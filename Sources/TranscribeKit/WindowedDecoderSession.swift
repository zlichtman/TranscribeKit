import CoreML

/// The decoder of a format-2 variant (docs/windows.md) and the state it needs.
///
/// The decoder comes in sizes: a cross-attention length S and a cache of N slots. A chunk starts in the smallest
/// size that holds its valid encoder frames. Its prompt is fed in one call (`prefill_<S>`), which also computes the
/// cross-attention keys and values, written by Core ML straight into the arrays the steps read. Then come the
/// steps (`step_<S>`). A text that fills its cache moves to the next size: the cache and the cross-attention
/// inputs are copied over, and decoding goes on.
///
/// Why sizes: a step's time is the reading of the weights and of everything the call is handed. Measured on the
/// Neural Engine of an M5 Pro with the 8-bit Nano decoder: 0.94 ms with 438 frames and 512 slots, 0.81 ms with
/// 128 and 128. And the prompt in one call takes 0.8 ms where six steps and CrossKV took 7.
///
/// All arrays are allocated once and reused. In a float16 build they are IOSurface-backed
/// (`MultiArrays.makeShared`), so that the Neural Engine reads them in place.
///
/// The session starts with the largest size, which holds any chunk. Smaller sizes may be loaded later, on another
/// thread (`WindowedRemainder`): each is made there (`makeSize`), put into `arrivals`, and taken into use when the
/// next chunk begins.
package final class WindowedDecoderSession: TokenDecoder {
    final class Size {
        let crossFrames: Int
        let slots: Int
        let prefill: MLModel
        let step: MLModel
        /// `prefill`'s input: the chunk's encoder output, its valid frames first, zeros after.
        let encoderOutput: MLMultiArray
        let encoderMask: MLMultiArray
        /// `prefill` writes the cross-attention keys and values here (output backings); `step` reads them.
        let crossKeys: MLMultiArray
        let crossValues: MLMultiArray
        let selfKeys: MLMultiArray
        let selfValues: MLMultiArray
        let prefillInputs: FixedFeatureProvider
        let prefillOptions = MLPredictionOptions()
        /// The step's inputs for the current chunk (the cross-attention arrays are those the prefill returned).
        var stepInputs: FixedFeatureProvider?

        init(_ decoder: WindowedModels.Decoder, configuration: VariantConfiguration, type: MLMultiArrayDataType,
             promptIDs: MLMultiArray, logits: MLMultiArray, promptKeys: MLMultiArray, promptValues: MLMultiArray)
            throws(TranscriptionError)
        {
            let d = configuration.decoder
            crossFrames = decoder.size.crossFrames
            slots = decoder.size.cacheSlots
            prefill = decoder.prefill
            step = decoder.step
            encoderOutput = try MultiArrays.makeShared([1, crossFrames, configuration.encoder.hiddenSize], type)
            encoderMask = try MultiArrays.make([1, crossFrames], .float32)
            crossKeys = try MultiArrays.makeShared([d.numLayers, d.numHeads, crossFrames, d.headDim], type)
            crossValues = try MultiArrays.makeShared([d.numLayers, d.numHeads, crossFrames, d.headDim], type)
            selfKeys = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, slots, d.headDim], type)
            selfValues = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, slots, d.headDim], type)
            prefillInputs = FixedFeatureProvider([
                "input_ids": promptIDs, "encoder_output": encoderOutput, "encoder_mask": encoderMask,
            ])
            prefillOptions.outputBackings = [
                "logits": logits, "new_keys": promptKeys, "new_values": promptValues,
                "cross_keys": crossKeys, "cross_values": crossValues,
            ]
        }

        func setMask(validFrames: Int) {
            let mask = [Float](repeating: 1, count: validFrames) + [Float](repeating: 0, count: crossFrames - validFrames)
            mask.withUnsafeBufferPointer { MultiArrays.setRows(encoderMask, $0, rows: 1, columns: crossFrames) }
        }
    }

    /// The sizes in use, ascending. Changed in `begin` only, where sizes loaded since the last chunk join.
    private var sizes: [Size]
    /// Sizes made on another thread, waiting for the next chunk.
    let arrivals = Mailbox<Size>()
    private let configuration: VariantConfiguration
    private let type: MLMultiArrayDataType
    private var current = 0
    private var validFrames = 0
    private let promptTokens: Int
    private let logitCount: Int
    private let promptIDs: MLMultiArray
    private let inputID: MLMultiArray
    private let position: MLMultiArray
    private let logits: MLMultiArray
    private let promptKeys: MLMultiArray
    private let promptValues: MLMultiArray
    private let newKeys: MLMultiArray
    private let newValues: MLMultiArray
    private let stepOptions = MLPredictionOptions()
    /// Positions the largest cache holds (512): the longest sequence, prompt included.
    package let capacity: Int
    /// The decoder sizes in use since `begin`, by cross-attention length: more than one when the text outgrew a cache.
    package private(set) var sizesUsed: [Int] = []

    /// A session with one size, the largest: `decoder` has the full cross-attention length and cache. `type` is
    /// the type of the tensors that travel between models and of the cache.
    package init(decoder: WindowedModels.Decoder, configuration: VariantConfiguration, type: MLMultiArrayDataType)
        throws(TranscriptionError)
    {
        let d = configuration.decoder
        self.configuration = configuration
        self.type = type
        promptTokens = d.promptTokens ?? Tokenizer.promptTokenCount
        logitCount = d.vocabSize
        promptIDs = try MultiArrays.make([promptTokens], .int32)
        inputID = try MultiArrays.make([1, 1], .int32)
        position = try MultiArrays.make([1], .int32)
        logits = try MultiArrays.make([1, d.vocabSize], .float32)
        promptKeys = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, promptTokens, d.headDim], type)
        promptValues = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, promptTokens, d.headDim], type)
        newKeys = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, 1, d.headDim], type)
        newValues = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, 1, d.headDim], type)
        stepOptions.outputBackings = ["logits": logits, "new_keys": newKeys, "new_values": newValues]
        sizes = [try Size(decoder, configuration: configuration, type: type, promptIDs: promptIDs, logits: logits,
                          promptKeys: promptKeys, promptValues: promptValues)]
        capacity = decoder.size.cacheSlots
    }

    /// The cross-attention lengths of the sizes in use, ascending.
    package var crossFrameSizes: [Int] { sizes.map(\.crossFrames) }

    /// A further size for this session, with arrays of its own. It joins the session through `arrivals`. Reads
    /// only what never changes, so another thread may call it while the session decodes.
    func makeSize(_ decoder: WindowedModels.Decoder) throws(TranscriptionError) -> Size {
        try Size(decoder, configuration: configuration, type: type, promptIDs: promptIDs, logits: logits,
                 promptKeys: promptKeys, promptValues: promptValues)
    }

    /// Takes the sizes that arrived since the last chunk into use.
    private func admitArrivals() {
        for size in arrivals.takeAll() where !sizes.contains(where: { $0.crossFrames == size.crossFrames }) {
            sizes.insert(size, at: sizes.firstIndex { $0.crossFrames > size.crossFrames } ?? sizes.count)
        }
    }

    /// The first prediction of the two functions of `decoder`, on arrays of their own and Core ML's: what makes a
    /// size loaded beside a working session fast from its first chunk on. Returns the seconds of each by
    /// `TextDecoder.<function>`.
    static func firstPredictions(_ decoder: WindowedModels.Decoder, configuration: VariantConfiguration,
                                 type: MLMultiArrayDataType, prompt: [Int]) throws -> [String: TimeInterval]
    {
        let d = configuration.decoder
        let size = decoder.size
        let promptIDs = try MultiArrays.make([prompt.count], .int32)
        promptIDs.withUnsafeMutableBytes { bytes, _ in
            for (index, token) in prompt.enumerated() {
                bytes.storeBytes(of: Int32(token), toByteOffset: index * MemoryLayout<Int32>.stride, as: Int32.self)
            }
        }
        let mask = try MultiArrays.make([1, size.crossFrames], .float32)
        let ones = [Float](repeating: 1, count: 1) + [Float](repeating: 0, count: size.crossFrames - 1)
        ones.withUnsafeBufferPointer { MultiArrays.setRows(mask, $0, rows: 1, columns: size.crossFrames) }
        let options = MLPredictionOptions()
        var seconds: [String: TimeInterval] = [:]
        var start = ContinuousClock.now
        let (crossKeys, crossValues) = try decoder.prefill.predict(
            "TextDecoder",
            FixedFeatureProvider([
                "input_ids": promptIDs,
                "encoder_output": try MultiArrays.makeShared([1, size.crossFrames, configuration.encoder.hiddenSize], type),
                "encoder_mask": mask,
            ]), options: options) {
                (try $0.array("cross_keys", of: "TextDecoder"), try $0.array("cross_values", of: "TextDecoder"))
            }
        seconds["TextDecoder.\(VariantConfiguration.prefillFunction(size.crossFrames))"] = start.duration(to: .now).seconds
        start = .now
        let position = try MultiArrays.make([1], .int32)
        position.withUnsafeMutableBytes { bytes, _ in bytes.storeBytes(of: Int32(prompt.count), as: Int32.self) }
        let cache = [d.numLayers, d.numKVHeads, size.cacheSlots, d.headDim]
        try decoder.step.predict(
            "TextDecoder",
            FixedFeatureProvider([
                "input_ids": try MultiArrays.make([1, 1], .int32), "position": position,
                "self_keys": try MultiArrays.makeShared(cache, type), "self_values": try MultiArrays.makeShared(cache, type),
                "cross_keys": crossKeys, "cross_values": crossValues, "encoder_mask": mask,
            ]), options: options) { _ in }
        seconds["TextDecoder.\(VariantConfiguration.stepFunction(size.crossFrames))"] = start.duration(to: .now).seconds
        return seconds
    }

    /// Starts a chunk on `encoderOutput` (`[1, S', D]` with at least `validEncoderFrames` rows, in the build's
    /// precision): picks the smallest size that holds the valid frames, or with `size` the one of that
    /// cross-attention length, copies the valid rows in and empties that size's cache.
    package func begin(encoderOutput: MLMultiArray, validEncoderFrames: Int, size crossFrames: Int? = nil) {
        admitArrivals()
        let index = crossFrames.map { wanted in sizes.firstIndex { $0.crossFrames == wanted } }
            ?? sizes.firstIndex { $0.crossFrames >= validEncoderFrames }
        guard let index, validEncoderFrames >= 1, validEncoderFrames <= sizes[index].crossFrames else {
            preconditionFailure("\(validEncoderFrames) valid encoder frames, decoder sizes \(crossFrameSizes), asked for \(String(describing: crossFrames))")
        }
        current = index
        validFrames = validEncoderFrames
        let size = sizes[index]
        MultiArrays.copyRows(encoderOutput, into: size.encoderOutput, rows: validEncoderFrames)
        size.setMask(validFrames: validEncoderFrames)
        // A stale slot is masked, but zeros cannot carry a NaN into a masked score (as in format 1).
        MultiArrays.zero(size.selfKeys)
        MultiArrays.zero(size.selfValues)
        size.stepInputs = nil
        sizesUsed = [size.crossFrames]
    }

    package func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> (result: R, calls: Int) {
        precondition(tokens.count >= promptTokens, "a prompt of \(tokens.count) tokens; this decoder feeds \(promptTokens) at once")
        guard tokens.count == promptTokens else {
            // Text already written follows the prompt: one step per token.
            _ = try prompt(Array(tokens[..<promptTokens])) { _ in }
            for position in promptTokens ..< tokens.count - 1 {
                try Task.checkCancellation()
                try step(token: tokens[position], position: position) { _ in }
            }
            return (try step(token: tokens[tokens.count - 1], position: tokens.count - 1, body), tokens.count - promptTokens + 1)
        }
        let size = sizes[current]
        promptIDs.withUnsafeMutableBytes { bytes, _ in
            for (index, token) in tokens.enumerated() {
                bytes.storeBytes(of: Int32(token), toByteOffset: index * MemoryLayout<Int32>.stride, as: Int32.self)
            }
        }
        let result: R = try size.prefill.predict("TextDecoder", size.prefillInputs, options: size.prefillOptions) { outputs in
            MultiArrays.copySlots(try outputs.array("new_keys", of: "TextDecoder"), count: promptTokens, into: size.selfKeys, at: 0)
            MultiArrays.copySlots(try outputs.array("new_values", of: "TextDecoder"), count: promptTokens, into: size.selfValues, at: 0)
            // Core ML writes into the backings; if it ever hands back other arrays, the steps read those.
            size.stepInputs = stepInputs(size, crossKeys: try outputs.array("cross_keys", of: "TextDecoder"),
                                         crossValues: try outputs.array("cross_values", of: "TextDecoder"))
            return try withLogits(outputs, body)
        }
        return (result, 1)
    }

    package func step<R>(token: Int, position: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
        precondition((0 ..< capacity).contains(position), "position \(position) outside the cache of \(capacity)")
        while position >= sizes[current].slots { grow() }
        let size = sizes[current]
        guard let inputs = size.stepInputs else { preconditionFailure("step before the prompt") }
        inputID.withUnsafeMutableBytes { bytes, _ in bytes.storeBytes(of: Int32(token), as: Int32.self) }
        self.position.withUnsafeMutableBytes { bytes, _ in bytes.storeBytes(of: Int32(position), as: Int32.self) }
        return try size.step.predict("TextDecoder", inputs, options: stepOptions) { outputs in
            MultiArrays.copySlot(try outputs.array("new_keys", of: "TextDecoder"), into: size.selfKeys, at: position)
            MultiArrays.copySlot(try outputs.array("new_values", of: "TextDecoder"), into: size.selfValues, at: position)
            return try withLogits(outputs, body)
        }
    }

    private func stepInputs(_ size: Size, crossKeys: MLMultiArray, crossValues: MLMultiArray) -> FixedFeatureProvider {
        FixedFeatureProvider([
            "input_ids": inputID, "position": position, "self_keys": size.selfKeys, "self_values": size.selfValues,
            "cross_keys": crossKeys, "cross_values": crossValues, "encoder_mask": size.encoderMask,
        ])
    }

    private func withLogits<R>(_ outputs: MLFeatureProvider, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
        let logits = try outputs.array("logits", of: "TextDecoder")
        precondition(logits.strides.last == 1 && logits.count == logitCount, "logits are not \(logitCount) dense values")
        return try logits.withUnsafeBufferPointer(ofType: Float.self) { try body($0) }
    }

    /// Moves the chunk to the next size: its cache and cross-attention inputs are copied into that size's arrays.
    /// The rows beyond the copied ones hold zeros or an earlier chunk's values; the masks keep them out.
    private func grow() {
        precondition(current + 1 < sizes.count, "the text outgrew the largest cache")
        let old = sizes[current], new = sizes[current + 1]
        guard let inputs = old.stepInputs, let crossKeys = inputs.featureValue(for: "cross_keys")?.multiArrayValue,
              let crossValues = inputs.featureValue(for: "cross_values")?.multiArrayValue
        else { preconditionFailure("growing the cache before the prompt") }
        MultiArrays.zero(new.selfKeys)
        MultiArrays.zero(new.selfValues)
        MultiArrays.copySlots(old.selfKeys, count: old.slots, into: new.selfKeys, at: 0)
        MultiArrays.copySlots(old.selfValues, count: old.slots, into: new.selfValues, at: 0)
        MultiArrays.copySlots(crossKeys, count: old.crossFrames, into: new.crossKeys, at: 0)
        MultiArrays.copySlots(crossValues, count: old.crossFrames, into: new.crossValues, at: 0)
        new.setMask(validFrames: validFrames)
        new.stepInputs = stepInputs(new, crossKeys: new.crossKeys, crossValues: new.crossValues)
        current += 1
        sizesUsed.append(new.crossFrames)
    }
}
