import CoreML

/// One decoder step: consume a token at a position, give the logits for the next token. The greedy loop is
/// written against this, so that it can be tested without a model.
package protocol TokenDecoder {
    /// Feeds `token` at `position` (0-based, the prompt's first token at 0) and passes the next-token logits to
    /// `body`, valid only during the call.
    func step<R>(token: Int, position: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R

    /// Feeds the prompt at positions `0 ..< tokens.count` and passes the logits after its last token to `body`,
    /// valid only during the call. Returns `body`'s result and the number of decoder calls made. The default feeds
    /// the tokens one step at a time; a decoder that can feed them at once does so in one call.
    func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> (result: R, calls: Int)
}

extension TokenDecoder {
    package func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> (result: R, calls: Int) {
        precondition(!tokens.isEmpty, "the prompt is empty")
        for (position, token) in tokens.dropLast().enumerated() {
            try Task.checkCancellation()
            try step(token: token, position: position) { _ in }
        }
        try Task.checkCancellation()
        return (try step(token: tokens[tokens.count - 1], position: tokens.count - 1, body), tokens.count)
    }
}

/// The explicit-cache TextDecoder (docs/model-contract.md section 2.3) and the state it needs: the self-attention
/// cache, owned here and refilled slot by slot, and the per-chunk cross-attention inputs.
///
/// All arrays are allocated once and reused for every step and every chunk; the feature provider is built once per
/// chunk; the outputs are written by Core ML into arrays allocated here (`outputBackings`), so a step allocates no
/// tensors. In a float16 build the cache and the new slot live in IOSurface-backed arrays (`MultiArrays.makeShared`),
/// which the Neural Engine reads in place: a step then copies nothing but the slot.
package final class TextDecoderSession: TokenDecoder {
    private let model: MLModel
    private let selfKeys: MLMultiArray
    private let selfValues: MLMultiArray
    private let inputID: MLMultiArray
    private let position: MLMultiArray
    private let encoderMask: MLMultiArray
    private let logits: MLMultiArray
    private let newKeys: MLMultiArray
    private let newValues: MLMultiArray
    private let options = MLPredictionOptions()
    private let encoderFrameCapacity: Int
    private var inputs: FixedFeatureProvider?
    /// Positions the cache holds (512): the longest sequence, prompt included.
    package let capacity: Int
    private let logitCount: Int

    package init(model: MLModel, configuration: VariantConfiguration, cacheType: MLMultiArrayDataType)
        throws(TranscriptionError)
    {
        let d = configuration.decoder
        self.model = model
        capacity = d.maxTokens
        logitCount = d.vocabSize
        encoderFrameCapacity = configuration.encoder.maxEncoderFrames
        selfKeys = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, d.maxTokens, d.headDim], cacheType)
        selfValues = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, d.maxTokens, d.headDim], cacheType)
        newKeys = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, 1, d.headDim], cacheType)
        newValues = try MultiArrays.makeShared([d.numLayers, d.numKVHeads, 1, d.headDim], cacheType)
        inputID = try MultiArrays.make([1, 1], .int32)
        position = try MultiArrays.make([1], .int32)
        encoderMask = try MultiArrays.make([1, encoderFrameCapacity], .float32)
        logits = try MultiArrays.make([1, d.vocabSize], .float32)
        options.outputBackings = ["logits": logits, "new_keys": newKeys, "new_values": newValues]
    }

    /// Starts a chunk: empties the cache (the contract's caller zeroes it per chunk; a stale slot is masked, but
    /// zeros cannot carry a NaN into a masked score) and takes CrossKV's outputs for this chunk as they are.
    package func begin(crossKeys: MLMultiArray, crossValues: MLMultiArray, validEncoderFrames: Int) {
        precondition((1 ... encoderFrameCapacity).contains(validEncoderFrames),
                     "\(validEncoderFrames) valid encoder frames, capacity \(encoderFrameCapacity)")
        MultiArrays.zero(selfKeys)
        MultiArrays.zero(selfValues)
        let mask = [Float](repeating: 1, count: validEncoderFrames)
            + [Float](repeating: 0, count: encoderFrameCapacity - validEncoderFrames)
        mask.withUnsafeBufferPointer { MultiArrays.setRows(encoderMask, $0, rows: 1, columns: encoderFrameCapacity) }
        inputs = FixedFeatureProvider([
            "input_ids": inputID, "position": position, "self_keys": selfKeys, "self_values": selfValues,
            "cross_keys": crossKeys, "cross_values": crossValues, "encoder_mask": encoderMask,
        ])
    }

    package func step<R>(token: Int, position: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
        guard let inputs else { preconditionFailure("step before begin") }
        precondition((0 ..< capacity).contains(position), "position \(position) outside the cache of \(capacity)")
        inputID.withUnsafeMutableBytes { bytes, _ in bytes.storeBytes(of: Int32(token), as: Int32.self) }
        self.position.withUnsafeMutableBytes { bytes, _ in bytes.storeBytes(of: Int32(position), as: Int32.self) }
        return try model.predict("TextDecoder", inputs, options: options) { outputs in
            // Core ML writes into the backings; if it ever hands back other arrays, read those.
            let newKeys = try outputs.array("new_keys", of: "TextDecoder")
            let newValues = try outputs.array("new_values", of: "TextDecoder")
            MultiArrays.copySlot(newKeys, into: selfKeys, at: position)
            MultiArrays.copySlot(newValues, into: selfValues, at: position)
            let logits = try outputs.array("logits", of: "TextDecoder")
            precondition(logits.strides.last == 1 && logits.count == logitCount, "logits are not \(logitCount) dense values")
            return try logits.withUnsafeBufferPointer(ofType: Float.self) { try body($0) }
        }
    }
}
