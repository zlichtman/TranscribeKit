import CoreML

/// Several chunks decoded at once: the `lanes<B>_<S>` function of a format-2 decoder steps B sequences in one call,
/// each with its own token, position, cache and audio (docs/windows.md, "Lanes").
///
/// A call's time is mostly the reading of the weights, which the lanes share. Measured on the Neural Engine of an
/// M5 Pro with the float16 Nano decoder, 128 frames and 128 slots: 1.84 ms a call for one sequence, 3.34 ms for 16,
/// so 0.21 ms a token per lane; with 438 frames and 512 slots, 2.03 and 6.99 ms.
///
/// A lane starts its chunk with the size's single-sequence `prefill_<S>` (the prompt in one call), whose cache slots
/// and cross-attention keys and values are then copied into the lane's part of the lane arrays. Every array is lane
/// first, so a lane's part is one block. All arrays are made once and reused; in a float16 build the ones the
/// Neural Engine reads are IOSurface-backed (`MultiArrays.makeShared`).
final class LaneSet {
    let crossFrames: Int
    let slots: Int
    let lanes: Int
    private let prefill: MLModel
    private let model: MLModel
    let promptTokens: Int
    private let vocabulary: Int
    private let hiddenSize: Int

    // The prefill's arrays.
    private let promptIDs: MLMultiArray
    private let prefillEncoderOutput: MLMultiArray
    private let prefillMask: MLMultiArray
    private let prefillInputs: FixedFeatureProvider
    private let prefillOptions = MLPredictionOptions()

    // The lane function's arrays.
    private let inputIDs: MLMultiArray
    private let positions: MLMultiArray
    private let selfKeys: MLMultiArray
    private let selfValues: MLMultiArray
    private let crossKeys: MLMultiArray
    private let crossValues: MLMultiArray
    private let encoderMask: MLMultiArray
    private let logits: MLMultiArray
    private let newKeys: MLMultiArray
    private let newValues: MLMultiArray
    private let inputs: FixedFeatureProvider
    private let options = MLPredictionOptions()

    init(size: VariantConfiguration.DecoderSize, lanes: Int, slots: Int, prefill: MLModel, model: MLModel,
         configuration: VariantConfiguration, type: MLMultiArrayDataType) throws(TranscriptionError)
    {
        let d = configuration.decoder
        crossFrames = size.crossFrames
        self.slots = slots
        self.lanes = lanes
        self.prefill = prefill
        self.model = model
        promptTokens = d.promptTokens ?? Tokenizer.promptTokenCount
        vocabulary = d.vocabSize
        hiddenSize = configuration.encoder.hiddenSize
        promptIDs = try MultiArrays.make([promptTokens], .int32)
        prefillEncoderOutput = try MultiArrays.makeShared([1, crossFrames, hiddenSize], type)
        prefillMask = try MultiArrays.make([1, crossFrames], .float32)
        prefillInputs = FixedFeatureProvider([
            "input_ids": promptIDs, "encoder_output": prefillEncoderOutput, "encoder_mask": prefillMask,
        ])
        prefillOptions.outputBackings = [
            "logits": try MultiArrays.make([1, vocabulary], .float32),
            "new_keys": try MultiArrays.makeShared([d.numLayers, d.numKVHeads, promptTokens, d.headDim], type),
            "new_values": try MultiArrays.makeShared([d.numLayers, d.numKVHeads, promptTokens, d.headDim], type),
            "cross_keys": try MultiArrays.makeShared([d.numLayers, d.numHeads, crossFrames, d.headDim], type),
            "cross_values": try MultiArrays.makeShared([d.numLayers, d.numHeads, crossFrames, d.headDim], type),
        ]
        inputIDs = try MultiArrays.make([lanes, 1], .int32)
        positions = try MultiArrays.make([lanes], .int32)
        selfKeys = try MultiArrays.makeShared([lanes, d.numLayers, d.numKVHeads, slots, d.headDim], type)
        selfValues = try MultiArrays.makeShared([lanes, d.numLayers, d.numKVHeads, slots, d.headDim], type)
        crossKeys = try MultiArrays.makeShared([lanes, d.numLayers, d.numHeads, crossFrames, d.headDim], type)
        crossValues = try MultiArrays.makeShared([lanes, d.numLayers, d.numHeads, crossFrames, d.headDim], type)
        encoderMask = try MultiArrays.make([lanes, crossFrames], .float32)
        logits = try MultiArrays.make([lanes, vocabulary], .float32)
        newKeys = try MultiArrays.makeShared([lanes, d.numLayers, d.numKVHeads, 1, d.headDim], type)
        newValues = try MultiArrays.makeShared([lanes, d.numLayers, d.numKVHeads, 1, d.headDim], type)
        inputs = FixedFeatureProvider([
            "input_ids": inputIDs, "position": positions, "self_keys": selfKeys, "self_values": selfValues,
            "cross_keys": crossKeys, "cross_values": crossValues, "encoder_mask": encoderMask,
        ])
        options.outputBackings = ["logits": logits, "new_keys": newKeys, "new_values": newValues]
    }

    /// Starts `lane` on a chunk: its encoder output (`[1, R, D]`, the first `validFrames` rows valid) and `prompt`.
    /// Runs the prompt in one call and returns the first generated token (the argmax).
    func start(lane: Int, encoderOutput: MLMultiArray, validFrames: Int, prompt: [Int]) throws -> Int {
        try start(lane: lane, encoderOutput: encoderOutput, validFrames: validFrames, prompt: prompt, Argmax.index)
    }

    /// The same, passing the logits after the prompt to `body`, valid only during the call.
    func start<R>(lane: Int, encoderOutput: MLMultiArray, validFrames: Int, prompt: [Int],
                  _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
        precondition(lane >= 0 && lane < lanes && validFrames >= 1 && validFrames <= crossFrames)
        precondition(prompt.count == promptTokens, "a prompt of \(prompt.count) tokens; the prefill takes \(promptTokens)")
        MultiArrays.copyRows(encoderOutput, into: prefillEncoderOutput, rows: validFrames)
        let mask = [Float](repeating: 1, count: validFrames) + [Float](repeating: 0, count: crossFrames - validFrames)
        mask.withUnsafeBufferPointer { MultiArrays.setRows(prefillMask, $0, rows: 1, columns: crossFrames) }
        promptIDs.withUnsafeMutableBytes { bytes, _ in
            for (index, token) in prompt.enumerated() {
                bytes.storeBytes(of: Int32(token), toByteOffset: index * MemoryLayout<Int32>.stride, as: Int32.self)
            }
        }
        return try prefill.predict("TextDecoder", prefillInputs, options: prefillOptions) { outputs in
            // A stale slot is masked, but zeros cannot carry a NaN into a masked score.
            MultiArrays.zeroLane(selfKeys, lane: lane)
            MultiArrays.zeroLane(selfValues, lane: lane)
            MultiArrays.copySlots(try outputs.array("new_keys", of: "TextDecoder"), count: promptTokens,
                                  into: selfKeys, lane: lane, at: 0)
            MultiArrays.copySlots(try outputs.array("new_values", of: "TextDecoder"), count: promptTokens,
                                  into: selfValues, lane: lane, at: 0)
            MultiArrays.copySlots(try outputs.array("cross_keys", of: "TextDecoder"), count: crossFrames,
                                  into: crossKeys, lane: lane, at: 0)
            MultiArrays.copySlots(try outputs.array("cross_values", of: "TextDecoder"), count: crossFrames,
                                  into: crossValues, lane: lane, at: 0)
            encoderMask.withUnsafeMutableBytes { bytes, strides in
                let row = bytes.baseAddress!.advanced(by: lane * strides[0] * MemoryLayout<Float>.stride)
                    .assumingMemoryBound(to: Float.self)
                for frame in 0 ..< crossFrames { row[frame * strides[1]] = frame < validFrames ? 1 : 0 }
            }
            let first = try outputs.array("logits", of: "TextDecoder")
            precondition(first.strides.last == 1 && first.count == vocabulary, "logits are not \(vocabulary) dense values")
            return try first.withUnsafeBufferPointer(ofType: Float.self) { try body($0) }
        }
    }

    /// One call for every lane in `work` (each lane at most once): feeds each its token at its position, writes the
    /// new cache slots, and returns each lane's next token (the argmax), in the order of `work`. Lanes not in `work`
    /// compute something that is thrown away.
    func step(_ work: [(lane: Int, token: Int, position: Int)]) throws -> [Int] {
        try step(work) { _, logits in try Argmax.index(logits) }
    }

    /// The same, returning what `body` makes of each lane's logits; it gets the entry's index in `work`.
    func step<R>(_ work: [(lane: Int, token: Int, position: Int)],
                 _ body: (Int, UnsafeBufferPointer<Float>) throws -> R) throws -> [R] {
        precondition(!work.isEmpty)
        inputIDs.withUnsafeMutableBytes { ids, idStrides in
            positions.withUnsafeMutableBytes { places, placeStrides in
                for lane in 0 ..< lanes {
                    ids.storeBytes(of: Int32(0), toByteOffset: lane * idStrides[0] * 4, as: Int32.self)
                    places.storeBytes(of: Int32(0), toByteOffset: lane * placeStrides[0] * 4, as: Int32.self)
                }
                for entry in work {
                    precondition(entry.position >= 0 && entry.position < slots, "position \(entry.position) outside \(slots) slots")
                    ids.storeBytes(of: Int32(entry.token), toByteOffset: entry.lane * idStrides[0] * 4, as: Int32.self)
                    places.storeBytes(of: Int32(entry.position), toByteOffset: entry.lane * placeStrides[0] * 4, as: Int32.self)
                }
            }
        }
        return try model.predict("TextDecoder", inputs, options: options) { outputs in
            let keys = try outputs.array("new_keys", of: "TextDecoder")
            let values = try outputs.array("new_values", of: "TextDecoder")
            let scores = try outputs.array("logits", of: "TextDecoder")
            precondition(scores.strides.last == 1 && scores.count == lanes * vocabulary, "logits are not dense")
            let rowStride = scores.strides[0].intValue
            return try scores.withUnsafeBufferPointer(ofType: Float.self) { all in
                try work.enumerated().map { index, entry in
                    MultiArrays.copyLaneSlot(keys, into: selfKeys, lane: entry.lane, at: entry.position)
                    MultiArrays.copyLaneSlot(values, into: selfValues, lane: entry.lane, at: entry.position)
                    return try body(index, UnsafeBufferPointer(rebasing: all[entry.lane * rowStride ..< entry.lane * rowStride + vocabulary]))
                }
            }
        }
    }

    /// Gives `lane` the audio of `source`, a lane that `start` has started: its cross-attention arrays and mask.
    func copyAudio(from source: Int, to lane: Int) {
        MultiArrays.copyLane(crossKeys, from: source, to: lane, rows: crossFrames)
        MultiArrays.copyLane(crossValues, from: source, to: lane, rows: crossFrames)
        encoderMask.withUnsafeMutableBytes { bytes, strides in
            let row = strides[0] * MemoryLayout<Float>.stride
            memcpy(bytes.baseAddress! + lane * row, bytes.baseAddress! + source * row, crossFrames * strides[1] * MemoryLayout<Float>.stride)
        }
    }

    /// Gives `lane` the text of `source`: the first `count` slots of its cache.
    func copyText(from source: Int, to lane: Int, count: Int) {
        MultiArrays.copyLane(selfKeys, from: source, to: lane, rows: count)
        MultiArrays.copyLane(selfValues, from: source, to: lane, rows: count)
    }
}

/// The lanes of a set as the candidates of one chunk, for `BeamSearch`. Every lane gets the chunk's audio; a candidate
/// stays in its parent's lane where it can, and the others' texts are copied into the lanes that became free.
final class LaneBeams: BeamDecoder {
    private let laneSet: LaneSet
    private let encoderOutput: MLMultiArray
    private let validFrames: Int
    let width: Int
    /// The lane of each present candidate.
    private var lanes = [0]
    private var lanesWithAudio = 1

    init(_ set: LaneSet, width: Int, encoderOutput: MLMultiArray, validFrames: Int) {
        laneSet = set
        self.width = min(width, set.lanes)
        self.encoderOutput = encoderOutput
        self.validFrames = validFrames
    }

    var capacity: Int { laneSet.slots }

    func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
        lanes = [0]
        lanesWithAudio = 1
        // Text already written follows the prompt: one step per token.
        let atOnce = min(tokens.count, laneSet.promptTokens)
        guard tokens.count > atOnce else {
            return try laneSet.start(lane: 0, encoderOutput: encoderOutput, validFrames: validFrames, prompt: tokens, body)
        }
        try laneSet.start(lane: 0, encoderOutput: encoderOutput, validFrames: validFrames, prompt: Array(tokens[..<atOnce])) { _ in }
        for position in atOnce ..< tokens.count - 1 {
            try Task.checkCancellation()
            _ = try laneSet.step([(lane: 0, token: tokens[position], position: position)]) { _, _ in }
        }
        return try laneSet.step([(lane: 0, token: tokens[tokens.count - 1], position: tokens.count - 1)]) { try body($1) }[0]
    }

    func step(parents: [Int], tokens: [Int], position: Int, _ body: (Int, UnsafeBufferPointer<Float>) throws -> Void) throws {
        precondition(parents.count == tokens.count && parents.count <= width)
        var taken = Set<Int>(), next = [Int?](repeating: nil, count: parents.count)
        for (number, parent) in parents.enumerated() where taken.insert(lanes[parent]).inserted { next[number] = lanes[parent] }
        // No candidate that goes on in its own lane is overwritten: those lanes are taken.
        var free = (0 ..< width).filter { !taken.contains($0) }[...]
        for (number, parent) in parents.enumerated() where next[number] == nil {
            let lane = free.removeFirst()
            while lanesWithAudio <= lane {
                laneSet.copyAudio(from: 0, to: lanesWithAudio)
                lanesWithAudio += 1
            }
            laneSet.copyText(from: lanes[parent], to: lane, count: position)
            next[number] = lane
        }
        lanes = next.map { $0! }
        _ = try laneSet.step(zip(lanes, tokens).map { (lane: $0, token: $1, position: position) }, body)
    }
}

extension MultiArrays {
    /// Copies the first `rows` rows of every plane of lane `source` to lane `target` of one lane-first array
    /// (`[B, L, H, N, D]`).
    static func copyLane(_ array: MLMultiArray, from source: Int, to target: Int, rows: Int) {
        let shape = array.shape.map(\.intValue)
        precondition(shape.count == 5 && source != target && rows <= shape[3]
            && (0 ..< shape[0]).contains(source) && (0 ..< shape[0]).contains(target))
        guard rows > 0 else { return }
        let size = array.dataType.byteCount
        array.withUnsafeMutableBytes { bytes, strides in
            precondition(strides[4] == 1, "a cache's last axis is not dense")
            let base = bytes.baseAddress!
            let length = ((rows - 1) * strides[3] + shape[4]) * size
            for layer in 0 ..< shape[1] {
                for head in 0 ..< shape[2] {
                    let plane = layer * strides[1] + head * strides[2]
                    memcpy(base + (target * strides[0] + plane) * size, base + (source * strides[0] + plane) * size, length)
                }
            }
        }
    }

    /// Zeros lane `lane` of a lane-first array (`[B, ...]`).
    static func zeroLane(_ array: MLMultiArray, lane: Int) {
        let shape = array.shape.map(\.intValue)
        let elementSize = array.dataType.byteCount
        array.withUnsafeMutableBytes { bytes, strides in
            // The lane's block runs from its first element to the start of the next lane (or the end).
            let start = lane * strides[0] * elementSize
            let end = lane + 1 < shape[0] ? (lane + 1) * strides[0] * elementSize : bytes.count
            memset(bytes.baseAddress! + start, 0, end - start)
        }
    }

    /// `copySlots` into lane `lane` of a lane-first cache or cross-attention array (`[B, L, H, N, D]`): the first
    /// `count` rows of every plane of `source` (`[L, H, M, D]`) go to rows `position ..< position + count`.
    static func copySlots(_ source: MLMultiArray, count: Int, into target: MLMultiArray, lane: Int, at position: Int) {
        copyPlanes(source, sourceLane: nil, count: count, into: target, lane: lane, at: position)
    }

    /// Lane `lane`'s new slot of a lane function's output (`[B, L, H, 1, D]`) into slot `position` of the same lane of
    /// the cache (`[B, L, H, N, D]`).
    static func copyLaneSlot(_ slot: MLMultiArray, into cache: MLMultiArray, lane: Int, at position: Int) {
        copyPlanes(slot, sourceLane: lane, count: 1, into: cache, lane: lane, at: position)
    }

    private static func copyPlanes(_ source: MLMultiArray, sourceLane: Int?, count: Int, into target: MLMultiArray,
                                   lane: Int, at position: Int) {
        let sourceShape = source.shape.map(\.intValue), targetShape = target.shape.map(\.intValue)
        let s = sourceLane == nil ? sourceShape : Array(sourceShape.dropFirst())
        let t = Array(targetShape.dropFirst())
        precondition(s.count == 4 && t.count == 4 && s[0] == t[0] && s[1] == t[1] && s[3] == t[3]
            && count >= 0 && count <= s[2] && position >= 0 && position + count <= t[2]
            && lane >= 0 && lane < targetShape[0] && source.dataType == target.dataType,
            "cannot copy \(count) slots of \(sourceShape) into lane \(lane) of \(targetShape) at \(position)")
        let elementSize = source.dataType.byteCount
        let allSourceStrides = source.strides.map(\.intValue)
        let sourceBase = sourceLane.map { $0 * allSourceStrides[0] } ?? 0
        let sourceStrides = sourceLane == nil ? allSourceStrides : Array(allSourceStrides.dropFirst())
        source.withUnsafeBytes { from in
            target.withUnsafeMutableBytes { to, allTargetStrides in
                let targetBase = lane * allTargetStrides[0]
                let targetStrides = Array(allTargetStrides.dropFirst())
                let width = s[3]
                let contiguous = sourceStrides[3] == 1 && targetStrides[3] == 1
                let packed = contiguous && sourceStrides[2] == width && targetStrides[2] == width
                for layer in 0 ..< s[0] {
                    for head in 0 ..< s[1] {
                        let sourcePlane = from.baseAddress!
                            + (sourceBase + layer * sourceStrides[0] + head * sourceStrides[1]) * elementSize
                        let targetPlane = to.baseAddress! + (targetBase + layer * targetStrides[0]
                            + head * targetStrides[1] + position * targetStrides[2]) * elementSize
                        if packed {
                            memcpy(targetPlane, sourcePlane, count * width * elementSize)
                            continue
                        }
                        for row in 0 ..< count {
                            let sourceRow = sourcePlane + row * sourceStrides[2] * elementSize
                            let targetRow = targetPlane + row * targetStrides[2] * elementSize
                            if contiguous {
                                memcpy(targetRow, sourceRow, width * elementSize)
                            } else {
                                for i in 0 ..< width {
                                    memcpy(targetRow + i * targetStrides[3] * elementSize,
                                           sourceRow + i * sourceStrides[3] * elementSize, elementSize)
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
