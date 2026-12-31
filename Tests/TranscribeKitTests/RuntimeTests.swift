@testable import TranscribeKit
import CoreML
import Foundation
import Testing

@Suite("Cache slots and arrays")
struct MultiArrayTests {
    /// An array of `shape` whose element `i` (row-major) holds `i + 1`, as float32 or float16.
    static func numbered(_ shape: [Int], _ type: MLMultiArrayDataType) throws -> MLMultiArray {
        let array = try MultiArrays.make(shape, type)
        for i in 0 ..< array.count { array[i] = NSNumber(value: Float(i + 1)) }
        return array
    }

    static func floats(_ array: MLMultiArray) -> [Float] {
        (0 ..< array.count).map { array[$0].floatValue }
    }

    @Test(arguments: [MLMultiArrayDataType.float32, .float16])
    func copySlotWritesOnlyThatSlot(type: MLMultiArrayDataType) throws {
        let cache = try MultiArrays.make([2, 3, 8, 4], type)
        MultiArrays.zero(cache)
        let slot = try Self.numbered([2, 3, 1, 4], type)
        MultiArrays.copySlot(slot, into: cache, at: 5)
        let values = Self.floats(cache)
        for layer in 0 ..< 2 {
            for head in 0 ..< 3 {
                for position in 0 ..< 8 {
                    for i in 0 ..< 4 {
                        let value = values[((layer * 3 + head) * 8 + position) * 4 + i]
                        let expected: Float = position == 5 ? Float((layer * 3 + head) * 4 + i + 1) : 0
                        #expect(value == expected, "layer \(layer) head \(head) position \(position) element \(i)")
                    }
                }
            }
        }
    }

    @Test func copySlotFollowsStrides() throws {
        // A slot whose rows are padded to 6 elements (strides as Core ML may return them), into a dense cache.
        var storage = [Float](repeating: -1, count: 2 * 3 * 6)
        for row in 0 ..< 6 {
            for i in 0 ..< 4 { storage[row * 6 + i] = Float(row * 10 + i) }
        }
        let cache = try MultiArrays.make([2, 3, 8, 4], .float32)
        MultiArrays.zero(cache)
        try storage.withUnsafeMutableBytes { bytes in
            let slot = try MLMultiArray(dataPointer: bytes.baseAddress!, shape: [2, 3, 1, 4], dataType: .float32,
                                        strides: [18, 6, 6, 1])
            MultiArrays.copySlot(slot, into: cache, at: 7)
        }
        let values = Self.floats(cache)
        for row in 0 ..< 6 {
            for i in 0 ..< 4 {
                #expect(values[(row * 8 + 7) * 4 + i] == Float(row * 10 + i))
            }
        }
        #expect(values.filter { $0 != 0 }.count == 6 * 4 - 1)  // row 0 element 0 is 0 itself
    }

    @Test func float16RowsRoundTripAndRoundToNearestEven() throws {
        let array = try MultiArrays.make([1, 3, 4], .float16)
        // 1 + 2^-11 is halfway between 1 and 1 + 2^-10: ties go to the even 1. 1 + 3 * 2^-11 goes up to 1 + 2^-9.
        let values: [Float] = [1, 1 + 0x1p-11, 1 + 3 * 0x1p-11, 65504, -0.5, 0x1p-24, 3.14159, 1e-3]
        values.withUnsafeBufferPointer { MultiArrays.setRows(array, $0, rows: 2, columns: 4) }
        let back = MultiArrays.rows(of: array, count: 3)
        let expected: [Float] = [1, 1, 1 + 0x1p-9, 65504, -0.5, 0x1p-24, Float(Float16(3.14159)), Float(Float16(1e-3))]
        #expect(Array(back[0 ..< 8]) == expected)
        #expect(Array(back[8...]) == [0, 0, 0, 0], "rows after the written ones are zeroed")
    }

    @Test func denseStrides() {
        #expect(MultiArrays.denseStrides([4, 4, 512, 128]) == [262_144, 65536, 128, 1])
        #expect(MultiArrays.denseStrides([1]) == [1])
    }

    /// Widths whose rows a pixel buffer pads (3, 5, 130) and one it does not (128).
    @Test(arguments: [3, 5, 128, 130])
    func sharedArraysBehaveLikeHeapArrays(width: Int) throws {
        let cache = try MultiArrays.makeShared([2, 3, 8, width], .float16)
        #expect(cache.dataType == .float16 && cache.shape.map(\.intValue) == [2, 3, 8, width])
        #expect(Self.floats(cache).allSatisfy { $0 == 0 }, "a new shared array is zeroed")
        let slot = try MultiArrays.makeShared([2, 3, 1, width], .float16)
        let numbers = (0 ..< 6 * width).map { Float($0 % 2000) }
        // Fill the slot through its strides, as Core ML's output would be laid out.
        slot.withUnsafeMutableBytes { bytes, strides in
            let halves = bytes.bindMemory(to: Float16.self)
            for row in 0 ..< 6 {
                for i in 0 ..< width {
                    halves[(row / 3) * strides[0] + (row % 3) * strides[1] + i * strides[3]] = Float16(numbers[row * width + i])
                }
            }
        }
        MultiArrays.copySlot(slot, into: cache, at: 6)
        for row in 0 ..< 6 {
            for position in 0 ..< 8 {
                for i in [0, width / 2, width - 1] {
                    let value = cache[[row / 3, row % 3, position, i] as [NSNumber]].floatValue
                    #expect(value == (position == 6 ? numbers[row * width + i] : 0), "row \(row) position \(position) element \(i)")
                }
            }
        }
        MultiArrays.zero(cache)
        #expect(Self.floats(cache).allSatisfy { $0 == 0 })

        let rows = try MultiArrays.makeShared([1, 4, width], .float16)
        let values = (0 ..< 3 * width).map { Float($0) * 0.25 }
        values.withUnsafeBufferPointer { MultiArrays.setRows(rows, $0, rows: 3, columns: width) }
        #expect(MultiArrays.rows(of: rows, count: 4) == values + [Float](repeating: 0, count: width))
    }

    @Test(arguments: [MLMultiArrayDataType.float32, .float16])
    func copySlotsMovesTheFirstRowsOfEveryPlane(type: MLMultiArrayDataType) throws {
        // Six slots of a [2, 3, 6, 4] array (the prompt's, or a short cache) into a cache of 16 at position 0,
        // and three of them at position 10.
        let source = try Self.numbered([2, 3, 6, 4], type)
        for shared in [false, true] {
            let cache = shared ? try MultiArrays.makeShared([2, 3, 16, 4], type) : try MultiArrays.make([2, 3, 16, 4], type)
            MultiArrays.zero(cache)
            MultiArrays.copySlots(source, count: 6, into: cache, at: 0)
            MultiArrays.copySlots(source, count: 3, into: cache, at: 10)
            for plane in 0 ..< 6 {
                for position in 0 ..< 16 {
                    for i in 0 ..< 4 {
                        let row: Int? = position < 6 ? position : (10 ..< 13).contains(position) ? position - 10 : nil
                        let expected = row.map { Float((plane * 6 + $0) * 4 + i + 1) } ?? 0
                        let value = cache[[plane / 3, plane % 3, position, i] as [NSNumber]].floatValue
                        #expect(value == expected, "shared \(shared) plane \(plane) position \(position) element \(i)")
                    }
                }
            }
        }
    }

    @Test func copyRowsTakesTheValidRowsAndZeroesTheRest() throws {
        // An encoder output of 8 rows, 5 of them valid, into decoder inputs of 6 and of 12 rows.
        let source = try MultiArrays.makeShared([1, 8, 130], .float16)
        let values = (0 ..< 8 * 130).map { Float($0 % 500) }
        values.withUnsafeBufferPointer { MultiArrays.setRows(source, $0, rows: 8, columns: 130) }
        for rows in [6, 12] {
            let target = try MultiArrays.makeShared([1, rows, 130], .float16)
            let stale = [Float](repeating: 7, count: rows * 130)
            stale.withUnsafeBufferPointer { MultiArrays.setRows(target, $0, rows: rows, columns: 130) }
            MultiArrays.copyRows(source, into: target, rows: 5)
            #expect(MultiArrays.rows(of: target, count: rows) == Array(values[0 ..< 5 * 130]) + [Float](repeating: 0, count: (rows - 5) * 130))
        }
    }

    @Test func sharedArraysFallBackToTheHeap() throws {
        // Only float16 has a pixel format; float32 and rank 1 get ordinary arrays.
        let float32 = try MultiArrays.makeShared([2, 4], .float32)
        #expect(float32.dataType == .float32 && float32.strides.map(\.intValue) == [4, 1])
        let vector = try MultiArrays.makeShared([7], .float16)
        #expect(vector.shape.map(\.intValue) == [7])
    }
}

@Suite("Argmax and the greedy loop")
struct GreedyDecodingTests {
    /// A decoder that returns scripted logits: after `token` at `position`, the logits favour `script[position]`.
    final class ScriptedDecoder: TokenDecoder {
        let script: [Int: Int]
        let vocabulary: Int
        let fallback: Int
        var fed: [(token: Int, position: Int)] = []

        init(script: [Int: Int], vocabulary: Int = 32, fallback: Int = 9) {
            self.script = script
            self.vocabulary = vocabulary
            self.fallback = fallback
        }

        func step<R>(token: Int, position: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
            fed.append((token, position))
            var logits = [Float](repeating: -1, count: vocabulary)
            logits[script[position] ?? fallback] = 5
            return try logits.withUnsafeBufferPointer(body)
        }
    }

    static let prompt = [13, 7, 4, 5, 22, 6]

    @Test func argmaxTakesTheFirstOfEqualMaxima() throws {
        let values: [Float] = [0, 3, -1, 3, 2, 3]
        #expect(try values.withUnsafeBufferPointer(Argmax.index) == 1)
        let large = (0 ..< 16384).map { Float($0 % 1000) }  // 999 first at index 999
        #expect(try large.withUnsafeBufferPointer(Argmax.index) == 999)
    }

    @Test func argmaxRejectsNonFiniteLogits() {
        for bad: Float in [.nan, .infinity, -.infinity] {
            let values: [Float] = [0, 1, bad, 2]
            #expect(throws: TranscriptionError.self) { try values.withUnsafeBufferPointer(Argmax.index) }
        }
    }

    @Test func stopsAtEndOfTextAndFeedsPositionsInOrder() throws {
        // Generated: 20 (after position 5), 21 (after 6), then end-of-text 3 (after 7).
        let decoder = ScriptedDecoder(script: [5: 20, 6: 21, 7: 3])
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
            .run(decoder, prompt: Self.prompt)
        #expect(result == GreedyDecoding.Result(tokens: [20, 21], reachedLimit: false, steps: 8))
        #expect(decoder.fed.map(\.token) == Self.prompt + [20, 21])
        #expect(decoder.fed.map(\.position) == Array(0 ..< 8))
    }

    @Test func stopsWhenTheSequenceFillsTheCache() throws {
        // Never end-of-text: the reference stops when prompt + output reaches max_length (512): 506 tokens.
        let decoder = ScriptedDecoder(script: [:])
        var counts: [Int] = []
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
            .run(decoder, prompt: Self.prompt) { counts.append($0) }
        #expect(result.tokens.count == 506)
        #expect(result.reachedLimit)
        #expect(result.steps == 511, "positions 0 to 510; the last token is not fed")
        #expect(decoder.fed.last?.position == 510)
        #expect(counts == Array(1 ... 506))
    }

    @Test func endOfTextAtTheLastPositionIsNotALimit() throws {
        // End-of-text predicted after position 510 (the 506th generated slot): generation ends normally.
        let decoder = ScriptedDecoder(script: [510: 3])
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
            .run(decoder, prompt: Self.prompt)
        #expect(result.tokens.count == 505)
        #expect(!result.reachedLimit)
    }

    @Test func stopsAtTheTokenLimit() throws {
        let decoder = ScriptedDecoder(script: [:])
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: 4)
            .run(decoder, prompt: Self.prompt)
        #expect(result == GreedyDecoding.Result(tokens: [9, 9, 9, 9], reachedLimit: true, steps: 9))
    }

    @Test func endOfTextFirstGivesNoTokens() throws {
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: 1)
            .run(ScriptedDecoder(script: [5: 3]), prompt: Self.prompt)
        #expect(result == GreedyDecoding.Result(tokens: [], reachedLimit: false, steps: 6))
    }

    /// A decoder that feeds the whole prompt in one call, as a format-2 decoder does.
    final class PrefillingDecoder: TokenDecoder {
        let inner: ScriptedDecoder
        var promptCalls = 0

        init(script: [Int: Int]) { inner = ScriptedDecoder(script: script) }

        func step<R>(token: Int, position: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
            try inner.step(token: token, position: position, body)
        }

        func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> (result: R, calls: Int) {
            promptCalls += 1
            for (position, token) in tokens.dropLast().enumerated() { inner.fed.append((token, position)) }
            return (try inner.step(token: tokens[tokens.count - 1], position: tokens.count - 1, body), 1)
        }
    }

    @Test func aPromptFedInOneCallGivesTheSameTokensInFewerCalls() throws {
        let script = [5: 20, 6: 21, 7: 3]
        let stepwise = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
            .run(ScriptedDecoder(script: script), prompt: Self.prompt)
        let decoder = PrefillingDecoder(script: script)
        let prefilled = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
            .run(decoder, prompt: Self.prompt)
        #expect(prefilled.tokens == stepwise.tokens && prefilled.reachedLimit == stepwise.reachedLimit)
        #expect(stepwise.steps == 8 && prefilled.steps == 3, "one call for the six prompt tokens, then one per token")
        #expect(decoder.promptCalls == 1)
        #expect(decoder.inner.fed.map(\.position) == Array(0 ..< 8))
    }

    @Test func theDefaultPromptFeedsOneTokenAStep() throws {
        let decoder = ScriptedDecoder(script: [5: 17])
        let (token, calls) = try decoder.prompt(Self.prompt, Argmax.index)
        #expect(token == 17 && calls == 6)
        #expect(decoder.fed.map(\.token) == Self.prompt && decoder.fed.map(\.position) == Array(0 ..< 6))
    }

    @Test func stopsWhenCancelled() async throws {
        let task = Task {
            try await Task.sleep(for: .seconds(10))
            return try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
                .run(ScriptedDecoder(script: [:]), prompt: Self.prompt)
        }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        // Cancelled during the loop: the check between steps stops it.
        let decoder = CancellingDecoder()
        let looping = Task { try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil).run(decoder, prompt: Self.prompt) }
        await #expect(throws: CancellationError.self) { try await looping.value }
        #expect(decoder.steps == 10)
    }

    /// Cancels its own task at its tenth step.
    final class CancellingDecoder: TokenDecoder, @unchecked Sendable {
        var steps = 0
        func step<R>(token: Int, position: Int, _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
            steps += 1
            if steps == 10 { withUnsafeCurrentTask { $0?.cancel() } }
            return try [Float](repeating: 0, count: 8).withUnsafeBufferPointer(body)
        }
    }
}

@Suite("Variant folders and options")
struct ModelFolderTests {
    /// The contract's config.json (section 6) for nano-fp16.
    static let config = """
    {"format_version": 1, "variant": "nano-fp16", "source_repo": "CohereLabs/cohere-transcribe-2.0-nano",
     "source_revision": "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8", "precision": "fp16",
     "encoder": {"hidden_size": 768, "num_layers": 24, "max_feature_frames": 3500, "max_encoder_frames": 438, "num_mel_bins": 128},
     "decoder": {"kind": "explicit", "num_layers": 4, "hidden_size": 1024, "num_heads": 8, "num_kv_heads": 4, "head_dim": 128,
                 "vocab_size": 16384, "max_tokens": 512},
     "frontend": {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160, "preemphasis": 0.97,
                  "dither": 1e-05, "max_audio_clip_s": 35, "overlap_chunk_second": 5, "min_energy_window_samples": 1600},
     "tokens": {"decoder_start": 13764, "start_of_context": 7, "start_of_transcript": 4, "pnc": 5, "verbatim": 221,
                "clean": 222, "unklang": 21, "eos": 3, "pad": 2, "last_special_id": 254,
                "languages": {"ar": 28, "de": 76, "el": 77, "en": 62, "es": 169, "fr": 69, "it": 97, "ja": 98, "ko": 110,
                              "nl": 60, "pl": 148, "pt": 149, "vi": 194, "zh": 50}}}
    """

    /// A tokenizer.json with 16,384 ids whose special tokens sit at the contract's ids.
    static func tokenizerJSON(endOfTextID: Int = 3) throws -> Data {
        var named: [Int: String] = [2: "<pad>", endOfTextID: "<|endoftext|>", 4: "<|startoftranscript|>", 5: "<|pnc|>",
                                    7: "<|startofcontext|>", 21: "<|unklang|>", 221: "<|verbatim|>", 222: "<|clean|>",
                                    13764: "\u{2581}"]
        for (code, id) in ["ar": 28, "de": 76, "el": 77, "en": 62, "es": 169, "fr": 69, "it": 97, "ja": 98, "ko": 110,
                           "nl": 60, "pl": 148, "pt": 149, "vi": 194, "zh": 50] {
            named[id] = "<|\(code)|>"
        }
        var vocab: [String: Int] = [:]
        for id in 0 ..< 16384 { vocab[named[id] ?? "t\(id)"] = id }
        let added = (0 ... 254).map { ["id": $0, "content": named[$0] ?? "t\($0)", "special": true] as [String: Any] }
        return try JSONSerialization.data(withJSONObject: ["model": ["vocab": vocab], "added_tokens": added])
    }

    /// A temporary variant folder with empty model packages.
    static func makeFolder(config: String = config, tokenizer: Data? = nil, compiled: Bool = false) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-folder-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        try Data(config.utf8).write(to: directory.appendingPathComponent("config.json"))
        try (tokenizer ?? tokenizerJSON()).write(to: directory.appendingPathComponent("tokenizer.json"))
        for name in ["AudioEncoder", "CrossKV", "TextDecoder"] {
            try FileManager.default.createDirectory(at: directory.appendingPathComponent(name + ".mlpackage"),
                                                    withIntermediateDirectories: true)
            if compiled {
                try FileManager.default.createDirectory(at: directory.appendingPathComponent(name + ".mlmodelc"),
                                                        withIntermediateDirectories: true)
            }
        }
        return directory
    }

    @Test func parsesTheContractConfig() throws {
        let config = try VariantConfiguration(data: Data(Self.config.utf8))
        #expect(config.incompatibilities().isEmpty)
        #expect(config.decoder.numKVHeads == 4)
        #expect(config.frontend.nFft == 512)
        #expect(config.frontend.maxAudioClipS == 35)
        #expect(config.tokens.languages["ja"] == 98)
        #expect(config.tokens.lastSpecialId == 254)
    }

    @Test func encoderFrames() {
        #expect(VariantConfiguration.encoderFrameCount(featureFrames: 3500) == 438)
        #expect(VariantConfiguration.encoderFrameCount(featureFrames: 1002) == 126)
        #expect(VariantConfiguration.encoderFrameCount(featureFrames: 2) == 1)
        #expect(VariantConfiguration.encoderFrameCount(featureFrames: 9) == 2)
    }

    @Test(arguments: [
        ("\"format_version\": 1", "\"format_version\": 3", "format_version 3"),
        ("\"kind\": \"explicit\"", "\"kind\": \"stateful\"", "decoder.kind \"stateful\""),
        ("\"kind\": \"explicit\"", "\"kind\": \"prefill\"", "decoder.kind \"prefill\""),
        ("\"n_fft\": 512", "\"n_fft\": 400", "frontend.n_fft 400"),
        ("\"max_encoder_frames\": 438", "\"max_encoder_frames\": 437", "encoder.max_encoder_frames 437"),
        ("\"max_audio_clip_s\": 35", "\"max_audio_clip_s\": 40", "frontend.max_audio_clip_s 40"),
        ("\"precision\": \"fp16\"", "\"precision\": \"int8\"", "precision \"int8\""),
    ])
    func rejectsConfigsThisRuntimeCannotRun(original: String, replacement: String, problem: String) throws {
        let text = Self.config.replacingOccurrences(of: original, with: replacement)
        let problems = try VariantConfiguration(data: Data(text.utf8)).incompatibilities()
        #expect(problems.count == 1)
        #expect(problems.first?.hasPrefix(problem) == true, "\(problems)")
    }

    /// The config of a format-2 variant (docs/windows.md): the contract's, with the encoder's windows, a prefill
    /// decoder in three sizes, and no CrossKV in `runtime`.
    static let windowedConfig = config
        .replacingOccurrences(of: "\"format_version\": 1", with: "\"format_version\": 2")
        .replacingOccurrences(of: "\"num_mel_bins\": 128}", with: "\"num_mel_bins\": 128, \"windows\": [512, 1024, 2048, 3500]}")
        .replacingOccurrences(of: "\"kind\": \"explicit\"", with: "\"kind\": \"prefill\"")
        .replacingOccurrences(of: "\"max_tokens\": 512}", with:
            "\"max_tokens\": 512, \"prompt_tokens\": 6, \"cross_frames\": [128, 256, 438], \"cache_slots\": [128, 256, 512]}")
        .replacingOccurrences(of: "\"zh\": 50}}}", with: """
            "zh": 50}},
             "runtime": {"macos": {"encoder": "gpu", "decoder": "ne", "windows": "1024, 3500", "encoder_1024": "ne"},
                         "ios": {"encoder": "ne", "decoder": "ne", "encoder_512": "gpu", "windows": "3500",
                                 "decoder_sizes": "128"}}}
            """)

    @Test func leavesOutWhatTheAppsMemoryMayNotHold() {
        // No limit known (a Mac): everything fits.
        #expect(MemoryRoom.hasRoom(for: 5_000_000_000, available: nil))
        // A phone: a piece fits when its files and the reserve are below what the app may still take.
        #expect(MemoryRoom.hasRoom(for: 400_000_000, available: 1_200_000_000))
        #expect(!MemoryRoom.hasRoom(for: 400_000_000, available: 900_000_000))
        #expect(!MemoryRoom.hasRoom(for: 1_900_000_000, available: 900_000_000))
        #if os(macOS)
        #expect(MemoryRoom.available() == nil)
        #endif
    }

    @Test func parsesAFormatTwoConfig() throws {
        let config = try VariantConfiguration(data: Data(Self.windowedConfig.utf8))
        #expect(config.incompatibilities().isEmpty, "\(config.incompatibilities())")
        #expect(config.isWindowed)
        #expect(config.encoder.windows == [512, 1024, 2048, 3500])
        #expect(config.decoderSizes == [
            VariantConfiguration.DecoderSize(crossFrames: 128, cacheSlots: 128),
            VariantConfiguration.DecoderSize(crossFrames: 256, cacheSlots: 256),
            VariantConfiguration.DecoderSize(crossFrames: 438, cacheSlots: 512),
        ])
        // A platform's list of windows always keeps the full one; a platform that names none loads them all.
        #expect(config.windows(platform: "macos") == [1024, 3500])
        #expect(config.windows(platform: "ios") == [3500])
        #expect(config.windows(platform: "elsewhere") == [512, 1024, 2048, 3500])
        // The list belongs to the recommended placement: a caller who chose the encoder's units gets every window.
        #expect(config.windows(platform: "macos", followingRecommendation: false) == [512, 1024, 2048, 3500])
        // Decoder sizes likewise: a platform's list keeps the largest; a platform that names none loads all.
        #expect(config.decoderSizes(platform: "ios").map(\.crossFrames) == [128, 438])
        #expect(config.decoderSizes(platform: "macos").map(\.crossFrames) == [128, 256, 438])
        #expect(config.encoderUnits(window: 1024, platform: "macos") == .cpuAndNeuralEngine)
        #expect(config.encoderUnits(window: 3500, platform: "macos") == nil)
        #expect(config.recommendedComputeUnits(platform: "macos") == [.encoder: .cpuAndGPU, .decoder: .cpuAndNeuralEngine])
        #expect(VariantConfiguration.windowFunction(1024) == "window_1024")
        #expect(VariantConfiguration.prefillFunction(128) == "prefill_128")
        #expect(VariantConfiguration.stepFunction(438) == "step_438")
        // The contract's own config is format 1 and has none of this.
        let classic = try VariantConfiguration(data: Data(Self.config.utf8))
        #expect(!classic.isWindowed && classic.decoderSizes.isEmpty && classic.windows(platform: "macos").isEmpty)
    }

    @Test(arguments: [
        ("\"windows\": [512, 1024, 2048, 3500]", "\"windows\": [512, 1024, 2048]", "encoder.windows"),
        ("\"windows\": [512, 1024, 2048, 3500]", "\"windows\": [1024, 512, 3500]", "encoder.windows"),
        ("\"cross_frames\": [128, 256, 438]", "\"cross_frames\": [128, 256, 400]", "decoder.cross_frames"),
        ("\"cache_slots\": [128, 256, 512]", "\"cache_slots\": [128, 512]", "decoder.cache_slots"),
        ("\"cache_slots\": [128, 256, 512]", "\"cache_slots\": [6, 256, 512]", "decoder.cache_slots"),
        ("\"prompt_tokens\": 6", "\"prompt_tokens\": 5", "decoder.prompt_tokens 5"),
        ("\"kind\": \"prefill\"", "\"kind\": \"explicit\"", "decoder.kind \"explicit\""),
        ("\"encoder_1024\": \"ne\"", "\"encoder_1024\": \"tpu\"", "runtime.macos.encoder_1024"),
    ])
    func rejectsFormatTwoConfigsThisRuntimeCannotRun(original: String, replacement: String, problem: String) throws {
        #expect(Self.windowedConfig.contains(original))
        let text = Self.windowedConfig.replacingOccurrences(of: original, with: replacement)
        let problems = try VariantConfiguration(data: Data(text.utf8)).incompatibilities()
        #expect(problems.count == 1, "\(problems)")
        #expect(problems.first?.hasPrefix(problem) == true, "\(problems)")
    }

    @Test func aFormatTwoFolderHasNoCrossKV() throws {
        let directory = try Self.makeFolder(config: Self.windowedConfig)
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.removeItem(at: directory.appendingPathComponent("CrossKV.mlpackage"))
        let folder = try ModelFolder(directory: directory)
        #expect(folder.models == [.audioEncoder, .textDecoder])
        #expect(Set(folder.modelURLs.keys) == [.audioEncoder, .textDecoder])
        // Format 1 needs all three.
        let classic = try Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: classic) }
        let crossKV = classic.appendingPathComponent("CrossKV.mlpackage")
        try FileManager.default.removeItem(at: crossKV)
        #expect {
            try ModelFolder(directory: classic)
        } throws: { error in
            guard case .modelNotFound(let url) = error as? TranscriptionError else { return false }
            return url.path == crossKV.path
        }
    }

    @Test func rejectsAConfigWithAMissingKey() throws {
        let text = Self.config.replacingOccurrences(of: "\"head_dim\": 128,", with: "")
        #expect(throws: DecodingError.self) { try VariantConfiguration(data: Data(text.utf8)) }
    }

    @Test func opensAValidFolder() throws {
        let directory = try Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let folder = try ModelFolder(directory: directory)
        #expect(folder.supportedLanguages.count == 14)
        #expect(folder.supportedLanguages.first == .arabic)
        #expect(folder.modelURLs[.textDecoder]?.lastPathComponent == "TextDecoder.mlpackage")
        #expect(try folder.prompt(for: TranscriptionOptions(language: .english)) == [13764, 7, 4, 5, 221, 62])
        #expect(try folder.prompt(for: TranscriptionOptions(mode: .clean)) == [13764, 7, 4, 5, 222, 21])
    }

    @Test func prefersCompiledModels() throws {
        let directory = try Self.makeFolder(compiled: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect(try ModelFolder(directory: directory).modelURLs[.audioEncoder]?.pathExtension == "mlmodelc")
    }

    @Test func reportsWhatIsMissing() throws {
        let missing = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-no-such-\(UUID().uuidString)")
        #expect(throws: TranscriptionError.modelNotFound(missing)) { try ModelFolder(directory: missing) }
        let directory = try Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let decoder = directory.appendingPathComponent("TextDecoder.mlpackage")
        try FileManager.default.removeItem(at: decoder)
        #expect {
            try ModelFolder(directory: directory)
        } throws: { error in
            guard case .modelNotFound(let url) = error as? TranscriptionError else { return false }
            return url.path == decoder.path
        }
    }

    @Test func rejectsATokenizerThatDisagreesWithTheConfig() throws {
        let directory = try Self.makeFolder(tokenizer: try Self.tokenizerJSON(endOfTextID: 1))
        defer { try? FileManager.default.removeItem(at: directory) }
        do {
            _ = try ModelFolder(directory: directory)
            Issue.record("opened a folder whose tokenizer disagrees with its config")
        } catch .invalidModel(_, let reason) {
            #expect(reason.contains("<|endoftext|> is 1, config says 3"), "\(reason)")
        } catch {
            Issue.record("unexpected \(error)")
        }
    }

    @Test func rejectsAStatefulDecoderVariant() throws {
        let directory = try Self.makeFolder(config: Self.config.replacingOccurrences(of: "\"explicit\"", with: "\"stateful\""))
        defer { try? FileManager.default.removeItem(at: directory) }
        #expect {
            try ModelFolder(directory: directory)
        } throws: { error in
            guard case .invalidModel(_, let reason) = error as? TranscriptionError else { return false }
            return reason.contains("explicit-cache")
        }
    }

    @Test func validatesOptions() throws {
        let directory = try Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let folder = try ModelFolder(directory: directory)
        let swahili = Language(rawValue: "sw")
        #expect(throws: TranscriptionError.unsupportedLanguage(swahili)) { try folder.prompt(for: TranscriptionOptions(language: swahili)) }
        let loud = TranscriptMode(rawValue: "loud")
        #expect(throws: TranscriptionError.unsupportedTranscriptMode(loud)) { try folder.prompt(for: TranscriptionOptions(mode: loud)) }
        for options in [TranscriptionOptions(maximumTokensPerChunk: 0), TranscriptionOptions(dither: -1),
                        TranscriptionOptions(dither: .nan)] {
            #expect { try folder.prompt(for: options) } throws: { error in
                if case .invalidOptions = error as? TranscriptionError { return true }
                return false
            }
        }
        #expect(try folder.prompt(for: TranscriptionOptions(language: .japanese, dither: 0, maximumTokensPerChunk: 1)).last == 98)
    }

    @Test func localStoreMapsNamesToFolders() async throws {
        let directory = try Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = LocalModelStore(root: directory.deletingLastPathComponent())
        #expect(try await store.directory(for: directory.lastPathComponent).standardizedFileURL.path == directory.standardizedFileURL.path)
        await #expect(throws: TranscriptionError.self) { try await store.directory(for: "no-such-model") }
        await #expect(throws: TranscriptionError.self) { try await store.directory(for: "../x") }
    }

    @Test func compiledModelKeyFollowsTheFiles() throws {
        let directory = try Self.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let package = directory.appendingPathComponent("CrossKV.mlpackage")
        let weights = package.appendingPathComponent("weights.bin")
        try Data([1, 2, 3]).write(to: weights)
        let first = try CompiledModelCache.key(for: package)
        #expect(try CompiledModelCache.key(for: package) == first, "stable while nothing changes")
        try Data([1, 2, 3, 4]).write(to: weights)
        #expect(try CompiledModelCache.key(for: package) != first, "a rebuilt package gets a new key")
        #expect(first.count == 32)
    }
}

@Suite("Public value types")
struct PublicTypeTests {
    @Test func timings() {
        let timings = TranscriptionTimings(audioDuration: 20, decoding: 0.5, total: 0.4, generatedTokens: 100)
        #expect(timings.tokensPerSecond == 200)
        #expect(timings.realTimeFactor == 0.02)
        #expect(TranscriptionTimings().realTimeFactor == 0)
    }

    @Test func computeUnits() {
        #expect([ComputeUnits.cpuOnly, .cpuAndGPU, .cpuAndNeuralEngine, .all].map(\.description)
            == ["cpuOnly", "cpuAndGPU", "cpuAndNeuralEngine", "all"])
        #expect(ComputeUnits.cpuAndGPU.coreML == .cpuAndGPU)
        #expect(ComputeUnits.recommended.description == "recommended")
        #expect(Transcriber.Configuration.default == Transcriber.Configuration(
            encoderComputeUnits: .recommended, crossKVComputeUnits: .recommended, decoderComputeUnits: .recommended))
        #expect(Transcriber.Configuration() == .default)
        #if os(macOS)
        #expect(Transcriber.Configuration.platformDefault.decoderComputeUnits == .cpuOnly)
        #expect(Transcriber.Configuration.platformDefault.encoderComputeUnits == .cpuAndGPU)
        #expect(Transcriber.Configuration.platformDefault.crossKVComputeUnits == .cpuAndGPU)
        #endif
    }

    @Test func defaultOptionsAreTheReferences() {
        let options = TranscriptionOptions()
        #expect(options.language == nil)
        #expect(options.mode == .verbatim)
        #expect(options.dither == 1e-5)
        #expect(options.maximumTokensPerChunk == nil)
        #expect(options.padsShortAudio && options.stopsRepetitionLoops && options.limitsTokensToAudioLength,
                "the guards are on by default")
    }
}
