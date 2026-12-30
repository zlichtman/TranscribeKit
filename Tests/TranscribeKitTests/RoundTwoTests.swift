@testable import TranscribeKit
import Foundation
@testable import ParityKit
import Testing

// Near-ties, compute units and input guards (docs/swift-runtime.md): the harness's near-tie rule, compute units from
// config.json, and the guards. None of these tests needs a model.

@Suite("Parity near-tie rule (contract section 7)")
struct NearTieRuleTests {
    typealias Difference = StageChecks.TokenDifference

    static func difference(step: Int = 3, gap: Double, margin: Double?) -> Difference {
        Difference(step: step, referenceToken: 10, token: 11, referenceTopTwoGap: gap, referenceMarginToToken: margin)
    }

    static func decoder(maxAbs: Double, differences: [Difference] = [], withinTolerance: Bool = true)
        -> StageChecks.DecoderResult
    {
        StageChecks.DecoderResult(steps: 50, maxAbs: maxAbs, maxAbsStep: 0, medianStepMaxAbs: maxAbs / 2,
                                  argmaxAgreements: 50 - differences.count, differences: differences,
                                  medianStepMilliseconds: 2, crossKVSeconds: 0.01,
                                  logitsWithinTolerance: withinTolerance,
                                  passed: withinTolerance && differences.isEmpty)
    }

    static func endToEnd(_ firstDifferences: [Difference?], chunksAlign: Bool = true) -> StageChecks.EndToEndResult {
        let chunks = firstDifferences.map { difference in
            StageChecks.ChunkComparison(sampleRange: [0, 16000], referenceSampleRange: nil, tokens: 20, referenceTokens: 20,
                                        firstDifference: difference, tokensEqual: difference == nil, endEqual: true,
                                        samples: 16000, padded: false, tokenBudget: 28, repetitionDetected: false,
                                        reachedTokenLimit: false)
        }
        let allEqual = firstDifferences.allSatisfy { $0 == nil } && chunksAlign
        return StageChecks.EndToEndResult(chunks: chunks, text: "a", referenceText: allEqual ? "a" : "b",
                                          textEqual: allEqual, timings: TranscriptionTimings(), allEqual: allEqual,
                                          chunksAlign: chunksAlign, passed: allEqual)
    }

    static func run(_ precision: String, _ cases: [ParityRun.CaseResult]) -> ParityRun {
        var run = ParityRun(modelDirectory: "/m", variant: "nano-\(precision)", precision: precision, units: "test",
                            thresholds: .forPrecision(precision), loadSeconds: 0, guards: "on", cases: cases)
        run.judge()
        return run
    }

    @Test func float32AcceptsNoDifference() {
        let rule = ParityThresholds.float32
        #expect(rule.tokenDifferences == .none)
        #expect(!rule.accepts(margin: 0, measuredLogitError: 1))
        #expect(!rule.accepts(margin: 1e-9, measuredLogitError: 10))
        let run = Self.run("fp32", [
            ParityRun.CaseResult(name: "a", decoder: Self.decoder(maxAbs: 4e-5, differences: [Self.difference(gap: 1e-6, margin: 1e-6)])),
        ])
        #expect(!run.passed, "float32 stays strict even at a margin far below its logit error")
        #expect(run.cases[0].decoder?.differences[0].accepted == false)
    }

    @Test func float16AcceptsOnlyMarginsBelowTheMeasuredError() {
        let rule = ParityThresholds.float16
        #expect(rule.tokenDifferences == .belowMeasuredLogitError)
        #expect(rule.accepts(margin: 0.034, measuredLogitError: 0.27))
        #expect(!rule.accepts(margin: 0.27, measuredLogitError: 0.27), "strictly below")
        #expect(!rule.accepts(margin: 0.3, measuredLogitError: 0.27))
        #expect(!rule.accepts(margin: 0.001, measuredLogitError: nil), "no decoder stage, no measured error")
        #expect(!rule.accepts(margin: .nan, measuredLogitError: 0.27), "no reference logits (long-form)")
        #expect(!rule.accepts(margin: nil, measuredLogitError: 0.27))
        #expect(!rule.accepts(margin: 0.001, measuredLogitError: .infinity))
    }

    @Test func theErrorIsTheLargestOfTheRunsDecoderStage() {
        // en_us-1852's real numbers: margin 0.034 in a run whose worst logit error is 0.267 on another case.
        let flip = Self.difference(step: 64, gap: 0.034, margin: 0.034)
        let run = Self.run("fp16", [
            ParityRun.CaseResult(name: "en_us-1852", decoder: Self.decoder(maxAbs: 0.17, differences: [flip]),
                                 endToEnd: Self.endToEnd([flip])),
            ParityRun.CaseResult(name: "nl_nl-1689", decoder: Self.decoder(maxAbs: 0.267)),
        ])
        #expect(run.measuredLogitError == 0.267)
        #expect(run.passed)
        #expect(run.cases[0].decoder?.differences[0].measuredLogitError == 0.267)
        #expect(run.cases[0].endToEnd?.chunks[0].firstDifference?.accepted == true)
        #expect(run.differenceLines.count == 2)
        #expect(run.differenceLines.allSatisfy { $0.contains("margin to ours 3.40e-02") && $0.contains("measured logit error 2.67e-01") && $0.hasSuffix(": accepted") },
                "\(run.differenceLines)")
    }

    @Test func aMarginAboveTheErrorFails() {
        // A GPU-like decoder (error 0.03) that flips a step with margin 0.092.
        let flip = Self.difference(step: 101, gap: 0.092, margin: 0.092)
        let run = Self.run("fp16", [
            ParityRun.CaseResult(name: "fr_fr-1735", decoder: Self.decoder(maxAbs: 0.03), endToEnd: Self.endToEnd([flip])),
        ])
        #expect(!run.passed)
        #expect(run.cases[0].endToEnd?.chunks[0].firstDifference?.accepted == false)
        #expect(run.differenceLines.first?.hasSuffix("NOT accepted") == true)
    }

    @Test func theMarginIsToOurTokenNotTheTopTwoGap() {
        // The port picked the reference's third token: the top-two gap is tiny, but the margin to the port's token is
        // what rounding would have had to overcome.
        let third = Self.difference(gap: 0.001, margin: 0.5)
        let run = Self.run("fp16", [
            ParityRun.CaseResult(name: "x", decoder: Self.decoder(maxAbs: 0.3, differences: [third])),
        ])
        #expect(!run.passed)
    }

    @Test func endToEndNeedsAlignedChunksAndJudgesEachChunksFirstDifference() {
        let small = Self.difference(gap: 0.01, margin: 0.01), large = Self.difference(gap: 0.5, margin: 0.5)
        let error = ParityRun.CaseResult(name: "d", decoder: Self.decoder(maxAbs: 0.2))
        #expect(Self.run("fp16", [error, ParityRun.CaseResult(name: "a", endToEnd: Self.endToEnd([nil, small]))]).passed)
        #expect(!Self.run("fp16", [error, ParityRun.CaseResult(name: "b", endToEnd: Self.endToEnd([small, large]))]).passed)
        #expect(!Self.run("fp16", [error, ParityRun.CaseResult(name: "c", endToEnd: Self.endToEnd([small], chunksAlign: false))]).passed)
        // Without the decoder stage nothing is measured, so nothing can be accepted.
        #expect(!Self.run("fp16", [ParityRun.CaseResult(name: "e", endToEnd: Self.endToEnd([small]))]).passed)
    }

    @Test func logitsOutOfToleranceFailWhateverTheDifferences() {
        let run = Self.run("fp32", [ParityRun.CaseResult(name: "x", decoder: Self.decoder(maxAbs: 2e-3, withinTolerance: false))])
        #expect(!run.passed)
    }
}

@Suite("Compute units from config.json (contract section 6)")
struct RecommendedComputeUnitsTests {
    static func config(runtime: String?) -> String {
        let base = ModelFolderTests.config
        guard let runtime else { return base }
        // Insert `"runtime": …` before the final closing brace.
        let end = base.lastIndex(of: "}")!
        return String(base[..<end]) + ", \"runtime\": \(runtime)}"
    }

    static let contractRuntime = """
    {"macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
     "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "cpu"}}
    """

    @Test func parsesTheRuntimeField() throws {
        let config = try VariantConfiguration(data: Data(Self.config(runtime: Self.contractRuntime).utf8))
        #expect(config.incompatibilities().isEmpty)
        #expect(config.recommendedComputeUnits(platform: "macos") == [.encoder: .cpuAndGPU, .crossKV: .cpuAndNeuralEngine,
                                                                     .decoder: .cpuAndNeuralEngine])
        #expect(config.recommendedComputeUnits(platform: "ios") == [.encoder: .cpuAndNeuralEngine,
                                                                   .crossKV: .cpuAndNeuralEngine, .decoder: .cpuOnly])
        #expect(config.recommendedComputeUnits(platform: "visionos").isEmpty)
        let absent = try VariantConfiguration(data: Data(Self.config(runtime: nil).utf8))
        #expect(absent.runtime == nil && absent.recommendedComputeUnits(platform: "macos").isEmpty)
    }

    @Test func rejectsUnknownUnitsButIgnoresUnknownPlatformsAndModels() throws {
        let bad = try VariantConfiguration(data: Data(Self.config(runtime: #"{"macos": {"encoder": "npu"}}"#).utf8))
        #expect(bad.incompatibilities() == [#"runtime.macos.encoder "npu" (expected cpu, gpu, ne or all)"#])
        let future = try VariantConfiguration(data: Data(Self.config(
            runtime: #"{"watchos": {"encoder": "cpu"}, "macos": {"aligner": "gpu", "decoder": "all"}}"#).utf8))
        #expect(future.incompatibilities().isEmpty)
        #expect(future.recommendedComputeUnits(platform: "macos") == [.decoder: .all])
    }

    @Test func resolvesRecommendedFromTheConfigThenThePlatformDefault() throws {
        let config = try VariantConfiguration(data: Data(Self.config(
            runtime: #"{"macos": {"crosskv": "ne", "decoder": "ne"}, "ios": {"decoder": "gpu"}}"#).utf8))
        let recommended = Transcriber.Configuration.default.modelComputeUnits
        #expect(recommended.resolved(for: config, platform: "macos")
            == ModelComputeUnits(encoder: .cpuAndGPU, crossKV: .cpuAndNeuralEngine, decoder: .cpuAndNeuralEngine),
            "the encoder, not named, takes the macOS default")
        let ios = recommended.resolved(for: config, platform: "ios")
        // The encoder, not named for iOS, takes the platform default; where that is the GPU (this test on a Mac),
        // iOS gets the Neural Engine instead.
        #expect(ios.encoder == .cpuAndNeuralEngine)
        // On iOS a recommended GPU is not followed (Core ML's GPU path needs more address space than an iPhone app
        // has): the Neural Engine takes its place for float16, the CPU for float32.
        #expect(config.precision == "fp16" && ios.decoder == .cpuAndNeuralEngine)
        let float32 = try VariantConfiguration(data: Data(Self.config(
            runtime: #"{"ios": {"encoder": "gpu", "crosskv": "all", "decoder": "cpu"}}"#)
            .replacingOccurrences(of: #""precision": "fp16""#, with: #""precision": "fp32""#).utf8))
        #expect(float32.precision == "fp32")
        #expect(recommended.resolved(for: float32, platform: "ios")
            == ModelComputeUnits(encoder: .cpuOnly, crossKV: .cpuOnly, decoder: .cpuOnly))
        // On a Mac the same recommendation is followed, and on iOS the GPU asked for explicitly is kept.
        #expect(recommended.resolved(for: config, platform: "macos").decoder == .cpuAndNeuralEngine)
        let askedFor = ModelComputeUnits(encoder: .cpuAndGPU, crossKV: .recommended, decoder: .all)
            .resolved(for: config, platform: "ios")
        #expect(askedFor.encoder == .cpuAndGPU && askedFor.decoder == .all)
        // Explicit units win over the config.
        let explicit = ModelComputeUnits(encoder: .cpuOnly, crossKV: .recommended, decoder: .all)
        #expect(explicit.resolved(for: config, platform: "macos")
            == ModelComputeUnits(encoder: .cpuOnly, crossKV: .cpuAndNeuralEngine, decoder: .all))
        // No runtime field: the platform defaults, as before this field existed.
        let plain = try VariantConfiguration(data: Data(Self.config(runtime: nil).utf8))
        let p = Transcriber.Configuration.platformDefault
        #expect(recommended.resolved(for: plain)
            == ModelComputeUnits(encoder: p.encoderComputeUnits, crossKV: p.crossKVComputeUnits, decoder: p.decoderComputeUnits))
        #expect(recommended.resolved(for: plain).isResolved && !recommended.isResolved)
    }

    @Test func modelDescriptionsShowWhatAVariantRecommendsHere() throws {
        let platform = VariantConfiguration.currentPlatform
        let named = try ModelFolderTests.makeFolder(config: Self.config(
            runtime: #"{"\#(platform)": {"encoder": "cpu", "crosskv": "all", "decoder": "ne"}}"#))
        let plain = try ModelFolderTests.makeFolder()
        let elsewhere = try ModelFolderTests.makeFolder(config: Self.config(runtime: #"{"elsewhere": {"encoder": "cpu"}}"#))
        let broken = try ModelFolderTests.makeFolder(config: Self.config(runtime: #"{"\#(platform)": {"decoder": "fast"}}"#))
        defer { for folder in [named, plain, elsewhere, broken] { try? FileManager.default.removeItem(at: folder) } }

        let description = try ModelDescription(directory: named)
        #expect(description.hasRecommendedComputeUnits)
        #expect(description.recommendedConfiguration == Transcriber.Configuration(
            encoderComputeUnits: .cpuOnly, crossKVComputeUnits: .all, decoderComputeUnits: .cpuAndNeuralEngine))
        for folder in [plain, elsewhere] {
            let description = try ModelDescription(directory: folder)
            #expect(!description.hasRecommendedComputeUnits)
            #expect(description.recommendedConfiguration == .platformDefault)
        }
        #expect {
            try ModelDescription(directory: broken)
        } throws: { error in
            guard case .invalidModel(_, let reason) = error as? TranscriptionError else { return false }
            return reason.contains("runtime.\(platform).decoder \"fast\"")
        }
    }

    @Test func thisPlatformsKey() {
        #if os(macOS)
        #expect(VariantConfiguration.currentPlatform == "macos")
        #elseif os(iOS)
        #expect(VariantConfiguration.currentPlatform == "ios")
        #endif
        #expect(ComputeUnits(configName: "gpu") == .cpuAndGPU)
        #expect(ComputeUnits(configName: "recommended") == nil)
        #expect(ModelComputeUnits(encoder: .cpuAndGPU, crossKV: .cpuAndNeuralEngine, decoder: .cpuOnly).description
            == "encoder=gpu,crosskv=ne,decoder=cpu")
    }
}

@Suite("Guards (report 14, section 3.6)")
struct GuardTests {
    typealias Scripted = GreedyDecodingTests.ScriptedDecoder

    @Test func repetitionStopNeedsEightRepeatsOfAGroupOfOneToEight() {
        let stop = RepetitionStop()
        #expect(stop.maximumGroupLength == 8 && stop.repeats == 8)
        for length in 1 ... 8 {
            let group = Array(100 ..< 100 + length)
            let prefix = [1, 2, 3]
            let eight = prefix + Array(repeating: group, count: 8).joined()
            let seven = prefix + Array(repeating: group, count: 7).joined()
            #expect(stop.endsInRepetition(eight), "group of \(length), 8 repeats")
            #expect(!stop.endsInRepetition(seven), "group of \(length), 7 repeats")
            #expect(!stop.endsInRepetition(eight + [5]), "the loop must be at the end")
            // Seven full repeats and a partial eighth: not yet.
            #expect(!stop.endsInRepetition(seven + group.dropLast()))
        }
        #expect(!stop.endsInRepetition([]))
        #expect(!stop.endsInRepetition(Array(0 ..< 500)))
        // A word that occurs often, but not back to back: "the cat the dog the cat ..."
        #expect(!stop.endsInRepetition(Array(repeating: [5, 6, 5, 7], count: 7).joined().map { $0 }))
    }

    @Test func repetitionStopNeedsFourRepeatsOfALongerGroup() {
        let stop = RepetitionStop()
        for length in [9, 12, 37, 60] {
            let sentence = Array(100 ..< 100 + length)
            let three = [1, 2, 3] + Array(repeating: sentence, count: 3).joined()
            #expect(!stop.endsInRepetition(three) && !stop.endsInRepetition(three + sentence.dropLast()), "group of \(length), 3 repeats")
            #expect(stop.endsInRepetition(three + sentence), "group of \(length), 4 repeats")
        }
        #expect(!stop.endsInRepetition(Array(repeating: Array(100 ..< 161), count: 4).joined().map { $0 }), "61 is beyond the stop")
        // Two copies of a phrase in each of four sentences are a short group's eight.
        #expect(!stop.endsInRepetition(Array(repeating: [1, 2, 3, 4, 5], count: 7).joined().map { $0 }))
    }

    @Test func repetitionStopEndsTheLoopAndMarksIt() throws {
        // A loop of the two tokens 24, 25 from position 7 on (after 20 and 21). The scripted vocabulary has 32 ids.
        var script: [Int: Int] = [5: 20, 6: 21]
        for position in 7 ..< 511 { script[position] = position % 2 == 1 ? 24 : 25 }
        let decoder = Scripted(script: script)
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil,
                                        repetitionStop: RepetitionStop()).run(decoder, prompt: GreedyDecodingTests.prompt)
        #expect(result.repetitionDetected && !result.reachedLimit && !result.endedWithEndOfText)
        #expect(result.tokens == [20, 21] + Array(repeating: [24, 25], count: 8).joined(), "stopped at the eighth repeat")
        #expect(result.steps == 6 + result.tokens.count - 1, "the last token is not fed")
        // Without the stop, the same loop runs to the cache's end, and the stopped output is its prefix.
        let plain = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil)
            .run(Scripted(script: script), prompt: GreedyDecodingTests.prompt)
        #expect(plain.tokens.count == 506 && plain.reachedLimit && !plain.repetitionDetected)
        #expect(Array(plain.tokens.prefix(result.tokens.count)) == result.tokens)
    }

    @Test func repetitionStopLeavesNormalOutputAlone() throws {
        let script: [Int: Int] = [5: 20, 6: 21, 7: 20, 8: 22, 9: 3]
        let result = try GreedyDecoding(endOfText: 3, maximumSequenceLength: 512, maximumNewTokens: nil,
                                        repetitionStop: RepetitionStop()).run(Scripted(script: script), prompt: GreedyDecodingTests.prompt)
        #expect(result == GreedyDecoding.Result(tokens: [20, 21, 20, 22], reachedLimit: false, steps: 10))
    }

    @Test func tokenBudget() {
        #expect(TranscriptionOptions.tokenBudget(sampleCount: 0) == 16)
        #expect(TranscriptionOptions.tokenBudget(sampleCount: 1) == 17, "12 x seconds rounded up")
        #expect(TranscriptionOptions.tokenBudget(sampleCount: 16_000) == 28)
        #expect(TranscriptionOptions.tokenBudget(sampleCount: 16_001) == 29)
        #expect(TranscriptionOptions.tokenBudget(sampleCount: 560_000) == 436, "a full 35 s chunk (report 14)")
        #expect(TranscriptionOptions.tokenBudget(sampleCount: 25_680 * 16) == 16 + 309)
        // Above the fastest measured speech (6.8 tokens per second) for every length.
        for seconds in stride(from: 1.0, through: 35, by: 0.5) {
            #expect(Double(TranscriptionOptions.tokenBudget(sampleCount: Int(seconds * 16000))) > 6.8 * seconds + 10)
        }
        #expect(TranscriptionOptions.shortAudioPaddingDuration == 1)
    }

    @Test func chunkTranscriptionsStoredBeforeTheFlagStillDecode() throws {
        let old = #"{"sampleRange": [0, 16000], "text": "Hi.", "tokenIDs": [1, 2], "reachedTokenLimit": false}"#
        let chunk = try JSONDecoder().decode(ChunkTranscription.self, from: Data(old.utf8))
        #expect(!chunk.repetitionDetected && chunk.text == "Hi.")
        let round = try JSONDecoder().decode(ChunkTranscription.self, from: JSONEncoder().encode(
            ChunkTranscription(sampleRange: 0 ..< 5, text: "a", tokenIDs: [9], reachedTokenLimit: false, repetitionDetected: true)))
        #expect(round.repetitionDetected)
    }
}

@Suite("Address space and the GPU")
struct AddressSpaceTests {
    @Test func measuresTheFreeAddressSpace() throws {
        let free = try #require(AddressSpace.freeBytes())
        // Any 64-bit process has gigabytes to spare when it starts; the exact figure depends on the system.
        #expect(free > 1 << 30, "free address space: \(free)")
        // Reserving address space makes the figure smaller by about that much.
        let size = 512 << 20
        let reserved = try #require(mmap(nil, size, PROT_NONE, MAP_ANON | MAP_PRIVATE, -1, 0))
        try #require(reserved != MAP_FAILED)
        defer { munmap(reserved, size) }
        let after = try #require(AddressSpace.freeBytes())
        #expect(after < free && free - after >= UInt64(size) / 2, "before \(free), after \(after)")
    }

    @Test func refusesAGPULoadThatHasNoRoom() throws {
        // A variant folder whose encoder weighs 1 MB and whose other models weigh nothing.
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent("TranscribeKitTests-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let variant = try ModelFolderTests.makeFolder(compiled: true)
        defer { try? FileManager.default.removeItem(at: variant) }
        let weights = variant.appendingPathComponent("AudioEncoder.mlmodelc/weights", isDirectory: true)
        try FileManager.default.createDirectory(at: weights, withIntermediateDirectories: true)
        try Data(count: 1 << 20).write(to: weights.appendingPathComponent("weight.bin"))
        let folder = try ModelFolder(directory: variant)

        let onGPU = ModelComputeUnits(encoder: .cpuAndGPU, crossKV: .cpuAndNeuralEngine, decoder: .cpuOnly)
        let needed = AddressSpace.bytesNeededOnGPU(folder, onGPU)
        #expect(needed >= (1 << 20) * AddressSpace.gpuBytesPerWeightByte)
        // Enough room, or no way to measure it: the load goes ahead.
        try AddressSpace.checkRoomForGPU(folder, onGPU, free: needed)
        try AddressSpace.checkRoomForGPU(folder, onGPU, free: nil)
        // Too little room: an error that says so, not a stopped process.
        #expect {
            try AddressSpace.checkRoomForGPU(folder, onGPU, free: needed - 1)
        } throws: { error in
            guard case .modelLoadingFailed(_, let reason)? = error as? TranscriptionError else { return false }
            return reason.contains("address space") && reason.contains("Neural Engine")
        }
        // Nothing on the GPU: nothing to check, however little room there is.
        let offGPU = ModelComputeUnits(encoder: .cpuAndNeuralEngine, crossKV: .cpuAndNeuralEngine, decoder: .cpuOnly)
        #expect(AddressSpace.bytesNeededOnGPU(folder, offGPU) == 0)
        try AddressSpace.checkRoomForGPU(folder, offGPU, free: 0)
        // `all` may end up on the GPU, so it is checked like the GPU.
        #expect(AddressSpace.bytesNeededOnGPU(
            folder, ModelComputeUnits(encoder: .all, crossKV: .cpuOnly, decoder: .cpuOnly)) == needed)
    }
}
