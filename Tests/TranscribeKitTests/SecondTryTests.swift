@testable import TranscribeKit
import Foundation
import Testing

@Suite("A second try after a loop")
struct SecondTryTests {
    @Test func halvesOverlapAroundTheQuietestPointNearTheMiddle() throws {
        var samples = [Float](repeating: 0.5, count: 100 * 16_000)
        for i in Int(51.0 * 16_000) ..< Int(51.3 * 16_000) { samples[i] = 0 }
        let halves = try #require(TranscriptionEngine.halves(of: samples, in: 32 * 16_000 ..< 66 * 16_000))
        #expect(halves[0].lowerBound == 32 * 16_000 && halves[1].upperBound == 66 * 16_000)
        #expect(halves[0].upperBound - halves[1].lowerBound == 8 * 16_000)
        let cut = Double(halves[1].lowerBound + 4 * 16_000) / 16_000
        #expect(cut >= 51 && cut <= 51.2, "cut at \(cut) s")
    }

    @Test func shortAudioHasShortOverlapsOrNoHalves() throws {
        let samples = [Float](repeating: 0.1, count: 8 * 16_000)
        let halves = try #require(TranscriptionEngine.halves(of: samples, in: 0 ..< samples.count))
        #expect(halves[0].upperBound - halves[1].lowerBound == 2 * 16_000)
        #expect(halves.allSatisfy { $0.count > 3 * 16_000 && $0.count < 7 * 16_000 })
        #expect(TranscriptionEngine.halves(of: samples, in: 0 ..< 60_000) == nil)
    }

    @Test func aLimitOfTheCallersIsNoLoop() {
        func chunk(limit: Bool, loop: Bool) -> ChunkTranscription {
            ChunkTranscription(sampleRange: 0 ..< 1, text: "", tokenIDs: [], reachedTokenLimit: limit, repetitionDetected: loop)
        }
        let plain = TranscriptionOptions(), limited = TranscriptionOptions(maximumTokensPerChunk: 5)
        #expect(TranscriptionEngine.looped(chunk(limit: false, loop: true), plain))
        #expect(TranscriptionEngine.looped(chunk(limit: true, loop: false), plain))
        #expect(!TranscriptionEngine.looped(chunk(limit: true, loop: false), limited))
        #expect(!TranscriptionEngine.looped(chunk(limit: false, loop: false), plain))
        #expect(!TranscriptionEngine.triesAgain(TranscriptionOptions(stopsRepetitionLoops: false)))
    }
}

@Suite("A second try, with a model", .serialized, .enabled(if: ModelEnvironment.isAvailable, ModelEnvironment.skipMessage))
struct SecondTryModelTests {
    /// A chunk said to have looped gets the words of its audio, and the chunks around it stay as they are.
    @Test func theLoopsPlaceIsTakenByWhatWasSaid() async throws {
        let engine = try await TranscriptionEngine.load(
            ModelFolder(directory: try #require(ModelEnvironment.modelDirectory)),
            computeUnits: Transcriber.Configuration.default.modelComputeUnits, compiledModelCache: CompiledModelCache.defaultDirectory)
        let one = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let audio = one + one + one, item = TranscriptionEngine.BatchItem(options: TranscriptionOptions(language: .english)) { audio }
        var forged = try engine.transcribeOnce(item).get()
        let real = forged.chunks[0]
        func sentences(_ text: String) -> Int { text.components(separatedBy: "Congress began funding").count - 1 }
        #expect(forged.chunks.count == 1 && sentences(real.text) == 3)
        let loop = Array(repeating: Array(real.tokenIDs.prefix(12)), count: 4).flatMap { $0 }
        #expect(RepetitionStop().endsInRepetition(loop))
        forged.chunks[0] = ChunkTranscription(sampleRange: real.sampleRange, text: "loop", tokenIDs: loop, reachedTokenLimit: false,
                                              repetitionDetected: true)
        let fixed = try engine.secondTry(forged, of: item)
        #expect(fixed.chunks.count == 1 && fixed.chunks[0].sampleRange == real.sampleRange && !fixed.chunks[0].repetitionDetected)
        #expect(sentences(fixed.text) == 3 && fixed.text == fixed.chunks[0].text && fixed.unprocessedText == fixed.text)
        #expect(fixed.timings.generatedTokens > forged.timings.generatedTokens)
    }
}
