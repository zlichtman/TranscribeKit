@testable import TranscribeKit
import Foundation
import Testing

@Suite("Overlapping chunks")
struct ChunkOverlapTests {
    /// Words as tokens: even numbers start a word, odd ones go on with it.
    private func resolve(_ chunks: [(Range<Int>, [Int])]) -> [ChunkTranscription] {
        let decode = { (ids: [Int]) in ids.map(String.init).joined(separator: " ") }
        return ChunkOverlap.resolve(chunks.map { ChunkTranscription(sampleRange: $0.0, text: decode($0.1), tokenIDs: $0.1, reachedTokenLimit: false) },
                                    startsWord: { $0 % 2 == 0 }, decode: decode)
    }

    @Test func neighboursMeetInTheMiddleOfWhatBothHeard() {
        // The first mishears its end (99), the second its beginning (77).
        let joined = resolve([(0 ..< 100, [2, 4, 6, 8, 10, 12, 14, 99]), (80 ..< 180, [77, 8, 10, 12, 14, 16, 18])])
        #expect(joined.flatMap(\.tokenIDs) == [2, 4, 6, 8, 10, 12, 14, 16, 18])
        #expect(joined.map(\.sampleRange) == [0 ..< 90, 90 ..< 180])
        #expect(joined.map(\.text) == ["2 4 6 8 10", "12 14 16 18"])
    }

    @Test func aWordIsNeverCutInTwo() {
        // The run is 8 9 11 13 14; its middle lies inside the word 8-9-11-13.
        let joined = resolve([(0 ..< 100, [2, 4, 8, 9, 11, 13, 14]), (80 ..< 180, [8, 9, 11, 13, 14, 16])])
        #expect(joined.map(\.tokenIDs) == [[2, 4, 8, 9, 11, 13], [14, 16]])
    }

    @Test func threeChunksInARow() {
        let joined = resolve([(0 ..< 100, [2, 4, 6, 8, 10]), (80 ..< 180, [6, 8, 10, 12, 14, 16, 18, 20]), (160 ..< 200, [16, 18, 20, 22])])
        #expect(joined.flatMap(\.tokenIDs) == [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22])
        #expect(joined.map(\.sampleRange) == [0 ..< 90, 90 ..< 170, 170 ..< 200])
    }

    @Test func textsWithNothingInCommonStayWhole() {
        #expect(resolve([(0 ..< 100, [2, 4, 6]), (80 ..< 180, [8, 10])]).map(\.tokenIDs) == [[2, 4, 6], [8, 10]])
        #expect(resolve([(0 ..< 100, []), (80 ..< 180, [8, 10])]).map(\.tokenIDs) == [[], [8, 10]])
        #expect(resolve([(0 ..< 100, [2, 4]), (80 ..< 180, [])]).map(\.tokenIDs) == [[2, 4], []])
        // One token in common, with others around it: chance. As the end of one and the start of the other: the same word.
        #expect(resolve([(0 ..< 100, [2, 4, 6]), (80 ..< 180, [8, 4, 10])]).flatMap(\.tokenIDs) == [2, 4, 6, 8, 4, 10])
        #expect(resolve([(0 ..< 100, [2, 4, 6]), (80 ..< 180, [6, 10])]).flatMap(\.tokenIDs) == [2, 4, 6, 10])
    }

    @Test func aPhraseFarFromTheCutIsNotTakenForTheOverlap() {
        // Both texts hold 2 4 6 8 10, but the first at its beginning and the second at its end, far from the cut.
        let phrase = [2, 4, 6, 8, 10], left = phrase + Array(stride(from: 100, to: 260, by: 2)), right = Array(stride(from: 300, to: 460, by: 2)) + phrase
        #expect(resolve([(0 ..< 1000, left), (900 ..< 1900, right)]).flatMap(\.tokenIDs) == left + right)
    }

    @Test func chunksWithoutOverlapAreLeftAlone() {
        #expect(resolve([(0 ..< 100, [2, 4, 6]), (100 ..< 180, [4, 6, 8])]).flatMap(\.tokenIDs) == [2, 4, 6, 4, 6, 8])
    }

    @Test(arguments: [4.0, 8.0, 12.0])
    func chunksOverlapAroundQuietCutsAndStayWithinTheWindow(overlap: Double) {
        var generator = SystemRandomNumberGenerator()
        let samples = (0 ..< 125 * 16_000).map { _ in Float.random(in: -0.5 ... 0.5, using: &generator) }
        let chunks = AudioChunker().chunks(of: samples, overlap: overlap)
        #expect(chunks.first?.lowerBound == 0 && chunks.last?.upperBound == samples.count)
        #expect(chunks.allSatisfy { $0.count <= 35 * 16_000 })
        for (left, right) in zip(chunks, chunks.dropFirst()) {
            #expect(left.upperBound - right.lowerBound == Int(overlap * 16_000))
        }
        #expect(AudioChunker().chunks(of: Array(samples[..<(35 * 16_000)]), overlap: overlap).count == 1)
        #expect(AudioChunker().chunks(of: samples, overlap: 0) == AudioChunker().chunks(of: samples))
    }
}

@Suite("Overlapping chunks, with a model", .serialized, .enabled(if: ModelEnvironment.isAvailable, ModelEnvironment.skipMessage))
struct ChunkOverlapModelTests {
    /// One sentence over and over, cut wherever it falls: every sentence comes out once, in lanes and one chunk at a time.
    @Test func noSentenceIsLostOrDoubledAtTheCuts() async throws {
        let transcriber = try await ModelTests.transcriber()
        try await transcriber.waitUntilFullyLoaded()
        let one = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let audio = (0 ..< 12).flatMap { _ in one }
        var options = TranscriptionOptions(language: .english)
        options.chunkOverlap = 8
        for vocabulary in [[], ["Zzyzx"]] {  // a word list is decoded one chunk at a time
            options.vocabulary = vocabulary
            let result = try await transcriber.transcribe(samples: audio, options: options)
            #expect(result.chunks.count >= 3)
            #expect(result.text.components(separatedBy: "pornography").count - 1 == 12)
            #expect(result.text.components(separatedBy: "Congress").count - 1 == 12)
            #expect(result.chunks.first?.sampleRange.lowerBound == 0 && result.chunks.last?.sampleRange.upperBound == audio.count)
            #expect(zip(result.chunks, result.chunks.dropFirst()).allSatisfy { $0.sampleRange.upperBound == $1.sampleRange.lowerBound })
        }
    }
}
