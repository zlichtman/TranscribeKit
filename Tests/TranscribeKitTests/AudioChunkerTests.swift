@testable import TranscribeKit
import CryptoKit
import Foundation
import Testing

@Suite("AudioChunker")
struct AudioChunkerTests {
    struct ChunkerFixture: Decodable {
        struct Span: Decodable {
            let start: Int
            let end: Int
            let amplitude: Double
        }

        struct Case: Decodable {
            let num_samples: Int
            let chunks: [[Int]]
        }

        let seed: UInt32
        let num_samples: Int
        let base_amplitude: Double
        let spans: [Span]
        let sha256_float32: String
        let cases: [Case]
    }

    /// `chunker_waveform()` of swift_fixtures.py: `amplitude[i] * (u[i] - 0.5)` in float32, `u[i]` from a hash of i.
    static func waveform(_ fixture: ChunkerFixture) -> [Float] {
        var amplitude = [Float](repeating: Float(fixture.base_amplitude), count: fixture.num_samples)
        for span in fixture.spans {
            for i in span.start ..< span.end { amplitude[i] = Float(span.amplitude) }
        }
        return (0 ..< fixture.num_samples).map { i in
            var x = UInt32(truncatingIfNeeded: i) &* 0x9E37_79B9 &+ fixture.seed
            x ^= x >> 16
            x &*= 0x7FEB_352D
            x ^= x >> 15
            x &*= 0x846C_A68B
            x ^= x >> 16
            let u = Float(x >> 8) * 0x1p-24
            return amplitude[i] * (u - 0.5)
        }
    }

    @Test func cutsWhereTheReferenceCuts() throws {
        let fixture: ChunkerFixture = try Fixtures.json("chunker.json")
        let samples = Self.waveform(fixture)
        let digest = samples.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
        try #require(digest == fixture.sha256_float32, "the Swift waveform differs from the one the reference was given")

        let chunker = AudioChunker()
        for testCase in fixture.cases {
            let prefix = Array(samples[..<testCase.num_samples])
            let chunks = chunker.chunks(of: prefix).map { [$0.lowerBound, $0.upperBound] }
            print("chunks of \(testCase.num_samples) samples: Swift \(chunks), reference \(testCase.chunks)")
            #expect(chunks == testCase.chunks)
        }
    }

    @Test func edgeCases() {
        let chunker = AudioChunker()
        #expect(chunker.chunks(of: []) == [0 ..< 0])
        // A cut is searched only in the last 5 s before start + 35 s; silence at 31 s wins over louder audio.
        var samples = [Float](repeating: 0.5, count: 800_000)
        for i in 496_000 ..< 497_600 { samples[i] = 0 }
        let chunks = chunker.chunks(of: samples)
        #expect(chunks == [0 ..< 496_000, 496_000 ..< 800_000])
        // Constant audio: every window ties and the first one in the search span wins.
        #expect(chunker.chunks(of: [Float](repeating: 0.25, count: 600_000)) == [0 ..< 480_000, 480_000 ..< 600_000])
    }

    @Test func torchSumMatchesTheCascadeOnSimpleInputs() {
        // Small integers sum exactly in any order, which checks that every element is added once.
        for length in [0, 1, 3, 4, 15, 16, 17, 63, 64, 65, 255, 256, 1599, 1600, 1601, 5000] {
            let values = (0 ..< length).map { Float($0 % 13) }
            #expect(TorchSum.sum(values) == Float((0 ..< length).reduce(0) { $0 + $1 % 13 }))
        }
    }
}
