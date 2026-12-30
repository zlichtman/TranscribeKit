@testable import TranscribeKit
import ParityKit
import Testing

@Suite("Dither: torch.randn port")
struct DitherTests {
    /// The lengths with a `randn_<m>.npy` fixture (`RANDN_LENGTHS` in swift_fixtures.py).
    static let lengths = Array(1 ... 17) + [31, 32, 33, 48, 100, 1000, 4097, 8000, 51203, 96001]

    @Test func mersenneTwisterIsTheStandardOne() {
        // C++ [rand.predef]: the 10000th output of a default-constructed std::mt19937 (seed 5489) is 4123659995.
        var generator = MersenneTwister(seed: 5489)
        for _ in 1 ..< 10000 { _ = generator.nextUInt32() }
        #expect(generator.nextUInt32() == 4_123_659_995)
    }

    @Test(arguments: lengths)
    func matchesTorchRandnBitForBit(length: Int) throws {
        let reference = try Fixtures.floats("randn_\(length).npy")
        let swift = TorchRandom.normal(count: length, seed: UInt64(length))
        let comparison = ULPComparison(actual: swift, reference: reference)
        print("randn(\(length)) seed \(length): \(comparison)")
        #expect(comparison.isBitExact)
    }
}
