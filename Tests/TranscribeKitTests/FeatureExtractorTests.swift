@testable import TranscribeKit
import ParityKit
import Testing

@Suite("FeatureExtractor")
struct FeatureExtractorTests {
    /// The contract's tolerance for Swift features against the reference (docs/model-contract.md, section 7).
    static let tolerance = 1e-3
    static let waveforms = ["short", "odd", "long"]
    /// Every waveform with dither on and off. Silence is the hard case: with dither its features are the noise
    /// alone, in bins whose standard deviation is about 1e-5; without it, every bin is constant and the
    /// reference's output is the float32 round-off of its own mean, which Swift reproduces exactly.
    static let cases = (waveforms + ["silence"]).flatMap { [($0, true), ($0, false)] }

    @Test func hannWindow() throws {
        let reference = try Fixtures.floats("hann_window.npy")
        let swift = SpectralTables.hannWindow(length: 400)
        let ulps = ULPComparison(actual: swift, reference: reference)
        print("Hann window vs torch.hann_window(400, periodic=False): \(ulps), \(Comparison(actual: swift, reference: reference))")
        // PyTorch's vectorized cosine and the correctly rounded one disagree by one rounding on a few angles; the
        // ulp distance of the window itself can be larger where 0.5 - 0.5 cos is small.
        #expect(Comparison(actual: swift, reference: reference).maxAbsDifference <= 0x1p-24)
    }

    @Test func melFilterBankIsBitExact() throws {
        let reference = try Fixtures.npy("mel_filterbank.npy")
        #expect(reference.shape == [257, 128])
        let swift = SpectralTables.melFilterBank(frequencyBinCount: 257, melFilterCount: 128, maxFrequency: 8000)
        let ulps = ULPComparison(actual: swift, reference: try reference.floats())
        print("mel filterbank vs transformers.audio_utils.mel_filter_bank: \(ulps)")
        #expect(ulps.isBitExact)
    }

    @Test(arguments: cases)
    func matchesReferenceFeatures(waveform name: String, dither: Bool) throws {
        let samples = try Fixtures.floats("waveform_\(name).npy")
        let reference = try Fixtures.npy("features_\(name)_\(dither ? "dither" : "nodither").npy")
        let extractor = FeatureExtractor(dither: dither ? FeatureExtractor.defaultDither : 0)
        let features = try extractor.features(for: samples)
        #expect(reference.shape == [features.frameCount, 128])
        let comparison = Comparison(actual: features.values, reference: try reference.floats())
        print("features \(name) (\(samples.count) samples, \(features.frameCount) frames), dither \(dither ? "on" : "off"): \(comparison)")
        #expect(comparison.maxAbsDifference <= Self.tolerance)
    }

    /// Shows that the comparison above would catch a wrong dither: the reference with dither on against Swift
    /// without it differs by far more than the error of a correct port.
    @Test(arguments: waveforms)
    func ditherMattersAtThisTolerance(waveform name: String) throws {
        let samples = try Fixtures.floats("waveform_\(name).npy")
        let reference = try Fixtures.floats("features_\(name)_dither.npy")
        let withoutDither = try FeatureExtractor(dither: 0).features(for: samples)
        let comparison = Comparison(actual: withoutDither.values, reference: reference)
        print("features \(name): Swift without dither vs reference with dither: \(comparison)")
        #expect(comparison.maxAbsDifference > 10 * Self.tolerance)
    }

    @Test func encoderInputLayout() throws {
        let samples = try Fixtures.floats("waveform_odd.npy")
        let features = try FeatureExtractor().features(for: samples)
        let (padded, mask) = try features.encoderInput()
        #expect(padded.count == 3500 * 128)
        #expect(mask.count == 3500)
        #expect(Array(padded[..<features.values.count]) == features.values)
        #expect(padded[features.values.count...].allSatisfy { $0 == 0 })
        #expect(mask[..<features.frameCount].allSatisfy { $0 == 1 })
        #expect(mask[features.frameCount...].allSatisfy { $0 == 0 })
        #expect(LogMelFeatures(frameCount: features.frameCount, values: features.values) == features)
    }

    @Test func limits() throws {
        let extractor = FeatureExtractor()
        #expect(throws: FeatureExtractionError.audioTooShort(sampleCount: 319, minimum: 320)) {
            try extractor.features(for: [Float](repeating: 0.1, count: 319))
        }
        let shortest = try extractor.features(for: (0 ..< 320).map { Float($0 % 7) * 0.01 })
        #expect(shortest.frameCount == 2)
        let tooLong = try FeatureExtractor(dither: 0).features(for: (0 ..< 560_160).map { Float($0 % 101) * 0.001 })
        #expect(tooLong.frameCount == 3501)
        #expect(throws: FeatureExtractionError.tooManyFrames(frameCount: 3501, maximum: 3500)) { try tooLong.encoderInput() }
    }
}
