import Accelerate
import Foundation

/// Log-mel features of one audio chunk, as `CohereAsrFeatureExtractor` computes them
/// (docs/model-contract.md, section 4).
///
/// Input is mono float32 at 16 kHz, at most one chunk (560,000 samples). For `m` samples:
/// 1. dither: add `dither * torch.randn(m)` from a generator seeded with `m` (skipped when `dither` is 0);
/// 2. pre-emphasis `y[0] = x[0]`, `y[i] = x[i] - 0.97 x[i-1]`;
/// 3. a short-time Fourier transform of 512 points every 160 samples, centered (256 zeros of padding on each
///    side), with a symmetric 400-sample Hann window centered in the 512 points; frames `0 ..< m / 160`;
/// 4. power spectrum (257 bins) times the 128-filter Slaney mel filterbank (0 to 8 kHz);
/// 5. `log(mel + 2^-24)`;
/// 6. per mel bin over the frames: subtract the mean, divide by the standard deviation (with `n - 1`) plus 1e-5.
///
/// The arithmetic follows the reference's float32 steps one by one, the dither noise and the normalization's
/// sums bit for bit. The FFT (vDSP, in double precision, so that only PyTorch's own float32 FFT rounding
/// remains), the filterbank product and the logarithm round differently from PyTorch's, so the output matches
/// to rounding, not bit for bit (docs/swift-frontend.md has the measured differences).
package struct FeatureExtractor: Sendable {
    /// Samples per second of the input.
    package static let sampleRate = AudioFormat.sampleRate
    /// Points of each Fourier transform.
    package static let fftLength = 512
    /// Samples of the Hann window, centered in the `fftLength` points.
    package static let windowLength = 400
    /// Samples between the starts of consecutive frames (10 ms).
    package static let hopLength = 160
    /// Bins of the power spectrum, 0 Hz to 8 kHz.
    package static let frequencyBinCount = fftLength / 2 + 1
    /// Mel bins per frame: the encoder's feature width.
    package static let melBinCount = 128
    /// Frames of the encoder's fixed input: 35 s.
    package static let maximumFrameCount = 3500
    /// The normalization divides by `n - 1`, so the reference needs at least two frames (20 ms); with fewer it
    /// returns NaN.
    package static let minimumSampleCount = 2 * hopLength
    /// The reference's dither amplitude.
    package static let defaultDither = 1e-5

    private static let preemphasis = Float(0.97 as Double)
    private static let logGuard: Float = 0x1p-24
    private static let normalizationEpsilon = Float(1e-5 as Double)

    /// Amplitude of the dither noise as float32, as PyTorch applies the Python float.
    private let dither: Float
    /// The Hann window zero-padded to the FFT length, centered.
    private let window: [Float]
    /// `[frequencyBinCount][melBinCount]`, row-major.
    private let melFilters: [Float]
    private let dft: RealDFT

    /// - Parameter dither: amplitude of the deterministic dither; 0 disables it.
    package init(dither: Double = defaultDither) {
        self.dither = Float(dither)
        let padding = (Self.fftLength - Self.windowLength) / 2
        window = [Float](repeating: 0, count: padding) + SpectralTables.hannWindow(length: Self.windowLength)
            + [Float](repeating: 0, count: padding)
        melFilters = SpectralTables.melFilterBank(
            frequencyBinCount: Self.frequencyBinCount, melFilterCount: Self.melBinCount,
            maxFrequency: Double(Self.sampleRate / 2))
        dft = RealDFT(length: Self.fftLength)
    }

    /// The features of one chunk of 16 kHz mono samples.
    /// - Throws: `FeatureExtractionError.audioTooShort` for fewer than `minimumSampleCount` samples.
    package func features(for samples: [Float]) throws -> LogMelFeatures {
        let sampleCount = samples.count
        guard sampleCount >= Self.minimumSampleCount else {
            throw FeatureExtractionError.audioTooShort(sampleCount: sampleCount, minimum: Self.minimumSampleCount)
        }
        let frameCount = sampleCount / Self.hopLength
        let emphasized = preemphasizedAndPadded(samples)
        let power = powerSpectrogram(of: emphasized, frameCount: frameCount)
        var mel = melSpectrogram(power, frameCount: frameCount)
        for i in mel.indices {
            mel[i] = log(mel[i] + Self.logGuard)
        }
        normalizePerBin(&mel, frameCount: frameCount)
        return LogMelFeatures(frameCount: frameCount, values: mel)
    }

    /// Steps 1 and 2, written into a buffer with the STFT's centering padding (`fftLength / 2` zeros each side).
    private func preemphasizedAndPadded(_ samples: [Float]) -> [Float] {
        var x = samples
        if dither > 0 {
            let noise = TorchRandom.normal(count: x.count, seed: UInt64(x.count))
            for i in x.indices {
                x[i] += dither * noise[i]
            }
        }
        let offset = Self.fftLength / 2
        var padded = [Float](repeating: 0, count: x.count + 2 * offset)
        padded[offset] = x[0]
        for i in 1 ..< x.count {
            padded[offset + i] = x[i] - Self.preemphasis * x[i - 1]
        }
        return padded
    }

    /// Step 3 and the power of step 4: `[frameCount][frequencyBinCount]`, row-major.
    private func powerSpectrogram(of padded: [Float], frameCount: Int) -> [Float] {
        let half = Self.fftLength / 2
        var power = [Float](repeating: 0, count: frameCount * Self.frequencyBinCount)
        var frame = [Float](repeating: 0, count: Self.fftLength)
        var real = [Float](repeating: 0, count: half), imaginary = [Float](repeating: 0, count: half)
        for t in 0 ..< frameCount {
            let start = t * Self.hopLength
            vDSP.multiply(padded[start ..< start + Self.fftLength], window, result: &frame)
            dft.transform(frame, real: &real, imaginary: &imaginary)
            let row = t * Self.frequencyBinCount
            // Bin 0 is in real[0] and the Nyquist bin in imaginary[0], both purely real.
            power[row] = Self.power(real[0], 0)
            power[row + half] = Self.power(imaginary[0], 0)
            for k in 1 ..< half {
                power[row + k] = Self.power(real[k], imaginary[k])
            }
        }
        return power
    }

    /// The reference's `sqrt(re^2 + im^2)^2`, in float32 as it computes it (not the same as `re^2 + im^2`).
    private static func power(_ re: Float, _ im: Float) -> Float {
        let magnitude = (re * re + im * im).squareRoot()
        return magnitude * magnitude
    }

    /// The filterbank product of step 4: `[frameCount][melBinCount]`, row-major.
    private func melSpectrogram(_ power: [Float], frameCount: Int) -> [Float] {
        var mel = [Float](repeating: 0, count: frameCount * Self.melBinCount)
        vDSP_mmul(power, 1, melFilters, 1, &mel, 1,
                  vDSP_Length(frameCount), vDSP_Length(Self.melBinCount), vDSP_Length(Self.frequencyBinCount))
        return mel
    }

    /// Step 6, in the reference's float32 steps: `mean = sum / n`, `var = sum((x - mean)^2) / (n - 1)`,
    /// `(x - mean) / (sqrt(var) + 1e-5)`, with the sums over frames done as PyTorch does them (`TorchSum`).
    ///
    /// Exact float32 emulation matters here: in a bin whose log-mel is nearly constant (mel far below the
    /// 2^-24 guard, as in silence with dither), the standard deviation is about 1e-5, so the normalization
    /// magnifies one rounding of the mean into about 0.1 (measured: 0.125 with float64 statistics).
    private func normalizePerBin(_ values: inout [Float], frameCount: Int) {
        let bins = Self.melBinCount
        // The reference sums over all STFT frames, the last one (frame n) masked to 0.
        var column = [Float](repeating: 0, count: frameCount + 1)
        var squares = [Float](repeating: 0, count: frameCount + 1)
        for bin in 0 ..< bins {
            for t in 0 ..< frameCount {
                column[t] = values[t * bins + bin]
            }
            let mean = TorchSum.sum(column) / Float(frameCount)
            for t in 0 ..< frameCount {
                let deviation = column[t] - mean
                squares[t] = deviation * deviation
            }
            let denominator = (TorchSum.sum(squares) / Float(frameCount - 1)).squareRoot() + Self.normalizationEpsilon
            for t in 0 ..< frameCount {
                values[t * bins + bin] = (column[t] - mean) / denominator
            }
        }
    }
}

/// The features of one chunk: `frameCount` rows of `FeatureExtractor.melBinCount` values.
package struct LogMelFeatures: Hashable, Sendable {
    /// Number of valid frames, `n = samples / 160`.
    package let frameCount: Int
    /// `[frameCount][melBinCount]`, row-major: row `t` is frame `t`.
    package let values: [Float]

    /// Features computed elsewhere, for example the reference's `features.npy` of a parity dump, so that they can
    /// be laid out with `encoderInput()`. `values` must hold `frameCount` rows of `FeatureExtractor.melBinCount`.
    package init(frameCount: Int, values: [Float]) {
        precondition(frameCount >= 0 && values.count == frameCount * FeatureExtractor.melBinCount,
                     "\(values.count) values are not \(frameCount) rows of \(FeatureExtractor.melBinCount)")
        self.frameCount = frameCount
        self.values = values
    }

    /// The encoder's fixed input layout (docs/model-contract.md, section 2.1): features `[1, 3500, 128]` with
    /// rows at and after `frameCount` set to 0, and the mask `[1, 3500]`, 1 for valid frames and 0 after.
    /// - Throws: `FeatureExtractionError.tooManyFrames` when the chunk has more than 3500 frames.
    package func encoderInput() throws -> (features: [Float], mask: [Float]) {
        let capacity = FeatureExtractor.maximumFrameCount
        guard frameCount <= capacity else {
            throw FeatureExtractionError.tooManyFrames(frameCount: frameCount, maximum: capacity)
        }
        let features = values + [Float](repeating: 0, count: (capacity - frameCount) * FeatureExtractor.melBinCount)
        let mask = [Float](repeating: 1, count: frameCount) + [Float](repeating: 0, count: capacity - frameCount)
        return (features, mask)
    }
}

/// Why `FeatureExtractor` or `LogMelFeatures` rejected their input.
package enum FeatureExtractionError: Error, Equatable, Sendable {
    /// The audio is shorter than two frames, for which the reference's normalization is undefined.
    case audioTooShort(sampleCount: Int, minimum: Int)
    /// The chunk is longer than the encoder's 3500 frames (35 s); split long audio with `AudioChunker`.
    case tooManyFrames(frameCount: Int, maximum: Int)
}

/// A forward real DFT of fixed length, computed by vDSP in double precision and rounded to float32.
///
/// PyTorch's float32 FFT has rounding errors of its own; a double-precision transform keeps Swift's error to
/// that floor instead of adding a second float32 FFT's (measured in docs/swift-frontend.md). The setup is only
/// read during execution, which vDSP documents as safe from several threads at once, so one instance is shared
/// by all copies of a `FeatureExtractor`.
private final class RealDFT: @unchecked Sendable {
    private let setup: vDSP_DFT_SetupD
    private let length: Int

    init(length: Int) {
        guard let setup = vDSP_DFT_zrop_CreateSetupD(nil, vDSP_Length(length), .FORWARD) else {
            preconditionFailure("vDSP has no real DFT of length \(length)")
        }
        self.setup = setup
        self.length = length
    }

    deinit {
        vDSP_DFT_DestroySetupD(setup)
    }

    /// Writes the DFT of `input` in vDSP's packed layout: `real[0]` = bin 0, `imaginary[0]` = bin N/2, and
    /// bins 1 ..< N/2 in `real[k]`, `imaginary[k]`.
    func transform(_ input: [Float], real: inout [Float], imaginary: inout [Float]) {
        let half = length / 2
        // The input goes in as even-indexed samples (real part) and odd-indexed samples (imaginary part).
        var evens = [Double](repeating: 0, count: half), odds = [Double](repeating: 0, count: half)
        for j in 0 ..< half {
            evens[j] = Double(input[2 * j])
            odds[j] = Double(input[2 * j + 1])
        }
        var outReal = [Double](repeating: 0, count: half), outImaginary = [Double](repeating: 0, count: half)
        vDSP_DFT_ExecuteD(setup, evens, odds, &outReal, &outImaginary)
        // vDSP's forward real DFT is twice the true DFT; halving is exact.
        for k in 0 ..< half {
            real[k] = Float(outReal[k] * 0.5)
            imaginary[k] = Float(outImaginary[k] * 0.5)
        }
    }
}
