import Foundation

/// The constant tables of the feature extractor, computed with the reference's formulas.
enum SpectralTables {
    /// `torch.hann_window(length, periodic=False)` in float32: `0.5 - 0.5 * cos(i * (2 pi / (length - 1)))`,
    /// with PyTorch's float32 steps (the step rounded to float, `i * step` in float, cosine, `* -0.5`, `+ 0.5`).
    /// The cosine is rounded correctly (computed in double, rounded once). PyTorch's vectorized cosine is not,
    /// so 9 of the 400 entries differ from `torch.hann_window` by 6e-8 (libm's `cosf` would give 13; vForce 73).
    static func hannWindow(length: Int) -> [Float] {
        let step = Float(Double.pi * 2.0 / Double(length - 1))
        return (0 ..< length).map { i in
            let angle = Float(i) * step
            let cosine = Float(cos(Double(angle)))
            return cosine * -0.5 + 0.5
        }
    }

    /// `transformers.audio_utils.mel_filter_bank(num_frequency_bins, num_mel_filters, min_frequency: 0,
    /// max_frequency, sampling_rate, norm="slaney", mel_scale="slaney", dtype=np.float32)`, bit for bit.
    ///
    /// Returned row-major as `[frequencyBinCount][melFilterCount]` (the reference's layout), so that a row of
    /// power spectrum times this matrix gives a row of mel energies. The steps follow the reference exactly:
    /// band edges evenly spaced on the Slaney mel scale (in float64), triangular weights in float64 rounded to
    /// float32, then multiplied in float64 by the Slaney normalization `2 / (upper edge - lower edge)` and rounded
    /// to float32 again.
    static func melFilterBank(frequencyBinCount: Int, melFilterCount: Int, maxFrequency: Double) -> [Float] {
        let melMin = hertzToMel(0)
        let melMax = hertzToMel(maxFrequency)
        // np.linspace: start + i * step, with the last point set to the stop value.
        let melStep = (melMax - melMin) / Double(melFilterCount + 1)
        var edges = (0 ..< melFilterCount + 2).map { melToHertz(Double($0) * melStep + melMin) }
        edges[melFilterCount + 1] = melToHertz(melMax)
        let binStep = maxFrequency / Double(frequencyBinCount - 1)

        var filters = [Float](repeating: 0, count: frequencyBinCount * melFilterCount)
        for filter in 0 ..< melFilterCount {
            let (lower, center, upper) = (edges[filter], edges[filter + 1], edges[filter + 2])
            let normalization = 2.0 / (upper - lower)
            for bin in 0 ..< frequencyBinCount {
                let frequency = Double(bin) * binStep
                let down = -(lower - frequency) / (center - lower)
                let up = (upper - frequency) / (upper - center)
                let triangle = min(down, up)
                // max(0, x) written so that it never yields -0.
                let weight = Float(triangle > 0 ? triangle : 0)
                filters[bin * melFilterCount + filter] = Float(Double(weight) * normalization)
            }
        }
        return filters
    }

    // The Slaney mel scale: linear below 1 kHz (3 mels per 200 Hz), logarithmic above (27 mels per factor 6.4).
    private static let minLogHertz = 1000.0
    private static let minLogMel = 15.0

    private static func hertzToMel(_ hertz: Double) -> Double {
        guard hertz >= minLogHertz else { return 3.0 * hertz / 200.0 }
        return minLogMel + log(hertz / minLogHertz) * (27.0 / log(6.4))
    }

    private static func melToHertz(_ mel: Double) -> Double {
        guard mel >= minLogMel else { return 200.0 * mel / 3.0 }
        return minLogHertz * exp((log(6.4) / 27.0) * (mel - minLogMel))
    }
}
