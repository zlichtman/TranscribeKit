/// Pass thresholds of the parity checks, per build precision. This is the one place to change them; every value
/// comes from docs/model-contract.md section 7 or from the runtime design (docs/swift-runtime.md), with the reason beside it.
package struct ParityThresholds: Sendable, Codable, Equatable {
    /// Which token differences against the reference a build may have.
    package enum TokenDifferenceRule: String, Sendable, Codable, Equatable {
        /// None: every generated token must equal the reference's (float32 builds).
        case none
        /// Contract section 7, float16 builds: wherever the tokens first differ from the reference's, the
        /// reference's margin at that step must be below the logit error measured for the build on the same
        /// compute units, in the same run (the decoder stage's largest max-abs logit difference over all cases).
        /// The margin is the reference's logit of its own token minus its logit of the port's token (equal to the
        /// reference's top-two gap when the port picked the reference's runner-up, and larger otherwise).
        case belowMeasuredLogitError
    }

    /// Features: max abs difference on mel bins with content (contract section 7).
    package var featuresMaxAbs: Double
    /// Features: a bin whose reference standard deviation of log-mel over the chunk is below 1e-4 is
    /// ill-conditioned (digital silence, empty bands) and left out of the max-abs check. The dumps hold normalized
    /// features, whose standard deviation in a bin is `s = sigma / (sigma + 1e-5)`; `sigma < 1e-4` is `s < 10/11`.
    package var illConditionedBinStd: Double
    /// Encoder output on valid frames: relative RMS error limit, or nil to report without failing. float16 builds
    /// are not held to an encoder tolerance: some clips are ill-conditioned in the model itself (rounding only
    /// the input features to float16 moves es_419-1729 by 5%), so they fail only on text.
    package var encoderRelativeRMS: Double?
    /// Teacher-forced logits: max abs difference limit, or nil to report without failing.
    package var logitsMaxAbs: Double?
    /// Which token differences are accepted.
    package var tokenDifferences: TokenDifferenceRule

    /// float32 builds: the contract's tolerances with the encoder judged by relative RMS (its max abs 1e-4 is below
    /// the float32 reference's own noise on some clips, docs/encoder-export.md), and no token difference allowed.
    package static let float32 = ParityThresholds(featuresMaxAbs: 1e-3, illConditionedBinStd: 10.0 / 11.0,
                                                  encoderRelativeRMS: 1e-3, logitsMaxAbs: 1e-3, tokenDifferences: .none)
    /// float16 builds: report the tensors, fail only on tokens, accepting a difference only where the reference's
    /// margin is below the measured logit error (contract section 7).
    package static let float16 = ParityThresholds(featuresMaxAbs: 1e-3, illConditionedBinStd: 10.0 / 11.0,
                                                  encoderRelativeRMS: nil, logitsMaxAbs: nil,
                                                  tokenDifferences: .belowMeasuredLogitError)

    package static func forPrecision(_ precision: String) -> ParityThresholds {
        precision == "fp32" ? .float32 : .float16
    }

    /// Whether a token difference at a step where the reference's margin to the port's token is `margin` is
    /// accepted, given the logit error measured for the build (`nil` when the decoder stage did not run). A margin
    /// that could not be computed (NaN: a long-form clip, whose dump holds no logits) is never accepted.
    package func accepts(margin: Double?, measuredLogitError: Double?) -> Bool {
        switch tokenDifferences {
        case .none:
            return false
        case .belowMeasuredLogitError:
            guard let margin, !margin.isNaN, let measuredLogitError, measuredLogitError.isFinite else { return false }
            return margin < measuredLogitError
        }
    }
}
