import TranscribeKit
import CoreML
import Foundation

/// The checks of each stage against a parity dump, each stage fed the reference's own input for it, so that an
/// error cannot hide behind an earlier one (docs/model-contract.md section 7):
/// features from the reference waveform; encoder from the reference features; the decoder's start (CrossKV in
/// format 1, the prompt's call in format 2) and its steps from the reference encoder output, teacher-forced along
/// the reference tokens; and end to end from the waveform.
///
/// Token differences are recorded with the reference's margins but judged afterwards (`judge(measuredLogitError:)`),
/// because the float16 rule compares them with the logit error of the whole run's decoder stage.
package struct StageChecks {
    package let engine: TranscriptionEngine
    package let thresholds: ParityThresholds
    /// The options of the end-to-end stage besides language, mode and dither (the guards are on by default).
    package let endToEndOptions: TranscriptionOptions

    package init(engine: TranscriptionEngine, thresholds: ParityThresholds,
                 endToEndOptions: TranscriptionOptions = TranscriptionOptions()) {
        self.engine = engine
        self.thresholds = thresholds
        self.endToEndOptions = endToEndOptions
    }

    // MARK: Features

    package struct FeaturesResult: Codable, Sendable {
        package var frames: Int
        package var referenceFrames: Int
        /// Max abs difference over the bins with content.
        package var maxAbs: Double
        package var relativeRMS: Double
        /// Bins left out as ill-conditioned, and the max abs difference in them.
        package var illConditionedBins: Int
        package var illConditionedMaxAbs: Double
        package var passed: Bool
    }

    package func features(_ testCase: ParityCase) throws -> FeaturesResult {
        let audio = try testCase.array("audio.npy").floats()
        let reference = try testCase.array("features.npy")
        let referenceValues = try reference.floats()
        let bins = FeatureExtractor.melBinCount
        let referenceFrames = reference.shape[0]
        let ours = try FeatureExtractor(dither: testCase.meta.dither).features(for: audio)
        guard ours.frameCount == referenceFrames else {
            return FeaturesResult(frames: ours.frameCount, referenceFrames: referenceFrames, maxAbs: .infinity,
                                  relativeRMS: .infinity, illConditionedBins: 0, illConditionedMaxAbs: 0, passed: false)
        }
        var illConditioned = [Bool](repeating: false, count: bins)
        for bin in 0 ..< bins {
            let column = (0 ..< referenceFrames).map { Double(referenceValues[$0 * bins + bin]) }
            let mean = column.reduce(0, +) / Double(referenceFrames)
            let variance = column.reduce(0) { $0 + ($1 - mean) * ($1 - mean) } / Double(max(1, referenceFrames - 1))
            illConditioned[bin] = variance.squareRoot() < thresholds.illConditionedBinStd
        }
        var maxAbs = 0.0, illMaxAbs = 0.0
        for (i, (a, r)) in zip(ours.values, referenceValues).enumerated() {
            let difference = abs(Double(a) - Double(r))
            if illConditioned[i % bins] {
                illMaxAbs = max(illMaxAbs, difference)
            } else {
                maxAbs = max(maxAbs, difference)
            }
        }
        let overall = Comparison(actual: ours.values, reference: referenceValues)
        return FeaturesResult(frames: ours.frameCount, referenceFrames: referenceFrames, maxAbs: maxAbs,
                              relativeRMS: overall.relativeRMSError, illConditionedBins: illConditioned.filter { $0 }.count,
                              illConditionedMaxAbs: illMaxAbs, passed: maxAbs <= thresholds.featuresMaxAbs)
    }

    // MARK: Encoder

    package struct EncoderResult: Codable, Sendable {
        package var frames: Int
        package var maxAbs: Double
        package var relativeRMS: Double
        package var cosine: Double
        package var seconds: Double
        package var passed: Bool
    }

    package func encoder(_ testCase: ParityCase) throws -> EncoderResult {
        let features = try testCase.array("features.npy")
        let reference = try testCase.array("encoder_output.npy")
        let frames = reference.shape[0]
        let input = LogMelFeatures(frameCount: features.shape[0], values: try features.floats())
        let start = ContinuousClock.now
        let output = try engine.encode(input)
        let seconds = start.duration(to: .now).seconds
        let comparison = Comparison(actual: MultiArrays.rows(of: output, count: frames), reference: try reference.floats())
        return EncoderResult(frames: frames, maxAbs: comparison.maxAbsDifference, relativeRMS: comparison.relativeRMSError,
                             cosine: comparison.cosineSimilarity, seconds: seconds,
                             passed: thresholds.encoderRelativeRMS.map { comparison.relativeRMSError <= $0 } ?? true)
    }

    // MARK: Decoder

    /// A step where the port's argmax is not the reference's.
    package struct TokenDifference: Codable, Sendable {
        /// Index into the generated tokens (row of logits.npy); the decoder position is 6 more.
        package var step: Int
        package var referenceToken: Int
        package var token: Int
        /// The reference's own gap between its top two logits at this step.
        package var referenceTopTwoGap: Double
        /// The reference's logit of its token minus its logit of the port's token: the margin the near-tie rule
        /// judges (nil, or NaN, when the dump holds no logits for this step).
        package var referenceMarginToToken: Double?
        /// The verdict of the near-tie rule (nil until judged).
        package var accepted: Bool?
        /// The logit error it was judged against (nil when none was measured).
        package var measuredLogitError: Double?

        package init(step: Int, referenceToken: Int, token: Int, referenceTopTwoGap: Double,
                     referenceMarginToToken: Double?) {
            self.step = step
            self.referenceToken = referenceToken
            self.token = token
            self.referenceTopTwoGap = referenceTopTwoGap
            self.referenceMarginToToken = referenceMarginToToken
        }

        package mutating func judge(_ thresholds: ParityThresholds, measuredLogitError: Double?) {
            self.measuredLogitError = measuredLogitError
            accepted = thresholds.accepts(margin: referenceMarginToToken, measuredLogitError: measuredLogitError)
        }
    }

    package struct DecoderResult: Codable, Sendable {
        package var steps: Int
        /// Largest max-abs logit difference over steps, and the step it is at.
        package var maxAbs: Double
        package var maxAbsStep: Int
        package var medianStepMaxAbs: Double
        package var argmaxAgreements: Int
        package var differences: [TokenDifference]
        /// Median wall time of one TextDecoder call, the prompt's included, in milliseconds.
        package var medianStepMilliseconds: Double
        package var crossKVSeconds: Double
        /// Whether the logits are within the build's tolerance (always true where none applies).
        package var logitsWithinTolerance: Bool
        /// The tolerance met and every difference accepted; false until judged when there are differences.
        package var passed: Bool

        package mutating func judge(_ thresholds: ParityThresholds, measuredLogitError: Double?) {
            for index in differences.indices {
                differences[index].judge(thresholds, measuredLogitError: measuredLogitError)
            }
            passed = logitsWithinTolerance && differences.allSatisfy { $0.accepted == true }
        }
    }

    package func decoder(_ testCase: ParityCase) throws -> DecoderResult {
        let reference = try testCase.array("encoder_output.npy")
        let logits = try testCase.array("logits.npy")
        let referenceLogits = try logits.floats()
        let vocabulary = logits.shape[1]
        let frames = reference.shape[0]
        guard let prompt = testCase.meta.promptIds, let tokens = testCase.meta.tokenIds, logits.shape[0] == tokens.count
        else { throw ParityError.malformedCase(testCase.name, "logits rows and token ids disagree") }

        let encoderOutput = try engine.encoderOutput(from: try reference.floats(), frames: frames)
        // Format 1 runs CrossKV in this call; format 2 does that work in the prompt's call.
        let crossStart = ContinuousClock.now
        let decoder = try engine.startDecoder(encoderOutput: encoderOutput, validEncoderFrames: frames)
        let crossKVSeconds = crossStart.duration(to: .now).seconds

        var stepTimes: [Double] = []
        var stepMaxAbs: [Double] = []
        var differences: [TokenDifference] = []
        // Teacher forcing: the prompt, then every reference token but the last; the logits after the last prompt
        // token are row 0. The prompt takes one call per token, or one call in all (format 2).
        let promptStart = ContinuousClock.now
        let (afterPrompt, promptCalls) = try decoder.prompt(prompt) { Array($0) }
        let promptMilliseconds = promptStart.duration(to: .now).seconds * 1e3
        stepTimes += [Double](repeating: promptMilliseconds / Double(promptCalls), count: promptCalls)
        for row in 0 ..< tokens.count {
            let ours: [Float]
            if row == 0 {
                ours = afterPrompt
            } else {
                let start = ContinuousClock.now
                ours = try decoder.step(token: tokens[row - 1], position: prompt.count + row - 1) { Array($0) }
                stepTimes.append(start.duration(to: .now).seconds * 1e3)
            }
            let referenceRow = referenceLogits[row * vocabulary ..< (row + 1) * vocabulary]
            var maxAbs = 0.0
            for (a, r) in zip(ours, referenceRow) {
                maxAbs = max(maxAbs, abs(Double(a) - Double(r)))
            }
            stepMaxAbs.append(maxAbs)
            let ourToken = try ours.withUnsafeBufferPointer(Argmax.index)
            if ourToken != tokens[row] {
                let top = TopTwo(referenceRow)
                let margin = Double(referenceRow[referenceRow.startIndex + tokens[row]])
                    - Double(referenceRow[referenceRow.startIndex + ourToken])
                differences.append(TokenDifference(step: row, referenceToken: tokens[row], token: ourToken,
                                                   referenceTopTwoGap: top.gap, referenceMarginToToken: margin))
            }
        }
        let worst = stepMaxAbs.enumerated().max { $0.element < $1.element }
        let maxAbs = worst?.element ?? 0
        let withinTolerance = thresholds.logitsMaxAbs.map { maxAbs <= $0 } ?? true
        return DecoderResult(steps: stepMaxAbs.count, maxAbs: maxAbs, maxAbsStep: worst?.offset ?? 0,
                             medianStepMaxAbs: median(stepMaxAbs), argmaxAgreements: stepMaxAbs.count - differences.count,
                             differences: differences, medianStepMilliseconds: median(stepTimes),
                             crossKVSeconds: crossKVSeconds, logitsWithinTolerance: withinTolerance,
                             passed: withinTolerance && differences.isEmpty)
    }

    // MARK: End to end

    /// One chunk of the port's end-to-end run against the reference's.
    package struct ChunkComparison: Codable, Sendable {
        package var sampleRange: [Int]
        package var referenceSampleRange: [Int]?
        package var tokens: Int
        package var referenceTokens: Int
        /// The first step where the ids differ (or one sequence ends), nil when they are equal.
        package var firstDifference: TokenDifference?
        package var tokensEqual: Bool
        /// Whether both ended the same way: at end-of-text, or at the token limit.
        package var endEqual: Bool
        /// The guards (TranscriptionOptions): the chunk's samples before padding, whether it was padded, its token
        /// budget (nil with the budget off), and whether the repetition stop or a token limit ended it.
        package var samples: Int
        package var padded: Bool
        package var tokenBudget: Int?
        package var repetitionDetected: Bool
        package var reachedTokenLimit: Bool
    }

    package struct EndToEndResult: Codable, Sendable {
        package var chunks: [ChunkComparison]
        package var text: String
        package var referenceText: String
        package var textEqual: Bool
        package var timings: TranscriptionTimings
        /// Everything equal: ranges, tokens, ends and text.
        package var allEqual: Bool
        /// The chunks line up (same count, same sample ranges), so that differences can be judged chunk by chunk.
        package var chunksAlign: Bool
        /// All equal, or chunks aligned and each chunk's first difference accepted; false until judged when there
        /// are differences.
        package var passed: Bool

        package var differences: [TokenDifference] { chunks.compactMap(\.firstDifference) }

        package mutating func judge(_ thresholds: ParityThresholds, measuredLogitError: Double?) {
            for index in chunks.indices {
                chunks[index].firstDifference?.judge(thresholds, measuredLogitError: measuredLogitError)
            }
            // A difference is accepted only at its first step; everything after it follows from it.
            let acceptable = chunksAlign && chunks.allSatisfy {
                $0.firstDifference.map { $0.accepted == true } ?? ($0.tokensEqual && $0.endEqual)
            }
            passed = allEqual || acceptable
        }
    }

    package func endToEnd(_ testCase: ParityCase) throws -> EndToEndResult {
        let audio = try testCase.array("audio.npy").floats()
        var options = endToEndOptions
        options.language = testCase.language
        options.mode = testCase.mode
        options.dither = testCase.meta.dither
        let result = try engine.transcribe(audio, options: options)
        let paddedLength = Int(TranscriptionOptions.shortAudioPaddingDuration * Double(AudioFormat.sampleRate))
        let referenceLogits = testCase.isLongForm ? nil : try testCase.array("logits.npy")
        let referenceChunks: [(range: [Int]?, tokens: [Int])] = testCase.meta.chunks.map { chunks in
            chunks.map { ([$0.start, $0.end], $0.tokenIds) }
        } ?? [(nil, testCase.meta.tokenIds ?? [])]

        var comparisons: [ChunkComparison] = []
        for index in 0 ..< max(result.chunks.count, referenceChunks.count) {
            let ours = index < result.chunks.count ? result.chunks[index] : nil
            let reference = index < referenceChunks.count ? referenceChunks[index] : nil
            let referenceEndsAtEOS = reference?.tokens.last == engine.configuration.tokens.eos
            let referenceTokens = referenceEndsAtEOS ? Array(reference!.tokens.dropLast()) : (reference?.tokens ?? [])
            let ourTokens = ours?.tokenIDs ?? []
            var difference: TokenDifference?
            let common = min(ourTokens.count, referenceTokens.count)
            let mismatch = (0 ..< common).first { ourTokens[$0] != referenceTokens[$0] }
            if let step = mismatch ?? (ourTokens.count == referenceTokens.count ? nil : common) {
                // Past the end of one sequence the "token" is the end-of-text token it stopped with.
                let eos = engine.configuration.tokens.eos
                let referenceToken = step < referenceTokens.count ? referenceTokens[step] : eos
                let ourToken = step < ourTokens.count ? ourTokens[step] : eos
                var gap = Double.nan, margin: Double? = .nan
                if let logits = referenceLogits, step < logits.shape[0] {
                    let vocabulary = logits.shape[1]
                    let row: ArraySlice<Float> = try logits.floats()[step * vocabulary ..< (step + 1) * vocabulary]
                    gap = TopTwo(row).gap
                    let referenceLogit = Double(row[row.startIndex + referenceToken])
                    margin = referenceLogit - Double(row[row.startIndex + ourToken])
                }
                difference = TokenDifference(step: step, referenceToken: referenceToken, token: ourToken,
                                             referenceTopTwoGap: gap, referenceMarginToToken: margin)
            }
            comparisons.append(ChunkComparison(
                sampleRange: ours.map { [$0.sampleRange.lowerBound, $0.sampleRange.upperBound] } ?? [],
                referenceSampleRange: reference?.range, tokens: ourTokens.count, referenceTokens: referenceTokens.count,
                firstDifference: difference, tokensEqual: difference == nil && ours != nil && reference != nil,
                endEqual: (ours.map { !$0.reachedTokenLimit && !$0.repetitionDetected } ?? false) == referenceEndsAtEOS,
                samples: ours?.sampleRange.count ?? 0,
                padded: options.padsShortAudio && (ours?.sampleRange.count ?? .max) < paddedLength,
                tokenBudget: options.limitsTokensToAudioLength
                    ? ours.map { TranscriptionOptions.tokenBudget(sampleCount: $0.sampleRange.count) } : nil,
                repetitionDetected: ours?.repetitionDetected ?? false, reachedTokenLimit: ours?.reachedTokenLimit ?? false))
        }
        let rangesEqual = comparisons.allSatisfy { $0.referenceSampleRange == nil || $0.referenceSampleRange == $0.sampleRange }
        let textEqual = result.text == testCase.meta.text
        let allEqual = comparisons.allSatisfy { $0.tokensEqual && $0.endEqual } && textEqual && rangesEqual
        return EndToEndResult(chunks: comparisons, text: result.text, referenceText: testCase.meta.text,
                              textEqual: textEqual, timings: result.timings, allEqual: allEqual,
                              chunksAlign: rangesEqual && result.chunks.count == referenceChunks.count, passed: allEqual)
    }
}

package enum ParityError: Error, CustomStringConvertible {
    case malformedCase(String, String)

    package var description: String {
        switch self {
        case .malformedCase(let name, let reason): "\(name): \(reason)"
        }
    }
}

package func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return .nan }
    let sorted = values.sorted()
    let middle = sorted.count / 2
    return sorted.count % 2 == 1 ? sorted[middle] : (sorted[middle - 1] + sorted[middle]) / 2
}
