import TranscribeKit
import Foundation

/// The stages a parity run can check.
package enum ParityStage: String, CaseIterable, Codable, Sendable {
    case features, encoder, decoder, endToEnd = "e2e"
}

/// One run of the stage checks over a set of cases with one compute-unit setting, and its report.
package struct ParityRun: Codable, Sendable {
    package struct CaseResult: Codable, Sendable {
        package var name: String
        package var features: StageChecks.FeaturesResult?
        package var encoder: StageChecks.EncoderResult?
        package var decoder: StageChecks.DecoderResult?
        package var endToEnd: StageChecks.EndToEndResult?
        /// An error that stopped the case, if any (the case then fails).
        package var error: String?

        /// Before `ParityRun.judge()`, a case with token differences shows as failed.
        package var passed: Bool {
            error == nil && (features?.passed ?? true) && (encoder?.passed ?? true) && (decoder?.passed ?? true)
                && (endToEnd?.passed ?? true)
        }
    }

    package var modelDirectory: String
    package var variant: String
    package var precision: String
    package var units: String
    package var thresholds: ParityThresholds
    package var loadSeconds: Double
    /// The guards of the end-to-end stage (`TranscriptionOptions`): padding, repetition stop, token budget.
    package var guards: String
    package var cases: [CaseResult] = []
    /// The logit error of this build on these compute units: the largest max-abs logit difference of the decoder
    /// stage over all cases of the run (nil when that stage did not run). Token differences are judged against it.
    package var measuredLogitError: Double?

    package var passed: Bool { cases.allSatisfy(\.passed) }

    /// Runs `stages` on every case, printing one line per case as it finishes, then judges the token differences
    /// against the logit error the run's decoder stage measured (contract section 7).
    package static func run(engine: TranscriptionEngine, units: String, cases: [ParityCase], stages: Set<ParityStage>,
                            endToEndOptions: TranscriptionOptions = TranscriptionOptions(),
                            log: (String) -> Void) -> ParityRun {
        let precision = engine.configuration.precision
        let checks = StageChecks(engine: engine, thresholds: .forPrecision(precision), endToEndOptions: endToEndOptions)
        let o = endToEndOptions
        var run = ParityRun(modelDirectory: engine.folder.directory.path, variant: engine.configuration.variant,
                            precision: precision, units: units, thresholds: checks.thresholds,
                            loadSeconds: engine.loadTimings.total,
                            guards: "pad short audio \(o.padsShortAudio ? "on" : "off"), repetition stop "
                                + "\(o.stopsRepetitionLoops ? "on" : "off"), token budget \(o.limitsTokensToAudioLength ? "on" : "off")")
        for testCase in cases {
            var result = CaseResult(name: testCase.name)
            do {
                if !testCase.isLongForm {
                    if stages.contains(.features) { result.features = try checks.features(testCase) }
                    if stages.contains(.encoder) { result.encoder = try checks.encoder(testCase) }
                    if stages.contains(.decoder) { result.decoder = try checks.decoder(testCase) }
                }
                if stages.contains(.endToEnd) { result.endToEnd = try checks.endToEnd(testCase) }
            } catch {
                result.error = String(describing: error)
            }
            log(result.line)
            run.cases.append(result)
        }
        run.judge()
        for line in run.differenceLines { log(line) }
        return run
    }

    /// Measures the logit error over the decoder stage's cases and judges every token difference against it.
    package mutating func judge() {
        let errors = cases.compactMap { $0.decoder?.maxAbs }
        measuredLogitError = errors.max()
        for index in cases.indices {
            cases[index].decoder?.judge(thresholds, measuredLogitError: measuredLogitError)
            cases[index].endToEnd?.judge(thresholds, measuredLogitError: measuredLogitError)
        }
    }

    /// Every token difference with both numbers the rule compares, and its verdict.
    package var differenceLines: [String] {
        var lines: [String] = []
        for c in cases {
            let decoder = c.decoder?.differences.map { ("decoder (teacher-forced)", $0) } ?? []
            let e2e = c.endToEnd?.chunks.enumerated().compactMap { index, chunk in
                chunk.firstDifference.map { ("end to end" + ((c.endToEnd?.chunks.count ?? 0) > 1 ? ", chunk \(index)" : ""), $0) }
            } ?? []
            for (stage, d) in decoder + e2e {
                lines.append("DIFFERENCE \(c.name), \(stage), step \(d.step): \(d.referenceToken) → \(d.token); "
                    + "reference margin to ours \(d.referenceMarginToToken.map(sci) ?? "n/a") (top-two gap \(sci(d.referenceTopTwoGap))), "
                    + "measured logit error \(d.measuredLogitError.map(sci) ?? "not measured"): "
                    + (d.accepted == true ? "accepted" : "NOT accepted"))
            }
        }
        return lines
    }
}

extension ParityRun.CaseResult {
    /// A one-line progress summary.
    var line: String {
        let unjudged = (decoder?.differences ?? []) + (endToEnd?.differences ?? [])
        // A case whose only problem is token differences is shown as DIFF until the run judges them.
        let pending = !unjudged.isEmpty && unjudged.allSatisfy { $0.accepted == nil } && error == nil
            && (features?.passed ?? true) && (encoder?.passed ?? true) && (decoder?.logitsWithinTolerance ?? true)
        var parts = [passed ? "PASS" : pending ? "DIFF" : "FAIL", name]
        if let f = features { parts.append("features \(sci(f.maxAbs))") }
        if let e = encoder { parts.append("encoder relRMS \(sci(e.relativeRMS)) maxAbs \(sci(e.maxAbs))") }
        if let d = decoder {
            parts.append("logits \(sci(d.maxAbs)) argmax \(d.argmaxAgreements)/\(d.steps) step \(fixed(d.medianStepMilliseconds)) ms")
            for difference in d.differences {
                parts.append("[step \(difference.step) margin \(difference.referenceMarginToToken.map(sci) ?? "n/a"), judged at the end]")
            }
        }
        if let e = endToEnd {
            parts.append("e2e tokens \(e.chunks.allSatisfy(\.tokensEqual) ? "equal" : "DIFFER") text \(e.textEqual ? "equal" : "DIFFERS")")
        }
        if let error { parts.append("error: \(error)") }
        return parts.joined(separator: "  ")
    }
}

// MARK: Markdown report

extension ParityRun {
    /// Tables per stage, then a summary, in Markdown.
    package var markdown: String {
        var out = "## \(variant), units \(units)\n\nModel folder `\(modelDirectory)`, load \(fixed(loadSeconds)) s. "
        out += "Thresholds: \(thresholdText). End-to-end guards: \(guards).\n\n"
        let withFeatures = cases.filter { $0.features != nil }
        if !withFeatures.isEmpty {
            out += "### Features (Swift front end on audio.npy vs features.npy)\n\n"
            out += "| Case | Frames | Max abs (bins with content) | Rel. RMS | Ill-conditioned bins (max abs) | Pass |\n|---|---|---|---|---|---|\n"
            for c in withFeatures {
                let f = c.features!
                out += "| \(c.name) | \(f.frames) | \(sci(f.maxAbs)) | \(sci(f.relativeRMS)) | \(f.illConditionedBins) (\(sci(f.illConditionedMaxAbs))) | \(mark(f.passed)) |\n"
            }
            let values = withFeatures.map { $0.features!.maxAbs }
            out += "\nMax abs: median \(sci(median(values))), worst \(sci(values.max()!)) (\(worstName(withFeatures) { $0.features!.maxAbs })). "
            out += "Passed \(withFeatures.filter { $0.features!.passed }.count) of \(withFeatures.count).\n\n"
        }
        let withEncoder = cases.filter { $0.encoder != nil }
        if !withEncoder.isEmpty {
            out += "### Encoder (AudioEncoder on features.npy vs encoder_output.npy, valid frames)\n\n"
            out += "| Case | Frames | Max abs | Rel. RMS | Cosine | Time (ms) | Pass |\n|---|---|---|---|---|---|---|\n"
            for c in withEncoder {
                let e = c.encoder!
                out += "| \(c.name) | \(e.frames) | \(sci(e.maxAbs)) | \(sci(e.relativeRMS)) | \(String(format: "%.7f", e.cosine)) | \(fixed(e.seconds * 1e3)) | \(mark(e.passed)) |\n"
            }
            let rms = withEncoder.map { $0.encoder!.relativeRMS }, maxAbs = withEncoder.map { $0.encoder!.maxAbs }
            out += "\nRel. RMS: median \(sci(median(rms))), worst \(sci(rms.max()!)) (\(worstName(withEncoder) { $0.encoder!.relativeRMS })). "
            out += "Max abs: median \(sci(median(maxAbs))), worst \(sci(maxAbs.max()!)). "
            out += "Lowest cosine \(String(format: "%.7f", withEncoder.map { $0.encoder!.cosine }.min()!)). "
            out += "Passed \(withEncoder.filter { $0.encoder!.passed }.count) of \(withEncoder.count).\n\n"
        }
        let withDecoder = cases.filter { $0.decoder != nil }
        if !withDecoder.isEmpty {
            out += "### Decoder (CrossKV + TextDecoder on encoder_output.npy, teacher-forced, vs logits.npy)\n\n"
            out += "| Case | Steps | Logits max abs (step) | Median step max abs | Argmax equal | Step (ms) | Pass |\n|---|---|---|---|---|---|---|\n"
            for c in withDecoder {
                let d = c.decoder!
                out += "| \(c.name) | \(d.steps) | \(sci(d.maxAbs)) (\(d.maxAbsStep)) | \(sci(d.medianStepMaxAbs)) | \(d.argmaxAgreements)/\(d.steps) | \(fixed(d.medianStepMilliseconds)) | \(mark(d.passed)) |\n"
            }
            let maxAbs = withDecoder.map { $0.decoder!.maxAbs }
            let steps = withDecoder.map { $0.decoder!.steps }.reduce(0, +)
            let agreements = withDecoder.map { $0.decoder!.argmaxAgreements }.reduce(0, +)
            out += "\nLogits max abs: median \(sci(median(maxAbs))), worst \(sci(maxAbs.max()!)) (\(worstName(withDecoder) { $0.decoder!.maxAbs })). "
            out += "Argmax equal at \(agreements) of \(steps) steps. Median step \(fixed(median(withDecoder.map { $0.decoder!.medianStepMilliseconds }))) ms. "
            out += "Passed \(withDecoder.filter { $0.decoder!.passed }.count) of \(withDecoder.count).\n\n"
            out += "Measured logit error of this build on these units (largest max abs above): \(measuredLogitError.map(sci) ?? "-").\n\n"
            let differences = withDecoder.flatMap { c in c.decoder!.differences.map { (c.name, $0) } }
            if !differences.isEmpty {
                out += "Argmax differences:\n\n" + differenceTable(differences) + "\n"
            }
        }
        let withEndToEnd = cases.filter { $0.endToEnd != nil }
        if !withEndToEnd.isEmpty {
            out += "### End to end (Swift pipeline on audio.npy vs the reference tokens and text)\n\n"
            out += "| Case | Chunks | Tokens (ref) | Tokens equal | Text equal | First difference: step, ref → ours, ref margin vs measured logit error | RTF | Pass |\n|---|---|---|---|---|---|---|---|\n"
            for c in withEndToEnd {
                let e = c.endToEnd!
                let tokens = e.chunks.map { "\($0.tokens) (\($0.referenceTokens))" }.joined(separator: ", ")
                let difference = e.chunks.enumerated().compactMap { index, chunk in
                    chunk.firstDifference.map { d in
                        (e.chunks.count > 1 ? "chunk \(index): " : "") + "\(d.step), \(d.referenceToken) → \(d.token), margin \(d.referenceMarginToToken.map(sci) ?? "n/a") vs error \(d.measuredLogitError.map(sci) ?? "-"): \(d.accepted == true ? "accepted" : "**not accepted**")"
                    }
                }.joined(separator: "; ")
                out += "| \(c.name) | \(e.chunks.count) | \(tokens) | \(mark(e.chunks.allSatisfy { $0.tokensEqual && $0.endEqual })) | \(mark(e.textEqual)) | \(difference.isEmpty ? "-" : difference) | \(String(format: "%.4f", e.timings.realTimeFactor)) | \(mark(e.passed)) |\n"
            }
            let tokensEqual = withEndToEnd.filter { $0.endToEnd!.chunks.allSatisfy { $0.tokensEqual && $0.endEqual } }.count
            let textEqual = withEndToEnd.filter { $0.endToEnd!.textEqual }.count
            out += "\nTokens equal in \(tokensEqual) of \(withEndToEnd.count) cases, text equal in \(textEqual). "
            out += "Passed \(withEndToEnd.filter { $0.endToEnd!.passed }.count) of \(withEndToEnd.count).\n\n"
            let chunks = withEndToEnd.flatMap { $0.endToEnd!.chunks }
            let ratios = chunks.compactMap { chunk in chunk.tokenBudget.map { Double(chunk.tokens) / Double($0) } }
            out += "Guards over \(chunks.count) chunks: padded \(chunks.filter(\.padded).count) (shortest chunk "
                + "\(chunks.map(\.samples).min() ?? 0) samples), repetition stop fired \(chunks.filter(\.repetitionDetected).count), "
                + "token limit reached \(chunks.filter(\.reachedTokenLimit).count)"
                + (ratios.isEmpty ? "" : "; tokens / budget at most \(String(format: "%.2f", ratios.max()!))") + ".\n\n"
            for c in withEndToEnd where !c.endToEnd!.textEqual {
                out += "- \(c.name):\n  - ours: \(c.endToEnd!.text)\n  - reference: \(c.endToEnd!.referenceText)\n"
            }
        }
        let errors = cases.filter { $0.error != nil }
        for c in errors { out += "\nError in \(c.name): \(c.error!)\n" }
        out += "\n**\(passed ? "PASSED" : "FAILED")**: \(cases.filter(\.passed).count) of \(cases.count) cases pass.\n"
        return out
    }

    private var thresholdText: String {
        let t = thresholds
        return "features max abs \(sci(t.featuresMaxAbs)); encoder rel. RMS \(t.encoderRelativeRMS.map(sci) ?? "report only"); "
            + "logits max abs \(t.logitsMaxAbs.map(sci) ?? "report only"); token differences: "
            + (t.tokenDifferences == .none ? "none allowed"
                : "accepted where the reference's margin to our token < the measured logit error (\(measuredLogitError.map(sci) ?? "not measured"))")
    }

    private func worstName(_ cases: [CaseResult], _ value: (CaseResult) -> Double) -> String {
        cases.max { value($0) < value($1) }?.name ?? "-"
    }

    private func differenceTable(_ rows: [(String, StageChecks.TokenDifference)]) -> String {
        var out = "| Case | Step | Reference token | Our token | Reference top-two gap | Reference margin to ours | Measured logit error | Accepted |\n|---|---|---|---|---|---|---|---|\n"
        for (name, d) in rows {
            out += "| \(name) | \(d.step) | \(d.referenceToken) | \(d.token) | \(sci(d.referenceTopTwoGap)) | \(d.referenceMarginToToken.map(sci) ?? "-") | \(d.measuredLogitError.map(sci) ?? "-") | \(mark(d.accepted == true)) |\n"
        }
        return out
    }
}

package func sci(_ value: Double) -> String {
    value == 0 ? "0" : value.isNaN ? "n/a" : String(format: "%.2e", value)
}

package func fixed(_ value: Double) -> String {
    String(format: "%.2f", value)
}

private func mark(_ value: Bool) -> String { value ? "yes" : "**no**" }
