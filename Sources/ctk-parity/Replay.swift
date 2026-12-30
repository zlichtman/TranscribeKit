import ArgumentParser
import Foundation
import ParityKit
import TranscribeKit

/// `ctk-parity replay`: an evaluation manifest played into `LiveTranscription` as a microphone would (`LiveReplay`),
/// into the result format that `python -m ctk.eval.score` reads. A result's text is its turns' final texts joined
/// with spaces; the turns themselves go to `<out>.turns.jsonl`.
struct Replay: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Plays every utterance of an evaluation manifest into live transcription, as a microphone would.")

    @Option(help: "A variant folder.")
    var modelDir: String

    @Option(help: "The manifest (written by python -m ctk.eval.prepare).")
    var manifest: String

    @Option(help: "The result file to write.")
    var out: String

    @Option(help: "Transcript mode: verbatim or clean.")
    var mode = "clean"

    @Option(help: "one (no split), punctuation (a dictation app's pauses) or short (its shortest pause).")
    var turns: LiveReplay.TurnRule = .one

    @Flag(help: "Each turn goes on from the speech before it (LiveTranscription(after:)).")
    var continues = false

    @Option(help: "With --continues: the most seconds of earlier speech a pass goes back.")
    var precedingSeconds = LiveTranscription.Settings().precedingLength

    @Option(help: "Milliseconds of audio per microphone buffer.")
    var pieceMs = 100

    @Option(help: "Seconds of faint noise before and after each recording, as a microphone left on hears.")
    var quiet = 0.0

    @Option(name: .customLong("units"), help: "Compute units (default: what the variant's config.json recommends).")
    var units: UnitsSpec = UnitsSpec(argument: "default")!

    @Option(help: "A file of words to expect, one a line (TranscriptionOptions.vocabulary).")
    var words: String?

    @Option(help: "What a letter of a listed word is worth, as a natural log probability.")
    var wordStrength = TranscriptionOptions.defaultVocabularyStrength

    func validate() throws {
        guard ["verbatim", "clean"].contains(mode) else { throw ValidationError("--mode must be verbatim or clean") }
        guard (1 ... 1000).contains(pieceMs) else { throw ValidationError("--piece-ms must be 1 to 1000") }
        guard (0 ... 30).contains(quiet) else { throw ValidationError("--quiet must be 0 to 30") }
    }

    func run() async throws {
        struct TurnLine: Encodable {
            let id: String
            let start: Double, end: Double
            let passes: Int
            let text: String
        }
        let manifest = try EvalManifest(contentsOf: URL(fileURLWithPath: self.manifest))
        let modelURL = URL(fileURLWithPath: modelDir)
        let vocabulary = try words.map { try String(contentsOfFile: $0, encoding: .utf8).split(separator: "\n").map(String.init) } ?? []
        let transcriber = try await Transcriber(modelDirectory: modelURL, configuration: units.configuration)
        let info = transcriber.model
        let guards = TranscriptionOptions()
        let header = EvalResults.RunHeader(
            system: EvalResults.System(
                kind: "swift", variant: info.variant, model: info.variant.split(separator: "-").first.map(String.init) ?? info.variant,
                precision: info.precision, sourceRevision: info.sourceRevision,
                modelDirDigest: try ModelDirectoryDigest.compute(modelURL),
                units: ModelComputeUnits(encoder: info.configuration.encoderComputeUnits,
                                         crossKV: info.configuration.crossKVComputeUnits,
                                         decoder: info.configuration.decoderComputeUnits).description,
                runtime: "TranscribeKit \(Transcribe.gitCommit() ?? "unknown commit")", torchThreads: nil),
            decoding: EvalResults.Decoding(
                mode: mode, language: "given", dither: guards.dither, maxTokensPerChunk: guards.maximumTokensPerChunk,
                guards: Transcribe.describe(guards) + (vocabulary.isEmpty ? "" : "; \(vocabulary.count) words, strength \(wordStrength)") + "; live, turns \(turns.rawValue), \(pieceMs) ms pieces, quiet \(quiet) s" + (continues ? ", each after up to \(precedingSeconds) s before it" : "")),
            manifest: EvalResults.ManifestRef(name: manifest.name, sha256: manifest.sha256),
            host: SystemSnapshot.now(),
            timing: EvalResults.LoadTiming(compileS: info.compileTime, loadS: info.loadTime, warmupS: nil),
            startedAt: EvalResults.timestamp())
        let writer = try EvalResultWriter(url: URL(fileURLWithPath: out), header: header, resume: false)
        let rate = Double(AudioFormat.sampleRate)
        var replay = LiveReplay(pieceLength: AudioFormat.sampleRate * pieceMs / 1000, rule: turns)
        replay.continues = continues
        replay.settings.precedingLength = precedingSeconds
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        var turnLines = Data()
        var errors = 0, turnCount = 0, passCount = 0
        var audioSeconds = 0.0
        let start = ContinuousClock.now
        for (index, utterance) in manifest.utterances.enumerated() {
            let url = manifest.audioURL(utterance)
            if let expected = utterance.sha256, try SHA256Digest.hex(ofFile: url) != expected {
                throw ValidationError("\(url.path): SHA-256 differs from the manifest")
            }
            var options = guards
            options.mode = TranscriptMode(rawValue: mode)
            options.vocabulary = vocabulary
            options.vocabularyStrength = wordStrength
            options.language = Language(rawValue: utterance.language)
            var text = "", failure: String?
            do {
                let samples = Self.surrounded(try AudioLoader.load(contentsOf: url), quiet: Int(quiet * rate))
                audioSeconds += Double(samples.count) / rate
                let heard = try await replay.run(samples, sampleRate: rate, transcriber: transcriber, options: options)
                text = heard.map(\.text).filter { !$0.isEmpty }.joined(separator: " ")
                turnCount += heard.count
                passCount += heard.map(\.passes).reduce(0, +)
                for turn in heard {
                    turnLines += try encoder.encode(TurnLine(
                        id: utterance.id, start: Double(turn.range.lowerBound) / rate,
                        end: Double(turn.range.upperBound) / rate, passes: turn.passes, text: turn.text)) + Data("\n".utf8)
                }
            } catch {
                failure = String(describing: error)
                errors += 1
            }
            try writer.write(EvalResults.Result(id: utterance.id, language: utterance.language, text: text, chunks: [],
                                                timing: nil, memory: nil, thermalState: nil, error: failure))
            if let failure { print("[\(index + 1)] \(utterance.id) ERROR \(failure)") }
        }
        try turnLines.write(to: URL(fileURLWithPath: out + ".turns.jsonl"))
        let wall = start.duration(to: .now).seconds
        try writer.finish(EvalResults.Summary(
            utterances: manifest.utterances.count, errors: errors, audioS: audioSeconds, wallS: wall,
            footprintPeakBytes: ProcessMemory.physicalFootprint()?.peak, finishedAt: EvalResults.timestamp()))
        print("\(manifest.name): \(manifest.utterances.count) utterances, \(turnCount) turns, \(passCount) passes, "
            + "\(errors) errors, \(Int(audioSeconds)) s of audio in \(Int(wall)) s")
    }

    /// `samples` between two stretches of faint noise (RMS about 0.0003, the same on every run).
    private static func surrounded(_ samples: [Float], quiet: Int) -> [Float] {
        guard quiet > 0 else { return samples }
        var state: UInt32 = 1
        func noise() -> [Float] {
            (0 ..< quiet).map { _ in
                state = state &* 1_664_525 &+ 1_013_904_223
                return (Float(state >> 8) / Float(1 << 24) - 0.5) * 0.001
            }
        }
        return noise() + samples + noise()
    }
}

extension LiveReplay.TurnRule: ExpressibleByArgument {}
