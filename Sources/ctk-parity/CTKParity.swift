import ArgumentParser
import TranscribeKit
import Foundation
import ParityKit

@main
struct CTKParity: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "ctk-parity",
        abstract: "Checks the Swift runtime stage by stage against the Python reference's parity dumps, benchmarks it, and runs it over evaluation manifests.",
        subcommands: [Check.self, Bench.self, Transcribe.self, Replay.self],
        defaultSubcommand: Check.self
    )
}

/// A compute-unit setting for the three models: `default` (as the model recommends: its config.json's `runtime`,
/// else the platform default), one of `cpu`, `gpu`, `ne`, `all` for all three, or per model, e.g.
/// `encoder=ne,crosskv=gpu,decoder=cpu` (models left out follow the model's recommendation).
struct UnitsSpec: ExpressibleByArgument, CustomStringConvertible {
    let configuration: Transcriber.Configuration
    let description: String

    init?(argument: String) {
        func units(_ name: Substring) -> ComputeUnits? {
            ComputeUnits(configName: String(name))
        }
        // The tool measures and compares: it waits for everything to be loaded (`--progressive` where offered).
        var configuration = Transcriber.Configuration(loading: .complete)
        if argument != "default" {
            if let all = units(Substring(argument)) {
                configuration = Transcriber.Configuration(encoderComputeUnits: all, crossKVComputeUnits: all,
                                                          decoderComputeUnits: all, loading: .complete)
            } else {
                for part in argument.split(separator: ",") {
                    let pair = part.split(separator: "=")
                    guard pair.count == 2, let value = units(pair[1]) else { return nil }
                    switch pair[0] {
                    case "encoder": configuration.encoderComputeUnits = value
                    case "crosskv": configuration.crossKVComputeUnits = value
                    case "decoder": configuration.decoderComputeUnits = value
                    default: return nil
                    }
                }
            }
        }
        self.configuration = configuration
        description = argument
    }

    var modelComputeUnits: ModelComputeUnits {
        ModelComputeUnits(encoder: configuration.encoderComputeUnits, crossKV: configuration.crossKVComputeUnits,
                          decoder: configuration.decoderComputeUnits)
    }
}

struct Check: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Features, encoder, decoder (teacher-forced) and end to end against the parity dumps.")

    @Option(help: "A variant folder.")
    var modelDir: String

    @Option(help: "The parity dumps of the model (contract section 5).")
    var parityDir: String

    @Option(name: .customLong("units"), help: "Compute units; repeat to run each setting in turn (default: the platform's).")
    var units: [UnitsSpec] = []

    @Option(help: "Comma-separated case names or name fragments (default: all, the long-form clip included).")
    var cases: String?

    @Option(help: "Comma-separated stages: features, encoder, decoder, e2e (default: all).")
    var stages: String?

    @Option(help: "Write the full results as JSON here.")
    var json: String?

    @Flag(help: "Run the end-to-end stage with the guards off (no padding, repetition stop or token budget).")
    var noGuards = false

    @Option(help: "Write the Markdown tables here as well as printing them.")
    var markdown: String?

    func run() async throws {
        var selected = try ParityCase.all(in: URL(fileURLWithPath: parityDir))
        if let cases {
            let fragments = cases.split(separator: ",").map(String.init)
            selected = selected.filter { testCase in fragments.contains { testCase.name.contains($0) } }
        }
        guard !selected.isEmpty else { throw ValidationError("no case matches --cases \(cases ?? "")") }
        let stageSet = try Set((stages?.split(separator: ",").map(String.init) ?? ParityStage.allCases.map(\.rawValue)).map {
            guard let stage = ParityStage(rawValue: $0) else { throw ValidationError("unknown stage \($0)") }
            return stage
        })
        let folder = try ModelFolder(directory: URL(fileURLWithPath: modelDir))
        var runs: [ParityRun] = []
        let options = noGuards
            ? TranscriptionOptions(padsShortAudio: false, stopsRepetitionLoops: false, limitsTokensToAudioLength: false)
            : TranscriptionOptions()
        for spec in units.isEmpty ? [UnitsSpec(argument: "default")!] : units {
            print("Loading \(modelDir) with \(spec) ...")
            let engine = try await TranscriptionEngine.load(
                folder, computeUnits: spec.modelComputeUnits, compiledModelCache: CompiledModelCache.defaultDirectory)
            let resolved = engine.computeUnits.description
            let source = folder.configuration.recommendedComputeUnits(platform: VariantConfiguration.currentPlatform).isEmpty
                ? "config.json names no units for this platform" : "config.json runtime: \(folder.configuration.runtime ?? [:])"
            print("Units: \(resolved) (asked: \(spec); \(source))")
            // Where the loading time went: each model or function, then the warm-up.
            let timings = engine.loadTimings
            func list(_ seconds: [String: TimeInterval]) -> String {
                seconds.sorted { $0.key < $1.key }.map { "\($0.key) \(fixed($0.value))" }.joined(separator: ", ")
            }
            print("Load: \(fixed(timings.total)) s (compile \(fixed(timings.compile.values.reduce(0, +))), "
                + "warm-up \(fixed(timings.warmUp)); load \(list(timings.load)); first prediction \(list(timings.warmUps)))")
            runs.append(ParityRun.run(engine: engine, units: "\(resolved) (asked: \(spec))", cases: selected,
                                      stages: stageSet, endToEndOptions: options) {
                print($0)
            })
        }
        let report = runs.map(\.markdown).joined(separator: "\n")
        print("\n" + report)
        if let markdown {
            try report.write(toFile: markdown, atomically: true, encoding: .utf8)
        }
        if let json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            encoder.nonConformingFloatEncodingStrategy = .convertToString(positiveInfinity: "inf", negativeInfinity: "-inf", nan: "nan")
            try encoder.encode(runs).write(to: URL(fileURLWithPath: json))
        }
        if !runs.allSatisfy(\.passed) {
            throw ExitCode.failure
        }
    }
}

struct Bench: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Times the public API on the model snapshot's bundled clips (tests/samples.json), per stage.")

    @Option(help: "A variant folder.")
    var modelDir: String

    @Option(help: "The model snapshot folder with tests/samples.json and tests/audio.")
    var snapshotDir: String

    @Option(name: .customLong("units"), help: "Compute units (default: the platform's).")
    var units: UnitsSpec = UnitsSpec(argument: "default")!

    @Option(help: "Transcript mode.")
    var mode = "verbatim"

    @Option(help: "Passes over all clips; the report gives each pass and the fastest.")
    var repeats = 3

    func run() async throws {
        struct Samples: Decodable {
            struct Sample: Decodable {
                let sample_id: String
                let language: String
                let audio: String
                let outputs: [String: Output]
            }
            struct Output: Decodable { let transcript: String }
            let samples: [Sample]
        }
        let snapshot = URL(fileURLWithPath: snapshotDir)
        let samples = try JSONDecoder().decode(Samples.self, from: Data(contentsOf: snapshot.appendingPathComponent("tests/samples.json"))).samples
        let transcriber = try await Transcriber(modelDirectory: URL(fileURLWithPath: modelDir), configuration: units.configuration)
        print("\(transcriber.model.variant), \(units): compile \(fixed(transcriber.model.compileTime)) s, load \(fixed(transcriber.model.loadTime)) s")
        // The first predictions of a loaded model are slower (GPU pipelines, caches); one clip warms up all three.
        let warmStart = ContinuousClock.now
        _ = try await transcriber.transcribe(contentsOf: snapshot.appendingPathComponent("tests/" + samples[0].audio),
                                             options: TranscriptionOptions(language: Language(rawValue: samples[0].language)))
        print("warm-up transcription: \(fixed(warmStart.duration(to: .now).seconds)) s")

        var passes: [TranscriptionTimings] = []
        for pass in 1 ... repeats {
            var sum = TranscriptionTimings()
            var equal = 0
            for sample in samples {
                let options = TranscriptionOptions(language: Language(rawValue: sample.language), mode: TranscriptMode(rawValue: mode))
                let result = try await transcriber.transcribe(contentsOf: snapshot.appendingPathComponent("tests/" + sample.audio), options: options)
                if result.text == sample.outputs[mode]?.transcript { equal += 1 }
                let t = result.timings
                sum.audioDuration += t.audioDuration
                sum.audioLoading += t.audioLoading
                sum.features += t.features
                sum.encoder += t.encoder
                sum.crossKV += t.crossKV
                sum.decoding += t.decoding
                sum.detokenization += t.detokenization
                sum.total += t.total
                sum.decoderSteps += t.decoderSteps
                sum.generatedTokens += t.generatedTokens
            }
            passes.append(sum)
            print("pass \(pass): \(row(sum)), texts equal to samples.json: \(equal)/\(samples.count)")
        }
        let best = passes.min { $0.total < $1.total }!
        print("\n| Pass | Audio (s) | Loading | Features | Encoder | CrossKV | Decoding | Detokenize | Total (s) | Steps | ms/step | Tokens/s | RTF |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for (index, t) in passes.enumerated() {
            print("| \(index + 1)\(t.total == best.total ? " (fastest)" : "") | \(table(t)) |")
        }
        let memory = ProcessMemory.physicalFootprint()
        print("\nPer clip (fastest pass, \(samples.count) clips): encoder \(fixed(best.encoder / Double(samples.count) * 1e3)) ms, "
            + "CrossKV \(fixed(best.crossKV / Double(samples.count) * 1e3)) ms, features \(fixed(best.features / Double(samples.count) * 1e3)) ms.")
        print("Physical footprint: now \(megabytes(memory?.current)), peak \(megabytes(memory?.peak)).")
    }

    private func row(_ t: TranscriptionTimings) -> String {
        "audio \(fixed(t.audioDuration)) s, total \(fixed(t.total)) s, RTF \(String(format: "%.4f", t.realTimeFactor)) (\(fixed(1 / t.realTimeFactor))x), \(fixed(t.tokensPerSecond)) tokens/s"
    }

    private func table(_ t: TranscriptionTimings) -> String {
        [fixed(t.audioDuration), fixed(t.audioLoading), fixed(t.features), fixed(t.encoder), fixed(t.crossKV),
         fixed(t.decoding), String(format: "%.3f", t.detokenization), fixed(t.total), "\(t.decoderSteps)",
         fixed(t.decoding / Double(t.decoderSteps) * 1e3), fixed(t.tokensPerSecond), String(format: "%.4f", t.realTimeFactor)]
            .joined(separator: " | ")
    }

    private func megabytes(_ bytes: UInt64?) -> String {
        bytes.map { String(format: "%.1f MB", Double($0) / 1e6) } ?? "n/a"
    }
}
