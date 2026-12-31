import ArgumentParser
import Foundation
import ParityKit
import TranscribeKit

/// `ctk-parity transcribe`: one variant over an evaluation manifest, through the public API
/// (`Transcriber.transcribe(contentsOf:options:)`, the audio file read as an app would read it), into the result
/// format that `python -m ctk.eval.score` reads (docs/evaluation.md).
struct Transcribe: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Transcribes every utterance of an evaluation manifest (ctk.eval) into a result file (JSON Lines).")

    @Option(help: "A variant folder.")
    var modelDir: String

    @Option(help: "The manifest (written by python -m ctk.eval.prepare).")
    var manifest: String

    @Option(help: "The result file to write.")
    var out: String

    @Option(help: "Transcript mode: verbatim or clean.")
    var mode = "verbatim"

    @Option(help: "given (each utterance's language from the manifest) or auto (the model detects it).")
    var language = "given"

    @Option(name: .customLong("units"), help: "Compute units (default: what the variant's config.json recommends).")
    var units: UnitsSpec = UnitsSpec(argument: "default")!

    @Flag(help: "Continue an existing result file: skip the utterances already in it.")
    var resume = false

    @Flag(help: "Turn the runtime's guards off (short-audio padding, repetition stop, token budget), as the reference runs.")
    var noGuards = false

    @Flag(help: "Transcribe all utterances in one call of the batch API: the next file is loaded and encoded while one is decoded.")
    var batch = false

    @Flag(help: "Start as soon as the model can transcribe and load the rest of it in the background, as an app does by default (the times of the first utterances then include that).")
    var progressive = false

    @Flag(help: "With --batch: decode one chunk at a time even where the model has lane functions.")
    var noLanes = false

    @Option(help: "A file of words to expect, one a line (TranscriptionOptions.vocabulary).")
    var words: String?

    @Option(help: "What a letter of a listed word is worth, as a natural log probability.")
    var wordStrength = TranscriptionOptions.defaultVocabularyStrength

    @Option(help: "Seconds the chunks of audio over 35 s overlap (TranscriptionOptions.chunkOverlap).")
    var chunkOverlap = 0.0

    func validate() throws {
        guard ["verbatim", "clean"].contains(mode) else { throw ValidationError("--mode must be verbatim or clean") }
        guard ["given", "auto"].contains(language) else { throw ValidationError("--language must be given or auto") }
    }

    func run() async throws {
        let manifest = try EvalManifest(contentsOf: URL(fileURLWithPath: self.manifest))
        let modelURL = URL(fileURLWithPath: modelDir)
        let vocabulary = try words.map { try String(contentsOfFile: $0, encoding: .utf8).split(separator: "\n").map(String.init) } ?? []
        var configuration = units.configuration
        if progressive { configuration.loading = .progressive }
        if noLanes { configuration.decodesInLanes = false }
        let transcriber = try await Transcriber(modelDirectory: modelURL, configuration: configuration)
        let info = transcriber.model
        let resolved = ModelComputeUnits(encoder: info.configuration.encoderComputeUnits,
                                         crossKV: info.configuration.crossKVComputeUnits,
                                         decoder: info.configuration.decoderComputeUnits)
        print("\(info.variant), units \(resolved): compile \(fixed(info.compileTime)) s, load \(fixed(info.loadTime)) s")

        let guards = TranscriptionOptions(padsShortAudio: !noGuards, stopsRepetitionLoops: !noGuards,
                                          limitsTokensToAudioLength: !noGuards)
        let header = EvalResults.RunHeader(
            system: EvalResults.System(
                kind: "swift", variant: info.variant, model: info.variant.split(separator: "-").first.map(String.init) ?? info.variant,
                precision: info.precision, sourceRevision: info.sourceRevision,
                modelDirDigest: try ModelDirectoryDigest.compute(modelURL), units: resolved.description,
                runtime: "TranscribeKit \(Self.gitCommit() ?? "unknown commit")", torchThreads: nil),
            decoding: EvalResults.Decoding(mode: mode, language: language, dither: guards.dither,
                                           maxTokensPerChunk: guards.maximumTokensPerChunk,
                                           guards: Self.describe(guards) + (vocabulary.isEmpty ? "" : "; \(vocabulary.count) words, strength \(wordStrength)")
                                               + (chunkOverlap > 0 ? "; chunks overlap \(chunkOverlap) s" : "")),
            manifest: EvalResults.ManifestRef(name: manifest.name, sha256: manifest.sha256),
            host: SystemSnapshot.now(),
            // Loading includes the warm-up predictions (`Transcriber.ModelInfo.loadTime`).
            timing: EvalResults.LoadTiming(compileS: info.compileTime, loadS: info.loadTime, warmupS: nil),
            startedAt: EvalResults.timestamp())
        let writer = try EvalResultWriter(url: URL(fileURLWithPath: out), header: header, resume: resume)
        let todo = manifest.utterances.filter { !writer.done.contains($0.id) }
        print("\(manifest.name): \(manifest.utterances.count) utterances, \(writer.done.count) already done, \(todo.count) to run")

        func options(for utterance: EvalManifest.Utterance) -> TranscriptionOptions {
            var options = guards
            options.mode = TranscriptMode(rawValue: mode)
            options.vocabulary = vocabulary
            options.vocabularyStrength = wordStrength
            options.chunkOverlap = chunkOverlap
            options.language = language == "given" ? Language(rawValue: utterance.language) : nil
            return options
        }
        func failure(_ utterance: EvalManifest.Utterance, _ error: any Error) -> EvalResults.Result {
            EvalResults.Result(id: utterance.id, language: options(for: utterance).language?.rawValue, text: "", chunks: [],
                               timing: nil, memory: nil, thermalState: nil, error: String(describing: error))
        }
        var errors = 0
        var audioSeconds = 0.0
        func record(_ index: Int, _ utterance: EvalManifest.Utterance, _ result: EvalResults.Result) throws {
            if result.error != nil { errors += 1 }
            try writer.write(result)
            audioSeconds += utterance.durationS ?? 0
            let tokens = result.chunks.map(\.tokenIds.count).reduce(0, +)
            print("[\(index + 1)/\(todo.count)] \(utterance.id) \(result.error.map { "ERROR \($0)" } ?? "\(tokens) tokens")")
        }
        // The files' hashes are checked before the clock starts in batch mode, and per utterance otherwise.
        if batch {
            for utterance in todo {
                if let expected = utterance.sha256, try SHA256Digest.hex(ofFile: manifest.audioURL(utterance)) != expected {
                    throw ValidationError("\(manifest.audioURL(utterance).path): SHA-256 differs from the manifest")
                }
            }
        }
        let start = ContinuousClock.now
        if batch {
            let requests = todo.map { Transcriber.AudioRequest(url: manifest.audioURL($0), options: options(for: $0)) }
            let results = try await transcriber.transcribe(requests)
            for (index, (utterance, result)) in zip(todo, results).enumerated() {
                switch result {
                case .success(let transcription):
                    do {
                        try record(index, utterance, try evalResult(utterance, in: manifest, options: options(for: utterance),
                                                                    transcription: transcription))
                    } catch let error as ValidationError {
                        try record(index, utterance, failure(utterance, error))
                    }
                case .failure(let error):
                    try record(index, utterance, failure(utterance, error))
                }
            }
        } else {
            for (index, utterance) in todo.enumerated() {
                let result: EvalResults.Result
                do {
                    result = try await transcribe(utterance, in: manifest, options: options(for: utterance), with: transcriber)
                } catch {
                    result = failure(utterance, error)
                }
                try record(index, utterance, result)
            }
        }
        try writer.finish(EvalResults.Summary(
            utterances: todo.count, errors: errors, audioS: audioSeconds, wallS: start.duration(to: .now).seconds,
            footprintPeakBytes: ProcessMemory.physicalFootprint()?.peak, finishedAt: EvalResults.timestamp()))
        print("wrote \(out)")
    }

    private func transcribe(_ utterance: EvalManifest.Utterance, in manifest: EvalManifest,
                            options: TranscriptionOptions, with transcriber: Transcriber) async throws -> EvalResults.Result {
        let url = manifest.audioURL(utterance)
        if let expected = utterance.sha256, try SHA256Digest.hex(ofFile: url) != expected {
            throw ValidationError("\(url.path): SHA-256 differs from the manifest")
        }
        let transcription = try await transcriber.transcribe(contentsOf: url, options: options)
        return try evalResult(utterance, in: manifest, options: options, transcription: transcription)
    }

    /// The result record of one utterance's transcription, after checking that all of its samples were decoded.
    private func evalResult(_ utterance: EvalManifest.Utterance, in manifest: EvalManifest, options: TranscriptionOptions,
                            transcription: Transcription) throws -> EvalResults.Result {
        let url = manifest.audioURL(utterance)
        let decoded = transcription.chunks.last?.sampleRange.upperBound ?? 0
        if let expected = utterance.numSamples, decoded != expected {
            throw ValidationError("\(url.path): \(decoded) samples decoded, the manifest says \(expected)")
        }
        let t = transcription.timings
        let memory = ProcessMemory.physicalFootprint()
        return EvalResults.Result(
            id: utterance.id, language: options.language?.rawValue, text: transcription.text,
            chunks: transcription.chunks.map {
                EvalResults.Chunk(start: $0.sampleRange.lowerBound, end: $0.sampleRange.upperBound, tokenIds: $0.tokenIDs,
                                  endedWithEos: !$0.reachedTokenLimit && !$0.repetitionDetected,
                                  reachedTokenLimit: $0.reachedTokenLimit, repetitionDetected: $0.repetitionDetected)
            },
            timing: EvalResults.Timing(audioLoadingS: t.audioLoading, featuresS: t.features, encoderS: t.encoder,
                                       crosskvS: t.crossKV, decodingS: t.decoding, detokenizationS: t.detokenization,
                                       totalS: t.total, decoderSteps: t.decoderSteps, generatedTokens: t.generatedTokens),
            memory: EvalResults.Memory(footprintBytes: memory?.current, footprintPeakBytes: memory?.peak),
            thermalState: SystemSnapshot.thermalStateName(ProcessInfo.processInfo.thermalState), error: nil)
    }

    static func describe(_ options: TranscriptionOptions) -> String {
        "pad short audio \(options.padsShortAudio ? "on" : "off"), repetition stop \(options.stopsRepetitionLoops ? "on" : "off"), "
            + "token budget \(options.limitsTokensToAudioLength ? "on" : "off")"
    }

    /// The repository's commit, with `-dirty` when the working tree has changes, or nil outside a git checkout
    /// (and where a program cannot start another: the package's tests are also built for iOS).
    static func gitCommit() -> String? {
        #if os(macOS)
        func git(_ arguments: [String]) -> String? {
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/git")
            process.arguments = arguments
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = FileHandle.nullDevice
            guard (try? process.run()) != nil else { return nil }
            let output = pipe.fileHandleForReading.readDataToEndOfFile()
            process.waitUntilExit()
            guard process.terminationStatus == 0 else { return nil }
            return String(decoding: output, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        guard let commit = git(["rev-parse", "--short", "HEAD"]) else { return nil }
        let dirty = git(["status", "--porcelain", "--untracked-files=no"]).map { !$0.isEmpty } ?? false
        return commit + (dirty ? "-dirty" : "")
        #else
        return nil
        #endif
    }
}
