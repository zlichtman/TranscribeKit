import ArgumentParser
import TranscribeKit
import Foundation
import Synchronization

@main
struct TranscribeKitCLI: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "transcribekit-cli",
        abstract: "Speech to text with Cohere Transcribe 2, on device.",
        subcommands: [Transcribe.self, Align.self, Live.self, Download.self, Polish.self],
        defaultSubcommand: Transcribe.self
    )
}

struct Transcribe: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "Transcribe an audio file or a movie.")

    @Argument(help: "A local audio file or a movie with a readable audio track.")
    var audio: String

    @OptionGroup var source: ModelSource

    @Option(help: "The spoken language's code (en, de, ja, ...), or auto to let the model detect it.")
    var language = "auto"

    @Option(help: "verbatim (disfluencies kept) or clean.")
    var mode = "verbatim"

    @Option(help: "Compute units of the encoder: cpu, gpu, ne or all (default: the platform's).")
    var encoderUnits: Units?

    @Option(name: .customLong("crosskv-units"), help: "Compute units of CrossKV: cpu, gpu, ne or all.")
    var crossKVUnits: Units?

    @Option(help: "Compute units of the decoder: cpu, gpu, ne or all.")
    var decoderUnits: Units?

    @Option(help: "Dither amplitude; 0 disables it.")
    var dither = TranscriptionOptions.defaultDither

    @Option(help: "Most tokens to generate per 35 s chunk.")
    var maxTokens: Int?

    @Flag(help: "Guard off: do not pad audio shorter than 1 s with silence.")
    var noPadShortAudio = false

    @Flag(help: "Guard off: do not stop a chunk whose output repeats itself 8 times.")
    var noRepetitionStop = false

    @Flag(help: "Guard off: no token budget of 16 + 12 per second of audio (the model's 506 still applies).")
    var noTokenBudget = false

    @Flag(help: "Clean the transcript up with the system's on-device language model: fillers, repeats and taken-back words go (needs Apple Intelligence; the text stays as it is where that is not available).")
    var polish = false

    @Option(help: "Names and terms to expect, as they should be spelled, separated by commas: the model listens for them, and --polish keeps to their spelling.")
    var vocabulary: String?

    @Flag(help: "Print the result, timings and memory as JSON.")
    var json = false

    @Option(help: "Nano word aligner directory. Adds word times to --json or supplies --subtitles.")
    var alignerDir: String?

    @Option(help: "Print timed subtitles (srt or vtt). Requires --aligner-dir.")
    var subtitles: CaptionFormat?

    func validate() throws {
        if subtitles != nil {
            guard !json else { throw ValidationError("Choose --json or --subtitles.") }
            guard !polish else { throw ValidationError("Subtitles use the original words. Omit --polish.") }
            guard alignerDir != nil else { throw ValidationError("--subtitles needs --aligner-dir.") }
        } else if alignerDir != nil && !json {
            throw ValidationError("--aligner-dir needs --json or --subtitles.")
        }
    }

    func run() async throws {
        try await reportingErrorsPlainly {
            try await transcribe()
        }
    }

    private func transcribe() async throws {
        // A missing file is reported before the model is loaded (which takes a second or more).
        let audioURL = URL(fileURLWithPath: audio)
        guard FileManager.default.fileExists(atPath: audioURL.path) else { throw TranscriptionError.audioFileNotFound(audioURL) }
        // Units not given follow the model's recommendation (config.json), else the platform default.
        let configuration = Transcriber.Configuration(
            encoderComputeUnits: encoderUnits?.value ?? .recommended,
            crossKVComputeUnits: crossKVUnits?.value ?? .recommended,
            decoderComputeUnits: decoderUnits?.value ?? .recommended,
            loading: terms(vocabulary).isEmpty ? .progressive : .complete)  // a list needs the part that loads last
        let transcriber = try await Transcriber(modelDirectory: try await source.directory(), configuration: configuration)
        let options = TranscriptionOptions(language: language == "auto" ? nil : Language(rawValue: language),
                                           mode: TranscriptMode(rawValue: mode), vocabulary: terms(vocabulary), dither: dither,
                                           maximumTokensPerChunk: maxTokens, padsShortAudio: !noPadShortAudio,
                                           stopsRepetitionLoops: !noRepetitionStop,
                                           limitsTokensToAudioLength: !noTokenBudget,
                                           postProcessor: polish ? polisher(vocabulary) : nil)
        let result: Transcription
        var alignment: WordAlignment?
        var alignmentLoadSeconds: Double?
        var alignmentSeconds: Double?
        if let alignerDir {
            // Capture the audio once. The two models must see the same samples even if
            // another program replaces the source file before transcription finishes.
            let loading = ContinuousClock.now
            let source = try await CaptionAudio(contentsOf: audioURL)
            let elapsed = loading.duration(to: .now).seconds
            var raw = try await transcriber.transcribe(samples: source.samples, options: options)
            raw.timings.audioLoading += elapsed
            raw.timings.total += elapsed
            result = raw
            let start = ContinuousClock.now
            let aligner = try await WordAligner(modelDirectory: URL(fileURLWithPath: alignerDir))
            let loaded = ContinuousClock.now
            alignmentLoadSeconds = start.duration(to: loaded).seconds
            let aligned = try await aligner.align(result, samples: source.samples)
            alignmentSeconds = loaded.duration(to: .now).seconds
            if let subtitles {
                print(subtitles.format.render(aligned.subtitles), terminator: "")
                return
            }
            alignment = aligned
        } else {
            result = try await transcriber.transcribe(contentsOf: audioURL, options: options)
        }
        guard json else {
            print(result.text)
            return
        }
        let report = Report(model: Report.Model(transcriber.model), text: result.text,
                            unprocessedText: polish ? result.unprocessedText : nil,
                            inferredLanguage: result.language == nil ? result.inferredLanguage : nil,
                            alignment: alignment, alignmentLoadSeconds: alignmentLoadSeconds,
                            alignmentSeconds: alignmentSeconds, chunks: result.chunks,
                            timings: Report.Timings(result.timings),
                            peakPhysicalFootprintBytes: ProcessMemory.physicalFootprint()?.peak)
        try printJSON(report)
    }
}

/// Live transcription of a file fed as a microphone would feed it: shows the passes, then compares the live result
/// with one transcription of the whole file.
struct Live: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Simulate live dictation from an audio file and compare with transcribing the whole file.",
        discussion: """
        By default the audio is fed in blocks of one second with one pass after each block, as fast as the \
        passes run (one tick per second of audio). With --realtime it is fed in blocks of 0.1 s at the speed \
        of speech and the passes tick on their own clock, as in an app.
        """)

    @Argument(help: "An audio file in any format AVFoundation reads.")
    var audio: String

    @OptionGroup var source: ModelSource

    @Option(help: "The spoken language's code (en, de, ja, ...), or auto to let the model detect it.")
    var language = "auto"

    @Option(help: "verbatim or clean.")
    var mode = "verbatim"

    @Option(help: "Names and terms to expect, as they should be spelled, separated by commas.")
    var vocabulary: String?

    @Option(help: "Seconds at which the unfinished segment is cut (more than 5 and at most 35).")
    var segmentLength = LiveTranscription.Settings().segmentLength

    @Flag(help: "Feed the audio at the speed of speech, with the passes on their own one-second clock.")
    var realtime = false

    @Flag(help: "Feed the file's samples at its own rate (as a 48 kHz microphone would), not resampled to 16 kHz.")
    var nativeRate = false

    @Flag(help: "Print every pass (on standard error with --json).")
    var verbose = false

    @Flag(help: "Print the result as JSON.")
    var json = false

    func validate() throws {
        guard segmentLength > LiveTranscription.Settings().cutSearch, segmentLength <= 35 else {
            throw ValidationError("--segment-length must be more than 5 and at most 35 seconds.")
        }
    }

    func run() async throws {
        try await reportingErrorsPlainly {
            try await simulate()
        }
    }

    private func simulate() async throws {
        let url = URL(fileURLWithPath: audio)
        let (samples, rate): ([Float], Double)
        do {
            (samples, rate) = nativeRate ? try AudioLoader.loadNative(contentsOf: url)
                : (try AudioLoader.load(contentsOf: url), Double(AudioFormat.sampleRate))
        } catch let error as AudioLoadingError {
            throw TranscriptionError(error, url: url)
        }
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(url) }
        let transcriber = try await Transcriber(
            modelDirectory: try await source.directory(),
            configuration: Transcriber.Configuration(loading: terms(vocabulary).isEmpty ? .progressive : .complete))
        let options = TranscriptionOptions(language: language == "auto" ? nil : Language(rawValue: language),
                                           mode: TranscriptMode(rawValue: mode), vocabulary: terms(vocabulary))
        let live = LiveTranscription(transcriber: transcriber, sampleRate: rate, options: options,
                                     settings: LiveTranscription.Settings(segmentLength: segmentLength))
        let verbose = verbose, json = json
        let printer = Task {
            var passes: [LiveReport.Pass] = []
            for try await update in live.updates {
                passes.append(LiveReport.Pass(audioSeconds: update.audioDuration, passAudioSeconds: update.passAudioDuration,
                                              passSeconds: update.passTime, confirmed: update.confirmedText,
                                              tentative: update.tentativeText, isFinal: update.isFinal))
                if verbose {
                    let line = String(format: "[%6.1f s] pass over %5.2f s took %5.3f s | %@ ‹%@›", update.audioDuration,
                                      update.passAudioDuration, update.passTime, update.confirmedText, update.tentativeText)
                    if json {
                        FileHandle.standardError.write(Data((line + "\n").utf8))
                    } else {
                        print(line)
                    }
                }
            }
            return passes
        }
        let started = ContinuousClock.now
        if realtime {
            await live.start()
            let block = Int(rate / 10)
            for start in stride(from: 0, to: samples.count, by: block) {
                live.append(Array(samples[start ..< min(start + block, samples.count)]))
                try await Task.sleep(until: started + .milliseconds((start + block) * 1000 / Int(rate)))
            }
        } else {
            let block = Int(rate)
            for start in stride(from: 0, to: samples.count, by: block) {
                live.append(Array(samples[start ..< min(start + block, samples.count)]))
                try await live.step()
            }
        }
        let stopped = ContinuousClock.now
        let final = try await live.finish()
        let finalPassSeconds = stopped.duration(to: .now).seconds
        let passes = try await printer.value
        let whole = try await transcriber.transcribe(samples: samples, sampleRate: rate, options: options)
        let report = LiveReport(audioSeconds: Double(samples.count) / rate, liveText: final.text, wholeText: whole.text,
                                identical: final.text == whole.text, passes: passes,
                                secondsFromStopToFinalText: finalPassSeconds, wholeSeconds: whole.timings.total)
        if json {
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
        } else {
            let timed = passes.filter { !$0.isFinal && $0.passAudioSeconds > 0 }
            print("live:  \(final.text)")
            print("whole: \(whole.text)")
            print(report.identical ? "identical" : "DIFFERENT")
            print(String(format: "%d passes, longest audio %.1f s, slowest %.3f s; final text %.3f s after the end", timed.count,
                         timed.map(\.passAudioSeconds).max() ?? 0, timed.map(\.passSeconds).max() ?? 0, finalPassSeconds))
        }
    }
}

/// The `live --json` output.
struct LiveReport: Encodable {
    struct Pass: Encodable {
        let audioSeconds: Double
        let passAudioSeconds: Double
        let passSeconds: Double
        let confirmed: String
        let tentative: String
        let isFinal: Bool
    }

    let audioSeconds: Double
    let liveText: String
    let wholeText: String
    let identical: Bool
    let passes: [Pass]
    let secondsFromStopToFinalText: Double
    let wholeSeconds: Double
}

/// Runs `body`; a `TranscriptionError` (a missing file, a file that is not audio, audio with no samples, a model
/// folder problem, ...) or a `ModelDownloadError` (no network, repository not found, not enough space, ...) is
/// printed as one plain line on standard error, and the tool exits with status 1.
func reportingErrorsPlainly(_ body: () async throws -> Void) async throws {
    do {
        try await body()
    } catch let error as TranscriptionError {
        FileHandle.standardError.write(Data("transcribekit-cli: \(error.localizedDescription)\n".utf8))
        throw ExitCode.failure
    } catch let error as ModelDownloadError {
        FileHandle.standardError.write(Data("transcribekit-cli: \(error.localizedDescription)\n".utf8))
        throw ExitCode.failure
    }
}

/// Where the model comes from: a variant folder (`--model-dir`), or a variant downloaded on first use from a
/// Hugging Face repository (`--model` with `--repo`) and kept in a models folder for later runs.
struct ModelSource: ParsableArguments {
    @Option(help: "A variant folder: config.json, tokenizer.json and the three models.")
    var modelDir: String?

    @Option(help: "A variant to download on first use (nano-8bit, nano-fp16, nano-fp32, 2b-8bit, 2b-8bit-ne, 2b-fp16, 2b-fp32); needs --repo.")
    var model: String?

    @Option(help: "The Hugging Face repository holding the variants, OWNER/NAME (on https://huggingface.co, or the mirror HF_ENDPOINT names).")
    var repo: String?

    @Option(help: "A branch, tag or full commit hash of the repository; a commit hash pins the files.")
    var revision = "main"

    @Option(help: "Where downloaded variants are kept (default: ~/Library/Application Support/TranscribeKit/Models).")
    var modelsDir: String?

    func validate() throws {
        switch (modelDir, model, repo) {
        case (_?, nil, nil): break
        case (nil, _?, _?): break
        case (nil, _?, nil): throw ValidationError("--model needs --repo OWNER/NAME.")
        case (nil, nil, _?): throw ValidationError("--repo needs --model, the variant to download.")
        case (nil, nil, nil): throw ValidationError("Give --model-dir, or --model with --repo.")
        default: throw ValidationError("Give either --model-dir or --model with --repo, not both.")
        }
    }

    /// The variant folder: `--model-dir`, or the downloaded variant, fetched now if it is not on disk (progress on
    /// standard error).
    func directory() async throws -> URL {
        if let modelDir { return URL(fileURLWithPath: modelDir) }
        guard let model, let repo else { throw ValidationError("Give --model-dir, or --model with --repo.") }
        let printer = DownloadPrinter()
        defer { printer.finish() }
        return try await Self.store(repository: repo, revision: revision, modelsDir: modelsDir)
            .directory(for: model) { printer.show($0) }
    }

    /// The store for `repository`. As for Hugging Face's own tools, `HF_ENDPOINT` names a mirror and `HF_TOKEN` holds
    /// an access token for a private or gated repository; the token is read only from the environment (an argument
    /// would show in the process list and the shell history) and is never printed.
    static func store(repository: String, revision: String, modelsDir: String?) -> HuggingFaceModelStore {
        let environment = ProcessInfo.processInfo.environment
        return HuggingFaceModelStore(
            repository: repository, revision: revision,
            directory: modelsDir.map { URL(fileURLWithPath: $0, isDirectory: true) } ?? HuggingFaceModelStore.defaultDirectory,
            endpoint: environment["HF_ENDPOINT"].flatMap(URL.init(string:)) ?? URL(string: "https://huggingface.co")!,
            token: environment["HF_TOKEN"].flatMap { $0.isEmpty ? nil : $0 })
    }
}

/// Downloads a variant without transcribing: ahead of time, or with --update to bring a copy to the latest files of
/// its revision.
struct Download: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Download a model variant (or update it) without transcribing.",
        discussion: """
        Prints the version folder on standard output, progress on standard error. Without --update a version \
        already on disk is used as it is, with no network request (with a commit as --revision, that commit's \
        version); with --update the server is asked for the revision's files, and what changed is installed as a \
        new version beside the old one. HF_TOKEN may hold an access token, HF_ENDPOINT a mirror.
        """)

    @Option(help: "The variant (nano-8bit, nano-fp16, nano-fp32, 2b-8bit, 2b-8bit-ne, 2b-fp16, 2b-fp32), or word-aligner for --aligner-dir.")
    var model: String

    @Option(help: "The Hugging Face repository holding the variants, OWNER/NAME.")
    var repo: String

    @Option(help: "A branch, tag or full commit hash of the repository; a commit hash pins the files.")
    var revision = "main"

    @Option(help: "Where downloaded variants are kept (default: ~/Library/Application Support/TranscribeKit/Models).")
    var modelsDir: String?

    @Flag(help: "Ask the server for the revision's files and download what changed.")
    var update = false

    func run() async throws {
        try await reportingErrorsPlainly {
            let store = ModelSource.store(repository: repo, revision: revision, modelsDir: modelsDir)
            let printer = DownloadPrinter()
            if update {
                let changed = try await store.update(model) { printer.show($0) }
                printer.finish()
                FileHandle.standardError.write(Data("\(model): \(changed ? "updated" : "up to date")\n".utf8))
            }
            let directory = try await store.directory(for: model) { printer.show($0) }
            printer.finish()
            print(directory.path)
        }
    }
}

/// Download progress on standard error: one line rewritten in place on a terminal, else a line per tenth.
final class DownloadPrinter: Sendable {
    private let isTerminal = isatty(FileHandle.standardError.fileDescriptor) != 0
    /// The last tenth printed (not on a terminal), and whether anything was printed.
    private let state = Mutex<(tenth: Int, printed: Bool)>((-1, false))

    func show(_ progress: ModelDownloadProgress) {
        let formatter = ByteCountFormatter()
        formatter.allowsNonnumericFormatting = false  // "0 bytes", not "Zero KB"
        let done = formatter.string(fromByteCount: progress.completedBytes)
        let verified = formatter.string(fromByteCount: progress.verifiedBytes)
        let total = formatter.string(fromByteCount: progress.totalBytes)
        let percent = Int(progress.fractionCompleted * 100)
        let line = "downloading \(progress.name): \(done) of \(total) on disk, \(verified) verified (\(percent) %)"
            + (progress.currentFile.map { ", \($0)" } ?? "")
        let shouldPrint = state.withLock { state in
            state.printed = true
            guard !isTerminal else { return true }
            guard percent / 10 > state.tenth else { return false }
            state.tenth = percent / 10
            return true
        }
        guard shouldPrint else { return }
        // On a terminal: back to the line's start, the text, then clear the rest of the line.
        FileHandle.standardError.write(Data((isTerminal ? "\r\(line)\u{1B}[K" : line + "\n").utf8))
    }

    /// Ends the progress line, if one was printed.
    func finish() {
        let printed = state.withLock { state in
            defer { state.printed = false }
            return state.printed
        }
        if isTerminal, printed { FileHandle.standardError.write(Data("\n".utf8)) }
    }
}

/// A compute-unit setting as typed on the command line.
struct Units: ExpressibleByArgument {
    let value: ComputeUnits

    init?(argument: String) {
        switch argument {
        case "cpu": value = .cpuOnly
        case "gpu": value = .cpuAndGPU
        case "ne": value = .cpuAndNeuralEngine
        case "all": value = .all
        default: return nil
        }
    }
}

/// The names and terms of a `--vocabulary` option.
func terms(_ vocabulary: String?) -> [String] {
    (vocabulary ?? "").split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }.filter { !$0.isEmpty }
}

/// The clean-up pass for `--polish`, with a note on standard error when the system has no language model to run it.
func polisher(_ vocabulary: String?) -> TranscriptPolisher {
    if case .unavailable(let reason) = TranscriptPolisher.availability {
        FileHandle.standardError.write(Data("transcribekit-cli: --polish does nothing here: \(reason).\n".utf8))
    }
    return TranscriptPolisher(options: .init(vocabulary: terms(vocabulary)))
}

/// The clean-up pass on its own: text in, cleaned text out.
struct Polish: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Clean up dictated text with the system's on-device language model.",
        discussion: """
            Takes out fillers, repeated words and what the speaker took back, and nothing else: a rewrite that \
            adds or changes a word, or leaves out more than that, is refused and the text is kept as it is. \
            Reads the text from the argument, or from standard input when none is given.
            """)

    @Argument(help: "The text. Read from standard input when left out.")
    var text: String?

    @Option(help: "The text's language code (en, de, ja, ...); recognized from the text when left out.")
    var language: String?

    @Option(help: "Names and terms the speaker uses, as they should be spelled, separated by commas.")
    var vocabulary: String?

    @Flag(help: "Print what happened to each piece of the text on standard error.")
    var verbose = false

    func run() async throws {
        if case .unavailable(let reason) = TranscriptPolisher.availability {
            FileHandle.standardError.write(Data("transcribekit-cli: the clean-up pass cannot run here: \(reason).\n".utf8))
            throw ExitCode.failure
        }
        let input = text ?? String(decoding: FileHandle.standardInput.readDataToEndOfFile(), as: UTF8.self)
        let outcome = await polisher(vocabulary).polish(input, language: language.map(Language.init(rawValue:)))
        if verbose {
            for piece in outcome.pieces {
                let what = switch piece.result {
                case .polished: "cleaned"
                case .unchanged: "unchanged"
                case .kept(let reason): "kept as it was: \(reason)"
                }
                let start = piece.original.trimmingCharacters(in: .whitespacesAndNewlines).prefix(48)
                FileHandle.standardError.write(Data("\(what) | \(start)\n".utf8))
            }
            FileHandle.standardError.write(Data(String(format: "%.2f s\n", outcome.duration).utf8))
        }
        print(outcome.text, terminator: outcome.text.hasSuffix("\n") ? "" : "\n")
    }
}

struct Report: Encodable {
    struct Model: Encodable {
        let variant: String
        let precision: String
        let encoderUnits: String
        let crossKVUnits: String
        let decoderUnits: String
        let compileSeconds: Double
        let loadSeconds: Double

        init(_ info: Transcriber.ModelInfo) {
            variant = info.variant
            precision = info.precision
            encoderUnits = info.configuration.encoderComputeUnits.description
            crossKVUnits = info.configuration.crossKVComputeUnits.description
            decoderUnits = info.configuration.decoderComputeUnits.description
            compileSeconds = info.compileTime
            loadSeconds = info.loadTime
        }
    }

    struct Timings: Encodable {
        let timings: TranscriptionTimings
        let tokensPerSecond: Double
        let realTimeFactor: Double

        init(_ timings: TranscriptionTimings) {
            self.timings = timings
            tokensPerSecond = timings.tokensPerSecond
            realTimeFactor = timings.realTimeFactor
        }

        func encode(to encoder: any Encoder) throws {
            try timings.encode(to: encoder)
            var container = encoder.container(keyedBy: Keys.self)
            try container.encode(tokensPerSecond, forKey: .tokensPerSecond)
            try container.encode(realTimeFactor, forKey: .realTimeFactor)
        }

        enum Keys: String, CodingKey { case tokensPerSecond, realTimeFactor }
    }

    let model: Model
    let text: String
    /// With `--polish`: the text as the speech model wrote it, before the clean-up pass.
    let unprocessedText: String?
    let inferredLanguage: Language?
    let alignment: WordAlignment?
    let alignmentLoadSeconds: Double?
    let alignmentSeconds: Double?
    let chunks: [ChunkTranscription]
    let timings: Timings
    let peakPhysicalFootprintBytes: UInt64?
}
