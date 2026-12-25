import Dispatch
import Foundation

/// Transcribes audio with one loaded Cohere Transcribe 2 model.
///
/// Load it once and reuse it: loading compiles the models on first use (seconds, more for the Neural Engine) and
/// takes a few hundred megabytes. One transcriber runs one transcription at a time; calls made concurrently wait
/// their turn. For parallel work, load several.
///
/// It is an actor because a transcription mutates state that must not be shared (the decoder's cache and the
/// reused input arrays), and an actor gives callers that guarantee under Swift 6 strict concurrency without locks.
/// Its executor is its own serial dispatch queue rather than Swift's cooperative thread pool, because a
/// transcription is long blocking work (Core ML predictions are synchronous), which would otherwise hold a thread
/// of the pool that other async code needs.
public actor Transcriber {
    /// How to load a model: where each of its three models runs, and where compiled models are cached.
    ///
    /// Each model's units may be `.recommended` (the default), which uses what the variant's `config.json`
    /// recommends for this platform and, where it names nothing, `platformDefault`'s units. Name units explicitly
    /// only to override the model's recommendation.
    public struct Configuration: Sendable, Hashable {
        /// Where the AudioEncoder runs.
        public var encoderComputeUnits: ComputeUnits
        /// Where CrossKV (the decoder's cross-attention keys and values, once per chunk) runs.
        public var crossKVComputeUnits: ComputeUnits
        /// Where the TextDecoder (one call per token) runs.
        public var decoderComputeUnits: ComputeUnits
        /// Where models in `.mlpackage` form are compiled to and found again; `nil` for
        /// `Caches/TranscribeKit/CompiledModels` in the user's (or app's) caches directory.
        public var compiledModelCacheDirectory: URL?
        /// What loading waits for (see `Loading`).
        public var loading: Loading
        /// Whether a batch (`transcribe(_:)` with several requests) decodes several chunks at once, for a model
        /// with lane functions (published from version 0.3 on): one decoder call then steps up to 16 chunks, in
        /// two to three times the time of a call for one chunk. On by default; off decodes one chunk at a time. The lane
        /// functions load in the background after everything else; a batch before that runs one chunk at a time.
        public var decodesInLanes = true

        /// What `init` waits for, for a model whose encoder has several input windows and whose decoder comes in
        /// several sizes (the models published from version 0.2 on). Such a model runs any audio with its full
        /// window and its largest decoder size alone; the shorter windows and smaller sizes make shorter audio
        /// faster. For the models of version 0.1 the two are the same.
        public enum Loading: Sendable, Hashable {
            /// `init` returns as soon as the model can transcribe, and the rest is loaded in the background, each
            /// piece used from when it is ready. The default: an app is ready about as fast as with a version 0.1
            /// model (measured on an M5 Pro with the 8-bit Nano: 0.6 s, and 8 s the first time the app loads the
            /// model, against 2.5 s and 50 s for `.complete`; a version 0.1 model takes 0.5 s and 4.5 s).
            ///
            /// Until the background loading has ended (`Transcriber.isFullyLoaded`,
            /// `Transcriber.waitUntilFullyLoaded()`) audio may run in a longer window than it will later. That
            /// is slower, and it is the same computation on other hardware paths, so a token whose two best
            /// candidates are nearly tied can come out differently than later (about 3 texts in 1,000 differ
            /// between such paths).
            case progressive
            /// `init` returns when everything this platform uses is loaded: every transcription runs at full
            /// speed and on the same paths. For measurements and for tests that compare outputs.
            case complete
        }

        public init(encoderComputeUnits: ComputeUnits = .recommended, crossKVComputeUnits: ComputeUnits = .recommended,
                    decoderComputeUnits: ComputeUnits = .recommended, compiledModelCacheDirectory: URL? = nil,
                    loading: Loading = .progressive) {
            self.encoderComputeUnits = encoderComputeUnits
            self.crossKVComputeUnits = crossKVComputeUnits
            self.decoderComputeUnits = decoderComputeUnits
            self.compiledModelCacheDirectory = compiledModelCacheDirectory
            self.loading = loading
        }

        /// As the model recommends: all three models on `.recommended` (see the type's documentation).
        public static var `default`: Configuration { Configuration() }

        /// Everything on the Neural Engine: the least memory in the app. Measured on an M5 Pro with the 8-bit Nano
        /// of version 0.2: 70 MB against 410 MB as the model recommends for a Mac (which runs audio longer than
        /// 10 s on the GPU), at the same speed for audio up to 10 s and 3 to 12% slower on sets of longer clips.
        /// A batch gains less than with the GPU in use (`Transcriber.transcribe(contentsOf:options:completed:)`),
        /// and the first load of the model in an app takes longer (the Neural Engine prepares each function for
        /// 10 to 20 s, once). On iOS this is what the models recommend anyway. Float16 models only: the Neural
        /// Engine does not run float32.
        public static var lowMemory: Configuration {
            Configuration(encoderComputeUnits: .cpuAndNeuralEngine, crossKVComputeUnits: .cpuAndNeuralEngine,
                          decoderComputeUnits: .cpuAndNeuralEngine)
        }

        /// The library's own choice for this platform, used for each model whose variant recommends nothing. On
        /// macOS the encoder and CrossKV run on the CPU and GPU and the decoder on the CPU (measured on an M5 Pro:
        /// the GPU runs the encoder about twice as fast as the Neural Engine, and a decoder step is fastest on the
        /// CPU). On iOS the encoder and CrossKV run on the CPU and Neural Engine and the decoder on the CPU. The GPU
        /// is never chosen by default on iOS, also not when a variant recommends it: Core ML's GPU path needs more
        /// address space than an iPhone app has (docs/benchmarks.md).
        public static var platformDefault: Configuration {
            #if os(macOS)
            Configuration(encoderComputeUnits: .cpuAndGPU, crossKVComputeUnits: .cpuAndGPU, decoderComputeUnits: .cpuOnly)
            #else
            Configuration(encoderComputeUnits: .cpuAndNeuralEngine, crossKVComputeUnits: .cpuAndNeuralEngine,
                          decoderComputeUnits: .cpuOnly)
            #endif
        }

        var modelComputeUnits: ModelComputeUnits {
            ModelComputeUnits(encoder: encoderComputeUnits, crossKV: crossKVComputeUnits, decoder: decoderComputeUnits)
        }

        func with(_ units: ModelComputeUnits) -> Configuration {
            Configuration(encoderComputeUnits: units.encoder, crossKVComputeUnits: units.crossKV,
                          decoderComputeUnits: units.decoder, compiledModelCacheDirectory: compiledModelCacheDirectory,
                          loading: loading)
        }
    }

    /// What was loaded, and how long it took.
    public struct ModelInfo: Sendable, Hashable {
        /// The variant's name from its config, for example `"nano-fp16"`.
        public let variant: String
        /// `"fp32"` or `"fp16"`.
        public let precision: String
        /// The Hugging Face repository and revision the variant was converted from.
        public let sourceRepository: String
        public let sourceRevision: String
        /// The folder it was loaded from.
        public let directory: URL
        /// The configuration it was loaded with, each `.recommended` replaced by the units actually used.
        public let configuration: Configuration
        /// Whether `runtime` in the variant's `config.json` names compute units for this platform (which
        /// `.recommended` then follows).
        public let hasRecommendedComputeUnits: Bool
        /// Seconds spent compiling packages (0 when compiled copies were cached).
        public let compileTime: TimeInterval
        /// Seconds spent loading the compiled models and running each once, so that the first transcription runs
        /// at full speed (the first prediction of a loaded model is slow, on the GPU by seconds). After a
        /// `.progressive` load: of what `init` waited for.
        public let loadTime: TimeInterval
    }

    private let queue: DispatchSerialQueue
    private let engine: TranscriptionEngine
    var tokenizer: Tokenizer { engine.tokenizer }

    /// The model this transcriber runs.
    public nonisolated let model: ModelInfo
    /// The languages the model accepts in `TranscriptionOptions.language`, sorted by code.
    public nonisolated let supportedLanguages: [Language]

    public nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    /// Loads a variant folder (docs/model-contract.md section 2): `config.json`, `tokenizer.json` and the three
    /// models as `.mlmodelc`, or as `.mlpackage` to be compiled on first use and cached.
    ///
    /// `progress`, if given, is called as each loading step starts (compiling, loading, warming up), on whatever
    /// thread the load runs on; it must return quickly.
    public init(modelDirectory: URL, configuration: Configuration = .default,
                progress: (@Sendable (ModelLoadingProgress) -> Void)? = nil) async throws {
        let folder = try ModelFolder(directory: modelDirectory)
        let engine = try await TranscriptionEngine.load(
            folder, computeUnits: configuration.modelComputeUnits,
            compiledModelCache: configuration.compiledModelCacheDirectory ?? CompiledModelCache.defaultDirectory,
            loading: configuration.loading == .complete ? .complete : .progressive, progress: progress)
        self.queue = DispatchSerialQueue(label: "TranscribeKit.Transcriber", qos: .userInitiated)
        engine.usesLanes = configuration.decodesInLanes
        self.engine = engine
        let config = folder.configuration
        model = ModelInfo(variant: config.variant, precision: config.precision, sourceRepository: config.sourceRepo,
                          sourceRevision: config.sourceRevision, directory: modelDirectory,
                          configuration: configuration.with(engine.computeUnits),
                          hasRecommendedComputeUnits: !config.recommendedComputeUnits(
                              platform: VariantConfiguration.currentPlatform).isEmpty,
                          compileTime: engine.loadTimings.compile.values.reduce(0, +),
                          loadTime: engine.loadTimings.load.values.reduce(0, +) + engine.loadTimings.warmUp)
        supportedLanguages = folder.supportedLanguages
    }

    /// Loads the model a store names (see `ModelStore`). A store that downloads (`HuggingFaceModelStore`) fetches
    /// the model first if it is not on disk; `progress` then reports `.downloading` steps with the bytes done
    /// before the loading steps.
    public init(model name: String, store: some ModelStore, configuration: Configuration = .default,
                progress: (@Sendable (ModelLoadingProgress) -> Void)? = nil) async throws {
        let downloadProgress: (@Sendable (ModelDownloadProgress) -> Void)? = progress.map { progress in
            { @Sendable in progress(ModelLoadingProgress(step: .downloading, model: nil, fractionCompleted: 0, download: $0)) }
        }
        let directory = try await store.directory(for: name, progress: downloadProgress)
        try await self.init(modelDirectory: directory, configuration: configuration, progress: progress)
    }

    /// Whether everything this platform uses of the model is loaded: always after a `.complete` load; after a
    /// `.progressive` one (`Configuration.Loading`), once its background loading has ended without an error.
    ///
    /// On iOS a piece is left out when the app's memory might not hold it (the system ends an app that takes too
    /// much, and there an app's memory includes the models on the Neural Engine). The model then runs without it,
    /// and this is still true.
    public var isFullyLoaded: Bool { engine.isFullyLoaded }

    /// Returns when the background loading of a `.progressive` load has ended (at once after a `.complete` one).
    /// Transcriptions made meanwhile are not held up by this call.
    ///
    /// - Throws: the error that stopped the background loading. The transcriber keeps working with what it has
    ///   loaded; only the speed-up of the missing pieces is lost.
    public func waitUntilFullyLoaded() async throws {
        try await engine.remainingLoad?.value
    }

    /// Transcribes an audio file in any format AVFoundation reads. Channels are averaged; audio at another rate is
    /// resampled to 16 kHz.
    ///
    /// - Throws: `TranscriptionError.audioFileNotFound` when no file exists at `url`, `.audioUnreadable` when it is
    ///   not audio this system reads, `.emptyAudio` when it holds no samples, and the errors of
    ///   `transcribe(samples:sampleRate:options:)`.
    public func transcribe(contentsOf url: URL, options: TranscriptionOptions = TranscriptionOptions())
        async throws -> Transcription
    {
        let start = ContinuousClock.now
        let samples: [Float]
        do {
            samples = try AudioLoader.load(contentsOf: url)
        } catch let error as AudioLoadingError {
            throw TranscriptionError(error, url: url)
        }
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(url) }
        return try await transcribe(samples16kHz: samples, options: options, loadingTime: start.duration(to: .now).seconds)
    }

    /// Transcribes mono samples at `sampleRate` hertz (resampled to 16 kHz if needed).
    public func transcribe(samples: [Float], sampleRate: Double = 16_000,
                           options: TranscriptionOptions = TranscriptionOptions()) async throws -> Transcription {
        let start = ContinuousClock.now
        let resampled: [Float]
        do {
            resampled = try AudioLoader.load(samples: samples, sampleRate: sampleRate)
        } catch let error as AudioLoadingError {
            throw TranscriptionError(error, url: nil)
        }
        return try await transcribe(samples16kHz: resampled, options: options,
                                    loadingTime: start.duration(to: .now).seconds)
    }

    /// Transcribes several audio files, one after another, faster than one call per file would: while a file is
    /// being decoded, the next one is read, resampled and run through the audio encoder. With the encoder on the
    /// GPU and the decoder on the Neural Engine (see `Configuration`) the two stages run side by side.
    ///
    /// Each file gets its own result: its transcription, or the error that stopped it (a missing or unreadable
    /// file, empty audio, a failed prediction). One file's error does not affect the others. In a transcription's
    /// `timings`, `total` is the time from the end of the file before it to its own end, so the totals add up to
    /// the call's time; `audioLoading`, `features` and `encoder` are what those steps took on their own thread.
    ///
    /// - Parameters:
    ///   - urls: the files, in any format AVFoundation reads.
    ///   - options: language, mode and guards for every file. Its `progress` is called for each file's chunks.
    ///   - completed: called with each file's index and result as soon as it is ready, in order.
    /// - Returns: one result per file, in the order of `urls`.
    /// - Throws: `CancellationError` when the task is cancelled; nothing else.
    public func transcribe(contentsOf urls: [URL], options: TranscriptionOptions = TranscriptionOptions(),
                           completed: (@Sendable (Int, Result<Transcription, any Error>) -> Void)? = nil)
        async throws -> [Result<Transcription, any Error>]
    {
        try await transcribe(urls.map { AudioRequest(url: $0, options: options) }, completed: completed)
    }

    /// A file to transcribe and the options for it, for `transcribe(_:completed:)`.
    public struct AudioRequest: Sendable {
        public var url: URL
        public var options: TranscriptionOptions

        public init(url: URL, options: TranscriptionOptions = TranscriptionOptions()) {
            self.url = url
            self.options = options
        }
    }

    /// As `transcribe(contentsOf:options:completed:)`, with options of its own for each file (a language per
    /// file, for example).
    public func transcribe(_ requests: [AudioRequest],
                           completed: (@Sendable (Int, Result<Transcription, any Error>) -> Void)? = nil)
        async throws -> [Result<Transcription, any Error>]
    {
        let items = requests.map { request in
            TranscriptionEngine.BatchItem(options: request.options) {
                let samples: [Float]
                do {
                    samples = try AudioLoader.load(contentsOf: request.url)
                } catch let error as AudioLoadingError {
                    throw TranscriptionError(error, url: request.url)
                }
                guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(request.url) }
                return samples
            }
        }
        // A post-processor is asynchronous, so it runs here, after the pipeline; `completed` then gets its result.
        let needsPostProcessing = requests.contains { $0.options.postProcessor != nil }
        var callback: ((Int, Result<Transcription, any Error>) -> Void)?
        if !needsPostProcessing, let completed { callback = { completed($0, $1) } }
        var results = try engine.transcribe(batch: items, completed: callback)
        guard needsPostProcessing else { return results }
        for index in results.indices {
            if case .success(var transcription) = results[index], let postProcessor = requests[index].options.postProcessor {
                let start = ContinuousClock.now
                do {
                    transcription.text = try await postProcessor.process(transcription.unprocessedText,
                                                                         language: requests[index].options.language)
                    transcription.timings.postProcessing = start.duration(to: .now).seconds
                    transcription.timings.total += transcription.timings.postProcessing
                    results[index] = .success(transcription)
                } catch {
                    results[index] = .failure(error)
                }
            }
            completed?(index, results[index])
        }
        return results
    }

    private func transcribe(samples16kHz samples: [Float], options: TranscriptionOptions, loadingTime: TimeInterval)
        async throws -> Transcription
    {
        var transcription = try engine.transcribe(samples, options: options)
        transcription.timings.audioLoading = loadingTime
        if let postProcessor = options.postProcessor {
            let start = ContinuousClock.now
            transcription.text = try await postProcessor.process(transcription.unprocessedText, language: options.language)
            transcription.timings.postProcessing = start.duration(to: .now).seconds
        }
        transcription.timings.total += loadingTime + transcription.timings.postProcessing
        return transcription
    }
}
