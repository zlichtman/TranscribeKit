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

        public init(encoderComputeUnits: ComputeUnits = .recommended, crossKVComputeUnits: ComputeUnits = .recommended,
                    decoderComputeUnits: ComputeUnits = .recommended, compiledModelCacheDirectory: URL? = nil) {
            self.encoderComputeUnits = encoderComputeUnits
            self.crossKVComputeUnits = crossKVComputeUnits
            self.decoderComputeUnits = decoderComputeUnits
            self.compiledModelCacheDirectory = compiledModelCacheDirectory
        }

        /// As the model recommends: all three models on `.recommended` (see the type's documentation).
        public static var `default`: Configuration { Configuration() }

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
                          decoderComputeUnits: units.decoder, compiledModelCacheDirectory: compiledModelCacheDirectory)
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
        /// at full speed (the first prediction of a loaded model is slow, on the GPU by seconds).
        public let loadTime: TimeInterval
    }

    private let queue: DispatchSerialQueue
    private let engine: TranscriptionEngine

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
            progress: progress)
        self.queue = DispatchSerialQueue(label: "TranscribeKit.Transcriber", qos: .userInitiated)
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
