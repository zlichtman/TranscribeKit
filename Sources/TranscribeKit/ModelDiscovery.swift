import Foundation

/// A variant folder described without loading its models: what a model picker needs.
///
/// Reading one checks what `Transcriber` checks before loading (the files exist, `config.json` describes models
/// this runtime can run, the tokenizer agrees with the config) and reads `config.json` and `tokenizer.json`; it
/// loads no Core ML model, so it takes milliseconds.
public struct ModelDescription: Sendable, Hashable, Identifiable {
    /// The model's name: for a version folder of `HuggingFaceModelStore`, the variant named in its download receipt
    /// (the folder itself is named by version); otherwise the folder's name, which is the name
    /// `LocalModelStore.directory(for:)` takes (for example `"nano-fp16"`).
    public let name: String
    /// The variant folder.
    public let directory: URL
    /// The variant's name from its config (usually equal to `name`).
    public let variant: String
    /// `"fp32"` or `"fp16"`.
    public let precision: String
    /// The Hugging Face repository the variant was converted from.
    public let sourceRepository: String
    /// The languages the model accepts in `TranscriptionOptions.language`, sorted by code.
    public let supportedLanguages: [Language]
    /// Whether all three models are compiled (`.mlmodelc`). If not, the first load compiles the packages, which
    /// takes seconds for Nano and longer for 2B; the compiled copies are cached for later loads.
    public let isCompiled: Bool
    /// The compute units `Transcriber.Configuration.default` resolves to for this variant on this platform: what its
    /// `config.json` recommends (`runtime`), and the platform default for any model it names nothing for.
    public let recommendedConfiguration: Transcriber.Configuration
    /// Whether the variant's `config.json` names compute units for this platform.
    public let hasRecommendedComputeUnits: Bool

    public var id: URL { directory }

    /// Describes the variant folder at `directory`.
    /// - Throws: `TranscriptionError.modelNotFound` (the folder or a required file is missing) or
    ///   `TranscriptionError.invalidModel` (this runtime cannot use it), as `Transcriber` would.
    public init(directory: URL) throws(TranscriptionError) {
        let folder = try ModelFolder(directory: directory)
        let configuration = folder.configuration
        name = (try? DownloadReceipt(contentsOf: directory.appendingPathComponent(DownloadReceipt.fileName)))?.variant
            ?? directory.lastPathComponent
        self.directory = directory
        variant = configuration.variant
        precision = configuration.precision
        sourceRepository = configuration.sourceRepo
        supportedLanguages = folder.supportedLanguages
        isCompiled = folder.modelURLs.values.allSatisfy { $0.pathExtension == "mlmodelc" }
        recommendedConfiguration = Transcriber.Configuration.default.with(
            Transcriber.Configuration.default.modelComputeUnits.resolved(for: configuration))
        hasRecommendedComputeUnits = !configuration.recommendedComputeUnits(
            platform: VariantConfiguration.currentPlatform).isEmpty
    }
}

extension LocalModelStore {
    /// The variant folders directly under `root` that this runtime can load, sorted by name. Other subfolders and
    /// files (unfinished builds, unrelated folders) are left out; `ModelDescription(directory:)` on one of them
    /// says what is wrong with it.
    /// - Throws: `TranscriptionError.modelNotFound(root)` when `root` is not a readable folder.
    public func availableModels() throws(TranscriptionError) -> [ModelDescription] {
        let contents: [URL]
        do {
            contents = try FileManager.default.contentsOfDirectory(
                at: root, includingPropertiesForKeys: [.isDirectoryKey], options: [.skipsHiddenFiles])
        } catch {
            throw .modelNotFound(root)
        }
        return contents
            .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
            .compactMap { try? ModelDescription(directory: $0) }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
}

/// How far loading a model has come (see `Transcriber.init(modelDirectory:configuration:progress:)`), including
/// its download when `Transcriber.init(model:store:configuration:progress:)` loads from a store that downloads.
public struct ModelLoadingProgress: Sendable, Hashable {
    /// A kind of loading step.
    ///
    /// A struct rather than an enum, as `Language` is, so that a later release can add steps without breaking
    /// callers' exhaustive `switch` statements.
    public struct Step: RawRepresentable, Hashable, Sendable, CustomStringConvertible {
        public let rawValue: String

        public init(rawValue: String) {
            self.rawValue = rawValue
        }

        /// Downloading the variant before it is loaded (only from a store that downloads, and only when it is not
        /// on disk yet). `download` carries the bytes done and the current file; reported many times.
        public static let downloading = Step(rawValue: "downloading")
        /// Compiling a `.mlpackage` into Core ML's compiled form. Only the first load of a package does this (the
        /// result is cached); it is the slow step, seconds for Nano and up to minutes for 2B.
        public static let compiling = Step(rawValue: "compiling")
        /// Loading a compiled model for its compute units.
        public static let loading = Step(rawValue: "loading")
        /// Running each model once, so that the first transcription runs at full speed.
        public static let warmingUp = Step(rawValue: "warmingUp")

        public var description: String { rawValue }
    }

    /// The step that is starting.
    public let step: Step
    /// The model the step works on (`"AudioEncoder"`, `"CrossKV"` or `"TextDecoder"`); `nil` for warming up,
    /// which runs all three.
    public let model: String?
    /// The share of the load's steps finished before this one, from 0 to 1. Steps differ greatly in length (a
    /// compile can take far longer than a load), so this counts steps, not time. It is 0 while downloading, which
    /// comes before every load step: show `download.fractionCompleted` then.
    public let fractionCompleted: Double
    /// The download's progress, for `.downloading`; `nil` for every other step.
    public let download: ModelDownloadProgress?

    package init(step: Step, model: String?, fractionCompleted: Double, download: ModelDownloadProgress? = nil) {
        self.step = step
        self.model = model
        self.fractionCompleted = fractionCompleted
        self.download = download
    }
}
