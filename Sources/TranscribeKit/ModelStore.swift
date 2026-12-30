import Foundation

/// Maps a model name (a variant, such as `"nano-fp16"`) to a local variant folder that `Transcriber` can load.
///
/// This is the seam for getting models onto a device. `LocalModelStore` only looks in a folder;
/// `HuggingFaceModelStore` downloads a missing model on first use.
public protocol ModelStore: Sendable {
    /// The local folder of the model `name`, ready to load. A store may fetch it first.
    func directory(for name: String) async throws -> URL

    /// As `directory(for:)`, reporting the progress of a download if the store makes one. `progress` is called on
    /// whatever thread the download runs on and must return quickly. A store that never downloads uses the default
    /// implementation, which calls `directory(for:)` and never `progress`.
    func directory(for name: String, progress: (@Sendable (ModelDownloadProgress) -> Void)?) async throws -> URL
}

extension ModelStore {
    public func directory(for name: String, progress: (@Sendable (ModelDownloadProgress) -> Void)?) async throws -> URL {
        try await directory(for: name)
    }
}

/// How far a model's download has come, for a progress bar: bytes of the whole variant, and the file being worked on.
///
/// Every byte passes twice: it is written to the disk (downloaded, or copied from another version of the model), then
/// read back to verify its SHA-256. `completedBytes` counts the first pass and `verifiedBytes` the second, so a bar
/// driven by `fractionCompleted` keeps moving while large files are verified, and a download that reuses files only
/// moves through the second pass.
public struct ModelDownloadProgress: Sendable, Hashable {
    /// The model (variant) being downloaded, for example `"nano-fp16"`.
    public let name: String
    /// Bytes of the variant on disk: files complete or reused, plus those received of the current file. It can go
    /// back once, to the start of a file, when a server ignores a request to resume that file.
    public let completedBytes: Int64
    /// Bytes of the variant whose SHA-256 has been checked from the disk.
    public let verifiedBytes: Int64
    /// Bytes of the whole variant (the manifest's total).
    public let totalBytes: Int64
    /// The file being downloaded or verified, relative to the variant folder (for example
    /// `"AudioEncoder.mlmodelc/weights/weight.bin"`); `nil` before the first file and after the last.
    public let currentFile: String?

    /// `(completedBytes + verifiedBytes) / (2 × totalBytes)`, from 0 to 1.
    public var fractionCompleted: Double {
        totalBytes > 0 ? min(1, Double(completedBytes + verifiedBytes) / (2 * Double(totalBytes))) : 1
    }

    package init(name: String, completedBytes: Int64, verifiedBytes: Int64, totalBytes: Int64, currentFile: String?) {
        self.name = name
        self.completedBytes = completedBytes
        self.verifiedBytes = verifiedBytes
        self.totalBytes = totalBytes
        self.currentFile = currentFile
    }
}

/// Models already on disk, one variant folder per name under a root folder (`<root>/<name>`).
public struct LocalModelStore: ModelStore {
    /// The folder holding one subfolder per variant.
    public let root: URL

    public init(root: URL) {
        self.root = root
    }

    /// `<root>/<name>`.
    /// - Throws: `TranscriptionError.modelNotFound` when that folder does not exist.
    public func directory(for name: String) async throws -> URL {
        let directory = root.appendingPathComponent(name, isDirectory: true)
        var isDirectory: ObjCBool = false
        guard !name.isEmpty, !name.contains("/"),
              FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory), isDirectory.boolValue
        else { throw TranscriptionError.modelNotFound(directory) }
        return directory
    }
}

/// Transcribes an audio file with the model in `modelDirectory`, in one call.
///
/// This loads the model for each call, which costs more than the transcription of a short clip: to transcribe
/// several files, create one `Transcriber` and reuse it.
public func transcribe(_ audioURL: URL, modelDirectory: URL, options: TranscriptionOptions = TranscriptionOptions())
    async throws -> String
{
    let transcriber = try await Transcriber(modelDirectory: modelDirectory)
    return try await transcriber.transcribe(contentsOf: audioURL, options: options).text
}

/// Transcribes an audio file with the model `name` from `store`, in one call; the store may download the model
/// first (see `HuggingFaceModelStore`).
///
/// As `transcribe(_:modelDirectory:options:)`, this loads the model for each call: to transcribe several files,
/// create one `Transcriber(model:store:)` and reuse it.
public func transcribe(_ audioURL: URL, model name: String, store: some ModelStore,
                       options: TranscriptionOptions = TranscriptionOptions()) async throws -> String {
    let transcriber = try await Transcriber(model: name, store: store)
    return try await transcriber.transcribe(contentsOf: audioURL, options: options).text
}
