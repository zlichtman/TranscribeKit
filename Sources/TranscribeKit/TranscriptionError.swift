import Foundation

/// Why a model could not be loaded or a transcription could not be made. Each case says what to fix.
///
/// Cancellation is not a case: a cancelled task gets the standard `CancellationError`, as everywhere in Swift
/// concurrency. Errors thrown by a `TranscriptPostProcessor` reach the caller unchanged.
public enum TranscriptionError: Error, Equatable, Sendable {
    /// A model folder or one of its required files does not exist (the associated URL is what is missing).
    case modelNotFound(URL)
    /// The model folder exists but cannot be used by this runtime: an unreadable or inconsistent `config.json` or
    /// `tokenizer.json`, a format version or decoder kind this runtime does not implement, or models whose inputs
    /// and outputs do not match the contract. Replace the folder.
    case invalidModel(URL, reason: String)
    /// Core ML could not compile or load one of the models (named `AudioEncoder`, `CrossKV` or `TextDecoder`) with
    /// the requested compute units. Another compute-unit setting may work.
    case modelLoadingFailed(model: String, reason: String)
    /// A prediction failed, or produced non-finite numbers, in the named model. Another compute-unit setting may
    /// work.
    case predictionFailed(model: String, reason: String)
    /// Nothing exists at the audio file's URL.
    case audioFileNotFound(URL)
    /// The audio file exists but could not be opened or decoded as audio: it is a folder, it may not be read, it is
    /// not in a format this system reads, or it is damaged. The reason says which, in plain words where known.
    case audioUnreadable(URL, reason: String)
    /// The audio holds no samples: an audio file with no frames (its URL), or an empty array (`nil`).
    case emptyAudio(URL?)
    /// The audio cannot be transcribed: a sample rate that is not a positive number, non-finite samples, or a
    /// conversion that failed.
    case invalidAudio(reason: String)
    /// The audio is shorter than the shortest the model takes (`minimum` samples at 16 kHz: 20 ms).
    case audioTooShort(sampleCount: Int, minimum: Int)
    /// The model has no prompt token for this language (see `Transcriber.supportedLanguages`).
    case unsupportedLanguage(Language)
    /// The model has no prompt token for this transcript mode.
    case unsupportedTranscriptMode(TranscriptMode)
    /// An option is out of range (the associated text says which and why).
    case invalidOptions(reason: String)
}

extension TranscriptionError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .modelNotFound(let url): "Model not found: \(url.path)"
        case .invalidModel(let url, let reason): "Invalid model folder \(url.path): \(reason)"
        case .modelLoadingFailed(let model, let reason): "Could not load \(model): \(reason)"
        case .predictionFailed(let model, let reason): "\(model) failed: \(reason)"
        case .audioFileNotFound(let url): "No such file: \(url.path)"
        case .audioUnreadable(let url, let reason): "Not readable as audio: \(url.path) (\(reason))"
        case .emptyAudio(let url): url.map { "The audio file holds no samples: \($0.path)" } ?? "The audio holds no samples"
        case .invalidAudio(let reason): "Invalid audio: \(reason)"
        case .audioTooShort(let count, let minimum):
            "Audio too short: \(count) samples at 16 kHz, at least \(minimum) needed"
        case .unsupportedLanguage(let language): "The model does not support the language \"\(language)\""
        case .unsupportedTranscriptMode(let mode): "The model does not support the transcript mode \"\(mode)\""
        case .invalidOptions(let reason): "Invalid options: \(reason)"
        }
    }
}

extension TranscriptionError {
    /// The public error for a failure of the audio loader; `url` is the file read, `nil` for samples passed in.
    package init(_ error: AudioLoadingError, url: URL?) {
        switch error {
        case .fileNotFound(let url): self = .audioFileNotFound(url)
        case .cannotOpen(let url, let reason): self = .audioUnreadable(url, reason: reason)
        case .readFailed(let reason):
            self = url.map { .audioUnreadable($0, reason: reason) } ?? .invalidAudio(reason: reason)
        case .unsupportedFormat(let format):
            self = url.map { .audioUnreadable($0, reason: "unsupported format \(format)") }
                ?? .invalidAudio(reason: "unsupported format \(format)")
        case .conversionFailed(let reason): self = .invalidAudio(reason: "conversion failed: \(reason)")
        case .invalidSampleRate(let rate): self = .invalidAudio(reason: "sample rate \(rate) Hz")
        case .tooLong(let frames): self = .invalidAudio(reason: "\(frames) frames do not fit one buffer")
        }
    }
}
