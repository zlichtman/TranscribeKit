/// A pass over a finished transcript, run after decoding: the hook for a clean-up step (for example punctuation or
/// formatting by another model). `TranscriptPolisher` is one; an app can write its own.
public protocol TranscriptPostProcessor: Sendable {
    /// Returns the processed transcript.
    func process(_ transcript: String) async throws -> String

    /// The same, told the transcript's language when the caller gave one to the transcriber (`nil` when the model
    /// detected it). The transcriber calls this one; by default it calls `process(_:)`.
    func process(_ transcript: String, language: Language?) async throws -> String
}

extension TranscriptPostProcessor {
    public func process(_ transcript: String, language: Language?) async throws -> String {
        try await process(transcript)
    }
}
