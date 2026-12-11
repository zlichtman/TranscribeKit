/// A pass over a finished transcript, run after decoding: the hook for a later clean-up step (for example
/// punctuation or formatting by another model). Nothing in this package implements it yet.
public protocol TranscriptPostProcessor: Sendable {
    /// Returns the processed transcript.
    func process(_ transcript: String) async throws -> String
}
