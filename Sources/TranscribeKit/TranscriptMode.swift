/// The style of transcript the model is asked for, named by its prompt token (`<|verbatim|>`, `<|clean|>`).
///
/// A struct rather than an enum, for the same reason as `Language`: a later model may add styles.
public struct TranscriptMode: RawRepresentable, Hashable, Codable, Sendable, CustomStringConvertible {
    /// The mode's name in its prompt token, for example `"verbatim"`.
    public let rawValue: String

    /// Any mode name; whether the model's vocabulary has its token is checked when transcribing.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    /// Everything spoken, disfluencies (fillers, repetitions) included.
    public static let verbatim = TranscriptMode(rawValue: "verbatim")
    /// Disfluencies removed.
    public static let clean = TranscriptMode(rawValue: "clean")

    public var description: String { rawValue }

    /// The mode's prompt token in the vocabulary, `<|verbatim|>` or `<|clean|>`.
    package var promptToken: String { "<|\(rawValue)|>" }
}
