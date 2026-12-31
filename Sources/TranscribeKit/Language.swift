/// A language to transcribe, named by the code the model's prompt uses (ISO 639-1, as in `<|en|>`).
///
/// A struct rather than an enum so that a later model can add languages without breaking callers' exhaustive
/// `switch` statements. Which languages a loaded model accepts is data, read from its variant folder:
/// `Transcriber.supportedLanguages`. Transcribing in a language the model lacks throws
/// `TranscriptionError.unsupportedLanguage`.
public struct Language: RawRepresentable, Hashable, Codable, Sendable, CustomStringConvertible {
    /// The language code, for example `"en"`.
    public let rawValue: String

    /// Any language code; whether a model supports it is checked when transcribing.
    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    public static let arabic = Language(rawValue: "ar")
    public static let german = Language(rawValue: "de")
    public static let greek = Language(rawValue: "el")
    public static let english = Language(rawValue: "en")
    public static let spanish = Language(rawValue: "es")
    public static let french = Language(rawValue: "fr")
    public static let italian = Language(rawValue: "it")
    public static let japanese = Language(rawValue: "ja")
    public static let korean = Language(rawValue: "ko")
    public static let dutch = Language(rawValue: "nl")
    public static let polish = Language(rawValue: "pl")
    public static let portuguese = Language(rawValue: "pt")
    public static let vietnamese = Language(rawValue: "vi")
    public static let chinese = Language(rawValue: "zh")

    public var description: String { rawValue }

    /// The 14 languages of Cohere Transcribe 2 (Nano and 2B), in the order of docs/model-contract.md section 3.
    package static let transcribe2: [Language] = [
        .arabic, .german, .greek, .english, .spanish, .french, .italian, .japanese, .korean, .dutch, .polish,
        .portuguese, .vietnamese, .chinese,
    ]

    /// The language's prompt token in the vocabulary, for example `<|en|>`.
    package var promptToken: String { "<|\(rawValue)|>" }

    /// Whether the transcripts of consecutive chunks of long audio are joined with a space, as the reference
    /// processor decides from the prompt's language: Japanese and Chinese are joined with nothing.
    package var separatesWordsWithSpaces: Bool {
        self != .japanese && self != .chinese
    }
}
