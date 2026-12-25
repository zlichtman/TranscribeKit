import Foundation

/// The model's vocabulary, read from the variant's `tokenizer.json`: builds decoder prompts and turns generated
/// ids into text exactly as `CohereAsrV2Processor.decode(ids, skip_special_tokens=True)` does.
///
/// Only the vocabulary and the added tokens are read; the BPE merges are not needed to decode. Decoding follows
/// the decoder chain declared in tokenizer.json (the `tokenizers` library's semantics):
/// 1. special tokens (the added tokens marked special, ids 0 to 254) and ids outside the vocabulary are dropped
///    (the reference drops ids past the vocabulary too, but raises `OverflowError` on negative ones);
/// 2. `Replace`: each `▁` becomes a space;
/// 3. `ByteFallback`: a run of consecutive byte tokens `<0xNN>` becomes its bytes decoded as UTF-8, or, if the
///    run is not valid UTF-8, one U+FFFD per byte token in the run;
/// 4. `Fuse` concatenates, and `Strip` removes one leading space;
/// then the processor strips surrounding whitespace as Python's `str.strip()` does.
package struct Tokenizer: Sendable {
    /// What each id decodes to, indexed by id.
    private let pieces: [Piece]
    private let tokenIDs: [String: Int]

    /// The ids of the first four prompt tokens (docs/model-contract.md, section 3).
    private let promptPrefix: [Int]
    private let unknownLanguageID: Int

    /// The token the decoder starts with: `▁`, which no text tokenizes to on its own.
    package static let decoderStartToken = "▁"
    /// The prompt's language token when the model is to detect the language.
    package static let unknownLanguageToken = "<|unklang|>"
    /// The token that ends generation.
    package static let endOfTextToken = "<|endoftext|>"
    /// The length of the decoder prompt `promptIDs` makes.
    package static let promptTokenCount = 6

    /// The id of the end-of-text token that ends generation.
    package let endOfTextID: Int

    private enum Piece: Sendable {
        case special
        /// UTF-8 bytes, with `▁` already replaced by a space.
        case text([UInt8])
        case byte(UInt8)
    }

    /// Reads a `tokenizer.json`.
    package init(contentsOf url: URL) throws {
        try self.init(data: try Data(contentsOf: url))
    }

    /// Parses the contents of a `tokenizer.json`.
    package init(data: Data) throws {
        let file: TokenizerFile
        do {
            file = try JSONDecoder().decode(TokenizerFile.self, from: data)
        } catch {
            throw TokenizerError.unreadable(String(describing: error))
        }
        var tokens = [String?](repeating: nil, count: file.model.vocab.count)
        for (token, id) in file.model.vocab {
            guard tokens.indices.contains(id), tokens[id] == nil else { throw TokenizerError.vocabularyNotContiguous(id: id) }
            tokens[id] = token
        }
        var special = Set<Int>()
        for added in file.addedTokens {
            guard tokens.indices.contains(added.id), tokens[added.id] == added.content else {
                throw TokenizerError.addedTokenNotInVocabulary(added.content)
            }
            if added.special { special.insert(added.id) }
        }
        pieces = tokens.enumerated().map { id, token in
            guard let token else { preconditionFailure("every id was filled above") }
            if special.contains(id) { return .special }
            if let byte = Self.byteValue(of: token) { return .byte(byte) }
            let replaced = token.unicodeScalars.map { $0 == "\u{2581}" ? " " : $0 }
            return .text(Array(String(String.UnicodeScalarView(replaced)).utf8))
        }
        tokenIDs = file.model.vocab

        func id(_ token: String) throws -> Int {
            guard let id = file.model.vocab[token] else { throw TokenizerError.missingToken(token) }
            return id
        }
        promptPrefix = try [Self.decoderStartToken, "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>"].map(id)
        unknownLanguageID = try id(Self.unknownLanguageToken)
        endOfTextID = try id(Self.endOfTextToken)
    }

    /// Number of ids in the vocabulary.
    package var vocabularySize: Int { pieces.count }

    /// The id of a token, if the vocabulary has it.
    package func id(of token: String) -> Int? { tokenIDs[token] }

    /// The six-token decoder prompt: `▁ <|startofcontext|> <|startoftranscript|> <|pnc|>`, the mode token, then
    /// the language token, or `<|unklang|>` when `language` is nil (the model then detects the language). Nil when
    /// the vocabulary has no token for the mode or the language.
    package func promptIDs(language: Language?, mode: TranscriptMode) -> [Int]? {
        guard let modeID = tokenIDs[mode.promptToken] else { return nil }
        guard let languageID = language.map({ tokenIDs[$0.promptToken] }) ?? unknownLanguageID else { return nil }
        return promptPrefix + [modeID, languageID]
    }

    /// The text of generated ids, prompt and end-of-text included or not, as
    /// `processor.decode(ids, skip_special_tokens=True)` returns it.
    package func decode(_ ids: [Int]) -> String {
        var bytes: [UInt8] = []
        var byteRun: [UInt8] = []

        func flushByteRun() {
            guard !byteRun.isEmpty else { return }
            if String(validating: byteRun, as: UTF8.self) != nil {
                bytes += byteRun
            } else {
                for _ in byteRun { bytes += Self.replacementCharacter }
            }
            byteRun.removeAll(keepingCapacity: true)
        }

        for id in ids where pieces.indices.contains(id) {
            switch pieces[id] {
            case .special:
                continue
            case .byte(let byte):
                byteRun.append(byte)
            case .text(let text):
                flushByteRun()
                bytes += text
            }
        }
        flushByteRun()

        var text = String(decoding: bytes, as: UTF8.self)
        if text.unicodeScalars.first == " " {
            text.unicodeScalars.removeFirst()
        }
        return PythonText.strip(text)
    }

    /// Whether a token begins with a space, as the first of a word does (in languages that write them).
    package func startsWord(_ id: Int) -> Bool {
        guard pieces.indices.contains(id), case .text(let bytes) = pieces[id] else { return false }
        return bytes.first == UInt8(ascii: " ")
    }

    /// Whether a token is a punctuation mark and nothing else.
    package func isMark(_ id: Int) -> Bool {
        guard pieces.indices.contains(id), case .text(let bytes) = pieces[id] else { return false }
        return Self.marks.contains(String(decoding: bytes, as: UTF8.self))
    }

    private static let marks: Set<String> = [".", ",", "?", "!", "...", "…", ";", ":", "-", "。", "，", "、", "？", "！", "؟", "،"]

    /// The text of each token as `WordList` compares it: its letters, a space where a word starts, nothing for a
    /// special token, and U+FFFD for a byte token.
    package func letters() -> [[UInt32]] {
        pieces.map { piece in
            switch piece {
            case .special: []
            case .byte: [0xFFFD]
            case .text(let bytes): String(decoding: bytes, as: UTF8.self).unicodeScalars.map(\.value)
            }
        }
    }

    private static let replacementCharacter: [UInt8] = [0xEF, 0xBF, 0xBD]

    /// The byte of a byte-fallback token `<0xNN>` (exactly six bytes, two hexadecimal digits).
    private static func byteValue(of token: String) -> UInt8? {
        let utf8 = Array(token.utf8)
        guard utf8.count == 6, utf8[0 ..< 3] == Array("<0x".utf8)[...], utf8[5] == UInt8(ascii: ">") else { return nil }
        return UInt8(String(decoding: utf8[3 ..< 5], as: UTF8.self), radix: 16)
    }
}

/// Why a `tokenizer.json` could not be used.
package enum TokenizerError: Error, Equatable, Sendable {
    /// The file is not JSON with `model.vocab` and `added_tokens` (the associated text is the decoding error).
    case unreadable(String)
    /// The vocabulary's ids are not exactly 0 ..< count.
    case vocabularyNotContiguous(id: Int)
    /// An added token whose id and text are not an entry of the vocabulary.
    case addedTokenNotInVocabulary(String)
    /// A token the prompt needs is not in the vocabulary.
    case missingToken(String)
}

/// The parts of tokenizer.json that decoding needs.
private struct TokenizerFile: Decodable {
    struct Model: Decodable {
        let vocab: [String: Int]
    }

    struct AddedToken: Decodable {
        let id: Int
        let content: String
        let special: Bool
    }

    let model: Model
    let addedTokens: [AddedToken]

    enum CodingKeys: String, CodingKey {
        case model
        case addedTokens = "added_tokens"
    }
}

/// Python string semantics the processor relies on.
enum PythonText {
    /// The code points for which Python's `str.isspace()` is true: what `str.strip()` removes. This differs from
    /// Unicode's White_Space property (it includes U+001C to U+001F).
    private static let whitespace: Set<UInt32> = Set([0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x1C, 0x1D, 0x1E, 0x1F, 0x20, 0x85, 0xA0,
                                                      0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000] + Array(0x2000 ... 0x200A))

    private static func isWhitespace(_ scalar: Unicode.Scalar) -> Bool { whitespace.contains(scalar.value) }

    static func strip(_ text: String) -> String {
        let scalars = text.unicodeScalars
        guard let first = scalars.firstIndex(where: { !isWhitespace($0) }),
              let last = scalars.lastIndex(where: { !isWhitespace($0) })
        else { return "" }
        return String(String.UnicodeScalarView(scalars[first ... last]))
    }

    static func rstrip(_ text: String) -> String {
        let scalars = text.unicodeScalars
        guard let last = scalars.lastIndex(where: { !isWhitespace($0) }) else { return "" }
        return String(String.UnicodeScalarView(scalars[...last]))
    }

    /// `_is_chinese_or_japanese_script`: more than half of the letters (general category L*) are CJK ideographs
    /// or kana, in the code point ranges the processor lists.
    static func isMostlyChineseOrJapanese(_ text: String) -> Bool {
        var letters = 0, chineseOrJapanese = 0
        for scalar in text.unicodeScalars where isLetter(scalar) {
            letters += 1
            if chineseOrJapaneseRanges.contains(where: { $0.contains(scalar.value) }) {
                chineseOrJapanese += 1
            }
        }
        return 2 * chineseOrJapanese > letters
    }

    private static func isLetter(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: true
        default: false
        }
    }

    private static let chineseOrJapaneseRanges: [ClosedRange<UInt32>] = [
        0x4E00 ... 0x9FFF, 0x3400 ... 0x4DBF, 0x20000 ... 0x2A6DF, 0x2A700 ... 0x2B73F, 0x2B740 ... 0x2B81F,
        0x2B820 ... 0x2CEAF, 0xF900 ... 0xFAFF, 0x2F800 ... 0x2FA1F, 0x3040 ... 0x30FF, 0x31F0 ... 0x31FF,
        0xFF66 ... 0xFF9F,
    ]
}
