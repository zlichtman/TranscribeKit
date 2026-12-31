import Foundation

/// A word (a tokenizer piece for Chinese or Japanese) and its CTC targets. The caption also
/// keeps spaces and punctuation that have no acoustic label of their own.
struct AlignmentTarget: Equatable {
    let text: String
    let labels: [Int]
    var caption: String
}

/// The two BPE vocabularies in the optional aligner directory. The speech model's decoder
/// vocabulary splits unspaced scripts. The CTC head uses different ids, even for the same text.
struct AlignmentTokenizer: Sendable {
    static let blank = 14_964
    private let speech: AlignmentBPE
    private let ctc: AlignmentBPE

    init(directory: URL) throws {
        speech = try AlignmentBPE(file: directory.appendingPathComponent("tokenizer.json"),
                                  size: 16_384, marker: 13_764, byteStart: 255)
        ctc = try AlignmentBPE(file: directory.appendingPathComponent("alignment_tokenizer.json"),
                               size: 14_716, marker: Self.blank, byteStart: 1)
    }

    func targets(_ text: String, language: Language?) throws -> [AlignmentTarget] {
        // Bound work on supplied transcripts, including a single word with no breaks.
        guard text.utf8.count <= 32_768 else {
            throw TranscriptionError.invalidOptions(reason: "too much text for one 35-second alignment window")
        }
        let normalized = text.precomposedStringWithCompatibilityMapping
        let unspaced = language.map { !$0.separatesWordsWithSpaces } ?? PythonText.isMostlyChineseOrJapanese(text)
        var result: [AlignmentTarget] = []
        var pending = ""
        for word in normalized.split(whereSeparator: { $0.isWhitespace || $0 == "▁" }) {
            guard word.unicodeScalars.count <= 4096 else {
                throw TranscriptionError.invalidOptions(reason: "word too long for the aligner")
            }
            if !result.isEmpty || !pending.isEmpty { pending += " " }
            let parts = unspaced ? speech.pieces(String(word)) : [(String(word), true)]
            for (part, timeable) in parts where !part.isEmpty {
                let labels = timeable ? ctc.labels(Self.normalizedLabelText(part)) : []
                if labels.isEmpty {
                    if result.isEmpty || !pending.isEmpty {
                        pending += part
                    } else {
                        result[result.count - 1].caption += part
                    }
                    continue
                }
                result.append(AlignmentTarget(text: part, labels: labels, caption: pending + part))
                pending = ""
            }
        }
        if !result.isEmpty {
            result[result.count - 1].caption += pending
        } else if !Self.normalizedLabelText(pending).isEmpty {
            // A clip made entirely of speech-tokenizer byte fallbacks has no neighboring
            // word to carry its caption. Do not silently omit those words from a file.
            throw TranscriptionError.invalidOptions(reason: "the text contains no words the aligner can time")
        }
        return result
    }

    /// The CTC tokenizer drops controls, punctuation and symbols. Keep decimal points between
    /// digits (including U+066B), and case-fold rather than lowercase, e.g. Straße -> strasse.
    static func normalizedLabelText(_ text: String) -> String {
        let folded = text.precomposedStringWithCompatibilityMapping.folding(options: .caseInsensitive, locale: nil)
        let scalars = Array(folded.unicodeScalars)
        func numeric(_ index: Int) -> Bool {
            guard scalars.indices.contains(index) else { return false }
            let category = scalars[index].properties.generalCategory
            return category == .decimalNumber || category == .otherNumber
        }
        var result = ""
        for (index, scalar) in scalars.enumerated() {
            if scalar == "." || scalar == "٫" {
                if numeric(index - 1), numeric(index + 1) { result += "." }
                continue
            }
            switch scalar.properties.generalCategory {
            case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter,
                 .nonspacingMark, .spacingMark, .enclosingMark, .decimalNumber, .letterNumber, .otherNumber:
                result.unicodeScalars.append(scalar)
            default: break
            }
        }
        return result.precomposedStringWithCompatibilityMapping
    }
}

private struct AlignmentBPE: Sendable {
    private struct File: Decodable {
        struct Model: Decodable {
            let type: String
            let vocab: [String: Int]
            let merges: [[String]]
        }
        let model: Model
    }

    private struct Pair: Hashable {
        let left: Int
        let right: Int
    }

    private let vocabulary: [String: Int]
    private struct Merge: Sendable {
        let rank: Int
        let id: Int
    }

    private let ranks: [Pair: Merge]
    private let byteStart: Int

    init(file: URL, size: Int, marker: Int, byteStart: Int) throws {
        guard FileManager.default.fileExists(atPath: file.path) else { throw TranscriptionError.modelNotFound(file) }
        let model: File.Model
        do {
            model = try JSONDecoder().decode(File.self, from: Data(contentsOf: file)).model
        } catch {
            throw TranscriptionError.invalidModel(file, reason: "unreadable tokenizer: \(error)")
        }
        let vocab = model.vocab
        // The CTC vocabulary has gaps. Its largest id, the blank, is the last column.
        let limit = marker == AlignmentTokenizer.blank ? marker + 1 : size
        guard model.type == "BPE", vocab.count == size, Set(vocab.values).count == size,
              vocab.values.allSatisfy({ (0 ..< limit).contains($0) }), vocab["▁"] == marker,
              (0 ... 255).allSatisfy({ vocab[String(format: "<0x%02X>", $0)] == byteStart + $0 }),
              !model.merges.isEmpty else {
            throw TranscriptionError.invalidModel(file, reason: "expected the Nano aligner's BPE vocabulary")
        }
        var ranks: [Pair: Merge] = [:]
        for (index, merge) in model.merges.enumerated() {
            guard merge.count == 2, let left = vocab[merge[0]], let right = vocab[merge[1]],
                  let id = vocab[merge[0] + merge[1]],
                  ranks.updateValue(Merge(rank: index, id: id), forKey: Pair(left: left, right: right)) == nil else {
                throw TranscriptionError.invalidModel(file, reason: "invalid BPE merge \(index)")
            }
        }
        self.vocabulary = vocab
        self.ranks = ranks
        self.byteStart = byteStart
    }

    /// Merge the highest priority pair first, leftmost on a tie. An unknown scalar cannot
    /// merge. Keep it intact for display and fall back to its UTF-8 bytes for CTC.
    private func merged(_ word: String) -> [String] {
        var pieces = ["▁"] + word.unicodeScalars.map(String.init)
        var ids = pieces.map { vocabulary[$0] ?? -1 }
        while ids.count > 1 {
            var best: Merge?
            var at = 0
            for index in 1 ..< ids.count {
                let pair = Pair(left: ids[index - 1], right: ids[index])
                if let merge = ranks[pair], merge.rank < (best?.rank ?? .max) {
                    best = merge
                    at = index - 1
                }
            }
            guard let best else { break }
            pieces[at] += pieces.remove(at: at + 1)
            ids[at] = best.id
            ids.remove(at: at + 1)
        }
        return pieces
    }

    /// The reference decodes each speech token in isolation. The individual fallback
    /// bytes of a rare character have no CTC label. Keep the character in the caption
    /// instead of inventing a separate time or losing it to the byte decoder.
    func pieces(_ word: String) -> [(String, Bool)] {
        merged(word).map { piece in
            (piece.hasPrefix("▁") ? String(piece.dropFirst()) : piece, vocabulary[piece] != nil)
        }
    }

    func labels(_ word: String) -> [Int] {
        var result: [Int] = []
        for piece in merged(word) where piece != "▁" {
            if let id = vocabulary[piece] {
                result.append(id)
            } else {
                result += piece.utf8.map { byteStart + Int($0) }
            }
        }
        return result
    }
}
