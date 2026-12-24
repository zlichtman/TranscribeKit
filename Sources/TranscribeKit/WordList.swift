import Foundation

/// The words a caller expects (`TranscriptionOptions.vocabulary`), as a credit for candidate texts: a text earns credit
/// for every letter with which it follows a listed word, from a word's start, and loses all of it when the word turns
/// out to be another one ("Fai…" for "Faifman", then "fair"). A listed word keeps its credit when the text goes on with
/// something that is not a letter or a digit, or ends. `BeamSearch` weighs the credit against the model's own
/// probabilities.
///
/// The comparison is by spelling, so it does not depend on how the model cuts a word into tokens. A letter written as in
/// the list earns 1, one in the other case `otherCaseCredit`, so that "EBITDA" is preferred to "Ebitda" but either is
/// recognized. Letters are Unicode scalars. Chinese and Japanese, written without spaces, may start a word anywhere,
/// and Korean may add an ending to one.
///
/// Not thread-safe: it keeps what it has worked out (`continuations`).
package final class WordList {
    package static let otherCaseCredit = 0.75

    /// Where a text stands, and its credit so far.
    package struct Standing: Equatable, Sendable {
        /// The node of the tree of listed words: 0 where a word may start, -1 inside a word that is not listed.
        var node = 0
        /// Credit that is safe: that of complete listed words.
        package var kept = 0.0
        /// Credit of the listed word being followed, lost if it turns out to be another word.
        package var open = 0.0

        package init() {}
        package var credit: Double { kept + open }
    }

    private struct Node {
        var children: [UInt32: Int] = [:]
        /// The letter that leads here, as the list writes it.
        var letter: UInt32 = 0
        /// Whether a listed word ends here.
        var endsWord = false
        /// The letters of the longest way on from here to the end of a listed word.
        var ahead = 0
    }

    private var nodes = [Node()]
    private let pieces: [[UInt32]]
    private var known: [Int: [Int]] = [:]
    /// The list this was made from.
    package let words: [String]

    /// - Parameter pieces: the text of each token (`Tokenizer.letters`).
    package init(_ words: [String], pieces: [[UInt32]]) {
        self.words = words
        self.pieces = pieces
        for word in words {
            // One space between the parts of a phrase, none around it.
            let letters = word.split(whereSeparator: \.isWhitespace).joined(separator: " ")
                .precomposedStringWithCanonicalMapping.unicodeScalars.map(\.value)
            guard letters.contains(where: Self.isLetterOrDigit) else { continue }
            var node = 0
            for letter in letters {
                if let next = nodes[node].children[Self.folded(letter)] {
                    node = next
                    continue
                }
                nodes.append(Node(letter: letter))
                nodes[node].children[Self.folded(letter)] = nodes.count - 1
                node = nodes.count - 1
            }
            nodes[node].endsWord = true
        }
        // Parents come before their children.
        for index in nodes.indices.reversed() {
            nodes[index].ahead = nodes[index].children.values.map { nodes[$0].ahead + 1 }.max() ?? 0
        }
    }

    package var isEmpty: Bool { nodes.count == 1 }

    /// The standing after `token`.
    package func advance(_ standing: Standing, token: Int) -> Standing {
        guard pieces.indices.contains(token) else { return standing }
        return pieces[token].reduce(standing, advance)
    }

    /// The most credit the listed word being followed can still add.
    package func creditAhead(of standing: Standing) -> Double {
        standing.node > 0 ? Double(nodes[standing.node].ahead) : 0
    }

    /// The standing of a text that ends here.
    package func end(_ standing: Standing) -> Standing {
        var end = standing
        if end.node > 0, nodes[end.node].endsWord { end.kept += end.open }
        end.open = 0
        end.node = 0
        return end
    }

    /// The tokens that take a text along a listed word from where `standing` is, on with the present one or into the
    /// next, worked out once per place.
    package func continuations(of standing: Standing) -> [Int] {
        if let found = known[standing.node] { return found }
        var place = Standing()
        place.node = standing.node
        let found = pieces.indices.filter { !pieces[$0].isEmpty && advance(place, token: $0).credit > 0 }
        known[standing.node] = found
        return found
    }

    private func advance(_ standing: Standing, letter: UInt32) -> Standing {
        var next = standing
        if standing.node >= 0, let child = nodes[standing.node].children[Self.folded(letter)] {
            if standing.node > 0, nodes[standing.node].endsWord, !Self.isWordLetter(letter) {
                next.kept += next.open  // "New" of "New York" is safe
                next.open = 0
            }
            next.node = child
            next.open += nodes[child].letter == letter ? 1 : Self.otherCaseCredit
            return next
        }
        let isWordLetter = Self.isWordLetter(letter)
        next.node = isWordLetter ? -1 : 0
        guard standing.node > 0 else { return next }
        let node = nodes[standing.node]
        if node.endsWord, !isWordLetter || Self.isHangul(letter) { next.kept += next.open }
        next.open = 0
        // After "New " of "New York", another listed word may start.
        guard !Self.isWordLetter(node.letter) else { return next }
        next.node = 0
        return advance(next, letter: letter)
    }

    private static func folded(_ letter: UInt32) -> UInt32 {
        if letter < 128 { return (65 ... 90).contains(letter) ? letter + 32 : letter }
        guard let lower = Unicode.Scalar(letter)?.properties.lowercaseMapping.unicodeScalars, lower.count == 1 else { return letter }
        return lower.first!.value
    }

    /// Whether a word goes on with this letter: letters, marks and digits, but not Chinese characters or kana.
    private static func isWordLetter(_ value: UInt32) -> Bool {
        guard isLetterOrDigit(value) else { return false }
        return value < 128 || !((0x3040 ... 0x30FF).contains(value) || Unicode.Scalar(value)!.properties.isIdeographic)
    }

    /// A syllable of Korean, whose endings are written onto the word (a name and "는").
    private static func isHangul(_ value: UInt32) -> Bool { (0xAC00 ... 0xD7A3).contains(value) }

    private static func isLetterOrDigit(_ value: UInt32) -> Bool {
        if value < 128 { return (48 ... 57).contains(value) || (97 ... 122).contains(value) || (65 ... 90).contains(value) }
        guard let scalar = Unicode.Scalar(value) else { return false }
        if value == 0xFFFD { return true }  // a byte of a character that is spelled out
        switch scalar.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter, .nonspacingMark,
             .spacingMark, .decimalNumber: return true
        default: return false
        }
    }
}
