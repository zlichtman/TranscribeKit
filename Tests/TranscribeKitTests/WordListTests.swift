import CoreML
import Testing
@testable import TranscribeKit

/// A vocabulary of a few pieces, `▁` already a space, as `Tokenizer.letters` gives them.
private let pieces = ["", "<end>", " Fai", "f", "man", "r", " fair", " the", " New", " York", " ", "Ne", "w", ".", " EBITDA", " ebitda", "東", "京", "都", " 김", "철", "수", "는"]
private let letters = pieces.enumerated().map { $0.offset < 2 ? [] : $0.element.unicodeScalars.map(\.value) }
private func id(_ piece: String) -> Int { pieces.firstIndex(of: piece)! }

@Suite("Word list")
struct WordListTests {
    /// The credit after each piece, and at the end.
    private func credits(_ words: [String], _ text: [String]) -> [Double] {
        let list = WordList(words, pieces: letters)
        var standing = WordList.Standing(), credits: [Double] = []
        for piece in text {
            standing = list.advance(standing, token: id(piece))
            credits.append(standing.credit)
        }
        return credits + [list.end(standing).credit]
    }

    @Test func aListedWordEarnsItsLettersAndKeepsThem() {
        #expect(credits(["Faifman"], [" Fai", "f", "man", ".", " the"]) == [3, 4, 7, 7, 7, 7])
        #expect(credits(["Faifman"], [" Fai", "f", "man"]) == [3, 4, 7, 7])
    }

    @Test func aWordThatTurnsOutToBeAnotherGivesItsCreditBack() {
        #expect(credits(["Faifman"], [" Fai", "r"]) == [3, 0, 0])
        #expect(credits(["Faifman"], [" Fai", "f"]) == [3, 4, 0], "the text ends inside the word")
        #expect(credits(["Fai"], [" Fai", "f"]) == [3, 0, 0], "a longer word than the listed one")
        #expect(credits(["man"], [" Fai", "man"]) == [0, 0, 0], "not at the start of a word")
    }

    @Test func aWordIsFoundHoweverItIsCutAndInEitherCase() {
        #expect(credits(["New"], [" ", "Ne", "w"]).last == 3)
        #expect(credits(["EBITDA"], [" EBITDA"]).last == 6)
        #expect(credits(["EBITDA"], [" ebitda"]).last == 6 * WordList.otherCaseCredit)
    }

    @Test func aPhraseNeedsAllItsWords() {
        #expect(credits(["New York"], [" New", " York"]).last == 8)
        #expect(credits(["New York"], [" New", " the"]).last == 0)
        #expect(credits(["New", "New York"], [" New", " the"]).last == 3, "the shorter word is listed too")
        #expect(credits(["New York", "Faifman"], [" New", " Fai", "f", "man"]).last == 7, "a listed word right after half a phrase")
        #expect(credits(["  New   York "], [" New", " York"]).last == 8)
    }

    @Test func wordsWithoutSpacesStartAnywhere() {
        #expect(credits(["京都"], ["東", "京", "都"]) == [0, 1, 2, 2])
    }

    @Test func aKoreanWordMayTakeAnEnding() {
        #expect(credits(["김철수"], [" 김", "철", "수", "는", " the"]) == [1, 2, 3, 3, 3, 3])
        #expect(credits(["김철수"], [" 김", "철", "는"]) == [1, 2, 0, 0])
    }

    @Test func aListWithoutWordsIsEmpty() {
        #expect(WordList([], pieces: letters).isEmpty && WordList(["", " ", "."], pieces: letters).isEmpty)
        #expect(!WordList(["a"], pieces: letters).isEmpty)
    }

    @Test func continuationsAreTheTokensThatFollowAListedWord() {
        let list = WordList(["Faifman"], pieces: letters)
        // " fair" leaves the listed word at its last letter.
        #expect(list.continuations(of: WordList.Standing()) == [id(" Fai"), id("f")])
        let inside = list.advance(WordList.Standing(), token: id(" Fai"))
        #expect(list.continuations(of: inside) == [id(" Fai"), id("f")], "on with this one, or from the start again")
        #expect(list.creditAhead(of: inside) == 4 && list.creditAhead(of: WordList.Standing()) == 0)
    }
}

@Suite("Beam search with a word list")
struct BeamSearchTests {
    /// Gives each text the log probabilities `next` holds for it (every other token: -20), and records the calls.
    final class ScriptedBeams: BeamDecoder {
        let width: Int, capacity: Int
        let next: [[String]: [String: Float]]
        var texts: [[String]] = [[]]
        var widest = 0

        init(width: Int = 4, capacity: Int = 128, _ next: [[String]: [String: Float]]) {
            self.width = width
            self.capacity = capacity
            self.next = next
        }

        private func logits(_ text: [String]) -> [Float] {
            var logits = [Float](repeating: -20, count: pieces.count)
            for (piece, value) in next[text] ?? ["<end>": 0] { logits[id(piece)] = value }
            return logits
        }

        func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R {
            try logits([]).withUnsafeBufferPointer(body)
        }

        func step(parents: [Int], tokens: [Int], position: Int, _ body: (Int, UnsafeBufferPointer<Float>) throws -> Void) throws {
            texts = zip(parents, tokens).map { texts[$0] + [pieces[$1]] }
            #expect(texts.count <= width && texts.allSatisfy { $0.count == position - 1 })
            widest = max(widest, texts.count)
            for (number, text) in texts.enumerated() { try logits(text).withUnsafeBufferPointer { try body(number, $0) } }
        }
    }

    private func run(_ decoder: ScriptedBeams, words: [String] = ["Faifman"], strength: Double = 0.5, limit: Int? = nil,
                     stop: RepetitionStop? = nil) throws -> GreedyDecoding.Result? {
        try BeamSearch(words: WordList(words, pieces: letters), strength: strength, endOfText: id("<end>"), maximumSequenceLength: 512,
                       maximumNewTokens: limit, repetitionStop: stop).run(decoder, prompt: [0, 0])
    }

    private let script: [[String]: [String: Float]] = [
        []: [" fair": -0.2, " Fai": -2],
        [" Fai"]: ["r": -0.1, "f": -3],
        [" Fai", "f"]: ["man": 0],
    ]

    @Test func aListedWordIsWrittenWhereItFitsAboutAsWell() throws {
        #expect(try run(ScriptedBeams(script))?.tokens == [" fair"].map(id), "3.5 of credit do not make up for 4.8")
        #expect(try run(ScriptedBeams(script), strength: 0.9)?.tokens == [" Fai", "f", "man"].map(id))
        #expect(try run(ScriptedBeams(script), words: ["York"], strength: 0.9)?.tokens == [" fair"].map(id))
    }

    @Test func theGreedyTextStaysWithoutAListedWord() throws {
        // " the" is the first choice, but " fair ." is the more probable text.
        let better: [[String]: [String: Float]] = [
            []: [" the": -0.6, " fair": -0.8], [" the"]: ["r": -1.5, "f": -1.6, "w": -1.6], [" fair"]: [".": -0.01],
        ]
        let decoder = ScriptedBeams(better)
        #expect(try run(decoder)?.tokens == [" the", "r"].map(id))
        #expect(decoder.widest <= decoder.width)
    }

    @Test func aRepetitionLoopGivesWayToAnotherText() throws {
        var loop: [[String]: [String: Float]] = [[]: [" the": -0.1, " fair": -3]]
        for count in 1 ..< 200 { loop[[String](repeating: " the", count: count)] = [" the": 0] }
        let result = try run(ScriptedBeams(loop), stop: RepetitionStop())
        #expect(result?.tokens == [" fair"].map(id) && result?.repetitionDetected == false)
    }

    @Test func limitsEndTheSearch() throws {
        var endless: [[String]: [String: Float]] = [:]
        for count in 0 ..< 200 { endless[[String](repeating: "r", count: count)] = ["r": 0] }
        let limited = try run(ScriptedBeams(endless), limit: 5)
        #expect(limited?.tokens.count == 5 && limited?.reachedLimit == true)
        #expect(try run(ScriptedBeams(capacity: 16, endless)) == nil, "the texts outgrew the decoder")
    }

    @Test func cancellationStopsTheSearch() async throws {
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try run(ScriptedBeams(script))
        }
        await #expect(throws: CancellationError.self) { try await task.value }
    }

    @Test func lanesAreCopiedRowByRow() throws {
        let array = try MLMultiArray(shape: [3, 2, 2, 4, 5], dataType: .float32)
        for index in 0 ..< array.count { array[index] = NSNumber(value: index) }
        MultiArrays.copyLane(array, from: 0, to: 2, rows: 3)
        let lane = 2 * 2 * 4 * 5
        for index in 0 ..< array.count {
            let copied = index >= 2 * lane && (index % 20) < 15
            #expect(array[index].intValue == (copied ? index - 2 * lane : index))
        }
    }
}
