@testable import TranscribeKit
import Foundation
import Testing

@Suite("Tokenizer", .enabled(if: Snapshot.isAvailable, Snapshot.skipMessage))
struct TokenizerTests {
    struct Transcript: Decodable {
        let sample_id: String
        let language: String
        let mode: String
        let prompt_ids: [Int]
        let ids: [Int]
        let text: String
    }

    struct DecodeCase: Decodable {
        let ids: [Int]
        let text: String
    }

    struct JoinCase: Decodable {
        let language: String?
        let rows: [[Int]]
        let text: String
    }

    let tokenizer: Tokenizer

    init() throws {
        let directory = try #require(Snapshot.directory)
        tokenizer = try Tokenizer(contentsOf: directory.appendingPathComponent("tokenizer.json"))
    }

    /// The prompt table of docs/model-contract.md, section 3.
    @Test func promptIDsMatchTheContract() {
        let languageIDs: [Language: Int] = [
            .arabic: 28, .german: 76, .greek: 77, .english: 62, .spanish: 169, .french: 69, .italian: 97,
            .japanese: 98, .korean: 110, .dutch: 60, .polish: 148, .portuguese: 149, .vietnamese: 194, .chinese: 50,
        ]
        #expect(languageIDs.count == Language.transcribe2.count)
        let modeIDs: [TranscriptMode: Int] = [.verbatim: 221, .clean: 222]
        for mode in [TranscriptMode.verbatim, .clean] {
            for language in Language.transcribe2 {
                #expect(tokenizer.promptIDs(language: language, mode: mode) == [13764, 7, 4, 5, modeIDs[mode]!, languageIDs[language]!])
            }
            #expect(tokenizer.promptIDs(language: nil, mode: mode) == [13764, 7, 4, 5, modeIDs[mode]!, 21])
        }
        // The vocabulary has language tokens beyond the 14 (for example <|sw|>); the variant's config decides which
        // a model supports (ModelFolder). A code with no token at all gives no prompt.
        #expect(tokenizer.promptIDs(language: Language(rawValue: "sw"), mode: .verbatim) != nil)
        #expect(tokenizer.promptIDs(language: Language(rawValue: "xx"), mode: .verbatim) == nil)
        #expect(tokenizer.promptIDs(language: .english, mode: TranscriptMode(rawValue: "loud")) == nil)
        #expect(tokenizer.endOfTextID == 3)
        #expect(tokenizer.id(of: "<pad>") == 2)
        #expect(tokenizer.vocabularySize == 16384)
    }

    @Test func specialTokensAreIDs0Through254() {
        // Id 300 is the byte token <0x2D> ("-"). An id between two of them vanishes without a trace only if it is
        // skipped as special: anything else adds text, or bytes that change the run.
        let skipped = (0 ..< tokenizer.vocabularySize).filter { tokenizer.decode([300, $0, 300]) == "--" }
        #expect(skipped == Array(0 ... 254))
        // Ids past the vocabulary are dropped as the reference drops them (decode_cases.json has that case too).
        // Negative ids, on which the reference raises OverflowError, are dropped as well.
        #expect(tokenizer.decode([300, -1, 16384, 300]) == "--")
    }

    @Test func decodesAll56TranscriptsByteIdentically() throws {
        let transcripts: [Transcript] = try Fixtures.json("transcripts.json")
        #expect(transcripts.count == 56)
        var identical = 0
        for transcript in transcripts {
            let text = tokenizer.decode(transcript.ids)
            if Array(text.utf8) == Array(transcript.text.utf8) {
                identical += 1
            } else {
                Issue.record("\(transcript.sample_id) \(transcript.mode): got \(text.debugDescription), expected \(transcript.text.debugDescription)")
            }
            let language = Language(rawValue: transcript.language)
            #expect(tokenizer.promptIDs(language: language, mode: TranscriptMode(rawValue: transcript.mode)) == transcript.prompt_ids)
        }
        print("transcripts decoded byte-identically: \(identical) of \(transcripts.count)")
    }

    @Test func decodesEdgeCasesByteIdentically() throws {
        let cases: [DecodeCase] = try Fixtures.json("decode_cases.json")
        var identical = 0
        for testCase in cases {
            let text = tokenizer.decode(testCase.ids)
            if Array(text.utf8) == Array(testCase.text.utf8) {
                identical += 1
            } else {
                Issue.record("ids \(testCase.ids): got \(text.debugDescription), expected \(testCase.text.debugDescription)")
            }
        }
        print("decode edge cases byte-identical: \(identical) of \(cases.count)")
    }

    @Test func joinsChunksLikeTheProcessor() throws {
        let cases: [JoinCase] = try Fixtures.json("join_cases.json")
        var identical = 0
        for testCase in cases {
            let language = testCase.language.map(Language.init(rawValue:))
            let text = ChunkJoining.join(testCase.rows.map(tokenizer.decode), language: language)
            if Array(text.utf8) == Array(testCase.text.utf8) {
                identical += 1
            } else {
                Issue.record("\(testCase.language ?? "detected"): got \(text.debugDescription), expected \(testCase.text.debugDescription)")
            }
        }
        print("chunk joins byte-identical: \(identical) of \(cases.count)")
    }
}

@Suite("Python text semantics")
struct PythonTextTests {
    @Test func stripUsesPythonWhitespace() {
        #expect(PythonText.strip("\u{1C}\u{85}\u{A0} a b\u{3000}\u{2009}\n") == "a b")
        // U+200B (zero width space) and U+FEFF are not whitespace in Python.
        #expect(PythonText.strip("\u{200B}a\u{FEFF}") == "\u{200B}a\u{FEFF}")
        #expect(PythonText.rstrip("  a  ") == "  a")
        #expect(PythonText.strip(" \t ") == "")
    }

    @Test func chineseOrJapaneseScript() {
        // Letters only count: 3 of 5 letters are kanji or kana; digits and punctuation are ignored.
        #expect(PythonText.isMostlyChineseOrJapanese("今日は ab 123!"))
        // Exactly half is not most.
        #expect(!PythonText.isMostlyChineseOrJapanese("今日はabc"))
        #expect(!PythonText.isMostlyChineseOrJapanese("123 !"))
        #expect(PythonText.isMostlyChineseOrJapanese("ｶﾀｶﾅ"))
    }

    @Test func languages() throws {
        #expect(Language.transcribe2.count == 14)
        #expect(Set(Language.transcribe2.map(\.rawValue)).count == 14)
        #expect(Language.transcribe2.filter { !$0.separatesWordsWithSpaces } == [.japanese, .chinese])
        #expect(Language.english.promptToken == "<|en|>")
        #expect(TranscriptMode.clean.promptToken == "<|clean|>")
        // Any code is representable; whether a model supports it is checked when transcribing.
        #expect(Language(rawValue: "sw").promptToken == "<|sw|>")
        // Encoded as the bare code, so that stored values survive the change from an enum.
        #expect(String(decoding: try JSONEncoder().encode(Language.german), as: UTF8.self) == "\"de\"")
        #expect(try JSONDecoder().decode(TranscriptMode.self, from: Data("\"clean\"".utf8)) == .clean)
    }
}
