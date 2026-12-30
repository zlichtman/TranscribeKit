import Foundation
import Testing
@testable import TranscribeKit

@Suite("Subtitle export")
struct SubtitleTests {
    @Test func retimingValidatesMillisecondPrecision() throws {
        let cue = SubtitleCue(start: 1, end: 2, wordRange: 0 ..< 1, text: "Test")
        let moved = try cue.retimed(start: 0.9, end: 2.05)
        #expect(moved.start == 0.9)
        #expect(moved.end == 2.05)
        #expect(moved.text == cue.text && moved.wordRange == cue.wordRange)
        for (start, end) in [(-0.1, 1.0), (1, 1), (2, 0.1), (1, 1.0001),
                             (0, .infinity), (.nan, 1), (0, .greatestFiniteMagnitude)] {
            #expect(throws: TranscriptionError.self) { try cue.retimed(start: start, end: end) }
        }
    }

    @Test func rendersBothFormatsAndEscapesMarkup() {
        let cue = SubtitleCue(start: 59.9996, end: 3600.012, wordRange: 0 ..< 2, text: " <one> & two\n\nthree --> four")
        let srt = SubtitleFormat.srt.render([cue])
        let vtt = SubtitleFormat.vtt.render([cue])
        let body = "&lt;one&gt; &amp; two\nthree --&gt; four\n\n"
        #expect(srt == "1\n00:01:00,000 --> 01:00:00,012\n<one> & two\nthree -> four\n\n")
        #expect(vtt == "WEBVTT\n\n00:01:00.000 --> 01:00:00.012\n" + body)
        #expect(SubtitleFormat.srt.render([]).isEmpty)
        #expect(SubtitleFormat.vtt.render([]) == "WEBVTT\n\n")
    }

    @Test func keepsSentencePunctuationAndSplitsAtPauses() {
        let words = [
            WordTimestamp(text: "Hello", start: 0.4, end: 1.0, caption: "Hello"),
            WordTimestamp(text: "there!", start: 1.0, end: 1.6, caption: " there!"),
            WordTimestamp(text: "a", start: 1.7, end: 2.0, caption: " a"),
            WordTimestamp(text: "pause", start: 2.1, end: 2.7, caption: " pause"),
            WordTimestamp(text: "東京", start: 4.0, end: 4.3, caption: "東京、"),
            WordTimestamp(text: "日本", start: 4.3, end: 5.0, caption: "日本。"),
        ]
        var cues = WordAlignment(words: words, ctcOnlyChunks: []).subtitles
        #expect(cues.map(\.text) == ["Hello there!", "a pause", "東京、日本。"])
        #expect(cues.map(\.wordRange) == [0 ..< 2, 2 ..< 4, 4 ..< 6])
        #expect(cues.map(\.start) == [0.4, 1.7, 4])
        #expect(cues.map(\.end) == [1.6, 2.7, 5])
        cues[1].text = " "
        #expect(SubtitleFormat.srt.render(cues).contains("\n\n2\n00:00:04,000"))
    }

    @Test func noWordsLostAndAtMostTwoLines() {
        let words = (0 ..< 100).map { i in
            let t = Double(i) * 0.25
            return WordTimestamp(text: "caption", start: t, end: t + 0.2, caption: " caption")
        }
        let cues = WordAlignment(words: words, ctcOnlyChunks: []).subtitles
        #expect(cues.flatMap(\.wordRange) == Array(words.indices))
        #expect(cues.flatMap { $0.text.split(whereSeparator: \.isWhitespace).map(String.init) } == words.map(\.text))
        for cue in cues {
            let lines = cue.text.split(separator: "\n")
            #expect(lines.count <= 2)
            #expect(lines.allSatisfy { $0.count <= 42 })
            #expect(cue.end - cue.start <= 6)
        }
    }

    @Test func preservesLongWordsAndMissingSpeech() {
        let word = String(repeating: "a", count: 90)
        let words = [WordTimestamp(text: word, start: 0, end: 6.1, caption: word)]
        #expect(WordAlignment(words: words, ctcOnlyChunks: []).subtitles.first?.text == word)
        #expect(WordAlignment(words: [], ctcOnlyChunks: []).subtitles.isEmpty)
    }

    @Test func languageInferenceUsesOnlyTheOriginalText() {
        var result = Transcription(text: "a rewrite", unprocessedText: "今日はいい天気ですね。公園に行きましょう。",
                                   chunks: [], language: nil, mode: .verbatim, timings: TranscriptionTimings())
        #expect(result.inferredLanguage == .japanese)
        #expect(result.language == nil)
        result.unprocessedText = "Um, yes."
        #expect(result.inferredLanguage == nil)
    }
}
