import Foundation
import Testing
@testable import CaptionEditing
@testable import TranscribeKit

@Suite("Caption editing")
struct DraftTests {
    private let words = [
        WordTimestamp(text: "Come", start: 0.11, end: 0.24, caption: "Come"),
        WordTimestamp(text: "come", start: 0.25, end: 0.38, caption: " come"),
        WordTimestamp(text: "now.", start: 0.38, end: 0.55, caption: " now."),
        WordTimestamp(text: "Ready?", start: 0.75, end: 1.2, caption: " Ready?")
    ]

    private var draft: CaptionDraft {
        var cues = WordAlignment(words: words, ctcOnlyChunks: []).subtitles
        cues[0].text = "Come\ncome now."
        return CaptionDraft(cues, duration: 1.5)
    }

    @Test func exportedDocumentUsesTheChosenExtensionAndEditedText() {
        var track = draft
        track.edit(0, text: "Voilà & こんにちは")
        for format in SubtitleFormat.allCases {
            let doc = CaptionDocument(format: format, cues: track.cues)
            #expect(doc.type.preferredFilenameExtension == format.rawValue)
            #expect(doc.filename(for: "Film.02") == "Film.02.\(format.rawValue)")
            #expect(doc.bytes == Data(format.render(track.cues).utf8))
            #expect(String(decoding: doc.bytes, as: UTF8.self).contains(format == .vtt ? "Voilà &amp; こんにちは" : "Voilà & こんにちは"))
        }
    }

    @Test func dirtyMeansChangedSinceLastExport() {
        var track = draft
        track.edit(0, text: "A change")
        #expect(track.dirty)
        track.markSaved()
        #expect(!track.dirty)
        #expect(track.restore(0) == true)
        #expect(track.cues == track.original)
        #expect(track.dirty)
        track.edit(0, text: "A change")
        #expect(!track.dirty)
    }

    @Test func movesRespectAdjacentCuesAndRecordingBounds() {
        var track = draft
        #expect(track.move(.end, by: 0.05, at: 0) == true)
        #expect(SubtitleFormat.srt.render(track.cues).contains("00:00:00,110 --> 00:00:00,600"))
        #expect(track.move(.end, by: 1, at: 0) == true)
        #expect(track.cues[0].end == 0.75)
        #expect(track.move(.start, by: -1, at: 1) == false)
        #expect(track.move(.start, by: -1, at: 0) == true)
        #expect(track.cues[0].start == 0)
        #expect(track.move(.end, by: 3, at: 1) == true)
        #expect(track.cues[1].end == 1.5)
        #expect(track.move(.end, by: -3, at: 1) == true)
        #expect(track.cues[1].end == 0.76)
        #expect(track.cues[1].wordRange == track.original[1].wordRange)
        #expect(track.move(.start, by: .nan, at: 1) == false)
    }

    @Test func restoreCannotMoveOneCaptionOverAnother() {
        var track = draft
        #expect(track.move(.end, by: -0.15, at: 0) == true)
        #expect(track.move(.start, by: -0.5, at: 1) == true)
        #expect(track.restore(0) == false)
        #expect(track.restore(1) == true)
        #expect(track.restore(0) == true)
        #expect(!track.dirty)
    }

    @Test func highlightAndSearchFollowTheWrappedText() throws {
        var track = draft
        #expect(track.matches("come COME") == [0])
        #expect(track.matches("now") == [0])
        #expect(track.matches("   ") == [0, 1])
        #expect(track.matches("nonexistent").isEmpty)
        let range = try #require(track.highlight(in: 0, words: words, at: 0.31))
        #expect(track.cues[0].text[range] == "come")
        #expect(track.highlight(in: 0, words: words, at: 0.245) == nil)
        track.edit(0, text: "Changed")
        #expect(track.highlight(in: 0, words: words, at: 0.31) == nil)
        #expect(track.highlight(in: 9, words: [], at: 0) == nil)
    }
}
