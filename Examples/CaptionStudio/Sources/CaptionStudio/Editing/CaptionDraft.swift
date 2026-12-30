import Foundation
import TranscribeKit

/// Edits belong to a cue. The acoustic word times stay fixed so the preview can
/// highlight the same words even when a caption starts a little earlier.
struct CaptionDraft {
    enum Edge { case start, end }
    let original: [SubtitleCue]
    private(set) var cues: [SubtitleCue]
    private var saved: [SubtitleCue]
    let duration: Double
    var dirty: Bool { cues != saved }

    init(_ cues: [SubtitleCue] = [], duration: Double = 0) {
        self.cues = cues
        self.original = cues
        self.saved = cues
        self.duration = duration
    }

    mutating func markSaved() { saved = cues }

    mutating func edit(_ index: Int, text: String) {
        guard cues.indices.contains(index) else { return }
        cues[index].text = text
    }

    func matches(_ query: String) -> [Int] {
        func singleLine(_ text: String) -> String {
            text.split(whereSeparator: \.isWhitespace).joined(separator: " ")
        }
        let words = singleLine(query)
        guard !words.isEmpty else { return Array(cues.indices) }
        return cues.indices.filter { singleLine(cues[$0].text).localizedStandardContains(words) }
    }

    private func limits(_ index: Int) -> ClosedRange<Double> {
        let left = index == 0 ? 0 : cues[index - 1].end
        let right = index == cues.count - 1 ? duration : cues[index + 1].start
        return left ... right
    }

    /// Reserve at least 10 ms per caption, or its original length if shorter.
    /// Clamp either edge to neighboring captions, including off-grid chunk times.
    mutating func move(_ edge: Edge, by delta: Double, at index: Int) -> Bool {
        guard cues.indices.contains(index), delta.isFinite else { return false }
        let cue = cues[index]
        let interval = limits(index)
        let minimum = min(0.01, cue.end - cue.start)
        func shifted(_ x: Double) -> Double { ((x + delta) * 1000).rounded() / 1000 }
        let start = edge == .start ? max(interval.lowerBound, min(shifted(cue.start), cue.end - minimum)) : cue.start
        let end = edge == .end ? min(interval.upperBound, max(shifted(cue.end), cue.start + minimum)) : cue.end
        guard let moved = try? cue.retimed(start: start, end: end), moved != cue else { return false }
        cues[index] = moved
        return true
    }

    mutating func restore(_ index: Int) -> Bool {
        guard cues.indices.contains(index) else { return false }
        let interval = limits(index)
        let cue = original[index]
        guard interval.contains(cue.start), interval.contains(cue.end) else { return false }
        cues[index] = cue
        return true
    }

    /// Locate a spoken word in the already-wrapped display text, including repeated
    /// words and punctuation. Give up highlighting as soon as the user edits the text.
    func highlight(in index: Int, words: [WordTimestamp], at position: Double) -> Range<String.Index>? {
        guard cues.indices.contains(index), original[index].text == cues[index].text else { return nil }
        let cue = cues[index]
        guard position >= cue.start, position < cue.end, cue.wordRange.upperBound <= words.count else { return nil }
        var cursor = cue.text.startIndex
        for word in words[cue.wordRange] {
            if position < word.start { return nil }
            let token = word.caption.trimmingCharacters(in: .whitespacesAndNewlines)
            guard let range = cue.text.range(of: token, range: cursor ..< cue.text.endIndex) else { return nil }
            if position < word.end { return range }
            cursor = range.upperBound
        }
        return nil
    }
}
