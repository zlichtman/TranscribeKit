import Foundation

/// One subtitle and the range of WordAlignment.words that it covers. Edit the text
/// before rendering to make corrections without changing the original word times.
public struct SubtitleCue: Sendable, Hashable {
    public let start: TimeInterval
    public let end: TimeInterval
    public let wordRange: Range<Int>
    public var text: String

    /// Move the caption without shifting the original word timestamps. The interval must
    /// have a positive duration at millisecond precision. Check adjacent cues when editing a track.
    public func retimed(start: TimeInterval, end: TimeInterval) throws -> SubtitleCue {
        guard start >= 0, end.isFinite, end * 1000 < Double(Int.max),
              (start * 1000).rounded() < (end * 1000).rounded() else {
            throw TranscriptionError.invalidOptions(reason: "a subtitle needs a nonnegative start and a later end")
        }
        return SubtitleCue(start: start, end: end, wordRange: wordRange, text: text)
    }
}

/// UTF-8 subtitle files with millisecond timestamps.
public enum SubtitleFormat: String, CaseIterable, Sendable {
    case srt, vtt

    public func render(_ cues: [SubtitleCue]) -> String {
        var output = self == .vtt ? "WEBVTT\n\n" : ""
        var number = 0
        for cue in cues {
            // A blank line would prematurely terminate the cue. Treat all input as plain text.
            let text = cue.text.split(whereSeparator: \.isNewline)
                .map { $0.trimmingCharacters(in: .whitespaces) }
                .filter { !$0.isEmpty }
                .joined(separator: "\n")
            guard !text.isEmpty else { continue }
            number += 1
            if self == .srt { output += "\(number)\n" }
            output += "\(timestamp(cue.start)) --> \(timestamp(cue.end))\n\(escaped(text))\n\n"
        }
        return output
    }

    /// WebVTT decodes character references. SubRip has none, and players show "&amp;" as it stands, so its text stays
    /// as written but for the arrow that marks a timing line.
    private func escaped(_ text: String) -> String {
        switch self {
        case .srt:
            text.replacingOccurrences(of: "-->", with: "->")
        case .vtt:
            text.replacingOccurrences(of: "&", with: "&amp;")
                .replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;")
        }
    }

    private func timestamp(_ time: TimeInterval) -> String {
        let ms = Int((time * 1000).rounded())
        let clock = String(format: "%02d:%02d:%02d", ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60)
        return clock + (self == .srt ? "," : ".") + String(format: "%03d", ms % 1000)
    }
}

extension WordAlignment {
    /// Group words at sentence ends and pauses, balancing two lines when one won't do.
    /// A single long word is kept intact. Start and end times are the outer word times.
    public var subtitles: [SubtitleCue] {
        guard !words.isEmpty else { return [] }
        let widths = words.map { Self.width($0.caption) }
        let spaces = words.map { $0.caption.hasPrefix(" ") ? 1 : 0 }
        var sums = [0]
        for width in widths { sums.append(sums.last! + width) }
        func width(_ range: Range<Int>) -> Int {
            sums[range.upperBound] - sums[range.lowerBound] - spaces[range.lowerBound]
        }
        // Find the best sequence of cues from each word to the end. A pause of at
        // least 700 ms always ends a cue. Otherwise prefer punctuation and avoid
        // a short orphan at the end of a phrase.
        var costs = [Double](repeating: .infinity, count: words.count + 1)
        costs[words.count] = 0
        var cuts = [(end: Int, wrap: Int?)](repeating: (0, nil), count: words.count)
        for first in words.indices.reversed() {
            for last in first ..< words.count {
                let end = last + 1
                let duration = words[last].end - words[first].start
                let length = width(first ..< end)
                if first != last && (duration > 6 || length > 85) { break }
                var wrap: Int?
                if length > 42 && first != last {
                    var imbalance = Int.max
                    for at in (first + 1) ..< end {
                        let left = width(first ..< at), right = width(at ..< end)
                        if left <= 42, right <= 42, abs(left - right) < imbalance {
                            imbalance = abs(left - right)
                            wrap = at
                        }
                    }
                    if wrap == nil { break }
                }
                let gap = end < words.count ? words[end].start - words[last].end : .infinity
                let ending = words[last].caption.last ?? " "
                let sentence = ".!?。！？؟".contains(ending)
                let phrase = ",;:，、；،".contains(ending)
                let penalty = gap >= 0.7 || sentence ? 0.0 : (gap >= 0.25 || phrase ? 0.6 : 2.0)
                // Prefer a balanced pair of cues over a full one and a two-word orphan.
                let shortfall = max(0, 2.4 - duration)
                let cost = costs[end] + 1 + penalty + shortfall * shortfall * 0.5
                if cost < costs[first] {
                    costs[first] = cost
                    cuts[first] = (end, wrap)
                }
                if gap >= 0.7 || sentence { break }
            }
        }
        func line(_ range: Range<Int>) -> String {
            words[range].map(\.caption).joined().trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var cues: [SubtitleCue] = []
        var first = 0
        while first < words.count {
            let (end, wrap) = cuts[first]
            let text = wrap.map { line(first ..< $0) + "\n" + line($0 ..< end) } ?? line(first ..< end)
            cues.append(SubtitleCue(start: words[first].start, end: words[end - 1].end, wordRange: first ..< end, text: text))
            first = end
        }
        return cues
    }

    private static func width(_ text: String) -> Int {
        text.reduce(0) { total, character in
            switch character.unicodeScalars.first!.value {
            case 0x2E80 ... 0x9FFF, 0xAC00 ... 0xD7AF, 0xF900 ... 0xFAFF, 0xFF01 ... 0xFF60, 0x20000 ... 0x2FA1F:
                total + 2
            default: total + 1
            }
        }
    }
}
