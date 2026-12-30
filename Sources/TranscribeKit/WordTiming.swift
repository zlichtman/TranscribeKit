import Foundation

/// One word, or one tokenizer piece in Japanese and Chinese. Both times are in seconds
/// from the beginning of the recording, including for words in later chunks.
public struct WordTimestamp: Sendable, Hashable, Encodable {
    public let text: String
    public let start: TimeInterval
    public let end: TimeInterval
    /// The word with its preceding space, if any, and any nearby untimed punctuation.
    public let caption: String
}

/// Word times for the text before any post-processing.
public struct WordAlignment: Sendable, Hashable, Encodable {
    public let words: [WordTimestamp]
    /// Zero-based chunk indices where the boundary head could not place every word at
    /// least 60 ms apart. These words keep their coarser CTC times.
    public let ctcOnlyChunks: [Int]
}

/// Both dynamic programs work in 10 ms feature frames. Each one is bounded by one chunk.
enum WordTiming {
    /// Logits are in time order, one row per encoder frame. Each row holds just the blank
    /// and the target labels in transcript order, including duplicates. A log-softmax
    /// would subtract the same constant from every path through a frame.
    static func labelSpans(labels: [Int], frames: Int, scores: [Float]) throws -> [Range<Int>] {
        guard !labels.isEmpty else { return [] }
        let rows = (frames + 7) / 8
        let repeats = zip(labels, labels.dropFirst()).count(where: { $0 == $1 })
        let required = labels.count + repeats
        let split = required > rows ? 2 : 1
        let step = 8 / split
        // A final partial frame can be shorter than one half. Don't align a word into padding.
        let count = (frames + step - 1) / step
        guard required <= count else {
            throw TranscriptionError.invalidOptions(reason:
                "audio too short to align \(labels.count) labels with \(repeats) repeated pairs")
        }
        guard scores.count == rows * (labels.count + 1), scores.allSatisfy(\.isFinite) else {
            throw TranscriptionError.predictionFailed(model: "WordAligner", reason: "invalid CTC logits")
        }

        // Even states are blank. Odd states emit one label. Each frame may stay, advance
        // one state, or skip the intervening blank between two *different* labels.
        let width = labels.count * 2 + 1
        var previous = [Double](repeating: -.infinity, count: width)
        var current = previous
        var back = [UInt8](repeating: 0, count: count * width)
        previous[0] = 0
        for frame in 0 ..< count {
            if frame.isMultiple(of: 32) { try Task.checkCancellation() }
            let row = frame / split * (labels.count + 1)
            for state in 0 ..< width {
                let label = state / 2
                let blank = state.isMultiple(of: 2)
                var best = previous[state]
                var move: UInt8 = 0
                if state > 0, previous[state - 1] > best {
                    best = previous[state - 1]
                    move = 1
                }
                if !blank, label > 0, labels[label] != labels[label - 1], previous[state - 2] > best {
                    best = previous[state - 2]
                    move = 2
                }
                current[state] = best + Double(scores[row + (blank ? 0 : label + 1)])
                back[frame * width + state] = move
            }
            swap(&previous, &current)
        }
        var state = previous[width - 1] > previous[width - 2] ? width - 1 : width - 2
        var spans = [Range<Int>](repeating: 0 ..< 0, count: labels.count)
        for frame in (0 ..< count).reversed() {
            if !state.isMultiple(of: 2) {
                let index = state / 2
                let end = max(spans[index].upperBound, (frame + 1) * step)
                spans[index] = frame * step ..< end
            }
            state -= Int(back[frame * width + state])
        }
        return spans
    }

    /// Pick the joint best sequence of starts and ends, rather than moving boundaries
    /// independently and risking overlap. A running maximum keeps each search linear in
    /// the 97 candidate positions. Nil means no feasible placement, so keep CTC times.
    static func refine(_ anchors: [Range<Int>], logits: [Float]) throws -> [Range<Int>]? {
        guard !anchors.isEmpty else { return [] }
        guard !logits.isEmpty, logits.count.isMultiple(of: 2), logits.allSatisfy(\.isFinite) else {
            throw TranscriptionError.predictionFailed(model: "WordAligner", reason: "invalid boundary logits")
        }
        let frames = logits.count / 2
        guard 6 * anchors.count <= frames else { return nil }
        // log(sigmoid(x)), stable for either sign. The last frame scores the endpoint too.
        let scores = logits.map { value in
            let x = Double(value)
            return min(0, x) - log1p(exp(-abs(x)))
        }
        var previous: [Double] = []
        var back: [(low: Int, positions: [Int])] = []
        let bounds = anchors.flatMap { [$0.lowerBound, $0.upperBound] }
        for (index, anchor) in bounds.enumerated() {
            let kind = index % 2
            let low = max(0, anchor - 48), high = min(frames, anchor + 48)
            guard low <= high else { return nil }
            var current: [Double] = [], positions: [Int] = []
            let previousLow = back.last?.low ?? 0
            var next = 0, bestPosition = 0
            var best: Double = index == 0 ? 0 : -.infinity
            for position in low ... high {
                let latest = position - (kind == 1 ? 6 : 0)
                while next < previous.count, previousLow + next <= latest {
                    if previous[next] >= best {
                        best = previous[next]
                        bestPosition = previousLow + next
                    }
                    next += 1
                }
                let score = scores[min(position, frames - 1) * 2 + kind]
                current.append(best + score - 0.05 * Double(abs(position - anchor)))
                positions.append(bestPosition)
            }
            guard best.isFinite else { return nil }
            back.append((low, positions))
            previous = current
        }
        guard let best = previous.max(), best.isFinite, let offset = previous.firstIndex(of: best) else { return nil }
        var position = back[back.count - 1].low + offset
        var result = anchors
        for index in anchors.indices.reversed() {
            let end = back[index * 2 + 1], start = back[index * 2]
            let first = end.positions[position - end.low]
            result[index] = first ..< position
            position = start.positions[first - start.low]
        }
        return result
    }

    static func align(_ targets: [AlignmentTarget], frames: Int, scores: [Float], boundaries: [Float],
                      sampleOffset: Int) throws -> (words: [WordTimestamp], ctcOnly: Bool) {
        let labels = targets.flatMap(\.labels)
        let spans = try labelSpans(labels: labels, frames: frames, scores: scores)
        var index = 0
        let anchors = targets.map { target -> Range<Int> in
            let start = spans[index].lowerBound
            index += target.labels.count
            return start ..< spans[index - 1].upperBound
        }
        let refined = try refine(anchors, logits: boundaries)
        func time(_ frame: Int) -> TimeInterval {
            Double(sampleOffset + min(frame, frames) * FeatureExtractor.hopLength) / Double(AudioFormat.sampleRate)
        }
        let words = zip(targets, refined ?? anchors).map { target, span in
            WordTimestamp(text: target.text, start: time(span.lowerBound), end: time(span.upperBound), caption: target.caption)
        }
        return (words, refined == nil)
    }
}
