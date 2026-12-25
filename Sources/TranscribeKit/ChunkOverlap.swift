import Foundation

/// Puts chunks that overlap (`TranscriptionOptions.chunkOverlap`) together: two neighbours heard the same speech around
/// the cut, so the end of one text and the start of the next share a run of tokens. The first keeps its text up to the
/// middle of that run, the second goes on from there, and each writes the cut's surroundings with speech on both sides.
///
/// Measured on 354 recordings cut near their middle: with 8 s of overlap every pair shares 6 tokens or more, but for one
/// with a short word and one with silence around the cut.
package enum ChunkOverlap {
    /// `chunks` without their overlap: ranges that meet at the cuts, and each token once.
    package static func resolve(_ chunks: [ChunkTranscription], tokenizer: Tokenizer) -> [ChunkTranscription] {
        resolve(chunks, startsWord: tokenizer.startsWord, decode: tokenizer.decode)
    }

    package static func resolve(_ chunks: [ChunkTranscription], startsWord: (Int) -> Bool, decode: ([Int]) -> String)
        -> [ChunkTranscription] {
        var chunks = chunks
        for next in chunks.indices.dropFirst() {
            let left = chunks[next - 1], right = chunks[next]
            let overlap = left.sampleRange.upperBound - right.sampleRange.lowerBound
            guard overlap > 0 else { continue }
            let cut = right.sampleRange.lowerBound + overlap / 2
            chunks[next - 1].sampleRange = left.sampleRange.lowerBound ..< cut
            chunks[next].sampleRange = cut ..< right.sampleRange.upperBound
            // Without a common run the two heard different speech, or none, around the cut: both texts stay whole.
            guard let seam = seam(left.tokenIDs, right.tokenIDs, shares: (share(of: left, in: overlap), share(of: right, in: overlap)),
                                  startsWord: startsWord) else { continue }
            chunks[next - 1].tokenIDs = Array(left.tokenIDs[..<seam.left])
            chunks[next].tokenIDs = Array(right.tokenIDs[seam.right...])
            for index in [next - 1, next] { chunks[index].text = decode(chunks[index].tokenIDs) }
        }
        return chunks
    }

    /// How many tokens of a chunk lie in an overlap of `overlap` samples if it speaks evenly.
    private static func share(of chunk: ChunkTranscription, in overlap: Int) -> Double {
        Double(chunk.tokenIDs.count) * Double(overlap) / Double(max(chunk.sampleRange.count, 1))
    }

    /// Where to leave `left` and enter `right`: around the middle of the longest run that the end of one and the start of
    /// the other share, at the start of a word. `shares` are the tokens of each that the overlap should hold: the run is
    /// searched there and somewhat beyond, since speech is not even, and where a text repeats itself they tell which of
    /// the repeats is the same speech.
    static func seam(_ left: [Int], _ right: [Int], shares: (Double, Double), startsWord: (Int) -> Bool) -> (left: Int, right: Int)? {
        let tail = min(left.count, Int((shares.0 * 1.5).rounded(.up)) + 12)
        let head = min(right.count, Int((shares.1 * 1.5).rounded(.up)) + 12)
        let offset = left.count - tail
        let expected = max((shares.0 + shares.1) / 2, 1)
        /// The run's length, and the tokens it leaves over between the two texts.
        var best = (length: 0, over: 0, left: 0, right: 0), bestScore = 0.0
        // Lengths of the common runs that end at the previous token of `left` and each token of `right`.
        var runs = [Int](repeating: 0, count: head + 1)
        for i in 0 ..< tail {
            for j in stride(from: head - 1, through: 0, by: -1) {
                runs[j + 1] = left[offset + i] == right[j] ? runs[j] + 1 : 0
                let length = runs[j + 1]
                guard length > 0 else { continue }
                // Laid over each other like this, the texts have so many tokens in common time.
                let common = Double(tail - i + j)
                let score = Double(length) / (1 + 2 * abs(common - expected) / expected)
                guard score > bestScore else { continue }
                bestScore = score
                best = (length, tail - 1 - i + j + 1 - length, offset + i + 1 - length, j + 1 - length)
            }
        }
        // A short run may be chance, unless the texts meet in it without a rest.
        guard best.length > 0, best.over == 0 || (best.length >= 3 && best.over <= 4 * best.length) else { return nil }
        let middle = (best.length + 1) / 2
        let nearest = (0 ... best.length).sorted { abs($0 - middle) < abs($1 - middle) }
        let taken = nearest.first { best.right + $0 == right.count || startsWord(right[best.right + $0]) } ?? middle
        return (best.left + taken, best.right + taken)
    }
}
