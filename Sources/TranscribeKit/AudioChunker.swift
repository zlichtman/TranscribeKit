/// Splits long audio into chunks the encoder can take (at most 35 s), exactly where the reference does
/// (`CohereAsrFeatureExtractor.__call__` and `_split_audio_chunks_energy`, docs/model-contract.md section 4).
///
/// - Audio of at most `maxChunkSeconds - boundarySearchSeconds` (30 s) is one chunk (the reference's fast path).
/// - Longer audio of at most `maxChunkSeconds` (35 s) is also one chunk.
/// - Longer still, chunks are cut one after another: while more than `maxChunkSeconds` remain after the chunk
///   start, the cut is searched in the last `boundarySearchSeconds` before `start + maxChunkSeconds`. That span
///   is divided into windows of `energyWindowLength` samples starting every `energyWindowLength` samples
///   (the window that would end exactly at the span's end is not examined, as in the reference), and the cut
///   goes at the start of the window with the lowest RMS energy (the first one on a tie). The next chunk starts
///   at the cut; the last chunk runs to the end. Chunks do not overlap.
///
/// The energies are computed in float32 exactly as PyTorch sums them, so near-ties resolve as in the reference.
package struct AudioChunker: Hashable, Sendable {
    /// Samples per second of the audio to split.
    package static let sampleRate = AudioFormat.sampleRate

    /// Longest chunk, in seconds (`max_audio_clip_s`).
    package var maxChunkSeconds: Double
    /// Length of the span searched for a cut, in seconds (`overlap_chunk_second`).
    package var boundarySearchSeconds: Double
    /// Samples per energy window (`min_energy_window_samples`).
    package var energyWindowLength: Int

    /// The defaults are the reference's (and `frontend` in a variant's config.json).
    package init(maxChunkSeconds: Double = 35, boundarySearchSeconds: Double = 5, energyWindowLength: Int = 1600) {
        self.maxChunkSeconds = maxChunkSeconds
        self.boundarySearchSeconds = boundarySearchSeconds
        self.energyWindowLength = energyWindowLength
    }

    /// The chunks of `samples` (16 kHz mono) as ranges of sample indices, in order, covering all samples.
    /// Empty audio gives one empty chunk, as in the reference.
    ///
    /// With an `overlap` (in seconds; the reference has none) each chunk goes on for half of it past its cut, and the
    /// next one starts as much before the cut. No chunk is longer for it: the cuts are closer together.
    package func chunks(of samples: [Float], overlap: Double = 0) -> [Range<Int>] {
        precondition(energyWindowLength > 0 && maxChunkSeconds.isFinite && boundarySearchSeconds.isFinite,
                     "invalid chunker settings \(self)")
        let total = samples.count
        let fastPathSeconds = max(0, maxChunkSeconds - boundarySearchSeconds)
        if Double(total) / Double(Self.sampleRate) <= fastPathSeconds {
            return [0 ..< total]
        }
        // Python's round() rounds half to even.
        let chunkLength = max(1, Int((maxChunkSeconds * Double(Self.sampleRate)).rounded(.toNearestOrEven)))
        let searchLength = max(1, Int((boundarySearchSeconds * Double(Self.sampleRate)).rounded(.toNearestOrEven)))
        if total <= chunkLength {
            return [0 ..< total]
        }
        let half = Int(overlap / 2 * Double(Self.sampleRate))
        precondition(half >= 0 && 4 * half + searchLength < chunkLength, "an overlap of \(overlap) s")
        return samples.withUnsafeBufferPointer { waveform in
            var chunks: [Range<Int>] = []
            var start = 0
            while true {
                if start + chunkLength >= total {
                    chunks.append(start ..< total)
                    return chunks
                }
                // Here start + chunkLength < total, so the search span is never empty (the reference's
                // `search_end <= search_start` case cannot occur) and the cut is before the end.
                let searchEnd = start + chunkLength - half
                let searchStart = max(start, searchEnd - searchLength)
                let cut = max(start + 1, quietestWindowStart(waveform, from: searchStart, to: searchEnd))
                chunks.append(start ..< cut + half)
                start = cut - half
            }
        }
    }

    /// `_find_split_point_energy`: the start of the quietest window in `range`, or its midpoint when the range
    /// is no longer than one window.
    private func quietestWindowStart(_ waveform: UnsafeBufferPointer<Float>, from start: Int, to end: Int) -> Int {
        Self.quietestWindowStart(waveform, from: start, to: end, windowLength: energyWindowLength)
    }

    /// The reference's energy rule for any window length (live transcription uses it at the microphone's rate, with
    /// windows of the same duration): windows of `windowLength` samples start every `windowLength` samples from
    /// `start` (the one that would end exactly at `end` is not examined); the cut is the start of the window with
    /// the lowest RMS energy, the first on a tie, or the midpoint when the range is no longer than one window.
    package static func quietestWindowStart(_ waveform: UnsafeBufferPointer<Float>, from start: Int, to end: Int,
                                            windowLength energyWindowLength: Int) -> Int {
        let length = end - start
        if length <= energyWindowLength {
            return (start + end) / 2
        }
        var lowest = Float.infinity
        var quietest = start
        var squares = [Float](repeating: 0, count: energyWindowLength)
        for offset in stride(from: 0, to: length - energyWindowLength, by: energyWindowLength) {
            for i in 0 ..< energyWindowLength {
                let sample = waveform[start + offset + i]
                squares[i] = sample * sample
            }
            // torch.sqrt(torch.mean(window * window)) in float32: the mean is the sum divided by the count.
            let energy = (TorchSum.sum(squares) / Float(energyWindowLength)).squareRoot()
            if energy < lowest {
                lowest = energy
                quietest = start + offset
            }
        }
        return quietest
    }
}
