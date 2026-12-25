import Foundation

/// A chunk in which the model fell into a loop is transcribed again in two halves: with other audio around it the model
/// rarely loops at the same place, and otherwise everything said after the loop began would be lost.
extension TranscriptionEngine {
    /// Whether a guard ended the chunk in a loop. (A limit the caller set is no loop.)
    static func looped(_ chunk: ChunkTranscription, _ options: TranscriptionOptions) -> Bool {
        chunk.repetitionDetected || (chunk.reachedTokenLimit && options.maximumTokensPerChunk == nil)
    }

    /// Whether `options` allow a second try: the loops are looked for, and no text is given that covers the beginning of
    /// the audio (`LiveTranscription` then tries again without it).
    static func triesAgain(_ options: TranscriptionOptions) -> Bool {
        options.stopsRepetitionLoops && options.precedingTokens.isEmpty
    }

    /// `transcription` with the chunks that looped transcribed in halves, where neither half loops. Its chunks are as they
    /// were decoded, before `ChunkOverlap`.
    func secondTry(_ transcription: Transcription, of item: BatchItem) throws -> Transcription {
        let start = ContinuousClock.now
        var transcription = transcription
        var options = item.options
        options.progress = nil
        let samples = try item.samples()
        for index in transcription.chunks.indices where Self.looped(transcription.chunks[index], options) {
            let range = transcription.chunks[index].sampleRange
            guard range.upperBound <= samples.count, let halves = Self.halves(of: samples, in: range) else { continue }
            let results = try halves.map { half in
                try transcribeOnce(BatchItem(options: options) { Array(samples[half]) }).get()
            }
            for result in results { transcription.timings.addWork(of: result.timings) }
            guard results.allSatisfy({ $0.chunks.count == 1 && !Self.looped($0.chunks[0], options) }) else { continue }
            let parts = zip(halves, results).map { half, result in
                ChunkTranscription(sampleRange: half, text: result.chunks[0].text, tokenIDs: result.chunks[0].tokenIDs,
                                   reachedTokenLimit: false)
            }
            let tokens = ChunkOverlap.resolve(parts, tokenizer: tokenizer).flatMap(\.tokenIDs)
            transcription.chunks[index] = ChunkTranscription(sampleRange: range, text: tokenizer.decode(tokens),
                                                             tokenIDs: tokens, reachedTokenLimit: false)
        }
        transcription = joined(transcription)
        transcription.timings.total += start.duration(to: .now).seconds
        return transcription
    }

    /// Two overlapping parts of `range`, cut at the quietest point near its middle; nil when it is too short to divide.
    static func halves(of samples: [Float], in range: Range<Int>) -> [Range<Int>]? {
        let second = AudioFormat.sampleRate
        guard range.count >= 4 * second else { return nil }
        let middle = range.lowerBound + range.count / 2, search = min(5 * second, range.count / 4) / 2
        let window = AudioChunker().energyWindowLength
        let cut = samples.withUnsafeBufferPointer {
            AudioChunker.quietestWindowStart($0, from: middle - search, to: middle + search, windowLength: window)
        }
        let overlap = min(8 * second, range.count / 4) / 2
        return [range.lowerBound ..< cut + overlap, cut - overlap ..< range.upperBound]
    }

    /// The chunks without their overlap, and their texts joined.
    func joined(_ transcription: Transcription) -> Transcription {
        var transcription = transcription
        transcription.chunks = ChunkOverlap.resolve(transcription.chunks, tokenizer: tokenizer)
        transcription.text = ChunkJoining.join(transcription.chunks.map(\.text), language: transcription.language)
        transcription.unprocessedText = transcription.text
        return transcription
    }
}

private extension TranscriptionTimings {
    mutating func addWork(of other: TranscriptionTimings) {
        features += other.features
        encoder += other.encoder
        crossKV += other.crossKV
        decoding += other.decoding
        detokenization += other.detokenization
        decoderSteps += other.decoderSteps
        generatedTokens += other.generatedTokens
    }
}
