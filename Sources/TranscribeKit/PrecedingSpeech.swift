import Foundation

/// What was said just before: its audio and the text it became, which a `LiveTranscription` goes on from
/// (`LiveTranscription(after:)`).
///
/// Dictation that ends a turn at every short pause cuts sentences in half, and the model hears the second half without
/// the first. With the speech before it, the model hears both and writes only what is new.
package struct PrecedingSpeech: Sendable {
    package struct Segment: Sendable {
        /// The audio at 16 kHz.
        package var samples: [Float]
        /// The tokens the model wrote for it.
        package var tokens: [Int]

        package init(samples: [Float], tokens: [Int]) {
            self.samples = samples
            self.tokens = tokens
        }
    }

    /// The most audio, in seconds, that is transcribed at once with what came before it: under the model's 35 s, so
    /// that it stays one chunk.
    package static let longest: TimeInterval = 34

    /// In the order they were said, without gaps.
    package private(set) var segments: [Segment] = []

    package init() {}

    /// Adds a segment and forgets what is too long ago to be used.
    package mutating func append(_ segment: Segment) {
        segments.append(segment)
        segments = last(Self.longest)
    }

    /// The latest segments that together last at most `seconds`.
    package func last(_ seconds: TimeInterval) -> [Segment] {
        var room = Int(seconds * Double(AudioFormat.sampleRate))
        return Array(segments.reversed().prefix { segment in
            room -= segment.samples.count
            return room >= 0
        }.reversed())
    }
}

/// A transcriber that can go on from what was said before.
package protocol ContinuingTranscriber: SegmentTranscriber {
    /// The transcript of `samples` (mono, 16 kHz), which follow `preceding` without a gap. The two together last at most
    /// `PrecedingSpeech.longest` seconds.
    func transcribeSegment(_ samples: [Float], after preceding: [PrecedingSpeech.Segment], options: TranscriptionOptions)
        async throws -> ContinuedText
}

/// The text of a segment that may follow others.
package struct ContinuedText: Sendable, Equatable {
    package var text: String
    package var tokens: [Int]
    /// Whether the text goes on in the sentence before it, whose final mark was then premature.
    package var continuesSentence: Bool
    /// Whether a guard ended the text early (a loop, the token limit). It then does not cover its audio, and nothing
    /// may go on from it: the loop would go on too.
    package var isCutOff: Bool

    package init(text: String, tokens: [Int], continuesSentence: Bool = false, isCutOff: Bool = false) {
        self.text = text
        self.tokens = tokens
        self.continuesSentence = continuesSentence
        self.isCutOff = isCutOff
    }
}

extension Transcriber: ContinuingTranscriber {
    package func transcribeSegment(_ samples: [Float], after preceding: [PrecedingSpeech.Segment],
                                   options: TranscriptionOptions) async throws -> ContinuedText {
        // The final mark of the text before is left for the model to write again, or not: a pause made it, and only what
        // follows tells whether the sentence had ended.
        let written = preceding.flatMap(\.tokens)
        let kept = Array(written[..<(written.lastIndex { !tokenizer.isMark($0) }.map { $0 + 1 } ?? 0)])
        guard !kept.isEmpty else {
            let result = try await transcribe(samples: samples, options: options)
            return ContinuedText(text: result.text, tokens: result.chunks.flatMap(\.tokenIDs), isCutOff: result.isCutOff)
        }
        var options = options
        options.precedingTokens = kept
        let result = try await transcribe(samples: preceding.flatMap(\.samples) + samples, options: options)
        // A loop, perhaps the earlier text's doing: again without it.
        if result.isCutOff { return try await transcribeSegment(samples, after: [], options: options.with(precedingTokens: [])) }
        let tokens = result.chunks.flatMap(\.tokenIDs)
        let new = Array(tokens.drop { tokenizer.isMark($0) })
        return ContinuedText(text: tokenizer.decode(new), tokens: new,
                             continuesSentence: !new.isEmpty && new.count == tokens.count && kept.count < written.count)
    }
}

private extension TranscriptionOptions {
    func with(precedingTokens: [Int]) -> TranscriptionOptions {
        var options = self
        options.precedingTokens = precedingTokens
        return options
    }
}

private extension Transcription {
    var isCutOff: Bool { chunks.contains { $0.reachedTokenLimit || $0.repetitionDetected } }
}
