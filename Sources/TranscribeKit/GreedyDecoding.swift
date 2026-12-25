import Accelerate

/// The greedy loop of docs/model-contract.md section 3, equal to the reference's `generate` with its defaults:
///
/// 1. feed the prompt at positions 0 ..< prompt.count, keeping only the last logits (`TokenDecoder.prompt`: one
///    step per token, or one call for all of them where the decoder has such a function);
/// 2. take the argmax; if it is end-of-text, stop; otherwise append it, and stop if the sequence (prompt plus
///    output) has reached `maximumSequenceLength`, or the output has reached `maximumNewTokens`, or (with a
///    `repetitionStop`) the output ends in a repetition loop;
/// 3. feed that token at the next position and go to 2.
///
/// The two optional stops only ever end the loop earlier: the tokens produced are always a prefix of what the
/// plain loop produces. Cancellation of the current task is checked before every step.
package struct GreedyDecoding {
    package struct Result: Equatable, Sendable {
        /// The generated ids, without the end-of-text token.
        package var tokens: [Int]
        /// Whether a length limit, not end-of-text, ended generation.
        package var reachedLimit: Bool
        /// Decoder calls made.
        package var steps: Int
        /// Whether the repetition stop ended generation (`tokens` then ends in the repeats).
        package var repetitionDetected = false

        /// Whether generation ended with the model's end-of-text token.
        package var endedWithEndOfText: Bool { !reachedLimit && !repetitionDetected }
    }

    package let endOfText: Int
    /// Longest sequence, prompt included (the reference's `max_length`, 512, which is also the cache size).
    package let maximumSequenceLength: Int
    /// Most tokens to generate, end-of-text not counted; nil for no limit beyond `maximumSequenceLength`.
    package let maximumNewTokens: Int?
    /// Ends generation when the output falls into a loop; nil for none.
    package let repetitionStop: RepetitionStop?

    package init(endOfText: Int, maximumSequenceLength: Int, maximumNewTokens: Int?,
                 repetitionStop: RepetitionStop? = nil) {
        precondition(maximumNewTokens.map { $0 > 0 } ?? true, "maximumNewTokens must be positive")
        self.endOfText = endOfText
        self.maximumSequenceLength = maximumSequenceLength
        self.maximumNewTokens = maximumNewTokens
        self.repetitionStop = repetitionStop
    }

    /// Runs the loop. `onToken` is called with the output length after each appended token.
    package func run(_ decoder: some TokenDecoder, prompt: [Int], onToken: (Int) -> Void = { _ in }) throws -> Result {
        precondition(!prompt.isEmpty && prompt.count < maximumSequenceLength,
                     "a prompt of \(prompt.count) tokens leaves no room in \(maximumSequenceLength)")
        try Task.checkCancellation()
        var (next, steps) = try decoder.prompt(prompt, Argmax.index)
        var output: [Int] = []
        while true {
            if next == endOfText {
                return Result(tokens: output, reachedLimit: false, steps: steps)
            }
            output.append(next)
            onToken(output.count)
            if let repetitionStop, repetitionStop.endsInRepetition(output) {
                return Result(tokens: output, reachedLimit: false, steps: steps, repetitionDetected: true)
            }
            if prompt.count + output.count >= maximumSequenceLength || output.count == maximumNewTokens {
                return Result(tokens: output, reachedLimit: true, steps: steps)
            }
            try Task.checkCancellation()
            next = try decoder.step(token: next, position: prompt.count + output.count - 1, Argmax.index)
            steps += 1
        }
    }
}

/// The repetition stop (docs/model-contract.md, section 3): a sequence is in a loop when it ends in
/// - `repeats` consecutive copies of the same group of 1 to `maximumGroupLength` tokens. With the defaults (8 and 8) it
///   was found to fire on none of 232 normal transcripts and on both loops it met; or
/// - `longRepeats` copies of a group of up to `maximumLongGroupLength` tokens: a whole sentence over and over. In 12,892
///   stored transcripts, three copies of a group longer than 8 tokens came up in loops only.
package struct RepetitionStop: Sendable, Equatable {
    package var maximumGroupLength: Int
    package var repeats: Int
    package var maximumLongGroupLength: Int
    package var longRepeats: Int

    package init(maximumGroupLength: Int = 8, repeats: Int = 8, maximumLongGroupLength: Int = 60, longRepeats: Int = 4) {
        precondition(maximumGroupLength >= 1 && repeats >= 2 && longRepeats >= 2, "invalid repetition stop")
        self.maximumGroupLength = maximumGroupLength
        self.repeats = repeats
        self.maximumLongGroupLength = maximumLongGroupLength
        self.longRepeats = longRepeats
    }

    /// Whether `tokens` ends in a loop.
    package func endsInRepetition(_ tokens: [Int]) -> Bool {
        let n = tokens.count
        for length in 1 ... max(maximumGroupLength, maximumLongGroupLength) {
            let copies = length <= maximumGroupLength ? repeats : longRepeats
            guard n >= length * copies else { continue }
            // The last length * copies tokens are `copies` copies of one group exactly when each equals the token
            // `length` places after it, up to the end.
            var repeated = true
            for i in (n - length * copies) ..< (n - length) where tokens[i] != tokens[i + length] {
                repeated = false
                break
            }
            if repeated { return true }
        }
        return false
    }
}

/// The index of the largest logit.
package enum Argmax {
    /// The first index of the largest value, as `torch.argmax` picks on a tie, found with vDSP.
    /// - Throws: `TranscriptionError.predictionFailed` when the values hold a NaN or an infinity, which no
    ///   working model produces and which make an argmax meaningless.
    package static func index(_ values: UnsafeBufferPointer<Float>) throws -> Int {
        precondition(!values.isEmpty, "argmax of no values")
        var maximum: Float = 0
        var index: vDSP_Length = 0
        vDSP_maxvi(values.baseAddress!, 1, &maximum, &index, vDSP_Length(values.count))
        // A NaN anywhere makes the sum NaN; an infinity makes it infinite or NaN.
        guard vDSP.sum(values).isFinite else {
            throw TranscriptionError.predictionFailed(model: "TextDecoder", reason: "non-finite logits")
        }
        return Int(index)
    }
}
