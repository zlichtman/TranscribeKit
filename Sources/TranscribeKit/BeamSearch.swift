import Accelerate
import Foundation

/// Decodes several candidate texts of one chunk side by side. `BeamSearch` is written against this, so that it can be
/// tested without a model.
package protocol BeamDecoder: AnyObject {
    /// The most candidates at once.
    var width: Int { get }
    /// The most tokens a text can have, the prompt included.
    var capacity: Int { get }

    /// Feeds the prompt and passes the logits after its last token to `body`, valid only during the call.
    func prompt<R>(_ tokens: [Int], _ body: (UnsafeBufferPointer<Float>) throws -> R) throws -> R

    /// The next candidates: number `i` goes on from the present candidate `parents[i]` with `tokens[i]` at `position`.
    /// `body` gets each new candidate's number and the logits after its token, valid only during the call.
    func step(parents: [Int], tokens: [Int], position: Int, _ body: (Int, UnsafeBufferPointer<Float>) throws -> Void) throws
}

/// Decoding with a word list: a beam search whose score is the model's log probability plus `strength` for every letter
/// of credit from the list (`WordList`).
///
/// Greedy decoding cannot use a list well. The model's first guess at the start of a name is often wrong, and only some
/// tokens later is it clear that the name fits the audio better. So several texts are kept side by side.
///
/// The greedy text is always one of them, and it is the result unless the search's best text has more credit from the
/// list, or the greedy text runs into a repetition loop. A list therefore changes only the chunks in which it finds a
/// word: without that rule the search also rewrote others, now and then for the worse ("But then I think we can apply a
/// little." became "But.").
package struct BeamSearch {
    package let words: WordList
    /// Log probability (natural) a letter of credit is worth.
    package let strength: Double
    package let endOfText: Int
    package let maximumSequenceLength: Int
    package let maximumNewTokens: Int?
    package let repetitionStop: RepetitionStop?

    package init(words: WordList, strength: Double, endOfText: Int, maximumSequenceLength: Int, maximumNewTokens: Int?,
                 repetitionStop: RepetitionStop? = nil) {
        self.words = words
        self.strength = strength
        self.endOfText = endOfText
        self.maximumSequenceLength = maximumSequenceLength
        self.maximumNewTokens = maximumNewTokens
        self.repetitionStop = repetitionStop
    }

    private struct Text {
        var tokens: [Int] = []
        var logProbability = 0.0
        var standing = WordList.Standing()
        var isGreedy = false
        var score = 0.0
    }

    private struct Candidate {
        let parent: Int
        let token: Int
        let logProbability: Double
        let standing: WordList.Standing
        let isGreedy: Bool
        let score: Double
    }

    /// Runs the search. Nil when the texts outgrew the decoder's `capacity` (decode the chunk another way).
    package func run(_ decoder: some BeamDecoder, prompt: [Int], onToken: (Int) -> Void = { _ in }) throws -> GreedyDecoding.Result? {
        precondition(!prompt.isEmpty && prompt.count < min(maximumSequenceLength, decoder.capacity) && decoder.width > 1)
        try Task.checkCancellation()
        var texts = [Text(isGreedy: true)]
        /// The best text that has ended, and the greedy text once it has ended or was stopped.
        var ended: Text?
        var greedy: GreedyDecoding.Result?
        var greedyCredit = 0.0
        var steps = 1
        var scratch: [Float] = []
        var candidates: [Candidate] = []
        /// The result, when nothing still open can change it.
        func result(bestOpen: Double) -> GreedyDecoding.Result? {
            guard var greedy, ended.map({ $0.score >= bestOpen }) ?? (bestOpen == -.infinity) else { return nil }
            greedy.steps = steps
            guard let ended, ended.standing.credit > greedyCredit || greedy.repetitionDetected else { return greedy }
            return GreedyDecoding.Result(tokens: ended.tokens, reachedLimit: false, steps: steps)
        }
        try decoder.prompt(prompt) { try collect(from: texts[0], number: 0, logits: $0, width: decoder.width, scratch: &scratch, into: &candidates) }
        while true {
            candidates.sort { $0.score > $1.score }
            var next: [Text] = [], parents: [Int] = []
            var seatsForOthers = decoder.width - (greedy == nil ? 1 : 0)
            for candidate in candidates {
                if !candidate.isGreedy, seatsForOthers == 0 { continue }
                var text = Text(tokens: texts[candidate.parent].tokens, logProbability: candidate.logProbability,
                                standing: candidate.standing, isGreedy: candidate.isGreedy, score: candidate.score)
                if candidate.token == endOfText {
                    if text.score > ended?.score ?? -.infinity { ended = text }
                    if text.isGreedy {
                        greedy = GreedyDecoding.Result(tokens: text.tokens, reachedLimit: false, steps: steps)
                        greedyCredit = text.standing.credit
                    }
                    continue
                }
                text.tokens.append(candidate.token)
                if let repetitionStop, repetitionStop.endsInRepetition(text.tokens) {
                    if text.isGreedy {
                        greedy = GreedyDecoding.Result(tokens: text.tokens, reachedLimit: false, steps: steps, repetitionDetected: true)
                    }
                    continue
                }
                if !text.isGreedy { seatsForOthers -= 1 }
                next.append(text)
                parents.append(candidate.parent)
            }
            // An open text may be in the middle of a listed word: what the rest of the word can earn counts for it.
            let bestOpen = next.map { $0.score + strength * words.creditAhead(of: $0.standing) }.max() ?? -.infinity
            if let result = result(bestOpen: bestOpen) { return result }
            let count = texts[0].tokens.count + 1  // every open text has the same length
            onToken(count)
            let length = prompt.count + count
            if length >= maximumSequenceLength || count == maximumNewTokens {
                if greedy == nil, let text = next.first(where: \.isGreedy) {
                    greedy = GreedyDecoding.Result(tokens: text.tokens, reachedLimit: true, steps: steps)
                    greedyCredit = words.end(text.standing).credit
                }
                return result(bestOpen: -.infinity)
            }
            guard length <= decoder.capacity else { return nil }
            try Task.checkCancellation()
            texts = next
            candidates.removeAll(keepingCapacity: true)
            try decoder.step(parents: parents, tokens: texts.map { $0.tokens[count - 1] }, position: length - 1) { number, logits in
                try collect(from: texts[number], number: number, logits: logits, width: decoder.width, scratch: &scratch, into: &candidates)
            }
            steps += 1
        }
    }

    /// Adds a text's candidates: its most probable tokens, and every token that takes it along a listed word.
    private func collect(from text: Text, number: Int, logits: UnsafeBufferPointer<Float>, width: Int, scratch: inout [Float],
                         into candidates: inout [Candidate]) throws {
        let count = logits.count
        // The greedy text goes on with the token `GreedyDecoding` takes, ties included.
        let first = try Argmax.index(logits)
        let maximum = logits[first]
        if scratch.count != count { scratch = [Float](repeating: 0, count: count) }
        vDSP.add(-maximum, logits, result: &scratch)
        vForce.exp(scratch, result: &scratch)
        let normalizer = Double(maximum) + log(Double(vDSP.sum(scratch)))

        // Four times the width: tokens that keep or lose credit are few enough to leave the best `width` among them.
        let wanted = min(4 * width, count)
        var top: [(token: Int, logit: Float)] = []
        top.reserveCapacity(wanted + 1)
        var least = -Float.infinity
        for token in 0 ..< count where logits[token] > least {
            let place = top.firstIndex { $0.logit < logits[token] } ?? top.count
            top.insert((token, logits[token]), at: place)
            if top.count > wanted { top.removeLast() }
            if top.count == wanted { least = top[wanted - 1].logit }
        }
        func add(_ token: Int) {
            let standing = token == endOfText ? words.end(text.standing) : words.advance(text.standing, token: token)
            let logProbability = text.logProbability + Double(logits[token]) - normalizer
            candidates.append(Candidate(parent: number, token: token, logProbability: logProbability, standing: standing,
                                        isGreedy: text.isGreedy && token == first,
                                        score: logProbability + strength * standing.credit))
        }
        for (token, _) in top { add(token) }
        for token in words.continuations(of: text.standing) where token < count && !top.contains(where: { $0.token == token }) {
            add(token)
        }
    }
}
