import Foundation
import TranscribeKit

/// Plays a recording into `LiveTranscription` as a microphone would, on a simulated clock: the audio arrives in
/// pieces, `step()` runs whenever `Settings.interval` of audio has passed, and with a turn rule a pause ends the
/// turn and the next one starts with a new `LiveTranscription`. Passes take no simulated time, so a replay is
/// deterministic and as fast as the model (in an app, a pass delays the next one by the time it takes).
package struct LiveReplay: Sendable {
    /// When a pause ends the turn.
    package enum TurnRule: String, Sendable, CaseIterable {
        /// Never: the whole recording is one turn.
        case one
        /// A dictation app's rule: how long a pause has to be depends on how the latest pass's text ends.
        case punctuation
        /// The same, but any text that does not trail off ends after the shortest pause.
        case short
    }

    /// The pauses, in seconds, and the least speech of a turn (the values of one dictation app).
    package struct Pauses: Sendable, Hashable {
        package var shortest = 0.8
        package var afterSentence = 1.6
        package var unpunctuated = 2.1
        package var unfinished = 2.8
        package var minimumSpeech = 0.09
        package init() {}
    }

    package struct Turn: Sendable, Equatable {
        package var text: String
        /// Where the turn starts and ends in the recording, in samples (silence included).
        package var range: Range<Int>
        package var passes: Int
    }

    package var pieceLength: Int
    package var rule: TurnRule
    package var pauses = Pauses()
    package var settings: LiveTranscription.Settings
    /// Whether each turn goes on from the one before it (`LiveTranscription(after:)`).
    package var continues = false

    /// - Parameter pieceLength: samples per microphone buffer.
    package init(pieceLength: Int, rule: TurnRule, settings: LiveTranscription.Settings = .init()) {
        precondition(pieceLength > 0)
        self.pieceLength = pieceLength
        self.rule = rule
        self.settings = settings
    }

    /// The turns heard in `samples`; the end of the recording ends the last one.
    package func run(_ samples: [Float], sampleRate: Double, transcriber: some SegmentTranscriber,
                     options: TranscriptionOptions) async throws -> [Turn] {
        func newTurn(after previous: LiveTranscription? = nil) -> LiveTranscription {
            LiveTranscription(transcriber: transcriber, sampleRate: sampleRate, options: options, settings: settings, after: previous)
        }
        let interval = Double(settings.interval.components.seconds) + Double(settings.interval.components.attoseconds) * 1e-18
        var turns: [Turn] = []
        var live = newTurn()
        var meter = SpeechMeter()
        var state = TurnState()
        var start = 0, index = 0
        var nextPass = interval
        while index < samples.count {
            let piece = Array(samples[index ..< min(index + pieceLength, samples.count)])
            live.append(piece)
            index += piece.count
            let now = Double(index) / sampleRate
            let seconds = Double(piece.count) / sampleRate
            let level = (piece.reduce(0) { $0 + $1 * $1 } / Float(piece.count)).squareRoot()
            state.heard(speech: meter.isSpeech(level: level, seconds: seconds), seconds: seconds, now: now, pauses: pauses)
            if rule != .one, index < samples.count, state.isOver(now: now, rule: rule, pauses: pauses) {
                let final = try await live.finish()
                turns.append(Turn(text: final.text, range: start ..< index, passes: final.passCount))
                live = newTurn(after: continues ? live : nil)
                state = TurnState()
                start = index
                nextPass = now + interval
            } else if now >= nextPass {
                if let update = try await live.step() { state.transcribed(update.text) }
                nextPass += interval
            }
        }
        let final = try await live.finish()
        turns.append(Turn(text: final.text, range: start ..< index, passes: final.passCount))
        return turns
    }
}

/// Speech or not, from a piece's loudness against a noise floor that follows quiet at once and rises slowly.
struct SpeechMeter {
    private var floor: Float = 0.004

    mutating func isSpeech(level: Float, seconds: Double) -> Bool {
        let rms = min(1, level)
        floor = min(rms, floor + min(rms - floor, 0.012) * Float(1 - exp(-seconds / 8)))
        return rms > max(0.006, floor * 3)
    }
}

/// What the turn rule knows of the turn being spoken.
struct TurnState {
    private var text = ""
    private var voiced = 0.0
    private var lastSpeech: Double?
    /// Speech came in that the latest text does not cover.
    private var speechSinceText = false

    mutating func heard(speech: Bool, seconds: Double, now: Double, pauses: LiveReplay.Pauses) {
        guard speech else { return }
        // A click long before does not count towards this speech.
        if let lastSpeech, now - lastSpeech > 1, voiced < pauses.minimumSpeech, text.isEmpty { voiced = 0 }
        voiced += seconds
        lastSpeech = now
        speechSinceText = true
    }

    /// Text that comes before any speech was heard is made of silence and does not count.
    mutating func transcribed(_ text: String) {
        guard lastSpeech != nil else { return }
        self.text = text.trimmingCharacters(in: .whitespacesAndNewlines)
        speechSinceText = false
    }

    func isOver(now: Double, rule: LiveReplay.TurnRule, pauses: LiveReplay.Pauses) -> Bool {
        guard let lastSpeech, now > lastSpeech, voiced >= pauses.minimumSpeech || !text.isEmpty else { return false }
        return now - lastSpeech >= pause(rule, pauses) - 1e-9
    }

    private func pause(_ rule: LiveReplay.TurnRule, _ pauses: LiveReplay.Pauses) -> Double {
        guard !speechSinceText, let last = text.last, last != ",", last != "…", !text.hasSuffix("...") else {
            return pauses.unfinished
        }
        if rule == .short { return pauses.shortest }
        return ".?!".contains(last) ? pauses.afterSentence : pauses.unpunctuated
    }
}
