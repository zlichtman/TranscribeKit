@testable import ParityKit
@testable import TranscribeKit
import Foundation
import Testing

/// The replay tool's clock and turn rules, with `ScriptedTranscriber` for the model.
struct LiveReplayTests {
    /// Audio of `(value, seconds)` runs at 16 kHz; value `k / 1000` is the word `w<k>`, 0 is silence.
    private func audio(_ runs: [(Int, Double)]) -> [Float] {
        runs.flatMap { [Float](repeating: Float($0.0) / 1000, count: Int($0.1 * 16_000)) }
    }

    private func turns(_ rule: LiveReplay.TurnRule, _ runs: [(Int, Double)], _ model: ScriptedTranscriber = .init())
        async throws -> [LiveReplay.Turn] {
        try await LiveReplay(pieceLength: 1600, rule: rule)
            .run(audio(runs), sampleRate: 16_000, transcriber: model, options: TranscriptionOptions(language: .english))
    }

    @Test func oneTurnRunsAPassASecondAndEndsOnTheWholeRecording() async throws {
        let model = ScriptedTranscriber()
        let heard = try await turns(.one, [(100, 2), (0, 4), (200, 1.5)], model)
        #expect(heard.map(\.text) == ["w100 w200"])
        // Seconds 2 to 7 (second 1 is too short for a first pass), then the final pass.
        #expect(model.calls.map(\.seconds) == [2, 3, 4, 5, 6, 7, 7.5])
    }

    @Test func aPauseEndsTheTurnAndNoAudioIsLost() async throws {
        let runs = [(100, 2.0), (0, 1.0), (200, 2.0), (0, 2.5), (300, 2.0)]
        // Scripted text has no punctuation: 2.1 s end a turn, or 0.8 s with the short rule.
        let punctuation = try await turns(.punctuation, runs)
        #expect(punctuation.map(\.text) == ["w100 w200", "w300"])
        let short = try await turns(.short, runs)
        #expect(short.map(\.text) == ["w100", "w200", "w300"])
        for heard in [punctuation, short] {
            #expect(heard.first?.range.lowerBound == 0 && heard.last?.range.upperBound == 152_000)
            #expect(zip(heard, heard.dropFirst()).allSatisfy { $0.range.upperBound == $1.range.lowerBound })
        }
    }

    @Test func thePauseDependsOnHowTheTextEnds() {
        func over(_ text: String, after pause: Double, _ rule: LiveReplay.TurnRule = .punctuation) -> Bool {
            var state = TurnState()
            state.heard(speech: true, seconds: 1, now: 1, pauses: .init())
            state.transcribed(text)
            return state.isOver(now: 1 + pause, rule: rule, pauses: .init())
        }
        #expect(!over("Done.", after: 1.5) && over("Done.", after: 1.6))
        #expect(!over("and then", after: 2.0) && over("and then", after: 2.1))
        #expect(!over("first,", after: 2.7) && over("first,", after: 2.8))
        #expect(!over("and then", after: 0.7, .short) && over("and then", after: 0.8, .short))
        #expect(!over("first,", after: 2.7, .short))
    }
}
