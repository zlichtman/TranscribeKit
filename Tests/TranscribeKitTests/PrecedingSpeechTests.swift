@testable import ParityKit
@testable import TranscribeKit
import Foundation
import Synchronization
import Testing

/// A `ScriptedTranscriber` that goes on from earlier speech: word `w<k>` is the token `k`. It notes the lengths of the
/// earlier segments each pass got.
final class ContinuingScript: ContinuingTranscriber {
    private let passes = Mutex<[(after: [Double], seconds: Double)]>([])
    /// Every text is one that a guard ended.
    let cutsOff: Bool
    let delay: Duration

    init(cutsOff: Bool = false, delay: Duration = .zero) {
        self.cutsOff = cutsOff
        self.delay = delay
    }

    var seen: [(after: [Double], seconds: Double)] { passes.withLock { $0 } }

    func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions) async throws -> String {
        Issue.record("a pass without its earlier speech")
        return ""
    }

    func transcribeSegment(_ samples: [Float], after preceding: [PrecedingSpeech.Segment], options: TranscriptionOptions)
        async throws -> ContinuedText {
        passes.withLock { $0.append((preceding.map { Double($0.samples.count) / 16_000 }, Double(samples.count) / 16_000)) }
        if delay > .zero { try await Task.sleep(for: delay) }
        let words = ScriptedTranscriber.words(in: samples)
        return ContinuedText(text: words.joined(separator: " "), tokens: words.map { Int($0.dropFirst())! },
                             continuesSentence: !preceding.isEmpty && !words.isEmpty, isCutOff: cutsOff)
    }
}

@Suite("Live transcription: going on from earlier speech")
struct PrecedingSpeechTests {
    private func audio(_ runs: [(Int, Double)]) -> [Float] {
        runs.flatMap { [Float](repeating: Float($0.0) / 1000, count: Int($0.1 * 16_000)) }
    }

    /// Everything `runs` says, in a transcription that goes on from `previous`: finished.
    private func hear(_ runs: [(Int, Double)], _ model: some SegmentTranscriber, after previous: LiveTranscription? = nil)
        async throws -> (update: LiveTranscriptionUpdate, live: LiveTranscription) {
        let live = LiveTranscription(transcriber: model, sampleRate: 16_000, after: previous)
        _ = try await LiveTranscriptionTests.dictate(audio(runs), into: live)
        return (try await live.finish(), live)
    }

    @Test func theNextTurnHearsTheOnesBeforeAndWritesOnlyWhatIsNew() async throws {
        let model = ContinuingScript()
        let first = try await hear([(100, 2), (0, 1)], model)
        #expect(first.update.text == "w100" && !first.update.continuesSentence)
        #expect(model.seen.allSatisfy { $0.after.isEmpty })
        let second = try await hear([(200, 2.5)], model, after: first.live)
        #expect(second.update.text == "w200" && second.update.continuesSentence)
        #expect(await second.live.speech.segments.map(\.tokens) == [[100], [200]])
        #expect(await second.live.speech.segments.map(\.samples.count) == [48_000, 40_000])
        _ = try await hear([(300, 2)], model, after: second.live)
        #expect(model.seen.last?.after == [3, 2.5] && model.seen.last?.seconds == 2)
    }

    @Test func earlierTurnsMakeRoomForTheNewAudio() async throws {
        let model = ContinuingScript()
        let first = try await hear([(100, 10)], model), second = try await hear([(200, 10)], model, after: first.live)
        let before = model.seen.count
        let third = try await hear([(300, 30)], model, after: second.live)
        for pass in model.seen[before...] {
            #expect(pass.after.reduce(0, +) + pass.seconds <= PrecedingSpeech.longest)
            #expect(pass.after == (pass.seconds <= 24 ? [10] : []), "at most 15 s of whole turns, and 34 s in all")
        }
        #expect(await third.live.speech.segments.map(\.tokens) == [[300]], "the turns before it are out of reach for good")
    }

    @Test func aSegmentAfterACutStartsAfresh() async throws {
        let model = ContinuingScript()
        let first = try await hear([(100, 2)], model)
        let before = model.seen.count
        let long = try await hear((1 ... 40).flatMap { [($0, 0.8), (0, 0.2)] }, model, after: first.live)
        #expect(long.update.text == ScriptedTranscriber.expectedText(words: 40))
        let passes = Array(model.seen[before...])
        let cut = try #require(passes.indices.dropFirst().first { passes[$0].seconds < passes[$0 - 1].seconds - 10 })
        #expect(passes[cut...].allSatisfy { $0.after.isEmpty })
    }

    /// As a dictation app does it: the next turn starts and hears audio while the last one is still finishing.
    @Test func theNextTurnMayStartWhileTheLastOneFinishes() async throws {
        let model = ContinuingScript(delay: .milliseconds(150))
        let first = LiveTranscription(transcriber: model, sampleRate: 16_000)
        first.append(audio([(100, 2), (0, 1)]))
        let finishing = Task { try await first.finish() }
        while model.seen.isEmpty { try await Task.sleep(for: .milliseconds(5)) }  // its last pass is running
        let second = LiveTranscription(transcriber: model, sampleRate: 16_000, after: first)
        second.append(audio([(200, 2)]))
        _ = try await second.step()
        #expect(model.seen.last?.after == [], "a pass meanwhile does not wait")
        second.append(audio([(300, 1)]))
        #expect(try await second.finish().text == "w200 w300")
        #expect(model.seen.last?.after == [3], "the last pass has it")
        #expect(try await finishing.value.text == "w100")
    }

    @Test func theLastPassWaitsForTheTranscriptionBefore() async throws {
        let model = ContinuingScript(delay: .milliseconds(200))
        let first = LiveTranscription(transcriber: model, sampleRate: 16_000)
        first.append(audio([(100, 2)]))
        let finishing = Task { try await first.finish() }
        while model.seen.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        let second = LiveTranscription(transcriber: model, sampleRate: 16_000, after: first)
        second.append(audio([(200, 1)]))
        _ = try await second.finish()
        #expect(model.seen.map(\.after) == [[], [2]])
        _ = try await finishing.value
    }

    /// The last turn's `finish()` may itself be waiting for a pass that is still running.
    @Test(.timeLimit(.minutes(1))) func theLastPassAlsoWaitsForAPassBeforeTheFinalOne() async throws {
        let model = ContinuingScript(delay: .milliseconds(200))
        let first = LiveTranscription(transcriber: model, sampleRate: 16_000)
        first.append(audio([(100, 2)]))
        let pass = Task { try await first.step() }
        while model.seen.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        let finishing = Task { try await first.finish() }
        try await Task.sleep(for: .milliseconds(30))
        let second = LiveTranscription(transcriber: model, sampleRate: 16_000, after: first)
        second.append(audio([(200, 1)]))
        _ = try await second.finish()
        #expect(model.seen.map(\.after) == [[], [], [2]])
        _ = try await (pass.value, finishing.value)
    }

    @Test(.timeLimit(.minutes(1))) func aTranscriptionThatIsCancelledOrNeverFinishedIsNotUsed() async throws {
        let model = ContinuingScript()
        let cancelled = LiveTranscription(transcriber: model, sampleRate: 16_000)
        cancelled.append(audio([(100, 2)]))
        await cancelled.cancel()
        let open = LiveTranscription(transcriber: model, sampleRate: 16_000)
        open.append(audio([(100, 2)]))
        for previous in [cancelled, open] {
            let next = try await hear([(200, 2)], model, after: previous)
            #expect(next.update.text == "w200" && model.seen.last?.after == [])
        }
    }

    @Test func aTurnWithoutAudioPassesTheSpeechOn() async throws {
        let model = ContinuingScript()
        let first = try await hear([(100, 2)], model), nothing = try await hear([], model, after: first.live)
        _ = try await hear([(200, 2)], model, after: nothing.live)
        #expect(nothing.update.text.isEmpty && model.seen.last?.after == [2])
    }

    @Test func nothingGoesOnFromATextThatAGuardEnded() async throws {
        let first = try await hear([(100, 2)], ContinuingScript())
        let second = try await hear([(200, 2)], ContinuingScript(cutsOff: true), after: first.live)
        #expect(second.update.text == "w200")
        #expect(await second.live.speech.segments.isEmpty)
    }

    @Test func aTranscriberOfYourOwnIsNotAffected() async throws {
        let model = ScriptedTranscriber()
        let first = try await hear([(100, 2)], model), second = try await hear([(200, 2)], model, after: first.live)
        #expect(second.update.text == "w200" && !second.update.continuesSentence)
        #expect(model.calls.allSatisfy { $0.seconds <= 2 })
    }

    @Test func theReplayHandsTheSpeechOn() async throws {
        let model = ContinuingScript()
        var replay = LiveReplay(pieceLength: 1600, rule: .short)
        replay.continues = true
        let heard = try await replay.run(audio([(100, 2), (0, 1), (200, 2)]), sampleRate: 16_000, transcriber: model,
                                         options: TranscriptionOptions(language: .english))
        #expect(heard.map(\.text) == ["w100", "w200"])
        #expect(model.seen.last?.after.count == 1)
    }

    @Test func keepsOnlyWhatCanStillBeUsed() {
        var speech = PrecedingSpeech()
        for k in 1 ... 5 { speech.append(.init(samples: [Float](repeating: 0, count: 10 * 16_000), tokens: [k])) }
        #expect(speech.segments.map(\.tokens) == [[3], [4], [5]])
        #expect(speech.last(20).map(\.tokens) == [[4], [5]] && speech.last(19.9).map(\.tokens) == [[5]])
        #expect(speech.last(9).isEmpty && speech.last(-1).isEmpty)
        speech.append(.init(samples: [Float](repeating: 0, count: 35 * 16_000), tokens: [6]))
        #expect(speech.segments.isEmpty, "a segment too long to go before anything ends the memory")
    }
}

@Suite("Going on from earlier speech, with a model", .serialized, .enabled(if: ModelEnvironment.isAvailable, ModelEnvironment.skipMessage))
struct PrecedingSpeechModelTests {
    /// The tokens a text begins with, given as already written, are followed by exactly the rest of it: in the usual
    /// decoding and in the search with a word list.
    @Test(arguments: [[], ["Zzyzx"]])
    func goesOnWithTheSameText(vocabulary: [String]) async throws {
        let transcriber = try await ModelTests.transcriber()
        try await transcriber.waitUntilFullyLoaded()
        let audio = try ModelEnvironment.parityCase().array("audio.npy").floats()
        var options = TranscriptionOptions(language: .english, vocabulary: vocabulary)
        let whole = try #require(try await transcriber.transcribe(samples: audio, options: options).chunks.first).tokenIDs
        #expect(whole.count > 12)
        for count in [1, 2, whole.count / 2, whole.count - 1] {
            options.precedingTokens = Array(whole[..<count])
            let rest = try await transcriber.transcribe(samples: audio, options: options).chunks[0]
            #expect(rest.tokenIDs == Array(whole[count...]), "after \(count) tokens")
        }
    }

    @Test func aSentenceSplitInTheMiddleIsNotWrittenTwice() async throws {
        let transcriber = try await ModelTests.transcriber()
        let audio = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let options = TranscriptionOptions(language: .english, mode: .clean)
        let whole = try await transcriber.transcribe(samples: audio, options: options).text
        var previous: LiveTranscription?, texts: [String] = []
        for part in [audio[..<(audio.count / 2)], audio[(audio.count / 2)...]] {
            let live = LiveTranscription(transcriber: transcriber, sampleRate: 16_000, options: options, after: previous)
            live.append(Array(part))
            texts.append(try await live.finish().text)
            previous = live
        }
        func words(_ text: String) -> [String] { text.lowercased().split { !$0.isLetter && !$0.isNumber }.map(String.init) }
        print("whole: \(whole)\nsplit: \(texts)")
        #expect(abs(words(texts.joined(separator: " ")).count - words(whole).count) <= 2)
        #expect(await previous?.speech.segments.count == 2)
    }
}
