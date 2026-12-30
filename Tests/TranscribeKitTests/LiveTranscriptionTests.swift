@testable import TranscribeKit
import Foundation
import Synchronization
import Testing

/// A stand-in for the model: audio made of "words" (runs of one constant non-zero value, `k / 1000` for word `k`)
/// separated by silence, which it transcribes as `w<k>` per run. Cuts in silence therefore lose or double no word,
/// and the final text of any correct segmentation is `w1 w2 ... wN`. Resampled audio rings for a few samples where
/// the value jumps, so values are read to the nearest thousandth and runs shorter than 50 ms are ignored.
final class ScriptedTranscriber: SegmentTranscriber {
    struct Call: Sendable {
        let sampleCount: Int
        var sampleRate: Double = 16_000
        var seconds: Double { Double(sampleCount) / sampleRate }
    }
    private struct State {
        var calls: [Call] = []
        var running = 0
        var mostRunning = 0
    }

    private let state = Mutex(State())
    let delay: Duration
    /// When false, every pass returns "" (for audio that is not made of scripted words).
    let producesText: Bool

    init(delay: Duration = .zero, producesText: Bool = true) {
        self.delay = delay
        self.producesText = producesText
    }

    var calls: [Call] { state.withLock { $0.calls } }
    var mostRunningAtOnce: Int { state.withLock { $0.mostRunning } }

    func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions) async throws -> String {
        state.withLock {
            $0.calls.append(Call(sampleCount: samples.count, sampleRate: sampleRate))
            $0.running += 1
            $0.mostRunning = max($0.mostRunning, $0.running)
        }
        defer { state.withLock { $0.running -= 1 } }
        if delay > .zero { try await Task.sleep(for: delay) }
        return producesText ? Self.words(in: samples, sampleRate: sampleRate).joined(separator: " ") : ""
    }

    static func words(in samples: [Float], sampleRate: Double = 16_000) -> [String] {
        // Runs of one value (in thousandths), then the words: a run of a non-zero value that lasts at least 50 ms
        // and differs from the last such run, or follows a lasting silence.
        var runs: [(value: Int, length: Int)] = []
        for sample in samples {
            let value = Int((sample * 1000).rounded())
            if let last = runs.last, last.value == value {
                runs[runs.count - 1].length += 1
            } else {
                runs.append((value, 1))
            }
        }
        let minimum = Int(0.05 * sampleRate)
        var words: [String] = []
        var previous = 0
        for run in runs where run.length >= minimum && run.value != previous {
            if run.value != 0 { words.append("w\(run.value)") }
            previous = run.value
        }
        return words
    }

    /// `count` words of `wordSeconds` each, each followed by `gapSeconds` of silence.
    static func audio(words count: Int, sampleRate: Double, wordSeconds: Double = 0.4, gapSeconds: Double = 0.3) -> [Float] {
        var samples: [Float] = []
        for k in 1 ... count {
            samples += [Float](repeating: Float(k) / 1000, count: Int(wordSeconds * sampleRate))
            samples += [Float](repeating: 0, count: Int(gapSeconds * sampleRate))
        }
        return samples
    }

    static func expectedText(words count: Int) -> String {
        (1 ... count).map { "w\($0)" }.joined(separator: " ")
    }
}

@Suite("Live transcription: agreement")
struct LiveAgreementTests {
    @Test func confirmsWhatTwoPassesAgreeOnAndNeverTakesItBack() {
        var agreement = LiveAgreement(language: .english)
        agreement.add("The")
        #expect(agreement.confirmed.isEmpty)
        #expect(agreement.tentativeText == "The")
        agreement.add("The cat sat")
        #expect(agreement.confirmedText == "The")
        #expect(agreement.tentativeText == "cat sat")
        agreement.add("The cat sat on")
        #expect(agreement.confirmedText == "The cat sat")
        #expect(agreement.tentativeText == "on")
        // The model changes its mind about a confirmed word: the confirmed text stays.
        agreement.add("The bat sat on the")
        #expect(agreement.confirmedText == "The cat sat")
        #expect(agreement.tentativeText == "on the")
        // The next pass agrees with that one on five words: the two after the confirmed ones are confirmed too.
        agreement.add("The bat sat on the mat.")
        #expect(agreement.confirmedText == "The cat sat on the")
        #expect(agreement.tentativeText == "mat.")
        // Punctuation that arrives with more audio keeps a word tentative until two passes agree on it.
        agreement.add("The cat sat on the mat, and")
        #expect(agreement.confirmedText == "The cat sat on the")
        #expect(agreement.tentativeText == "mat, and")
        agreement.add("The cat sat on the mat, and then")
        #expect(agreement.confirmedText == "The cat sat on the mat, and")
        #expect(agreement.tentativeText == "then")
        // An empty pass shows nothing tentative and keeps what was confirmed.
        agreement.add("")
        #expect(agreement.confirmedText == "The cat sat on the mat, and")
        #expect(agreement.tentativeText.isEmpty)
    }

    @Test func countsCharactersInJapaneseAndChinese() {
        var agreement = LiveAgreement(language: .japanese)
        agreement.add("今日は")
        agreement.add("今日はいい天")
        #expect(agreement.confirmedText == "今日は")
        #expect(agreement.tentativeText == "いい天")
        var detected = LiveAgreement(language: nil)
        detected.add("我们今天")
        detected.add("我们今天去")
        #expect(detected.confirmedText == "我们今天")
        #expect(detected.tentativeText == "去")
    }
}

@Suite("Live transcription: passes and segments")
struct LiveTranscriptionTests {
    /// Feeds `samples` in blocks of `blockSeconds` and runs one step after each block (a tick per block), as a
    /// microphone would deliver them, faster than real time.
    static func dictate(_ samples: [Float], into live: LiveTranscription, blockSeconds: Double = 1) async throws
        -> [LiveTranscriptionUpdate]
    {
        let block = Int(blockSeconds * live.sampleRate)
        var updates: [LiveTranscriptionUpdate] = []
        for start in stride(from: 0, to: samples.count, by: block) {
            live.append(Array(samples[start ..< min(start + block, samples.count)]))
            if let update = try await live.step() { updates.append(update) }
        }
        return updates
    }

    @Test func waitsForTheFirstSecondsThenConfirmsAsPassesAgree() async throws {
        let transcriber = ScriptedTranscriber()
        let live = LiveTranscription(transcriber: transcriber, sampleRate: 16_000)
        let audio = ScriptedTranscriber.audio(words: 10, sampleRate: 16_000)  // 7 s
        live.append(Array(audio[0 ..< 16_000]))
        #expect(try await live.step() == nil, "no pass on 1 s of audio")
        #expect(transcriber.calls.isEmpty)
        let updates = try await Self.dictate(Array(audio[16_000...]), into: live)
        #expect(transcriber.calls.count == updates.count)
        #expect(updates.first?.audioDuration == 2)
        // Confirmed text only grows, and is always a prefix of the full text.
        let full = ScriptedTranscriber.expectedText(words: 10)
        for (earlier, later) in zip(updates, updates.dropFirst()) {
            #expect(later.confirmedText.hasPrefix(earlier.confirmedText))
        }
        for update in updates {
            #expect(full.hasPrefix(update.confirmedText))
            #expect(update.tentativeText.isEmpty || update.confirmedText.isEmpty || update.tentativeText.hasPrefix(" "))
            #expect(!update.isFinal)
        }
        #expect(!(updates.last?.confirmedText.isEmpty ?? true))
        let final = try await live.finish()
        #expect(final.isFinal)
        #expect(final.text == full)
        #expect(final.tentativeText.isEmpty)
        #expect(try await live.finish() == final, "finish is idempotent")
    }

    @Test(arguments: [16_000.0, 48_000.0])
    func cutsLongSpeechAtQuietPointsAndKeepsPassesBounded(sampleRate: Double) async throws {
        let transcriber = ScriptedTranscriber()
        let settings = LiveTranscription.Settings(segmentLength: 20)
        let live = LiveTranscription(transcriber: transcriber, sampleRate: sampleRate, settings: settings)
        let words = 180  // 126 s of "speech"
        let audio = ScriptedTranscriber.audio(words: words, sampleRate: sampleRate)
        let updates = try await Self.dictate(audio, into: live)
        let final = try await live.finish()
        #expect(final.text == ScriptedTranscriber.expectedText(words: words), "no word lost or doubled at the cuts")
        // No pass covered more than the segment length.
        #expect(transcriber.calls.allSatisfy { $0.sampleRate == 16_000 }, "passes get 16 kHz audio, resampled once")
        let longest = transcriber.calls.map(\.seconds).max() ?? 0
        #expect(longest <= settings.segmentLength, "longest pass \(longest) s")
        #expect(longest >= settings.segmentLength - settings.cutSearch - 1)
        // Cuts happened: the passes' lengths fell back to a few seconds several times.
        let cuts = zip(transcriber.calls, transcriber.calls.dropFirst()).filter { $0.sampleCount > 2 * $1.sampleCount }
        #expect(cuts.count >= 5)
        #expect(updates.allSatisfy { ScriptedTranscriber.expectedText(words: words).hasPrefix($0.confirmedText) })
    }

    @Test func theCutFallsInTheQuietestWindow() async throws {
        // Loud noise with one quiet stretch at 16.2 to 16.5 s; the segment passes 20 s and is cut there (the search
        // spans 15 to 20 s).
        let rate = 16_000.0
        var audio = (0 ..< Int(21 * rate)).map { Float(sin(Double($0) * 0.3)) * 0.5 }
        for i in Int(16.2 * rate) ..< Int(16.5 * rate) { audio[i] = 0.001 }
        let transcriber = ScriptedTranscriber(producesText: false)
        let live = LiveTranscription(transcriber: transcriber, sampleRate: rate, settings: .init(segmentLength: 20))
        _ = try await Self.dictate(audio, into: live)
        // Passes over the growing segment cover whole blocks of 1 s; the pass that finalizes the cut does not.
        let cutPass = try #require(transcriber.calls.first { $0.sampleCount % Int(rate) != 0 })
        let cut = Double(cutPass.sampleCount) / rate
        #expect(cut >= 16.2 && cut <= 16.4, "cut at \(cut) s")
    }

    @Test func publishesEveryUpdateOnTheStreamAndEndsIt() async throws {
        let live = LiveTranscription(transcriber: ScriptedTranscriber(), sampleRate: 16_000)
        let collector = Task {
            var received: [LiveTranscriptionUpdate] = []
            for try await update in live.updates { received.append(update) }
            return received
        }
        let returned = try await Self.dictate(ScriptedTranscriber.audio(words: 6, sampleRate: 16_000), into: live)
        let final = try await live.finish()
        let received = try await collector.value
        #expect(received == returned + [final])
        #expect(received.last?.isFinal == true)
        #expect(received.last?.passCount == returned.count + 1)
    }

    @Test func ticksOnItsOwnAndNeverRunsTwoPassesAtOnce() async throws {
        let transcriber = ScriptedTranscriber(delay: .milliseconds(30))
        let settings = LiveTranscription.Settings(interval: .milliseconds(5), firstPassAfter: 0.1)
        let live = LiveTranscription(transcriber: transcriber, sampleRate: 16_000, settings: settings)
        await live.start()
        let audio = ScriptedTranscriber.audio(words: 8, sampleRate: 16_000)
        for start in stride(from: 0, to: audio.count, by: 1_600) {
            live.append(Array(audio[start ..< min(start + 1_600, audio.count)]))
            try await Task.sleep(for: .milliseconds(10))
        }
        let final = try await live.finish()
        #expect(transcriber.calls.count >= 3)
        #expect(transcriber.mostRunningAtOnce == 1)
        #expect(final.text == ScriptedTranscriber.expectedText(words: 8))
        #expect(try await live.step() == nil, "no pass after finishing")
    }

    @Test func finishingWithLittleAudioRunsNoPass() async throws {
        let transcriber = ScriptedTranscriber()
        let live = LiveTranscription(transcriber: transcriber, sampleRate: 16_000)
        live.append([Float](repeating: 0.1, count: 400))  // 25 ms
        let final = try await live.finish()
        #expect(final.text.isEmpty && final.isFinal)
        #expect(transcriber.calls.isEmpty)
    }

    @Test(.timeLimit(.minutes(1))) func overlappingStopsShareOneFinalPass() async throws {
        let model = ScriptedTranscriber(delay: .milliseconds(150))
        let live = LiveTranscription(transcriber: model, sampleRate: 16_000)
        live.append(ScriptedTranscriber.audio(words: 3, sampleRate: 16_000))
        let first = Task { try await live.finish() }
        while model.calls.isEmpty { try await Task.sleep(for: .milliseconds(5)) }

        live.append([Float](repeating: 0, count: 16_000))  // a late microphone callback
        #expect(try await live.step() == nil)
        let second = try await live.finish()
        #expect(try await first.value == second)
        #expect(second.audioDuration == 2.1)
        #expect(second.text == "w1 w2 w3")
        #expect(model.calls.count == 1)
        var updates: [LiveTranscriptionUpdate] = []
        for try await update in live.updates { updates.append(update) }
        #expect(updates == [second])
        #expect(second.isFinal)
    }

    @Test(.timeLimit(.minutes(1))) func cancellingDuringFinishDiscardsThePass() async throws {
        let model = ScriptedTranscriber(delay: .seconds(30))
        let live = LiveTranscription(transcriber: model, sampleRate: 16_000)
        live.append(ScriptedTranscriber.audio(words: 3, sampleRate: 16_000))
        let finishing = Task { try await live.finish() }
        while model.calls.isEmpty { try await Task.sleep(for: .milliseconds(5)) }
        await live.cancel()
        await #expect(throws: CancellationError.self) { try await finishing.value }
        await #expect(throws: CancellationError.self) { try await live.finish() }
        for try await _ in live.updates { Issue.record("cancelled audio produced a final update") }
        #expect(await live.speech.segments.isEmpty)
    }

    @Test func cancellingEndsTheStreamWithoutAFinalUpdate() async throws {
        let live = LiveTranscription(transcriber: ScriptedTranscriber(), sampleRate: 16_000)
        await live.start()
        await live.cancel()
        var count = 0
        for try await _ in live.updates { count += 1 }
        #expect(count == 0)
        #expect(try await live.step() == nil)
    }

    private struct Failing: SegmentTranscriber {
        struct Failure: Error {}
        func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions) async throws -> String {
            throw Failure()
        }
    }

    @Test(arguments: [true, false])
    func aFailedPassCannotRestartTheResampler(duringFinish: Bool) async throws {
        let live = LiveTranscription(transcriber: Failing(), sampleRate: 16_000)
        live.append([Float](repeating: 0.1, count: 32_000))
        if duringFinish {
            await #expect(throws: Failing.Failure.self) { try await live.finish() }
        } else {
            await #expect(throws: Failing.Failure.self) { try await live.step() }
        }
        #expect(try await live.step() == nil)
        await #expect(throws: Failing.Failure.self) { try await live.finish() }
        await #expect(throws: Failing.Failure.self) {
            for try await _ in live.updates {}
        }
    }

    /// Fails its first call only.
    private final class FailingOnce: SegmentTranscriber {
        private let words = ScriptedTranscriber()
        private let failed = Mutex(false)
        func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions) async throws -> String {
            let first = failed.withLock { failed in
                defer { failed = true }
                return !failed
            }
            if first { throw Failing.Failure() }
            return try await words.transcribeSegment(samples, sampleRate: sampleRate, options: options)
        }
    }

    /// One failed early pass must not lose the dictation: what was said before and after it is in the final text.
    @Test func finishStillTranscribesAfterAFailedPass() async throws {
        let live = LiveTranscription(transcriber: FailingOnce(), sampleRate: 16_000)
        let audio = ScriptedTranscriber.audio(words: 6, sampleRate: 16_000)
        live.append(Array(audio.prefix(audio.count / 2)))
        await #expect(throws: Failing.Failure.self) { try await live.step() }
        live.append(Array(audio.dropFirst(audio.count / 2)))
        let final = try await live.finish()
        #expect(final.text == ScriptedTranscriber.expectedText(words: 6))
        #expect(final.isFinal)
        #expect(try await live.finish() == final)
        await #expect(throws: Failing.Failure.self) { for try await _ in live.updates {} }
    }

    @Test func passErrorsEndTheStream() async throws {
        let live = LiveTranscription(transcriber: Failing(), sampleRate: 16_000,
                                     settings: .init(interval: .milliseconds(5), firstPassAfter: 0.1))
        live.append([Float](repeating: 0.1, count: 16_000))
        await live.start()
        await #expect(throws: Failing.Failure.self) {
            for try await _ in live.updates {}
        }
    }
}

@Suite("Live transcription: cuts where the chunker cuts")
struct LiveCutTests {
    /// A stop can arrive before the first tick or when the model is several segments behind.
    @Test(arguments: [16_000.0, 48_000.0])
    func finishCutsAllPendingSegments(rate: Double) async throws {
        let model = ScriptedTranscriber()
        let settings = LiveTranscription.Settings(segmentLength: 10, cutSearch: 2)
        let live = LiveTranscription(transcriber: model, sampleRate: rate, settings: settings)
        let audio = ScriptedTranscriber.audio(words: 40, sampleRate: rate)
        live.append(audio)
        let final = try await live.finish()

        let whole = try AudioLoader.load(samples: audio, sampleRate: rate)
        let chunker = AudioChunker(maxChunkSeconds: settings.segmentLength, boundarySearchSeconds: settings.cutSearch)
        let lengths = chunker.chunks(of: whole).map(\.count)
        #expect(lengths.count > 2)
        #expect(model.calls.map(\.sampleCount) == lengths)
        #expect(final.text == ScriptedTranscriber.expectedText(words: 40))
        #expect(final.passCount == lengths.count)
        var received: [LiveTranscriptionUpdate] = []
        for try await update in live.updates { received.append(update) }
        #expect(received == [final])
    }

    /// With the default settings (35 s segments, 5 s search), at 16 kHz or any other rate, the segments are the chunks
    /// the library's chunker makes of the whole recording, sample for sample, so the final text equals a
    /// transcription of the whole recording.
    @Test(arguments: [16_000.0, 48_000.0, 44_100.0])
    func segmentsAreTheChunkersChunks(rate: Double) async throws {
        // Noise whose loudness varies, so that each search span has one quietest window.
        var generator = SystemRandomNumberGenerator()
        let audio = (0 ..< Int(100 * rate)).map { i -> Float in
            let envelope = 0.2 + 0.2 * Float(sin(Double(i) / rate * 1.7)) * Float(sin(Double(i) / rate * 0.31))
            return envelope * Float.random(in: -1 ... 1, using: &generator)
        }
        let transcriber = SampleRecorder()
        let live = LiveTranscription(transcriber: transcriber, sampleRate: rate)
        _ = try await LiveTranscriptionTests.dictate(audio, into: live, blockSeconds: 0.37)
        _ = try await live.finish()
        // What a transcription of the whole recording works on: the recording resampled at once.
        let whole = try AudioLoader.load(samples: audio, sampleRate: rate)
        let chunks = AudioChunker().chunks(of: whole)
        // Each finalized segment is exactly the whole recording's chunk, sample for sample.
        #expect(transcriber.finalSegments() == chunks.map { Array(whole[$0]) },
                "live segments \(transcriber.segmentLengths), chunks \(chunks.map(\.count))")
        #expect(chunks.count == 3)
    }
}

/// Keeps every pass's samples (16 kHz), to compare live segments with the chunks of the whole recording.
final class SampleRecorder: SegmentTranscriber {
    private let passes = Mutex<[[Float]]>([])

    func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions) async throws -> String {
        precondition(sampleRate == 16_000)
        passes.withLock { $0.append(samples) }
        return ""
    }

    var segmentLengths: [Int] { passes.withLock { $0.map(\.count) } }

    /// The passes that finalized segments: passes over one segment all begin with the segment's first samples, so
    /// the last pass of each run of passes that begin alike finalized that segment (the cut's pass, or the final
    /// pass).
    func finalSegments() -> [[Float]] {
        let all = passes.withLock { $0 }
        var finals: [[Float]] = []
        for (index, pass) in all.enumerated() {
            let next = index + 1 < all.count ? all[index + 1] : nil
            let sameSegment = next.map { next in
                let k = min(1_000, pass.count, next.count)
                return k > 0 && pass.prefix(k) == next.prefix(k)
            } ?? false
            if !sameSegment { finals.append(pass) }
        }
        return finals
    }
}

@Suite("Streaming resampler")
struct StreamingResamplerTests {
    /// Fed in pieces of any size and finished, it gives exactly what resampling the whole recording at once gives.
    @Test(arguments: [8_000.0, 22_050, 44_100, 48_000, 16_000])
    func equalsResamplingTheWholeRecording(rate: Double) throws {
        var generator = SystemRandomNumberGenerator()
        func recording(seconds: Double) -> [Float] {
            (0 ..< Int(seconds * rate) + 17).map { i in
                Float(0.3 * sin(Double(i) * 2 * .pi * 440 / rate)) + Float.random(in: -0.05 ... 0.05, using: &generator)
            }
        }
        // Pieces of one sample on a short recording; larger pieces, uneven and even, on a longer one.
        for (seconds, piece) in [(0.2, 1), (7.3, 441), (7.3, 4_800), (7.3, Int(rate)), (7.3, Int(7.3 * rate) + 17)] {
            let audio = recording(seconds: seconds)
            let whole = try AudioLoader.load(samples: audio, sampleRate: rate)
            let resampler = try StreamingResampler(sampleRate: rate)
            var stream: [Float] = []
            for start in stride(from: 0, to: audio.count, by: piece) {
                stream += try resampler.process(Array(audio[start ..< min(start + piece, audio.count)]))
            }
            #expect(stream == Array(whole.prefix(stream.count)), "samples returned before the end are final")
            stream += try resampler.finish()
            #expect(stream.count == whole.count, "\(rate) Hz, pieces of \(piece)")
            #expect(stream == whole, "\(rate) Hz, pieces of \(piece)")
            #expect(resampler.inputCount == audio.count && resampler.outputCount == whole.count)
        }
    }

    @Test func holdsBackOnlyAFewMilliseconds() throws {
        let resampler = try StreamingResampler(sampleRate: 48_000)
        let out = try resampler.process([Float](repeating: 0.1, count: 48_000))
        #expect(out.count > 16_000 - 1_600, "\(out.count) of 16000 samples out after 1 s in")
        print("streaming resampler at 48 kHz: \(out.count) of 16000 samples out after 1 s in")
        #expect(try StreamingResampler(sampleRate: 48_000).finish().isEmpty, "no input, no output")
        #expect(throws: AudioLoadingError.invalidSampleRate(0)) { try StreamingResampler(sampleRate: 0) }
    }
}
