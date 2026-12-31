import Foundation
import Synchronization

/// Something that transcribes a stretch of mono audio to text: `Transcriber`, or a stand-in in tests.
public protocol SegmentTranscriber: Sendable {
    /// The transcript of `samples` (mono, at `sampleRate` hertz).
    func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions) async throws -> String
}

extension Transcriber: SegmentTranscriber {
    public func transcribeSegment(_ samples: [Float], sampleRate: Double, options: TranscriptionOptions)
        async throws -> String
    {
        try await transcribe(samples: samples, sampleRate: sampleRate, options: options).text
    }
}

/// What live transcription has produced so far.
public struct LiveTranscriptionUpdate: Sendable, Hashable {
    /// Text that will not change any more, or only slightly when its segment is finalized: finished segments, then
    /// the words of the unfinished segment that the last two passes agreed on.
    public let confirmedText: String
    /// The rest of the last pass, which the next pass may still change (show it dimmed). It begins with the
    /// separator (a space, except in Japanese and Chinese) when both parts are non-empty, so that
    /// `confirmedText + tentativeText` is the whole text.
    public let tentativeText: String
    /// Whether this is the last update: `finish()` ran its final pass and the text is the result.
    public let isFinal: Bool
    /// Seconds of audio received so far.
    public let audioDuration: TimeInterval
    /// Seconds of audio in the pass that produced this update, and the seconds that pass took.
    public let passAudioDuration: TimeInterval
    public let passTime: TimeInterval
    /// Passes run so far, the final one included.
    public let passCount: Int
    /// Whether the text goes on in the last sentence of the speech before it (`LiveTranscription(after:)`), whose final
    /// mark the pause put there too early: an app can then take that mark back. "I think." and "that's important."
    /// Always false without earlier speech.
    public let continuesSentence: Bool

    /// The whole text: confirmed, then tentative.
    public var text: String { confirmedText + tentativeText }
}

/// Live transcription of audio as it arrives, built on a model that is not a streaming model.
///
/// Cohere Transcribe 2 transcribes a window of up to 35 s in one pass. This runs that pass again and again over the
/// audio of the unfinished *segment*, about once a second, and publishes each result as an update:
///
/// - **Agreement.** Words on which two consecutive passes agree become confirmed; the rest is tentative. Confirmed
///   words are not taken back, so the text does not flicker.
/// - **Segments.** When the unfinished segment reaches `Settings.segmentLength` seconds, it is cut at the quietest
///   point of the `Settings.cutSearch` seconds before that length, the audio before the cut is transcribed once
///   more and that text is final, and the remainder starts the next segment. This is the rule the library's
///   chunker applies to long audio, and with the default settings (35 s and 5 s, the reference's) the cuts fall
///   exactly where a transcription of the whole recording would cut it, so the final text equals that
///   transcription's. A pass never covers more than `segmentLength` seconds (at most the model's 35 s window),
///   however long the speaker talks.
/// - **Resampling.** Audio at another rate than 16 kHz is resampled as it arrives, once: each pass resamples
///   only the audio that came in since the last one (`StreamingResampler`), and the resampled stream is bit for
///   bit what `Transcriber.transcribe(samples:sampleRate:)` makes of the whole recording, so segments and cuts are
///   the same at any input rate.
/// - **One pass at a time.** A tick that comes while a pass is still running is skipped.
/// - **Start.** The first pass of a segment waits for `Settings.firstPassAfter` seconds of audio: language detection
///   is unreliable on shorter audio. Giving the language in the options avoids detection altogether.
/// - **Turns.** An app that ends a turn at a pause starts a new `LiveTranscription` for the next one. Give it the one
///   before (`after: previous`): the model then hears the sentence from its beginning and writes only what is new, which
///   makes up for most of what splitting at short pauses costs.
/// - **Finish.** `finish()` stops the ticks, processes all queued segments and sends one final update.
///
/// Feed audio with `append(_:)` from any thread, call `start()` to tick on a timer (or `step()` to run passes
/// yourself, for example in tests), read `updates`, and call `finish()` (or `cancel()`) at the end.
///
/// The text can differ slightly from a single transcription of the whole recording, because the audio is cut in
/// different places; transcribe the whole recording afterwards when the exact batch result matters.
public actor LiveTranscription {
    /// How often and over how much audio the passes run.
    public struct Settings: Sendable, Hashable {
        /// Time between passes. A pass that takes longer delays the next one; it never overlaps.
        public var interval: Duration
        /// Seconds of audio a segment needs before its first pass.
        public var firstPassAfter: TimeInterval
        /// Length, in seconds, at which the unfinished segment is cut; at most 35 (the model's window).
        public var segmentLength: TimeInterval
        /// The cut is searched in the `cutSearch` seconds before `segmentLength`.
        public var cutSearch: TimeInterval
        /// The most seconds of earlier speech (`LiveTranscription(after:)`) a pass goes back. Every pass covers them
        /// again. Whole turns only, and only as many as fit in the model's window with the new audio.
        package var precedingLength: TimeInterval = 15

        /// The defaults: a pass a second, the first after 1.5 s, segments of at most 35 s cut within their last 5 s,
        /// as the reference cuts long audio. (The encoder always runs on a 35 s window, so a pass over a long segment
        /// costs little more than one over a short one; measured on Nano.)
        public init(interval: Duration = .seconds(1), firstPassAfter: TimeInterval = 1.5,
                    segmentLength: TimeInterval = 35, cutSearch: TimeInterval = 5) {
            self.interval = interval
            self.firstPassAfter = firstPassAfter
            self.segmentLength = segmentLength
            self.cutSearch = cutSearch
        }
    }

    /// One update per live pass and one final update after `finish()` processes the remaining audio.
    /// The sequence ends after that update or with an error if a pass fails.
    public nonisolated let updates: AsyncThrowingStream<LiveTranscriptionUpdate, any Error>
    /// The rate of the samples given to `append(_:)`.
    public nonisolated let sampleRate: Double
    public nonisolated let settings: Settings

    /// What was said so far, the speech this one goes on from included.
    package private(set) var speech = PrecedingSpeech()

    private let continuation: AsyncThrowingStream<LiveTranscriptionUpdate, any Error>.Continuation
    private let transcriber: any SegmentTranscriber
    private let options: TranscriptionOptions
    /// What `append(_:)` received and no pass has taken yet, at `sampleRate`.
    private let buffer = LiveSampleBuffer()
    /// The audio at 16 kHz from the start of the unfinished segment on (indices count from the recording's start).
    private let resampled = LiveSampleBuffer()
    /// Turns `buffer`'s samples into `resampled`'s, created by the first pass.
    private var resampler: StreamingResampler?
    private static let modelRate = Double(AudioFormat.sampleRate)
    private var finalized: [String] = []
    private var agreement: LiveAgreement
    private var segmentStart = 0
    /// The transcription this one goes on from, until its speech has been taken.
    private var previous: LiveTranscription?
    /// The earlier speech, for the first segment.
    private var preceding = PrecedingSpeech()
    /// Only one task may flush the resampler, even if several callers stop the recording together.
    private var stage = Stage.open
    private enum Stage {
        case open
        /// A pass before the last one failed: `updates` ended with its error, but audio is still taken in and `finish()`
        /// still transcribes it, so that one failed pass does not lose what was said.
        case failed
        case finishing(Task<Void, Never>)
        case ended(Result<LiveTranscriptionUpdate, any Error>)
    }
    private var waitingForEnd: [CheckedContinuation<LiveTranscriptionUpdate, any Error>] = []
    private var continuesSentence = false
    private var ticker: Task<Void, Never>?
    private var runningPass: Task<LiveTranscriptionUpdate?, any Error>?
    private var passCount = 0
    private var lastPass: (audio: TimeInterval, time: TimeInterval) = (0, 0)

    /// - Parameters:
    ///   - transcriber: runs the passes; one loaded `Transcriber` is enough.
    ///   - sampleRate: the rate of the samples that will be appended (the microphone's own rate is fine).
    ///   - options: language and mode for every pass. Their `progress` and `postProcessor` are not used.
    ///   - previous: the transcription of what was said just before, when the same speaker goes on and no audio is
    ///     missing in between. Its text is not repeated here. It may still be finishing: the first passes then do without
    ///     it, and the last one waits for it. Audio that was cancelled is not used. It has an effect with a `Transcriber`;
    ///     a transcriber of your own does not get it.
    public init(transcriber: some SegmentTranscriber, sampleRate: Double,
                options: TranscriptionOptions = TranscriptionOptions(), settings: Settings = Settings(),
                after previous: LiveTranscription? = nil) {
        precondition(sampleRate > 0 && sampleRate.isFinite, "sample rate \(sampleRate)")
        precondition(settings.segmentLength <= 35 && settings.cutSearch > 0 && settings.cutSearch < settings.segmentLength
                     && settings.firstPassAfter >= 0.05, "invalid live transcription settings \(settings)")
        self.transcriber = transcriber
        self.sampleRate = sampleRate
        var options = options
        options.progress = nil
        options.postProcessor = nil
        self.options = options
        self.settings = settings
        self.previous = previous
        agreement = LiveAgreement(language: options.language)
        (updates, continuation) = AsyncThrowingStream.makeStream()
    }

    /// Adds mono samples at `sampleRate`. Cheap and safe from any thread, the audio thread included.
    /// Samples arriving after finishing starts or the session ends are ignored.
    public nonisolated func append(_ samples: [Float]) {
        buffer.append(samples)
    }

    /// Starts running a pass every `settings.interval`.
    public func start() {
        guard case .open = stage, ticker == nil else { return }
        let interval = settings.interval
        ticker = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: interval)
                guard !Task.isCancelled, let self else { return }
                do {
                    _ = try await self.step()
                } catch {
                    return  // step() has already ended the stream.
                }
            }
        }
    }

    /// Runs one pass now, unless one is running or the transcription has ended: cuts the segment if it has reached
    /// its length, otherwise transcribes it once it holds `firstPassAfter` seconds. Returns the update it published,
    /// or `nil` when it ran nothing.
    @discardableResult
    public func step() async throws -> LiveTranscriptionUpdate? {
        guard case .open = stage, runningPass == nil else { return nil }
        let pass = Task { try await self.performStep() }
        runningPass = pass
        defer { runningPass = nil }
        do {
            return try await pass.value
        } catch {
            // While finishing, the last pass covers this one's audio; after `cancel()` there is nothing to end.
            if case .open = stage {
                stage = .failed
                ticker?.cancel()
                ticker = nil
                speech = PrecedingSpeech()
                continuation.finish(throwing: error)
            }
            throw error
        }
    }

    /// Stops the passes, transcribes what is unfinished, publishes the final update, ends `updates` and returns
    /// the final update. Concurrent and later calls share the same result, including failures. After
    /// `cancel()`, this throws `CancellationError`. After a pass failed (`updates` ended with its error) it still
    /// transcribes everything that was appended, and throws only if that fails too.
    public func finish() async throws -> LiveTranscriptionUpdate {
        switch stage {
        case .open, .failed: break
        case .finishing, .ended: return try await waitForEnd()
        }
        buffer.stop()
        ticker?.cancel()
        let work = Task { await self.finishPasses() }
        stage = .finishing(work)
        return try await withTaskCancellationHandler {
            try await waitForEnd()
        } onCancel: {
            work.cancel()
        }
    }

    private func waitForEnd() async throws -> LiveTranscriptionUpdate {
        if case .ended(let result) = stage { return try result.get() }
        return try await withCheckedThrowingContinuation { waitingForEnd.append($0) }
    }

    private func finishPasses() async {
        await ticker?.value
        do {
            if let runningPass { _ = try? await runningPass.value }
            try Task.checkCancellation()
            try ingest()
            if let resampler {
                resampled.append(try resampler.finish())
            }
            let end = resampled.end
            await takePreceding(waiting: true)
            // The last tick may have missed several cuts, or there may have been no ticks at all.
            while end - segmentStart > segmentSamples {
                try await finishSegment(at: cutPoint())
            }
            // Under 50 ms is too short to transcribe (and is silence at the end of a recording).
            if Double(end - segmentStart) >= 0.05 * Self.modelRate {
                try await finishSegment(at: end)
            }
            try Task.checkCancellation()
        } catch {
            fail(error)
            return
        }
        agreement = LiveAgreement(language: options.language)
        let update = publish(isFinal: true)
        continuation.finish()
        close(.success(update))
    }

    /// Stops the passes without a final one and ends `updates`.
    public func cancel() {
        if case .ended = stage { return }
        runningPass?.cancel()
        continuation.finish()
        close(.failure(CancellationError()))
    }

    // MARK: Going on from another

    /// Nothing more comes: lets go of the transcription before, and lets the one after go on.
    private func close(_ result: Result<LiveTranscriptionUpdate, any Error>) {
        if case .failure = result {
            if case .finishing(let work) = stage { work.cancel() }
            speech = PrecedingSpeech()
        }
        stage = .ended(result)
        buffer.stop()
        ticker?.cancel()
        ticker = nil
        previous = nil
        for waiting in waitingForEnd { waiting.resume(with: result) }
        waitingForEnd = []
    }

    /// The speech for the transcription that goes on from this one; nil while more may come. With `waiting`, one that is
    /// finishing is waited for.
    private func finalSpeech(waiting: Bool) async -> PrecedingSpeech? {
        if case .finishing = stage, waiting { _ = try? await waitForEnd() }
        switch stage {
        case .ended: return speech
        case .failed: return PrecedingSpeech()
        case .open, .finishing: return nil
        }
    }

    /// Takes the speech of the transcription before, once it is there.
    private func takePreceding(waiting: Bool) async {
        guard let previous else { return }
        guard finalized.isEmpty else { return self.previous = nil }
        guard let earlier = await previous.finalSpeech(waiting: waiting), self.previous != nil else { return }
        self.previous = nil
        preceding = earlier
        speech = earlier
    }

    // MARK: Passes

    /// Moves the samples appended since the last pass through the resampler into `resampled`.
    private func ingest() throws {
        if resampler == nil {
            do {
                resampler = try StreamingResampler(sampleRate: sampleRate)
            } catch let error as AudioLoadingError {
                throw TranscriptionError(error, url: nil)
            }
        }
        let end = buffer.end
        let samples = buffer.samples(buffer.start ..< end)
        buffer.discard(before: end)
        do {
            resampled.append(try resampler!.process(samples))
        } catch let error as AudioLoadingError {
            throw TranscriptionError(error, url: nil)
        }
    }

    private func performStep() async throws -> LiveTranscriptionUpdate? {
        try ingest()
        let end = resampled.end
        let length = end - segmentStart
        if length > segmentSamples {
            try await finishSegment(at: cutPoint())
            return publish(isFinal: false)
        }
        guard Double(length) >= settings.firstPassAfter * Self.modelRate else { return nil }
        let text = try await pass(segmentStart ..< end).text
        agreement.add(text)
        return publish(isFinal: false)
    }

    private var segmentSamples: Int {
        Int((settings.segmentLength * Self.modelRate).rounded(.toNearestOrEven))
    }

    /// Where the chunker would cut a segment longer than `segmentSamples`: the start of the quietest 0.1 s window in
    /// the `cutSearch` seconds before `segmentStart + segmentSamples`.
    private func cutPoint() -> Int {
        let searchEnd = segmentStart + segmentSamples
        let searchStart = max(segmentStart,
                              searchEnd - Int((settings.cutSearch * Self.modelRate).rounded(.toNearestOrEven)))
        // The chunker's 1600-sample windows (the audio is at 16 kHz here, whatever the input rate).
        let window = AudioChunker().energyWindowLength
        let samples = resampled.samples(searchStart ..< searchEnd)
        let offset = samples.withUnsafeBufferPointer {
            AudioChunker.quietestWindowStart($0, from: 0, to: $0.count, windowLength: window)
        }
        return max(segmentStart + 1, searchStart + offset)
    }

    /// One pass over `range`. `isLast`: the segment's last, whose text stays.
    private func pass(_ range: Range<Int>, isLast: Bool = false) async throws -> ContinuedText {
        await takePreceding(waiting: isLast)
        try Task.checkCancellation()
        let samples = resampled.samples(range)
        let start = ContinuousClock.now
        let result: ContinuedText
        if let transcriber = transcriber as? any ContinuingTranscriber {
            let room = PrecedingSpeech.longest - Double(samples.count) / Self.modelRate
            result = try await transcriber.transcribeSegment(
                samples, after: preceding.last(min(room, settings.precedingLength)), options: options)
        } else {
            result = ContinuedText(text: try await transcriber.transcribeSegment(samples, sampleRate: Self.modelRate, options: options),
                                   tokens: [])
        }
        // A custom transcriber may return normally even after cancel().
        try Task.checkCancellation()
        if finalized.isEmpty { continuesSentence = result.continuesSentence }
        passCount += 1
        lastPass = (Double(range.count) / Self.modelRate, start.duration(to: .now).seconds)
        return result
    }

    /// Takes the last pass over a segment as its final text.
    private func finishSegment(at cut: Int) async throws {
        let range = segmentStart ..< cut
        let result = try await pass(range, isLast: true)
        finalized.append(result.text)
        if result.isCutOff {
            speech = PrecedingSpeech()
        } else {
            speech.append(PrecedingSpeech.Segment(samples: resampled.samples(range), tokens: result.tokens))
        }
        preceding = PrecedingSpeech()
        agreement = LiveAgreement(language: options.language)
        segmentStart = cut
        resampled.discard(before: cut)
    }

    @discardableResult
    private func publish(isFinal: Bool) -> LiveTranscriptionUpdate {
        let confirmed = ChunkJoining.join(finalized + [agreement.confirmedText], language: options.language)
        var tentative = agreement.tentativeText
        if !confirmed.isEmpty, !tentative.isEmpty {
            let withoutSpaces = options.language.map { !$0.separatesWordsWithSpaces }
                ?? PythonText.isMostlyChineseOrJapanese(confirmed + tentative)
            if !withoutSpaces { tentative = " " + tentative }
        }
        let update = LiveTranscriptionUpdate(
            confirmedText: confirmed, tentativeText: tentative, isFinal: isFinal,
            audioDuration: Double(buffer.end) / sampleRate, passAudioDuration: lastPass.audio,
            passTime: lastPass.time, passCount: passCount, continuesSentence: continuesSentence)
        continuation.yield(update)
        return update
    }

    private func fail(_ error: any Error) {
        if case .ended = stage { return }
        continuation.finish(throwing: error)
        close(.failure(error))
    }
}

/// The audio received so far, from the start of the unfinished segment on. Written by the audio thread, read by
/// the passes.
final class LiveSampleBuffer: Sendable {
    private struct State {
        var samples: [Float] = []
        var stopped = false
        /// The index, counted from the first sample ever appended, of `samples[0]`.
        var base = 0
    }

    private let state = Mutex(State())

    func append(_ samples: [Float]) {
        state.withLock { state in
            if !state.stopped { state.samples.append(contentsOf: samples) }
        }
    }

    /// Freeze the input at the last accepted sample, including while the final passes run.
    func stop() {
        state.withLock { $0.stopped = true }
    }

    /// The index after the last sample appended.
    var end: Int { state.withLock { $0.base + $0.samples.count } }

    /// The index of the first sample kept.
    var start: Int { state.withLock { $0.base } }

    /// The samples at `range` (indices counted from the first sample ever appended; not before a discard).
    func samples(_ range: Range<Int>) -> [Float] {
        state.withLock { state in
            let lower = max(range.lowerBound - state.base, 0)
            let upper = min(max(range.upperBound - state.base, lower), state.samples.count)
            return Array(state.samples[lower ..< upper])
        }
    }

    /// Forgets the samples before `index`.
    func discard(before index: Int) {
        state.withLock { state in
            let count = min(max(index - state.base, 0), state.samples.count)
            state.samples.removeFirst(count)
            state.base += count
        }
    }
}

/// Which words of a growing segment's transcript are settled: those on which two consecutive passes agree, from
/// the start (the LocalAgreement rule of streaming speech recognition). Confirmed words are never taken back.
///
/// Words are split at whitespace; in Japanese and Chinese, which do not separate words with spaces, every
/// character counts as a word.
package struct LiveAgreement: Sendable, Hashable {
    package let language: Language?
    package private(set) var confirmed: [String] = []
    package private(set) var tentative: [String] = []
    private var previous: [String]?
    private var withoutSpaces = false

    package init(language: Language?) {
        self.language = language
    }

    /// Takes the transcript of the next pass over the segment (which holds at least the audio of the last one).
    package mutating func add(_ hypothesis: String) {
        if confirmed.isEmpty {
            withoutSpaces = language.map { !$0.separatesWordsWithSpaces }
                ?? PythonText.isMostlyChineseOrJapanese(hypothesis)
        }
        let units = withoutSpaces
            ? hypothesis.filter { !$0.isWhitespace }.map(String.init)
            : hypothesis.split(whereSeparator: \.isWhitespace).map(String.init)
        if let previous {
            let agreed = zip(previous, units).prefix { $0 == $1 }.count
            if agreed > confirmed.count {
                confirmed += units[confirmed.count ..< agreed]
            }
        }
        tentative = Array(units.dropFirst(confirmed.count))
        previous = units
    }

    package var confirmedText: String { confirmed.joined(separator: withoutSpaces ? "" : " ") }
    package var tentativeText: String { tentative.joined(separator: withoutSpaces ? "" : " ") }
}
