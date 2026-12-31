import Accelerate
import CoreML
import Foundation

/// The whole pipeline over one loaded variant, synchronous and single-threaded: chunking, features, the audio
/// encoder, the decoder's start, the greedy loop, detokenization and joining. `Transcriber` runs it on its own
/// queue; the parity tool drives its stages one at a time.
///
/// The models are behind an `EngineBackend`: format 1 (AudioEncoder, CrossKV, TextDecoder) or format 2 (an
/// encoder with several windows and a decoder that starts a chunk in one call).
///
/// Not thread-safe: it reuses its input and cache arrays from call to call.
package final class TranscriptionEngine {
    package let folder: ModelFolder
    /// The units the models were loaded with (never `.recommended`). In format 2 there is no CrossKV, and a
    /// window may run elsewhere than `encoder` says when the variant recommends that for it.
    package let computeUnits: ModelComputeUnits
    package private(set) var loadTimings: ModelLoadTimings
    private let backend: any EngineBackend
    /// A `.progressive` load's second part, running in the background; nil when the load waited for everything.
    private var backgroundLoad: Task<Void, any Error>?
    /// Where the first stage of the pipeline runs (`transcribe(batch:completed:)`): at most one chunk at a time.
    private let encoderQueue = DispatchQueue(label: "TranscribeKit.encoder", qos: .userInitiated)
    /// Where the lanes' pipeline loads audio and computes features, ahead of the encoder.
    private let featureQueue = DispatchQueue(label: "TranscribeKit.features", qos: .userInitiated)
    /// The lanes' second encoder thread.
    private let secondEncoderQueue = DispatchQueue(label: "TranscribeKit.encoder.2", qos: .userInitiated)
    private let chunker: AudioChunker
    private var featureExtractor: FeatureExtractor
    private var featureExtractorDither: Double

    /// What a load waits for, where a variant has pieces it can run without (format 2: the shorter encoder windows
    /// and the smaller decoder sizes; docs/windows.md, "Loading").
    package enum Loading: Sendable, Hashable {
        /// Everything this platform uses.
        case complete
        /// What runs any audio; the rest is loaded in the background and used from when it is ready.
        case progressive
    }

    package static func load(_ folder: ModelFolder, computeUnits: ModelComputeUnits, compiledModelCache: URL,
                             loading: Loading = .complete, progress: (@Sendable (ModelLoadingProgress) -> Void)? = nil)
        async throws(TranscriptionError) -> TranscriptionEngine
    {
        // A window follows its own recommendation only where the caller left the encoder to the variant, and the
        // variant's list of windows to load belongs to that recommendation.
        let followsWindowRecommendations = computeUnits.encoder == .recommended
        let reporter = progress.map {
            LoadingProgressReporter(folder: folder, compiledModelCache: compiledModelCache,
                                    essentialsOnly: loading == .progressive,
                                    followsWindowRecommendations: followsWindowRecommendations, handler: $0)
        }
        // `.recommended` becomes the variant's runtime setting for this platform, or the platform default.
        let computeUnits = computeUnits.resolved(for: folder.configuration)
        // Core ML stops the process when the GPU path runs out of address space (an iPhone app has little): refuse
        // such a load with an error instead.
        try AddressSpace.checkRoomForGPU(folder, computeUnits)
        let backend: any EngineBackend
        if folder.configuration.isWindowed {
            backend = try await WindowedBackend(
                folder: folder, computeUnits: computeUnits, followsWindowRecommendations: followsWindowRecommendations,
                compiledModelCache: compiledModelCache, progress: reporter)
        } else {
            backend = try await ClassicBackend(folder: folder, computeUnits: computeUnits,
                                               compiledModelCache: compiledModelCache, progress: reporter)
        }
        let engine = TranscriptionEngine(folder: folder, computeUnits: computeUnits, backend: backend)
        reporter?.report(.warmingUp, model: nil)
        let start = ContinuousClock.now
        engine.loadTimings.warmUps = try engine.warmUp()
        engine.loadTimings.warmUp = start.duration(to: .now).seconds
        guard let remainder = backend.remainder else { return engine }
        let prompt = engine.warmUpPrompt
        switch loading {
        case .complete:
            do {
                try await remainder.run(prompt: prompt, progress: reporter)
            } catch let error as TranscriptionError {
                throw error
            } catch {
                throw .modelLoadingFailed(model: folder.configuration.variant, reason: String(describing: error))
            }
            let rest = remainder.timings
            engine.loadTimings.load.merge(rest.load) { $1 }
            engine.loadTimings.warmUps.merge(rest.warmUps) { $1 }
            engine.loadTimings.warmUp += rest.warmUp
        case .progressive:
            // Below the transcriptions it runs beside: its work is preparation, theirs is what the user waits for.
            engine.backgroundLoad = Task.detached(priority: .utility) {
                try await remainder.run(prompt: prompt, progress: nil)
            }
        }
        return engine
    }

    deinit {
        backgroundLoad?.cancel()
    }

    /// Whether everything this platform uses of the variant is loaded, but for `piecesLeftOut`. False while a
    /// `.progressive` load's second part runs, and from then on if it failed.
    package var isFullyLoaded: Bool { backend.remainder?.isFinished ?? true }

    /// The functions that were not loaded because the app's memory might not have held them (iOS; `MemoryRoom`).
    /// The variant runs without them, more slowly on the audio they are for.
    package var piecesLeftOut: [String] { backend.remainder?.leftOut ?? [] }

    /// The second part of a `.progressive` load, to wait for (its error is the reason a piece could not be
    /// loaded); nil after a `.complete` load.
    package var remainingLoad: Task<Void, any Error>? { backgroundLoad }

    /// The seconds the pieces loaded after `load` returned have taken so far (a `.progressive` load).
    package var backgroundLoadTimings: ModelLoadTimings? {
        backgroundLoad == nil ? nil : backend.remainder?.timings
    }

    /// The encoder windows in use, in feature frames, and the decoder's cross-attention lengths in use, in encoder
    /// frames: one of each for a format-1 variant. A piece loaded in the background is counted from the first
    /// chunk transcribed after it was ready. Not to be read while a transcription runs.
    package var loadedWindows: [Int] { backend.windowLengths }
    package var loadedDecoderSizes: [Int] { backend.decoderSizes }

    /// Any valid prompt, for the models' first predictions.
    private var warmUpPrompt: [Int] {
        let tokens = configuration.tokens
        return [tokens.decoderStart, tokens.startOfContext, tokens.startOfTranscript, tokens.pnc, tokens.verbatim,
                tokens.unklang]
    }

    /// Runs each model once on silence. The first prediction of a loaded model is much slower than the next ones
    /// (measured: about 2.5 s on the GPU for nano-fp16, against 60 ms afterwards), so it belongs to loading, not to
    /// the caller's first transcription.
    private func warmUp() throws(TranscriptionError) -> [String: TimeInterval] {
        do {
            return try backend.warmUp(prompt: warmUpPrompt)
        } catch let error as TranscriptionError {
            throw error
        } catch {
            throw .predictionFailed(model: "warm-up", reason: String(describing: error))
        }
    }

    private init(folder: ModelFolder, computeUnits: ModelComputeUnits, backend: any EngineBackend) {
        let config = folder.configuration
        self.folder = folder
        self.computeUnits = computeUnits
        self.backend = backend
        loadTimings = backend.loadTimings
        chunker = AudioChunker(maxChunkSeconds: config.frontend.maxAudioClipS,
                               boundarySearchSeconds: config.frontend.overlapChunkSecond,
                               energyWindowLength: config.frontend.minEnergyWindowSamples)
        featureExtractorDither = TranscriptionOptions.defaultDither
        featureExtractor = FeatureExtractor(dither: featureExtractorDither)
    }

    package var configuration: VariantConfiguration { folder.configuration }
    package var tokenizer: Tokenizer { folder.tokenizer }

    // MARK: The whole pipeline

    /// Transcribes 16 kHz mono samples. The post-processor in `options` is not applied here (it is async; the
    /// caller applies it to `unprocessedText`), and `timings.total` covers this call only.
    package func transcribe(_ samples: [Float], options: TranscriptionOptions) throws -> Transcription {
        try transcribe(batch: [BatchItem(options: options) { samples }])[0].get()
    }

    /// One piece of audio of a batch: how to get its 16 kHz mono samples, and its options. `samples` is called
    /// on another thread than the caller's, while the piece before it is being decoded, and once more if a chunk gets a
    /// second try.
    package struct BatchItem: Sendable {
        package var options: TranscriptionOptions
        package var samples: @Sendable () throws -> [Float]

        package init(options: TranscriptionOptions = TranscriptionOptions(), samples: @escaping @Sendable () throws -> [Float]) {
            self.options = options
            self.samples = samples
        }
    }

    /// Transcribes the items one after another, as a pipeline of two stages: while one chunk is decoded, the next
    /// chunk (of the same audio, or the first of the next item) is loaded, turned into features and encoded on
    /// another thread. With the encoder on the GPU and the decoder on the Neural Engine the two run side by side,
    /// so a chunk costs little more than its decoding; where both run on the Neural Engine they take turns there
    /// and the gain is the loading and the features. A format-2 variant whose windows run in two places therefore
    /// encodes a chunk beside the decoder in a window that is not where the decoder is (`WindowedBackend`).
    ///
    /// The result of an item is its transcription, or the error that stopped it (unreadable or unusable audio, a
    /// failed prediction); the other items are not affected. `timings.total` of an item is the time from the end of
    /// the item before it (or the start of the call) to its own end, so the totals add up to the call's time, while
    /// `features` and `encoder` are the time those stages took on their thread, most of it hidden behind the
    /// decoding of the chunk before. `completed` is called with each result as it is ready, in order.
    ///
    /// - Throws: `CancellationError` when the task is cancelled, and nothing else: every other failure is an item's.
    package func transcribe(batch items: [BatchItem],
                            completed: ((Int, Result<Transcription, any Error>) -> Void)? = nil)
        throws -> [Result<Transcription, any Error>]
    {
        // Results with a loop in them wait, and those after them, until nothing else runs: then comes the second try.
        var waiting: [(index: Int, result: Result<Transcription, any Error>)] = []
        var results = try transcribe(batch: items, completed: { index, result in
            if waiting.isEmpty, !self.needsSecondTry(result, items[index].options) {
                completed?(index, result)
            } else {
                waiting.append((index, result))
            }
        }, lanes: true)
        for (index, result) in waiting {
            if needsSecondTry(result, items[index].options), case .success(let transcription) = result {
                do {
                    results[index] = .success(try secondTry(transcription, of: items[index]))
                } catch let error as CancellationError {
                    throw error
                } catch {
                    results[index] = .success(joined(transcription))
                }
            }
            completed?(index, results[index])
        }
        return results
    }

    private func needsSecondTry(_ result: Result<Transcription, any Error>, _ options: TranscriptionOptions) -> Bool {
        guard Self.triesAgain(options), case .success(let transcription) = result else { return false }
        return transcription.chunks.contains { Self.looped($0, options) }
    }

    /// One item, one chunk at a time and without a second try.
    func transcribeOnce(_ item: BatchItem) throws -> Result<Transcription, any Error> {
        try transcribe(batch: [item], completed: nil, lanes: false)[0]
    }

    private func transcribe(batch items: [BatchItem], completed: ((Int, Result<Transcription, any Error>) -> Void)?,
                            lanes: Bool) throws -> [Result<Transcription, any Error>]
    {
        if lanes, let sets = lanesApply(to: items) {
            return try transcribeInLanes(items, sets: sets, completed: completed)
        }
        // One long recording is several chunks, which lanes decode together: load it first to see.
        if lanes, items.count == 1, let sets = lanesApply(to: items, allowingOne: true) {
            let item = items[0]
            let samples: [Float]
            do {
                samples = try item.samples()
            } catch {
                let result: Result<Transcription, any Error> = .failure(error)
                completed?(0, result)
                return [result]
            }
            let loaded = BatchItem(options: item.options) { samples }
            if chunker.chunks(of: samples).count > 1 {
                return try transcribeInLanes([loaded], sets: sets, completed: completed)
            }
            return try transcribe(batch: [loaded], completed: completed, lanes: false)
        }
        var results: [Result<Transcription, any Error>] = []
        results.reserveCapacity(items.count)
        /// The chunk being prepared on the other thread. Never left running: every way out of this call waits.
        var ahead: Ahead<EncodedChunk>?
        defer { ahead?.wait() }
        var itemStart = ContinuousClock.now
        func finish(_ result: Result<Transcription, any Error>) {
            completed?(results.count, result)
            results.append(result)
            itemStart = .now
        }
        /// Starts the first chunk of item `index` (if there is one) on the other thread. `whileDecoding`: a chunk
        /// is being decoded meanwhile.
        func startItem(_ index: Int, whileDecoding: Bool) {
            guard index < items.count else { return ahead = nil }
            let item = items[index]
            let extractor = featureExtractor(dither: item.options.dither)
            ahead = Ahead(on: encoderQueue) { [self] in
                try encodeFirstChunk(of: item, extractor: extractor, whileDecoding: whileDecoding)
            }
        }
        startItem(0, whileDecoding: false)
        while let current = ahead {
            ahead = nil
            let chunk: EncodedChunk
            do {
                chunk = try current.get()
            } catch {
                // The item could not be loaded or encoded: it has no transcription. On with the next one.
                finish(.failure(error))
                startItem(results.count, whileDecoding: false)
                continue
            }
            let job = chunk.job
            let options = job.item.options
            let itemIndex = results.count
            let isLastChunk = chunk.index + 1 == job.ranges.count
            do {
                try Task.checkCancellation()
                let done = Double(chunk.range.lowerBound) / Double(job.samples.count)
                options.progress?(TranscriptionProgress(chunkIndex: chunk.index, chunkCount: job.ranges.count, tokenCount: 0,
                                                        fractionCompleted: done))
                var clock = ContinuousClock.now
                func lap() -> TimeInterval {
                    let now = ContinuousClock.now
                    defer { clock = now }
                    return clock.duration(to: now).seconds
                }
                job.timings.audioLoading += chunk.loadingSeconds
                job.timings.features += chunk.featureSeconds
                job.timings.encoder += chunk.encoderSeconds
                // Format 1 runs CrossKV here; format 2 computes its outputs with the prompt, inside the decoding.
                let search = try wordSearch(for: chunk, options: options)
                let decoder = search == nil
                    ? try backend.startDecoder(encoderOutput: chunk.output, validEncoderFrames: chunk.encoderFrames) : nil
                job.timings.crossKV += lap()
                // The decoder has taken what it needs of the encoder's output, so the encoder is free: the next chunk
                // of this audio, or the first of the next item, is prepared while this one is decoded.
                if isLastChunk {
                    startItem(itemIndex + 1, whileDecoding: true)
                } else {
                    let next = chunk.index + 1
                    ahead = Ahead(on: encoderQueue) { [self] in try encodeChunk(next, of: job, whileDecoding: true) }
                }
                let budget = options.limitsTokensToAudioLength
                    ? TranscriptionOptions.tokenBudget(sampleCount: chunk.range.count) : nil
                let limit = [options.maximumTokensPerChunk, budget].compactMap { $0 }.min()
                let decoding = GreedyDecoding(endOfText: configuration.tokens.eos,
                                              maximumSequenceLength: configuration.decoder.maxTokens,
                                              maximumNewTokens: limit,
                                              repetitionStop: options.stopsRepetitionLoops ? RepetitionStop() : nil)
                func onToken(_ count: Int) {
                    options.progress?(TranscriptionProgress(chunkIndex: chunk.index, chunkCount: job.ranges.count,
                                                            tokenCount: count, fractionCompleted: done))
                }
                let result: GreedyDecoding.Result
                if let search {
                    let beams = BeamSearch(words: search.words, strength: options.vocabularyStrength, endOfText: decoding.endOfText,
                                           maximumSequenceLength: decoding.maximumSequenceLength, maximumNewTokens: limit,
                                           repetitionStop: decoding.repetitionStop)
                    // A text that outgrows the lanes' caches is decoded without the list.
                    result = try beams.run(search.beams, prompt: job.prompt, onToken: onToken)
                        ?? decoding.run(backend.startDecoder(encoderOutput: search.output, validEncoderFrames: chunk.encoderFrames),
                                        prompt: job.prompt, onToken: onToken)
                } else {
                    result = try decoding.run(decoder!, prompt: job.prompt, onToken: onToken)
                }
                job.timings.decoding += lap()
                job.timings.decoderSteps += result.steps
                job.timings.generatedTokens += result.tokens.count + (result.endedWithEndOfText ? 1 : 0)
                job.chunks.append(ChunkTranscription(sampleRange: chunk.range, text: tokenizer.decode(result.tokens),
                                                     tokenIDs: result.tokens, reachedTokenLimit: result.reachedLimit,
                                                     repetitionDetected: result.repetitionDetected))
                job.timings.detokenization += lap()
                guard isLastChunk else { continue }
                resolveOverlap(of: job)
                let text = ChunkJoining.join(job.chunks.map(\.text), language: options.language)
                job.timings.detokenization += lap()
                options.progress?(TranscriptionProgress(chunkIndex: job.ranges.count - 1, chunkCount: job.ranges.count,
                                                        tokenCount: job.chunks.last?.tokenIDs.count ?? 0,
                                                        fractionCompleted: 1))
                job.timings.total = itemStart.duration(to: .now).seconds
                finish(.success(Transcription(text: text, unprocessedText: text, chunks: job.chunks,
                                              language: options.language, mode: options.mode, timings: job.timings)))
            } catch is CancellationError {
                throw CancellationError()
            } catch {
                // This item failed while its decoder was started or while decoding. What is being prepared now, if
                // anything, is its next chunk (let that finish and drop it) or the next item's first (keep it).
                if !isLastChunk {
                    ahead?.wait()
                    ahead = nil
                }
                finish(.failure(error))
                if ahead == nil { startItem(itemIndex + 1, whileDecoding: false) }
            }
        }
        return results
    }

    // MARK: Word list

    /// The candidates a chunk with a word list is decoded into at once.
    package var searchWidth = 8
    private var lastWords: WordList?

    /// What decoding a chunk with its word list needs; nil without a list, or where no lanes are loaded. The encoder's
    /// output is copied, since the next chunk is encoded meanwhile.
    private func wordSearch(for chunk: EncodedChunk, options: TranscriptionOptions) throws
        -> (words: WordList, beams: LaneBeams, output: MLMultiArray)?
    {
        guard !options.vocabulary.isEmpty,
              let set = backend.laneSets().first(where: { $0.crossFrames >= chunk.encoderFrames && $0.slots > chunk.job.prompt.count })
        else { return nil }
        let words: WordList
        if let lastWords, lastWords.words == options.vocabulary {
            words = lastWords  // live transcription passes the same list every second
        } else {
            words = WordList(options.vocabulary, pieces: tokenizer.letters())
            lastWords = words
        }
        guard !words.isEmpty else { return nil }
        let output = try MultiArrays.make([1, chunk.encoderFrames, configuration.encoder.hiddenSize], chunk.output.dataType)
        MultiArrays.copyRows(chunk.output, into: output, rows: chunk.encoderFrames)
        return (words, LaneBeams(set, width: searchWidth, encoderOutput: output, validFrames: chunk.encoderFrames), output)
    }

    // MARK: Lanes

    /// Whether a batch of two or more items, or one item of several chunks (audio longer than 35 s), is decoded in
    /// lanes when the variant's lane functions are loaded (`LaneSet`). Off: one chunk at a time, as
    /// `transcribe(batch:completed:)` describes.
    package var usesLanes = true

    /// Whether `transcribe(batch:completed:)` would decode `items` in lanes now.
    private func lanesApply(to items: [BatchItem], allowingOne: Bool = false) -> [LaneSet]? {
        // A chunk with a word list takes the lanes for its own candidates (`wordSearch`).
        guard usesLanes, items.count >= (allowingOne ? 1 : 2), items.allSatisfy({ $0.options.vocabulary.isEmpty && $0.options.precedingTokens.isEmpty })
        else { return nil }
        let sets = backend.laneSets()
        // Every chunk needs a set that holds it: the one of the full cross-attention length.
        guard let largest = sets.last, largest.crossFrames >= configuration.encoder.maxEncoderFrames else { return nil }
        return sets
    }

    /// An encoded chunk for the lanes, its encoder output copied out of the encoder's reused array.
    private struct LaneChunk {
        let job: Job
        let itemIndex: Int
        let index: Int
        let range: Range<Int>
        let output: MLMultiArray
        let encoderFrames: Int
        let loadingSeconds: TimeInterval
        let featureSeconds: TimeInterval
        let encoderSeconds: TimeInterval
    }

    /// A chunk's features, ready for the encoder.
    private struct PreparedChunk {
        let job: Job
        let itemIndex: Int
        let index: Int
        let range: Range<Int>
        let features: LogMelFeatures
        let loadingSeconds: TimeInterval
        let featureSeconds: TimeInterval
    }

    /// A chunk being decoded in a lane: the state of `GreedyDecoding.run`, kept between calls.
    private struct LaneWork {
        let chunk: LaneChunk
        let maximumNewTokens: Int?
        let repetitionStop: RepetitionStop?
        var output: [Int] = []
        var next = 0
        var steps = 0
        var seconds: TimeInterval = 0
        var reachedLimit = false
        var repetitionDetected = false
        var position: Int { chunk.job.prompt.count + output.count - 1 }
    }

    /// A bounded queue between the feature, encoder and decoder threads. Both encoders can
    /// wait on the same side of a queue. One condition protects its contents and state so
    /// shutdown wakes every waiter, even with a full buffer or no more producers.
    final class LaneFeed<Item>: @unchecked Sendable {
        enum Entry {
            case chunk(Item)
            case failed(Int, any Error)
            case end
        }

        private enum State { case open, finished, cancelled }
        private let condition = NSCondition()
        private let capacity: Int
        private var entries: [Entry] = []
        private var state = State.open

        init(capacity: Int) {
            precondition(capacity > 0)
            self.capacity = capacity
        }

        var isCancelled: Bool { condition.withLock { state == .cancelled } }

        /// Adds an entry, waiting while the feed is full. False once the feed is closed.
        func put(_ entry: Entry) -> Bool {
            condition.withLock {
                while state == .open && entries.count >= capacity { condition.wait() }
                guard state == .open else { return false }
                entries.append(entry)
                condition.broadcast()
                return true
            }
        }

        func take() -> Entry {
            condition.withLock {
                while state == .open && entries.isEmpty { condition.wait() }
                return remove()
            }
        }

        /// The oldest entry, or nil when none is ready.
        func takeIfReady() -> Entry? {
            condition.withLock {
                state == .open && entries.isEmpty ? nil : remove()
            }
        }

        /// Called with the condition locked.
        private func remove() -> Entry {
            guard state != .cancelled, !entries.isEmpty else { return .end }
            let entry = entries.removeFirst()
            condition.broadcast()
            return entry
        }

        /// Normal end of input. Deliver every accepted entry before either reader sees the end.
        func finish() {
            condition.withLock {
                if state == .open { state = .finished }
                condition.broadcast()
            }
        }

        /// Stop immediately. Pending entries are released with the queue, outside the lock.
        func cancel() {
            condition.withLock {
                state = .cancelled
                condition.broadcast()
            }
        }
    }

    /// The batch in lanes. The encoder works ahead on its own thread through every chunk of every item, as far as
    /// `LaneFeed` has room. Each chunk goes to a free lane of the smallest lane set that holds it, where the prefill
    /// starts it; then one call steps every busy lane of a set, the set with the most busy lanes first, and a lane
    /// whose text ends takes the next chunk at once. Items end in any order; `completed` sees them in order.
    ///
    /// A text that outgrows its set's cache (rare: 128 slots for 10 s of audio) is decoded again on its own, with
    /// the session that grows. Timings per item: `features` and `encoder` as always; `decoding` the item's share of
    /// each call it was in; `total` the elapsed time between consecutive results in input order.
    private func transcribeInLanes(_ items: [BatchItem], sets: [LaneSet],
                                   completed: ((Int, Result<Transcription, any Error>) -> Void)?)
        throws -> [Result<Transcription, any Error>]
    {
        // Two threads work ahead of the lanes: one loads the audio and computes each chunk's features, the other
        // runs the encoder on them (on its own the encoder's thread spent a sixth of its time on features). The
        // encoder takes the shortest window that holds a chunk, also where that is the decoder's Neural Engine: with
        // lanes the encoder is the limit, and a window beside the decoder (the rule one chunk at a time follows) is
        // often four times longer than the audio. Measured, quick sets, Nano 8-bit: AMI 149 -> 305 times real time,
        // LibriSpeech clean 222 -> 415, Monsoon 383 -> 536.
        var previousCompletion = ContinuousClock.now
        let prepared = LaneFeed<PreparedChunk>(capacity: 4)
        let feed = LaneFeed<LaneChunk>(capacity: 2 * sets.map(\.lanes).max()!)
        let preparing = Ahead<Void>(on: featureQueue) { [self] in
            var extractors: [Double: FeatureExtractor] = [:]
            for (itemIndex, item) in items.enumerated() {
                guard !prepared.isCancelled else { return }
                do {
                    let extractor = extractors[item.options.dither] ?? FeatureExtractor(dither: item.options.dither)
                    extractors[item.options.dither] = extractor
                    let loading = try loadItem(item, extractor: extractor)
                    let job = loading.job
                    for index in 0 ..< job.ranges.count {
                        let start = ContinuousClock.now
                        let features = try chunkFeatures(index, of: job)
                        let chunk = PreparedChunk(job: job, itemIndex: itemIndex, index: index, range: job.ranges[index],
                                                  features: features, loadingSeconds: index == 0 ? loading.seconds : 0,
                                                  featureSeconds: start.duration(to: .now).seconds)
                        guard prepared.put(.chunk(chunk)) else { return }
                    }
                } catch {
                    guard prepared.put(.failed(itemIndex, error)) else { return }
                }
            }
            prepared.finish()
        }
        // Two encoder threads, one preferring the GPU's windows and one the Neural Engine's, so that both run at once
        // (one thread left the GPU idle on short audio and the Neural Engine idle on long). Chunks may then reach
        // the lanes out of order, which the lanes do not mind.
        let encoderThreads = Countdown(2)
        func encoderLoop(preferring units: ComputeUnits) {
            defer {
                if encoderThreads.countDown() == 0 { feed.finish() }
            }
            while true {
                switch prepared.take() {
                case .end:
                    return
                case .failed(let itemIndex, let error):
                    guard feed.put(.failed(itemIndex, error)) else { return }
                case .chunk(let chunk):
                    do {
                        let start = ContinuousClock.now
                        let copy = try backend.encodeCopy(chunk.features, preferring: units)
                        let encoded = LaneChunk(job: chunk.job, itemIndex: chunk.itemIndex, index: chunk.index, range: chunk.range,
                                                output: copy, encoderFrames: copy.shape[1].intValue,
                                                loadingSeconds: chunk.loadingSeconds, featureSeconds: chunk.featureSeconds,
                                                encoderSeconds: start.duration(to: .now).seconds)
                        guard feed.put(.chunk(encoded)) else { return }
                    } catch {
                        guard feed.put(.failed(chunk.itemIndex, error)) else { return }
                    }
                }
            }
        }
        let encodingOnGPU = Ahead<Void>(on: encoderQueue) { encoderLoop(preferring: .cpuAndGPU) }
        let encodingOnNE = Ahead<Void>(on: secondEncoderQueue) { encoderLoop(preferring: .cpuAndNeuralEngine) }
        defer {
            prepared.cancel()
            feed.cancel()
            preparing.wait()
            encodingOnGPU.wait()
            encodingOnNE.wait()
        }

        var results = [Result<Transcription, any Error>?](repeating: nil, count: items.count)
        var emitted = 0
        var done: [Int: [Int: ChunkTranscription]] = [:]
        func emitReady() {
            while emitted < items.count, let result = results[emitted] {
                // Lanes can finish out of order and overlap. Account for the wall clock
                // exactly once, when the result is ready for delivery in input order.
                let now = ContinuousClock.now
                let timed = result.map { value in
                    var value = value
                    value.timings.total = previousCompletion.duration(to: now).seconds
                    return value
                }
                previousCompletion = now
                results[emitted] = timed
                completed?(emitted, timed)
                emitted += 1
            }
        }
        func fail(_ itemIndex: Int, _ error: any Error) {
            guard results[itemIndex] == nil else { return }
            results[itemIndex] = .failure(error)
            done[itemIndex] = nil
            emitReady()
        }
        /// Records a chunk's text; ends its item when it was the last one left.
        func finish(_ work: LaneWork) {
            let chunk = work.chunk, job = chunk.job
            guard results[chunk.itemIndex] == nil else { return }
            let clock = ContinuousClock.now
            job.timings.decoding += work.seconds
            job.timings.decoderSteps += work.steps
            let endedWithEndOfText = !work.reachedLimit && !work.repetitionDetected
            job.timings.generatedTokens += work.output.count + (endedWithEndOfText ? 1 : 0)
            done[chunk.itemIndex, default: [:]][chunk.index] = ChunkTranscription(
                sampleRange: chunk.range, text: tokenizer.decode(work.output), tokenIDs: work.output,
                reachedTokenLimit: work.reachedLimit, repetitionDetected: work.repetitionDetected)
            let options = job.item.options
            let finished = done[chunk.itemIndex]!.count
            options.progress?(TranscriptionProgress(chunkIndex: chunk.index, chunkCount: job.ranges.count,
                                                    tokenCount: work.output.count,
                                                    fractionCompleted: Double(finished) / Double(job.ranges.count)))
            guard finished == job.ranges.count else { return }
            job.chunks = (0 ..< job.ranges.count).map { done[chunk.itemIndex]![$0]! }
            resolveOverlap(of: job)
            done[chunk.itemIndex] = nil
            let text = ChunkJoining.join(job.chunks.map(\.text), language: options.language)
            job.timings.detokenization += clock.duration(to: .now).seconds
            results[chunk.itemIndex] = .success(Transcription(text: text, unprocessedText: text, chunks: job.chunks,
                                                              language: options.language, mode: options.mode,
                                                              timings: job.timings))
            emitReady()
        }
        let decoding = GreedyDecoding(endOfText: configuration.tokens.eos, maximumSequenceLength: configuration.decoder.maxTokens,
                                      maximumNewTokens: nil)
        /// Takes the token a call gave a lane, as `GreedyDecoding.run` does. Returns true when the chunk is done.
        func advance(_ work: inout LaneWork, _ token: Int) -> Bool {
            if token == decoding.endOfText { return true }
            work.output.append(token)
            if let stop = work.repetitionStop, stop.endsInRepetition(work.output) {
                work.repetitionDetected = true
                return true
            }
            if work.chunk.job.prompt.count + work.output.count >= decoding.maximumSequenceLength
                || work.output.count == work.maximumNewTokens {
                work.reachedLimit = true
                return true
            }
            work.next = token
            return false
        }
        /// Decodes a chunk on its own (the session whose cache grows): a text that outgrew its lane's cache.
        func decodeAlone(_ chunk: LaneChunk, limit: Int?, stop: RepetitionStop?) throws -> LaneWork {
            let start = ContinuousClock.now
            let decoder = try backend.startDecoder(encoderOutput: chunk.output, validEncoderFrames: chunk.encoderFrames)
            let alone = GreedyDecoding(endOfText: decoding.endOfText, maximumSequenceLength: decoding.maximumSequenceLength,
                                       maximumNewTokens: limit, repetitionStop: stop)
            let result = try alone.run(decoder, prompt: chunk.job.prompt)
            var work = LaneWork(chunk: chunk, maximumNewTokens: limit, repetitionStop: stop)
            work.output = result.tokens
            work.steps = result.steps
            work.reachedLimit = result.reachedLimit
            work.repetitionDetected = result.repetitionDetected
            work.seconds = start.duration(to: .now).seconds
            return work
        }

        var free = sets.map { Array((0 ..< $0.lanes).reversed()) }
        var busy = sets.map { _ in [Int: LaneWork]() }
        var pending: LaneChunk?
        var ended = false
        while true {
            try Task.checkCancellation()
            // Fill free lanes with what the encoder has ready (wait for it only when no lane is busy).
            while !ended {
                if pending == nil {
                    let idle = busy.allSatisfy(\.isEmpty)
                    guard let entry = idle ? feed.take() : feed.takeIfReady() else { break }
                    switch entry {
                    case .end:
                        ended = true
                        continue
                    case .failed(let itemIndex, let error):
                        fail(itemIndex, error)
                        continue
                    case .chunk(let chunk):
                        guard results[chunk.itemIndex] == nil else { continue }
                        let job = chunk.job
                        job.timings.audioLoading += chunk.loadingSeconds
                        job.timings.features += chunk.featureSeconds
                        job.timings.encoder += chunk.encoderSeconds
                        pending = chunk
                    }
                }
                guard let chunk = pending,
                      let set = sets.firstIndex(where: { $0.crossFrames >= chunk.encoderFrames }),
                      let lane = free[set].popLast() else { break }
                pending = nil
                let options = chunk.job.item.options
                let budget = options.limitsTokensToAudioLength ? TranscriptionOptions.tokenBudget(sampleCount: chunk.range.count) : nil
                var work = LaneWork(chunk: chunk, maximumNewTokens: [options.maximumTokensPerChunk, budget].compactMap { $0 }.min(),
                                    repetitionStop: options.stopsRepetitionLoops ? RepetitionStop() : nil)
                let start = ContinuousClock.now
                do {
                    let first = try sets[set].start(lane: lane, encoderOutput: chunk.output, validFrames: chunk.encoderFrames,
                                                    prompt: chunk.job.prompt)
                    work.steps = 1
                    work.seconds = start.duration(to: .now).seconds
                    if advance(&work, first) {
                        free[set].append(lane)
                        finish(work)
                    } else {
                        busy[set][lane] = work
                    }
                } catch {
                    free[set].append(lane)
                    fail(chunk.itemIndex, error)
                }
            }
            guard let set = busy.indices.max(by: { busy[$0].count < busy[$1].count }), !busy[set].isEmpty else {
                if ended && pending == nil { break } else { continue }
            }
            // A text that has filled its lane's cache is decoded again on its own.
            for (lane, work) in busy[set] where work.position >= sets[set].slots {
                busy[set][lane] = nil
                free[set].append(lane)
                do {
                    finish(try decodeAlone(work.chunk, limit: work.maximumNewTokens, stop: work.repetitionStop))
                } catch is CancellationError {
                    throw CancellationError()
                } catch {
                    fail(work.chunk.itemIndex, error)
                }
            }
            let lanes = busy[set].keys.sorted()
            guard !lanes.isEmpty else { continue }
            let start = ContinuousClock.now
            let next: [Int]
            do {
                next = try sets[set].step(lanes.map { (lane: $0, token: busy[set][$0]!.next, position: busy[set][$0]!.position) })
            } catch {
                for lane in lanes {
                    fail(busy[set][lane]!.chunk.itemIndex, error)
                    busy[set][lane] = nil
                    free[set].append(lane)
                }
                continue
            }
            let share = start.duration(to: .now).seconds / Double(lanes.count)
            for (lane, token) in zip(lanes, next) {
                var work = busy[set][lane]!
                work.steps += 1
                work.seconds += share
                if advance(&work, token) {
                    busy[set][lane] = nil
                    free[set].append(lane)
                    finish(work)
                } else {
                    busy[set][lane] = work
                }
            }
        }
        return results.map { $0 ?? .failure(CancellationError()) }
    }

    /// An item of a batch while it is worked on. `samples`, `ranges` and `prompt` are set once, before any chunk is
    /// handed on; the rest is touched by the decoding thread only.
    private final class Job {
        let item: BatchItem
        let prompt: [Int]
        let samples: [Float]
        let ranges: [Range<Int>]
        let extractor: FeatureExtractor
        var chunks: [ChunkTranscription] = []
        var timings: TranscriptionTimings

        init(item: BatchItem, prompt: [Int], samples: [Float], ranges: [Range<Int>], extractor: FeatureExtractor) {
            self.item = item
            self.prompt = prompt
            self.samples = samples
            self.ranges = ranges
            self.extractor = extractor
            timings = TranscriptionTimings(audioDuration: Double(samples.count) / Double(AudioFormat.sampleRate))
        }
    }

    /// One chunk through the encoder, with what that took.
    private struct EncodedChunk {
        let job: Job
        let index: Int
        let range: Range<Int>
        /// The encoder's output array, which the next run of the encoder overwrites.
        let output: MLMultiArray
        let encoderFrames: Int
        var loadingSeconds: TimeInterval = 0
        let featureSeconds: TimeInterval
        let encoderSeconds: TimeInterval
    }

    /// An item's samples, the checks on them and its chunking, with the seconds that took: the start of
    /// `encodeFirstChunk`, for the lanes' pipeline.
    private func loadItem(_ item: BatchItem, extractor: FeatureExtractor) throws -> (job: Job, seconds: TimeInterval) {
        let start = ContinuousClock.now
        let prompt = try folder.prompt(for: item.options)
        let samples = try item.samples()
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(nil) }
        let minimum = FeatureExtractor.minimumSampleCount
        guard samples.count >= minimum else {
            throw TranscriptionError.audioTooShort(sampleCount: samples.count, minimum: minimum)
        }
        guard samples.withUnsafeBufferPointer({ vDSP.sum($0).isFinite }) || samples.allSatisfy(\.isFinite) else {
            throw TranscriptionError.invalidAudio(reason: "the samples contain NaN or infinite values")
        }
        let job = Job(item: item, prompt: prompt, samples: samples, ranges: chunks(of: samples, options: item.options), extractor: extractor)
        return (job, start.duration(to: .now).seconds)
    }

    /// Takes the overlap out of a finished item's chunks, unless a second try comes first (`joined` does it then).
    private func resolveOverlap(of job: Job) {
        let options = job.item.options
        guard !(Self.triesAgain(options) && job.chunks.contains { Self.looped($0, options) }) else { return }
        job.chunks = ChunkOverlap.resolve(job.chunks, tokenizer: tokenizer)
    }

    private func chunks(of samples: [Float], options: TranscriptionOptions) -> [Range<Int>] {
        chunker.chunks(of: samples, overlap: min(max(options.chunkOverlap, 0), 12))
    }

    /// The features of chunk `index` of `job`, padded as `encodeChunk` pads them.
    private func chunkFeatures(_ index: Int, of job: Job) throws -> LogMelFeatures {
        var chunk = Array(job.samples[job.ranges[index]])
        let paddedLength = Int(TranscriptionOptions.shortAudioPaddingDuration * Double(AudioFormat.sampleRate))
        if job.item.options.padsShortAudio, chunk.count < paddedLength {
            chunk += [Float](repeating: 0, count: paddedLength - chunk.count)
        }
        return try job.extractor.features(for: chunk)
    }

    /// The first stage for an item's first chunk: its samples, the checks on them, the chunking, and the chunk's
    /// features and encoder output. Runs on the encoder's thread.
    private func encodeFirstChunk(of item: BatchItem, extractor: FeatureExtractor, whileDecoding: Bool) throws -> EncodedChunk {
        let start = ContinuousClock.now
        let prompt = try folder.prompt(for: item.options)
        let samples = try item.samples()
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(nil) }
        let minimum = FeatureExtractor.minimumSampleCount
        guard samples.count >= minimum else {
            throw TranscriptionError.audioTooShort(sampleCount: samples.count, minimum: minimum)
        }
        guard samples.withUnsafeBufferPointer({ vDSP.sum($0).isFinite }) || samples.allSatisfy(\.isFinite) else {
            throw TranscriptionError.invalidAudio(reason: "the samples contain NaN or infinite values")
        }
        let loaded = ContinuousClock.now
        let job = Job(item: item, prompt: prompt, samples: samples, ranges: chunks(of: samples, options: item.options), extractor: extractor)
        var chunk = try encodeChunk(0, of: job, whileDecoding: whileDecoding, chunkingStart: loaded)
        chunk.loadingSeconds = start.duration(to: loaded).seconds
        return chunk
    }

    /// The first stage for chunk `index` of `job`: features and encoder output. Runs on the encoder's thread; reads
    /// what of the job never changes.
    private func encodeChunk(_ index: Int, of job: Job, whileDecoding: Bool,
                             chunkingStart: ContinuousClock.Instant? = nil) throws -> EncodedChunk {
        let start = chunkingStart ?? .now
        let range = job.ranges[index]
        var chunk = Array(job.samples[range])
        let paddedLength = Int(TranscriptionOptions.shortAudioPaddingDuration * Double(AudioFormat.sampleRate))
        if job.item.options.padsShortAudio, chunk.count < paddedLength {
            chunk += [Float](repeating: 0, count: paddedLength - chunk.count)
        }
        let features = try job.extractor.features(for: chunk)
        let encoding = ContinuousClock.now
        let output = try backend.encode(features, whileDecoding: whileDecoding)
        return EncodedChunk(job: job, index: index, range: range, output: output,
                            encoderFrames: VariantConfiguration.encoderFrameCount(featureFrames: features.frameCount),
                            featureSeconds: start.duration(to: encoding).seconds,
                            encoderSeconds: encoding.duration(to: .now).seconds)
    }

    private func featureExtractor(dither: Double) -> FeatureExtractor {
        if dither != featureExtractorDither {
            featureExtractor = FeatureExtractor(dither: dither)
            featureExtractorDither = dither
        }
        return featureExtractor
    }

    // MARK: Stages, also driven one by one by the parity tool

    /// Runs the audio encoder on one chunk's features: `encoder_output [1, S, D]` in the build's precision, with at
    /// least the chunk's valid encoder frames (438 rows in format 1; the rows of the window it ran in in format 2).
    /// The array is reused: the next call overwrites it.
    package func encode(_ features: LogMelFeatures) throws -> MLMultiArray {
        try backend.encode(features, whileDecoding: false)
    }

    /// The decoder, started on a chunk's encoder output (`validEncoderFrames` valid rows first): feed it the prompt,
    /// then tokens. In format 1 this runs CrossKV; in format 2 the prompt's call does that work.
    package func startDecoder(encoderOutput: MLMultiArray, validEncoderFrames: Int) throws -> any TokenDecoder {
        try backend.startDecoder(encoderOutput: encoderOutput, validEncoderFrames: validEncoderFrames)
    }

    /// An encoder output made from float32 values (`frames` rows of D), padded with zero rows to 438 and stored in
    /// the build's precision: how the parity tool feeds the reference's encoder output to the decoder.
    package func encoderOutput(from values: [Float], frames: Int) throws(TranscriptionError) -> MLMultiArray {
        let e = configuration.encoder
        let array = try MultiArrays.makeShared([1, e.maxEncoderFrames, e.hiddenSize], backend.interModelType)
        values.withUnsafeBufferPointer { MultiArrays.setRows(array, $0, rows: frames, columns: e.hiddenSize) }
        return array
    }
}

/// One piece of work running on another thread, whose result the starting thread picks up later.
///
/// The work is not `Sendable`: it uses the engine's encoder and that encoder's arrays, which nothing else touches
/// while the work runs (the engine starts the next piece only after it has taken the last one's result).
private final class Ahead<Value>: @unchecked Sendable {
    private struct Work: @unchecked Sendable {
        let run: () throws -> Value
    }

    private var result: Result<Value, any Error>?
    private let finished = DispatchSemaphore(value: 0)

    init(on queue: DispatchQueue, _ work: @escaping () throws -> Value) {
        let work = Work(run: work)
        queue.async { [self] in
            result = Result { try work.run() }
            finished.signal()
        }
    }

    /// Waits for the work to end, whatever its result.
    func wait() {
        finished.wait()
        finished.signal()
    }

    /// Waits for the work and gives its result, or throws its error.
    func get() throws -> Value {
        wait()
        return try result!.get()
    }
}

/// A count that several threads take down, each learning what is left.
private final class Countdown: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Int

    init(_ value: Int) {
        self.value = value
    }

    func countDown() -> Int {
        lock.withLock {
            value -= 1
            return value
        }
    }
}
