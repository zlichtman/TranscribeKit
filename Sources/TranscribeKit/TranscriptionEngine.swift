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

    /// One piece of audio of a batch: how to get its 16 kHz mono samples, and its options. `samples` is called once,
    /// on another thread than the caller's, while the piece before it is being decoded.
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
                let decoder = try backend.startDecoder(encoderOutput: chunk.output, validEncoderFrames: chunk.encoderFrames)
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
                let result = try decoding.run(decoder, prompt: job.prompt) { count in
                    options.progress?(TranscriptionProgress(chunkIndex: chunk.index, chunkCount: job.ranges.count,
                                                            tokenCount: count, fractionCompleted: done))
                }
                job.timings.decoding += lap()
                job.timings.decoderSteps += result.steps
                job.timings.generatedTokens += result.tokens.count + (result.endedWithEndOfText ? 1 : 0)
                job.chunks.append(ChunkTranscription(sampleRange: chunk.range, text: tokenizer.decode(result.tokens),
                                                     tokenIDs: result.tokens, reachedTokenLimit: result.reachedLimit,
                                                     repetitionDetected: result.repetitionDetected))
                job.timings.detokenization += lap()
                guard isLastChunk else { continue }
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
        let job = Job(item: item, prompt: prompt, samples: samples, ranges: chunker.chunks(of: samples), extractor: extractor)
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
