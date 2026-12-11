import Accelerate
import CoreML
import Foundation

/// The whole pipeline over one loaded variant, synchronous and single-threaded: chunking, features, AudioEncoder,
/// CrossKV, the greedy loop, detokenization and joining. `Transcriber` runs it on its own queue; the parity tool
/// drives its stages one at a time.
///
/// Not thread-safe: it reuses its input and cache arrays from call to call.
package final class TranscriptionEngine {
    package let folder: ModelFolder
    /// The units the models were loaded with (never `.recommended`).
    package let computeUnits: ModelComputeUnits
    package private(set) var loadTimings: ModelLoadTimings
    private let models: CoreMLModels
    private let decoderSession: TextDecoderSession
    private let chunker: AudioChunker
    private let featureInput: MLMultiArray
    private let featureMask: MLMultiArray
    private let encoderInputs: FixedFeatureProvider
    private let noOptions = MLPredictionOptions()
    private var featureExtractor: FeatureExtractor
    private var featureExtractorDither: Double

    package static func load(_ folder: ModelFolder, computeUnits: ModelComputeUnits, compiledModelCache: URL,
                             progress: (@Sendable (ModelLoadingProgress) -> Void)? = nil)
        async throws(TranscriptionError) -> TranscriptionEngine
    {
        let reporter = progress.map {
            LoadingProgressReporter(folder: folder, compiledModelCache: compiledModelCache, handler: $0)
        }
        // `.recommended` becomes the variant's runtime setting for this platform, or the platform default.
        let computeUnits = computeUnits.resolved(for: folder.configuration)
        // Core ML stops the process when the GPU path runs out of address space (an iPhone app has little): refuse
        // such a load with an error instead.
        try AddressSpace.checkRoomForGPU(folder, computeUnits)
        let (models, timings) = try await CoreMLModels.load(folder, computeUnits: computeUnits,
                                                             compiledModelCache: compiledModelCache, progress: reporter)
        let engine = try TranscriptionEngine(folder: folder, computeUnits: computeUnits, models: models,
                                             loadTimings: timings)
        reporter?.report(.warmingUp, model: nil)
        let start = ContinuousClock.now
        try engine.warmUp()
        engine.loadTimings.warmUp = start.duration(to: .now).seconds
        return engine
    }

    /// Runs each model once on silence. The first prediction of a loaded model is much slower than the next ones
    /// (measured: about 2.5 s on the GPU for nano-fp16, against 60 ms afterwards), so it belongs to loading, not to
    /// the caller's first transcription.
    private func warmUp() throws(TranscriptionError) {
        do {
            setEncoderInput(LogMelFeatures(frameCount: FeatureExtractor.minimumSampleCount / FeatureExtractor.hopLength,
                                           values: [Float](repeating: 0, count: 2 * configuration.encoder.numMelBins)))
            let cross = try crossAttention(try encode())
            let decoder = startDecoder(crossKeys: cross.keys, crossValues: cross.values, validEncoderFrames: 1)
            _ = try decoder.step(token: configuration.tokens.decoderStart, position: 0, Argmax.index)
        } catch let error as TranscriptionError {
            throw error
        } catch {
            throw .predictionFailed(model: "warm-up", reason: String(describing: error))
        }
    }

    private init(folder: ModelFolder, computeUnits: ModelComputeUnits, models: CoreMLModels,
                 loadTimings: ModelLoadTimings) throws(TranscriptionError) {
        let config = folder.configuration
        self.folder = folder
        self.computeUnits = computeUnits
        self.models = models
        self.loadTimings = loadTimings
        decoderSession = try TextDecoderSession(model: models.decoder, configuration: config,
                                                cacheType: models.interModelType)
        chunker = AudioChunker(maxChunkSeconds: config.frontend.maxAudioClipS,
                               boundarySearchSeconds: config.frontend.overlapChunkSecond,
                               energyWindowLength: config.frontend.minEnergyWindowSamples)
        featureInput = try MultiArrays.make([1, config.encoder.maxFeatureFrames, config.encoder.numMelBins], .float32)
        featureMask = try MultiArrays.make([1, config.encoder.maxFeatureFrames], .float32)
        encoderInputs = FixedFeatureProvider(["input_features": featureInput, "feature_mask": featureMask])
        featureExtractorDither = TranscriptionOptions.defaultDither
        featureExtractor = FeatureExtractor(dither: featureExtractorDither)
    }

    package var configuration: VariantConfiguration { folder.configuration }
    package var tokenizer: Tokenizer { folder.tokenizer }

    // MARK: The whole pipeline

    /// Transcribes 16 kHz mono samples. The post-processor in `options` is not applied here (it is async; the
    /// caller applies it to `unprocessedText`), and `timings.total` covers this call only.
    package func transcribe(_ samples: [Float], options: TranscriptionOptions) throws -> Transcription {
        let start = ContinuousClock.now
        let prompt = try folder.prompt(for: options)
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(nil) }
        let minimum = FeatureExtractor.minimumSampleCount
        guard samples.count >= minimum else {
            throw TranscriptionError.audioTooShort(sampleCount: samples.count, minimum: minimum)
        }
        guard samples.withUnsafeBufferPointer({ vDSP.sum($0).isFinite }) || samples.allSatisfy(\.isFinite) else {
            throw TranscriptionError.invalidAudio(reason: "the samples contain NaN or infinite values")
        }
        let extractor = featureExtractor(dither: options.dither)
        let repetitionStop = options.stopsRepetitionLoops ? RepetitionStop() : nil
        let paddedLength = Int(TranscriptionOptions.shortAudioPaddingDuration * Double(AudioFormat.sampleRate))
        var timings = TranscriptionTimings(audioDuration: Double(samples.count) / Double(AudioFormat.sampleRate))
        var clock = ContinuousClock.now
        func lap() -> TimeInterval {
            let now = ContinuousClock.now
            defer { clock = now }
            return clock.duration(to: now).seconds
        }

        let ranges = chunker.chunks(of: samples)
        timings.features += lap()
        var chunks: [ChunkTranscription] = []
        for (index, range) in ranges.enumerated() {
            try Task.checkCancellation()
            let done = Double(range.lowerBound) / Double(samples.count)
            options.progress?(TranscriptionProgress(chunkIndex: index, chunkCount: ranges.count, tokenCount: 0,
                                                    fractionCompleted: done))
            var chunk = Array(samples[range])
            if options.padsShortAudio, chunk.count < paddedLength {
                chunk += [Float](repeating: 0, count: paddedLength - chunk.count)
            }
            let features = try extractor.features(for: chunk)
            setEncoderInput(features)
            timings.features += lap()
            let encoderOutput = try encode()
            timings.encoder += lap()
            let (crossKeys, crossValues) = try crossAttention(encoderOutput)
            timings.crossKV += lap()
            decoderSession.begin(crossKeys: crossKeys, crossValues: crossValues,
                                 validEncoderFrames: VariantConfiguration.encoderFrameCount(featureFrames: features.frameCount))
            let budget = options.limitsTokensToAudioLength
                ? TranscriptionOptions.tokenBudget(sampleCount: range.count) : nil
            let limit = [options.maximumTokensPerChunk, budget].compactMap { $0 }.min()
            let decoding = GreedyDecoding(endOfText: configuration.tokens.eos,
                                          maximumSequenceLength: decoderSession.capacity,
                                          maximumNewTokens: limit, repetitionStop: repetitionStop)
            let result = try decoding.run(decoderSession, prompt: prompt) { count in
                options.progress?(TranscriptionProgress(chunkIndex: index, chunkCount: ranges.count, tokenCount: count,
                                                        fractionCompleted: done))
            }
            timings.decoding += lap()
            timings.decoderSteps += result.steps
            timings.generatedTokens += result.tokens.count + (result.endedWithEndOfText ? 1 : 0)
            chunks.append(ChunkTranscription(sampleRange: range, text: tokenizer.decode(result.tokens),
                                             tokenIDs: result.tokens, reachedTokenLimit: result.reachedLimit,
                                             repetitionDetected: result.repetitionDetected))
            timings.detokenization += lap()
        }
        let text = ChunkJoining.join(chunks.map(\.text), language: options.language)
        timings.detokenization += lap()
        options.progress?(TranscriptionProgress(chunkIndex: ranges.count - 1, chunkCount: ranges.count,
                                                tokenCount: chunks.last?.tokenIDs.count ?? 0, fractionCompleted: 1))
        timings.total = start.duration(to: .now).seconds
        return Transcription(text: text, unprocessedText: text, chunks: chunks, language: options.language,
                             mode: options.mode, timings: timings)
    }

    private func featureExtractor(dither: Double) -> FeatureExtractor {
        if dither != featureExtractorDither {
            featureExtractor = FeatureExtractor(dither: dither)
            featureExtractorDither = dither
        }
        return featureExtractor
    }

    // MARK: Stages, also driven one by one by the parity tool

    /// Lays out one chunk's features as the encoder's fixed input: rows at and after `frameCount` zero, and the
    /// mask 1 for valid frames (docs/model-contract.md section 2.1).
    package func setEncoderInput(_ features: LogMelFeatures) {
        let capacity = configuration.encoder.maxFeatureFrames
        precondition(features.frameCount <= capacity, "\(features.frameCount) frames, encoder capacity \(capacity)")
        features.values.withUnsafeBufferPointer {
            MultiArrays.setRows(featureInput, $0, rows: features.frameCount, columns: configuration.encoder.numMelBins)
        }
        let mask = [Float](repeating: 1, count: features.frameCount)
            + [Float](repeating: 0, count: capacity - features.frameCount)
        mask.withUnsafeBufferPointer { MultiArrays.setRows(featureMask, $0, rows: 1, columns: capacity) }
    }

    /// Runs the AudioEncoder on the input set by `setEncoderInput`: `encoder_output [1, 438, D]` in the build's
    /// precision, to be handed on untouched.
    package func encode() throws -> MLMultiArray {
        try models.encoder.predict("AudioEncoder", encoderInputs, options: noOptions) {
            try $0.array("encoder_output", of: "AudioEncoder")
        }
    }

    /// Runs CrossKV on an encoder output: `cross_keys` and `cross_values`, `[L, 8, 438, 128]`.
    package func crossAttention(_ encoderOutput: MLMultiArray) throws -> (keys: MLMultiArray, values: MLMultiArray) {
        try models.crossKV.predict("CrossKV", FixedFeatureProvider(["encoder_output": encoderOutput]),
                                   options: noOptions) {
            (try $0.array("cross_keys", of: "CrossKV"), try $0.array("cross_values", of: "CrossKV"))
        }
    }

    /// The decoder, started on a chunk's cross-attention inputs.
    package func startDecoder(crossKeys: MLMultiArray, crossValues: MLMultiArray, validEncoderFrames: Int)
        -> TextDecoderSession
    {
        decoderSession.begin(crossKeys: crossKeys, crossValues: crossValues, validEncoderFrames: validEncoderFrames)
        return decoderSession
    }

    /// An encoder output made from float32 values (`frames` rows of D), padded with zero rows to 438 and stored in
    /// the build's precision: how the parity tool feeds the reference's encoder output to CrossKV.
    package func encoderOutput(from values: [Float], frames: Int) throws(TranscriptionError) -> MLMultiArray {
        let e = configuration.encoder
        let array = try MultiArrays.make([1, e.maxEncoderFrames, e.hiddenSize], models.interModelType)
        values.withUnsafeBufferPointer { MultiArrays.setRows(array, $0, rows: frames, columns: e.hiddenSize) }
        return array
    }
}
