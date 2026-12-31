import CoreML
import Foundation

/// Times the words of a completed transcription, or a supplied transcript of one clip.
/// The separate Nano alignment model works with any TranscribeKit variant. Load it once
/// and reuse it. A call runs one encoder pass per nonempty chunk, with no text decoding.
public actor WordAligner {
    private let queue = DispatchSerialQueue(label: "TranscribeKit.WordAligner", qos: .userInitiated)
    public nonisolated var unownedExecutor: UnownedSerialExecutor { queue.asUnownedSerialExecutor() }

    private let tokenizer: AlignmentTokenizer
    private let model: MLModel
    private let extractor = FeatureExtractor()
    private let features: MLMultiArray
    private let mask: MLMultiArray

    /// Loads the aligner a store names. `HuggingFaceModelStore` downloads it first if it is not on disk (606 MB), checks
    /// every file as it does for a transcription model, and reports `progress` meanwhile.
    public init(model name: String = "word-aligner", store: some ModelStore, computeUnits: ComputeUnits = .recommended,
                progress: (@Sendable (ModelDownloadProgress) -> Void)? = nil) async throws {
        let directory = try await store.directory(for: name, progress: progress)
        try await self.init(modelDirectory: directory, computeUnits: computeUnits)
    }

    /// Load a directory made by the conversion tool, with both tokenizer files and
    /// WordAligner.mlmodelc or WordAligner.mlpackage. The latter is compiled once and cached.
    /// The alignment export is tuned for the CPU and Neural Engine on both Mac and iPhone.
    /// Its compute units are independent of the transcription model's recommendations.
    public init(modelDirectory: URL, computeUnits: ComputeUnits = .recommended,
                compiledModelCacheDirectory: URL? = nil) async throws {
        let compiled = modelDirectory.appendingPathComponent("WordAligner.mlmodelc")
        let package = modelDirectory.appendingPathComponent("WordAligner.mlpackage")
        let installed = FileManager.default.fileExists(atPath: compiled.path)
        guard installed || FileManager.default.fileExists(atPath: package.path) else {
            throw TranscriptionError.modelNotFound(package)
        }
        tokenizer = try AlignmentTokenizer(directory: modelDirectory)
        let url: URL
        if installed {
            url = compiled
        } else {
            do {
                url = try await CompiledModelCache.compiledModel(
                    for: package, in: compiledModelCacheDirectory ?? CompiledModelCache.defaultDirectory)
            } catch {
                throw TranscriptionError.modelLoadingFailed(model: "WordAligner", reason: error.localizedDescription)
            }
        }
        let units: ComputeUnits = computeUnits == .recommended ? .cpuAndNeuralEngine : computeUnits
        let loaded = try await ModelLoader.load(url, name: "WordAligner", units: units, progress: nil)
        let problems = ModelLoader.interfaceProblems(loaded.model, "WordAligner",
            inputs: [("input_features", [1, 3500, 128], .float32), ("feature_mask", [1, 3500], .float32)],
            outputs: [("timestamp_logits", [1, 438, AlignmentTokenizer.blank + 1], .float32),
                      ("boundary_logits", [1, 3500, 2], .float32)])
        guard problems.isEmpty else {
            throw TranscriptionError.invalidModel(modelDirectory, reason: problems.joined(separator: "; "))
        }
        model = loaded.model
        features = try MultiArrays.make([1, 3500, 128], .float32)
        mask = try MultiArrays.make([1, 3500], .float32)
    }

    /// Time the words of the original chunks using the same audio file. The text of a
    /// post-processor can omit words and is deliberately left out of alignment.
    /// The optional progress callback receives the number of completed chunks and the total.
    public func align(_ transcription: Transcription, contentsOf url: URL,
                      progress: (@Sendable (Int, Int) -> Void)? = nil) async throws -> WordAlignment {
        let audio = try await CaptionAudio(contentsOf: url)
        return try align(chunks: transcription.chunks, language: transcription.language,
                         audio: audio.samples, progress: progress)
    }

    /// Time the original chunks using the same mono samples and rate as the transcription.
    public func align(_ transcription: Transcription, samples: [Float], sampleRate: Double = 16_000,
                      progress: (@Sendable (Int, Int) -> Void)? = nil) throws -> WordAlignment {
        try align(chunks: transcription.chunks, language: transcription.language,
                  audio: resample(samples, sampleRate), progress: progress)
    }

    /// Force-align a known transcript of a clip of at most 35 seconds. This places the given
    /// words in order, even if they are wrong. It does not verify the transcript.
    public func align(text: String, contentsOf url: URL, language: Language? = nil) async throws -> WordAlignment {
        let audio = try await CaptionAudio(contentsOf: url)
        return try align(text: text, audio: audio.samples, language: language)
    }

    /// Force-align a known transcript of at most 35 seconds of mono audio.
    public func align(text: String, samples: [Float], sampleRate: Double = 16_000,
                      language: Language? = nil) throws -> WordAlignment {
        try align(text: text, audio: resample(samples, sampleRate), language: language)
    }

    private func resample(_ samples: [Float], _ rate: Double) throws -> [Float] {
        try Task.checkCancellation()
        do {
            return try AudioLoader.load(samples: samples, sampleRate: rate)
        } catch let error as AudioLoadingError {
            throw TranscriptionError(error, url: nil)
        }
    }

    private func align(text: String, audio: [Float], language: Language?) throws -> WordAlignment {
        guard !audio.isEmpty else { throw TranscriptionError.emptyAudio(nil) }
        let chunk = ChunkTranscription(sampleRange: audio.indices, text: text, tokenIDs: [], reachedTokenLimit: false)
        return try align(chunks: [chunk], language: language, audio: audio)
    }

    /// Check the entire partition before slicing user-decodable chunk ranges.
    static func check(_ chunks: [ChunkTranscription], sampleCount: Int) throws {
        guard sampleCount > 0 else { throw TranscriptionError.emptyAudio(nil) }
        var next = 0
        for chunk in chunks {
            let range = chunk.sampleRange
            guard range.lowerBound == next, range.upperBound <= sampleCount, !range.isEmpty else {
                throw TranscriptionError.invalidAudio(reason: "the chunks do not match the recording")
            }
            guard range.count <= 35 * AudioFormat.sampleRate else {
                throw TranscriptionError.invalidOptions(reason: "align at most 35 seconds per chunk")
            }
            next = range.upperBound
        }
        guard next == sampleCount else {
            throw TranscriptionError.invalidAudio(reason: "the chunks do not cover the whole recording")
        }
    }

    private func align(chunks: [ChunkTranscription], language: Language?, audio: [Float],
                       progress: (@Sendable (Int, Int) -> Void)? = nil) throws -> WordAlignment {
        if let language, !Language.transcribe2.contains(language) {
            throw TranscriptionError.unsupportedLanguage(language)
        }
        try Self.check(chunks, sampleCount: audio.count)
        // Use the same recording-wide spacing decision as ChunkJoining, even on
        // multilingual recordings. Tokenization itself still follows each chunk.
        let separate = language?.separatesWordsWithSpaces
            ?? !PythonText.isMostlyChineseOrJapanese(chunks.map(\.text).joined())
        var words: [WordTimestamp] = [], fallback: [Int] = []
        for (index, chunk) in chunks.enumerated() {
            try Task.checkCancellation()
            var targets = try tokenizer.targets(chunk.text, language: language)
            guard !targets.isEmpty else {
                progress?(index + 1, chunks.count)
                continue
            }
            if !words.isEmpty, separate {
                targets[0].caption = " " + targets[0].caption
            }
            let samples = Array(audio[chunk.sampleRange])
            let minimum = FeatureExtractor.minimumSampleCount
            guard samples.count >= minimum else {
                throw TranscriptionError.audioTooShort(sampleCount: samples.count, minimum: minimum)
            }
            guard samples.allSatisfy(\.isFinite) else {
                throw TranscriptionError.invalidAudio(reason: "the samples contain NaN or infinite values")
            }
            let input = try extractor.features(for: samples)
            let labels = targets.flatMap(\.labels)
            let rows = VariantConfiguration.encoderFrameCount(featureFrames: input.frameCount)
            guard labels.count <= rows * 2 else {
                throw TranscriptionError.invalidOptions(reason: "too many labels for the audio in chunk \(index)")
            }
            let (scores, boundaries) = try predict(input, rows: rows, labels: labels)
            try Task.checkCancellation()
            let alignment = try WordTiming.align(targets, frames: input.frameCount, scores: scores,
                                                 boundaries: boundaries, sampleOffset: chunk.sampleRange.lowerBound)
            words += alignment.words
            if alignment.ctcOnly { fallback.append(index) }
            progress?(index + 1, chunks.count)
        }
        try Task.checkCancellation()
        return WordAlignment(words: words, ctcOnlyChunks: fallback)
    }

    private func predict(_ input: LogMelFeatures, rows: Int, labels: [Int]) throws -> ([Float], [Float]) {
        input.values.withUnsafeBufferPointer {
            MultiArrays.setRows(features, $0, rows: input.frameCount, columns: FeatureExtractor.melBinCount)
        }
        let valid = [Float](repeating: 1, count: input.frameCount)
            + [Float](repeating: 0, count: FeatureExtractor.maximumFrameCount - input.frameCount)
        valid.withUnsafeBufferPointer { MultiArrays.setRows(mask, $0, rows: 1, columns: valid.count) }
        let inputs = FixedFeatureProvider(["input_features": features, "feature_mask": mask])
        return try model.predict("WordAligner", inputs, options: MLPredictionOptions()) { outputs in
            let timestamps = try outputs.array("timestamp_logits", of: "WordAligner")
            let boundaries = try outputs.array("boundary_logits", of: "WordAligner")
            // Only target columns can contribute to the path. Avoid copying 26 MB per chunk.
            let columns = [AlignmentTokenizer.blank] + labels
            var scores: [Float] = []
            scores.reserveCapacity(rows * columns.count)
            timestamps.withUnsafeBytes { bytes in
                let strides = timestamps.strides.map(\.intValue)
                let values = bytes.bindMemory(to: Float.self)
                for row in 0 ..< rows {
                    let offset = row * strides[1]
                    for column in columns { scores.append(values[offset + column * strides[2]]) }
                }
            }
            return (scores, MultiArrays.rows(of: boundaries, count: input.frameCount))
        }
    }
}
