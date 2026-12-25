import CoreML
import Foundation

/// The models of a loaded variant as the pipeline uses them, whatever the variant's format: features in, encoder
/// output out; encoder output in, a decoder started on it out.
///
/// Not thread-safe: an implementation reuses its input, output and cache arrays from call to call.
protocol EngineBackend: AnyObject {
    /// The type of the tensors that travel between models and of the decoder's cache.
    var interModelType: MLMultiArrayDataType { get }
    /// Seconds each loading step took.
    var loadTimings: ModelLoadTimings { get }

    /// Runs the audio encoder on one chunk's features: `encoder_output [1, S, D]` in the build's precision, its
    /// first `encoderFrameCount(features.frameCount)` rows valid. The array is reused: the next call overwrites it.
    ///
    /// `whileDecoding` says that the decoder is at work on another thread during this call (the pipeline of
    /// `TranscriptionEngine.transcribe(batch:completed:)`). A backend with a choice then runs the encoder where
    /// the decoder is not.
    func encode(_ features: LogMelFeatures, whileDecoding: Bool) throws -> MLMultiArray

    /// The encoder output of one chunk as an array of its own (`[1, valid frames, D]`), safe to call from several
    /// threads at once: the lanes' encoder threads (`TranscriptionEngine.transcribeInLanes`). `preferring`: the
    /// compute units of the window to use when a window there holds the chunk.
    func encodeCopy(_ features: LogMelFeatures, preferring units: ComputeUnits?) throws -> MLMultiArray

    /// A decoder started on a chunk's encoder output (at least `validEncoderFrames` rows): the next thing to feed
    /// it is the prompt. The decoder is reused: the next call starts it again.
    func startDecoder(encoderOutput: MLMultiArray, validEncoderFrames: Int) throws -> any TokenDecoder

    /// Runs every model once, so that the first transcription runs at full speed. `prompt` is any valid prompt.
    /// Returns the seconds each model's (in format 2, each function's) first prediction took.
    func warmUp(prompt: [Int]) throws -> [String: TimeInterval]

    /// What the backend has not loaded: pieces it runs without, each of which makes some audio faster. Nil when
    /// everything is loaded.
    var remainder: (any RemainingLoad)? { get }

    /// The encoder windows in use, in feature frames, and the decoder's cross-attention lengths in use, in encoder
    /// frames, both ascending. A piece loaded in the background joins when the next chunk starts.
    var windowLengths: [Int] { get }
    var decoderSizes: [Int] { get }

    /// The lane sets loaded so far (`LaneSet`), by cross-attention length, ascending; empty when the variant has
    /// no lane functions or they are not loaded yet. Sets loaded in the background join at this call.
    func laneSets() -> [LaneSet]
}

/// The pieces of a variant a backend runs without, and their loading (docs/windows.md, "Loading").
protocol RemainingLoad: Sendable {
    /// How many models or functions are left when nothing has run.
    var functionCount: Int { get }
    /// Loads every piece that is left, in order, with its first prediction. The backend uses each from when it is
    /// ready. Checks for cancellation between pieces. `prompt` is any valid prompt.
    func run(prompt: [Int], progress: LoadingProgressReporter?) async throws
    /// The seconds the pieces loaded so far took (`load` and `warmUps`).
    var timings: ModelLoadTimings { get }
    /// Whether `run` has ended without an error: everything is loaded, but for `leftOut`.
    var isFinished: Bool { get }
    /// The pieces `run` did not load because the app's memory might not have held them (`MemoryRoom`), by the
    /// names of their functions.
    var leftOut: [String] { get }
}

/// Runs `body` and adds the seconds it took to `seconds[name]`.
private func timed<R>(_ name: String, into seconds: inout [String: TimeInterval], _ body: () throws -> R) rethrows -> R {
    let start = ContinuousClock.now
    defer { seconds[name, default: 0] += start.duration(to: .now).seconds }
    return try body()
}

/// A chunk of silence for a warm-up: two feature frames of zeros.
private func warmUpFeatures(melBins: Int) -> LogMelFeatures {
    LogMelFeatures(frameCount: FeatureExtractor.minimumSampleCount / FeatureExtractor.hopLength,
                   values: [Float](repeating: 0, count: 2 * melBins))
}

// MARK: - Format 1

/// Format 1: the AudioEncoder with its one 35 s window, CrossKV, and the explicit-cache TextDecoder fed one token
/// a call (docs/model-contract.md section 2).
final class ClassicBackend: EngineBackend {
    private let configuration: VariantConfiguration
    private let models: CoreMLModels
    let loadTimings: ModelLoadTimings
    private let decoderSession: TextDecoderSession
    private let featureInput: MLMultiArray
    private let featureMask: MLMultiArray
    private let encoderInputs: FixedFeatureProvider
    /// Prediction options that make Core ML write the encoder's output, and CrossKV's two, into arrays allocated
    /// once here: IOSurface-backed in a float16 build, so that the next model reads them without a copy.
    private let encoderOptions = MLPredictionOptions()
    private let crossKVOptions = MLPredictionOptions()

    var interModelType: MLMultiArrayDataType { models.interModelType }
    var remainder: (any RemainingLoad)? { nil }
    func laneSets() -> [LaneSet] { [] }

    func encodeCopy(_ features: LogMelFeatures, preferring units: ComputeUnits?) throws -> MLMultiArray {
        lock.lock()
        defer { lock.unlock() }
        let output = try encode(features, whileDecoding: false)
        let frames = VariantConfiguration.encoderFrameCount(featureFrames: features.frameCount)
        let copy = try MultiArrays.make([1, frames, output.shape[2].intValue], interModelType)
        MultiArrays.copyRows(output, into: copy, rows: frames)
        return copy
    }
    private let lock = NSLock()
    var windowLengths: [Int] { [configuration.encoder.maxFeatureFrames] }
    var decoderSizes: [Int] { [configuration.encoder.maxEncoderFrames] }

    init(folder: ModelFolder, computeUnits: ModelComputeUnits, compiledModelCache: URL,
         progress: LoadingProgressReporter?) async throws(TranscriptionError)
    {
        let config = folder.configuration
        configuration = config
        (models, loadTimings) = try await CoreMLModels.load(folder, computeUnits: computeUnits,
                                                             compiledModelCache: compiledModelCache, progress: progress)
        decoderSession = try TextDecoderSession(model: models.decoder, configuration: config,
                                                cacheType: models.interModelType)
        featureInput = try MultiArrays.make([1, config.encoder.maxFeatureFrames, config.encoder.numMelBins], .float32)
        featureMask = try MultiArrays.make([1, config.encoder.maxFeatureFrames], .float32)
        encoderInputs = FixedFeatureProvider(["input_features": featureInput, "feature_mask": featureMask])
        let cross = [config.decoder.numLayers, config.decoder.numHeads, config.encoder.maxEncoderFrames, config.decoder.headDim]
        encoderOptions.outputBackings = [
            "encoder_output": try MultiArrays.makeShared([1, config.encoder.maxEncoderFrames, config.encoder.hiddenSize],
                                                         models.interModelType),
        ]
        crossKVOptions.outputBackings = [
            "cross_keys": try MultiArrays.makeShared(cross, models.interModelType),
            "cross_values": try MultiArrays.makeShared(cross, models.interModelType),
        ]
    }

    func encode(_ features: LogMelFeatures, whileDecoding: Bool) throws -> MLMultiArray {
        // The encoder's fixed input: rows at and after `frameCount` zero, and the mask 1 for valid frames
        // (docs/model-contract.md section 2.1).
        let capacity = configuration.encoder.maxFeatureFrames
        precondition(features.frameCount <= capacity, "\(features.frameCount) frames, encoder capacity \(capacity)")
        features.values.withUnsafeBufferPointer {
            MultiArrays.setRows(featureInput, $0, rows: features.frameCount, columns: configuration.encoder.numMelBins)
        }
        let mask = [Float](repeating: 1, count: features.frameCount)
            + [Float](repeating: 0, count: capacity - features.frameCount)
        mask.withUnsafeBufferPointer { MultiArrays.setRows(featureMask, $0, rows: 1, columns: capacity) }
        return try models.encoder.predict("AudioEncoder", encoderInputs, options: encoderOptions) {
            try $0.array("encoder_output", of: "AudioEncoder")
        }
    }

    func startDecoder(encoderOutput: MLMultiArray, validEncoderFrames: Int) throws -> any TokenDecoder {
        // CrossKV: `cross_keys` and `cross_values`, `[L, 8, 438, 128]`, once per chunk.
        let (keys, values) = try models.crossKV.predict("CrossKV", FixedFeatureProvider(["encoder_output": encoderOutput]),
                                                        options: crossKVOptions) {
            (try $0.array("cross_keys", of: "CrossKV"), try $0.array("cross_values", of: "CrossKV"))
        }
        decoderSession.begin(crossKeys: keys, crossValues: values, validEncoderFrames: validEncoderFrames)
        return decoderSession
    }

    func warmUp(prompt: [Int]) throws -> [String: TimeInterval] {
        var seconds: [String: TimeInterval] = [:]
        let silence = warmUpFeatures(melBins: configuration.encoder.numMelBins)
        let output = try timed("AudioEncoder", into: &seconds) { try encode(silence, whileDecoding: false) }
        let decoder = try timed("CrossKV", into: &seconds) { try startDecoder(encoderOutput: output, validEncoderFrames: 1) }
        _ = try timed("TextDecoder", into: &seconds) { try decoder.step(token: prompt[0], position: 0, Argmax.index) }
        return seconds
    }
}

// MARK: - Format 2

/// Format 2 (docs/windows.md): an AudioEncoder function per input window, the chunk run in the shortest loaded
/// window that holds it, and a decoder that starts a chunk in one call and comes in sizes
/// (`WindowedDecoderSession`).
///
/// The encoder computes the same function on a chunk's valid frames whatever window it runs in; what changes is
/// the time. Measured on an M5 Pro, Nano float16: 8.5 ms for a 10 s window against 19.5 ms for the 35 s one on the
/// GPU, 13 ms against 56 ms on the Neural Engine.
///
/// Its init loads what runs any chunk: the full window and the largest decoder size. The shorter windows and the
/// smaller sizes are its `remainder`, loaded after the init or beside the first transcriptions.
final class WindowedBackend: EngineBackend {
    /// A loaded window with the arrays its predictions use. Not `Sendable`: one thread at a time runs it.
    fileprivate final class Window {
        let featureFrames: Int
        let units: ComputeUnits
        /// Held while the window runs from `encodeCopy`, where several threads may encode.
        let lock = NSLock()
        private let model: MLModel
        private let melBins: Int
        private let features: MLMultiArray
        private let mask: MLMultiArray
        private let inputs: FixedFeatureProvider
        private let options = MLPredictionOptions()

        init(_ window: WindowedModels.Window, configuration: VariantConfiguration, type: MLMultiArrayDataType)
            throws(TranscriptionError)
        {
            featureFrames = window.featureFrames
            units = window.units
            model = window.model
            melBins = configuration.encoder.numMelBins
            features = try MultiArrays.make([1, window.featureFrames, melBins], .float32)
            mask = try MultiArrays.make([1, window.featureFrames], .float32)
            inputs = FixedFeatureProvider(["input_features": features, "feature_mask": mask])
            options.outputBackings = [
                "encoder_output": try MultiArrays.makeShared([1, window.encoderFrames, configuration.encoder.hiddenSize], type),
            ]
        }

        /// Runs the window on a chunk's features (at most `featureFrames` of them).
        func encode(_ chunk: LogMelFeatures) throws -> MLMultiArray {
            chunk.values.withUnsafeBufferPointer {
                MultiArrays.setRows(features, $0, rows: chunk.frameCount, columns: melBins)
            }
            let valid = [Float](repeating: 1, count: chunk.frameCount)
                + [Float](repeating: 0, count: featureFrames - chunk.frameCount)
            valid.withUnsafeBufferPointer { MultiArrays.setRows(mask, $0, rows: 1, columns: featureFrames) }
            return try model.predict("AudioEncoder", inputs, options: options) {
                try $0.array("encoder_output", of: "AudioEncoder")
            }
        }
    }

    private let configuration: VariantConfiguration
    let interModelType: MLMultiArrayDataType
    let loadTimings: ModelLoadTimings
    /// The windows in use, ascending. Changed where a chunk is encoded only, where windows loaded since join.
    private var windows: [Window]
    /// Windows loaded on another thread, waiting for the next chunk.
    private let windowArrivals = Mailbox<Window>()
    private let decoderUnits: ComputeUnits
    private let decoderSession: WindowedDecoderSession
    private let remaining: Remainder?
    /// The lane sets in use, ascending; sets loaded on another thread wait in `laneArrivals`.
    private var lanes: [LaneSet] = []
    private let laneArrivals = Mailbox<LaneSet>()

    var remainder: (any RemainingLoad)? { remaining }

    init(folder: ModelFolder, computeUnits: ModelComputeUnits, followsWindowRecommendations: Bool,
         compiledModelCache: URL, progress: LoadingProgressReporter?) async throws(TranscriptionError)
    {
        let config = folder.configuration
        configuration = config
        var timings = ModelLoadTimings()
        let loader = try await WindowedLoader(
            folder, computeUnits: computeUnits, followsWindowRecommendations: followsWindowRecommendations,
            compiledModelCache: compiledModelCache, progress: progress, timings: &timings)
        let essentials = try await loader.essentials(progress: progress)
        timings.load.merge(essentials.seconds) { $1 }
        loadTimings = timings
        interModelType = loader.interModelType
        windows = [try Window(essentials.window, configuration: config, type: loader.interModelType)]
        decoderUnits = loader.decoderUnits
        decoderSession = try WindowedDecoderSession(decoder: essentials.decoder, configuration: config,
                                                    type: loader.interModelType)
        var pieces = Remainder.order(windows: loader.windowLengths.dropLast(), sizes: loader.decoderSizes.dropLast())
        if config.decoder.lanes != nil {
            pieces += loader.decoderSizes.map(Remainder.Piece.lanes)
        }
        remaining = pieces.isEmpty ? nil : Remainder(loader: loader, pieces: pieces, windowArrivals: windowArrivals,
                                                     decoderSession: decoderSession, laneArrivals: laneArrivals,
                                                     largest: essentials.decoder)
    }

    func laneSets() -> [LaneSet] {
        for set in laneArrivals.takeAll() where !lanes.contains(where: { $0.crossFrames == set.crossFrames }) {
            lanes.insert(set, at: lanes.firstIndex { $0.crossFrames > set.crossFrames } ?? lanes.count)
        }
        return lanes
    }

    var windowLengths: [Int] { windows.map(\.featureFrames) }
    var decoderSizes: [Int] { decoderSession.crossFrameSizes }

    func encode(_ features: LogMelFeatures, whileDecoding: Bool) throws -> MLMultiArray {
        let window = windowsLock.withLock {
            admitWindows()
            // `self.`: without it, Xcode 26's compiler takes the name for the constant being set.
            return self.window(for: features.frameCount, whileDecoding: whileDecoding)
        }
        return try window.encode(features)
    }

    func encodeCopy(_ features: LogMelFeatures, preferring units: ComputeUnits?) throws -> MLMultiArray {
        let window = windowsLock.withLock {
            admitWindows()
            let holding = windows.filter { $0.featureFrames >= features.frameCount }
            guard let shortest = holding.first else {
                preconditionFailure("\(features.frameCount) frames, encoder windows \(windowLengths)")
            }
            return units.flatMap { units in holding.first { $0.units == units } } ?? shortest
        }
        let frames = VariantConfiguration.encoderFrameCount(featureFrames: features.frameCount)
        return try window.lock.withLock {
            let output = try window.encode(features)
            let copy = try MultiArrays.make([1, frames, configuration.encoder.hiddenSize], interModelType)
            MultiArrays.copyRows(output, into: copy, rows: frames)
            return copy
        }
    }

    /// The windows used by the encode calls; `windowsLock` guards the list where the lanes encode on two threads.
    private let windowsLock = NSLock()

    private func admitWindows() {
        for window in windowArrivals.takeAll() where !windows.contains(where: { $0.featureFrames == window.featureFrames }) {
            windows.insert(window, at: windows.firstIndex { $0.featureFrames > window.featureFrames } ?? windows.count)
        }
    }

    /// The window a chunk of `frames` feature frames runs in: the shortest that holds it. While the decoder is at
    /// work, the shortest that holds it and runs on other compute units than the decoder, when there is one: two
    /// models on the Neural Engine take turns there, so an encoder beside the decoder slows the decoder by about
    /// its own time, while one on the GPU runs at the same time. Measured on an M5 Pro with the 8-bit Nano (short
    /// windows and decoder on the Neural Engine, long windows on the GPU), batches of 100 to 250 clips of 4 to 14 s:
    /// 172 to 267 times real time with the shortest window, 182 to 317 with this rule.
    private func window(for frames: Int, whileDecoding: Bool) -> Window {
        let holding = windows.filter { $0.featureFrames >= frames }
        guard let shortest = holding.first else {
            preconditionFailure("\(frames) frames, encoder windows \(windowLengths)")
        }
        guard whileDecoding else { return shortest }
        return holding.first { $0.units != decoderUnits } ?? shortest
    }

    func startDecoder(encoderOutput: MLMultiArray, validEncoderFrames: Int) throws -> any TokenDecoder {
        decoderSession.begin(encoderOutput: encoderOutput, validEncoderFrames: validEncoderFrames)
        return decoderSession
    }

    func warmUp(prompt: [Int]) throws -> [String: TimeInterval] {
        var seconds: [String: TimeInterval] = [:]
        let silence = warmUpFeatures(melBins: configuration.encoder.numMelBins)
        var output: MLMultiArray?
        for window in windows {
            output = try timed("AudioEncoder.\(VariantConfiguration.windowFunction(window.featureFrames))", into: &seconds) {
                try window.encode(silence)
            }
        }
        guard let output else { return seconds }
        for size in decoderSession.crossFrameSizes {
            decoderSession.begin(encoderOutput: output, validEncoderFrames: 1, size: size)
            try timed("TextDecoder.\(VariantConfiguration.prefillFunction(size))", into: &seconds) {
                let (_, _) = try decoderSession.prompt(prompt, Argmax.index)
            }
            try timed("TextDecoder.\(VariantConfiguration.stepFunction(size))", into: &seconds) {
                _ = try decoderSession.step(token: prompt[0], position: prompt.count, Argmax.index)
            }
        }
        return seconds
    }

    /// The windows and decoder sizes the init left out, and their loading on whatever thread runs it.
    ///
    /// A piece is loaded, run once on arrays nobody else uses, and put where the backend finds it when its next
    /// chunk starts (`Mailbox`). Until then the backend runs the chunk in a longer window or a larger size, which
    /// computes the same function on the chunk's valid frames, more slowly.
    fileprivate final class Remainder: RemainingLoad, @unchecked Sendable {
        enum Piece: Equatable {
            case window(Int)
            case decoder(VariantConfiguration.DecoderSize)
            /// The lane function of a decoder size, loaded after everything else: batches and long audio only.
            case lanes(VariantConfiguration.DecoderSize)

            /// The feature frames of the longest audio the piece serves (an encoder frame is eight of them).
            var reach: Int {
                switch self {
                case .window(let frames): frames
                case .decoder(let size), .lanes(let size): size.crossFrames * 8
                }
            }
        }

        /// Shortest audio first, since short audio gains most from its own window and size (on the Neural Engine
        /// 6 ms for a 5 s window against 56 ms for the full one); of two pieces with the same reach, the decoder
        /// size, which is the quicker to load.
        static func order(windows: some Sequence<Int>, sizes: some Sequence<VariantConfiguration.DecoderSize>) -> [Piece] {
            let pieces = sizes.map(Piece.decoder) + windows.map(Piece.window)
            return pieces.enumerated().sorted { ($0.element.reach, $0.offset) < ($1.element.reach, $1.offset) }.map(\.element)
        }

        private let loader: WindowedLoader
        private let pieces: [Piece]
        private let windowArrivals: Mailbox<Window>
        /// Used for `makeSize` and its `arrivals` only, both safe beside the thread that decodes.
        private let decoderSession: WindowedDecoderSession
        private let laneArrivals: Mailbox<LaneSet>
        /// The prefill of each decoder size loaded so far, by cross-attention length: a lane set starts its chunks
        /// with it.
        private var prefills: [Int: MLModel] = [:]
        private let lock = NSLock()
        private var seconds = ModelLoadTimings()
        private var finished = false
        private var skipped: [String] = []

        init(loader: WindowedLoader, pieces: [Piece], windowArrivals: Mailbox<Window>, decoderSession: WindowedDecoderSession,
             laneArrivals: Mailbox<LaneSet>, largest: WindowedModels.Decoder) {
            self.loader = loader
            self.pieces = pieces
            self.windowArrivals = windowArrivals
            self.decoderSession = decoderSession
            self.laneArrivals = laneArrivals
            prefills[largest.size.crossFrames] = largest.prefill
        }

        var functionCount: Int {
            pieces.reduce(0) { count, piece in
                if case .decoder = piece { count + 2 } else { count + 1 }
            }
        }

        var timings: ModelLoadTimings { lock.withLock { seconds } }
        var isFinished: Bool { lock.withLock { finished } }
        var leftOut: [String] { lock.withLock { skipped } }

        /// The most `piece` can take in memory, and the names of its functions.
        private func cost(of piece: Piece) -> (bytes: UInt64, functions: [String]) {
            switch piece {
            case .window(let frames):
                (loader.encoderBytes, [VariantConfiguration.windowFunction(frames)])
            case .decoder(let size):
                (2 * loader.decoderBytes, [VariantConfiguration.prefillFunction(size.crossFrames),
                                           VariantConfiguration.stepFunction(size.crossFrames)])
            case .lanes(let size):
                (loader.decoderBytes, [VariantConfiguration.lanesFunction(size.crossFrames,
                                                                          lanes: loader.configuration.decoder.lanes ?? 0)])
            }
        }

        func run(prompt: [Int], progress: LoadingProgressReporter?) async throws {
            let config = loader.configuration
            for piece in pieces {
                try Task.checkCancellation()
                // Where the system ends an app that takes too much memory (iOS), a piece that may not fit is left
                // out; a cheaper one after it may still fit.
                let cost = cost(of: piece)
                guard MemoryRoom.hasRoom(for: cost.bytes) else {
                    lock.withLock { skipped += cost.functions }
                    continue
                }
                var load: [String: TimeInterval]
                var first: [String: TimeInterval] = [:]
                switch piece {
                case .window(let frames):
                    let loaded = try await loader.window(frames, progress: progress)
                    load = loaded.seconds
                    let window = try Window(loaded.window, configuration: config, type: loader.interModelType)
                    _ = try timed("AudioEncoder.\(VariantConfiguration.windowFunction(frames))", into: &first) {
                        try window.encode(warmUpFeatures(melBins: config.encoder.numMelBins))
                    }
                    windowArrivals.put(window)
                case .decoder(let size):
                    let loaded = try await loader.decoder(size, progress: progress)
                    load = loaded.seconds
                    first = try WindowedDecoderSession.firstPredictions(loaded.decoder, configuration: config,
                                                                        type: loader.interModelType, prompt: prompt)
                    decoderSession.arrivals.put(try decoderSession.makeSize(loaded.decoder))
                    prefills[size.crossFrames] = loaded.decoder.prefill
                case .lanes(let size):
                    // A size left out for want of memory has no prefill: then its lanes are left out as well.
                    guard let prefill = prefills[size.crossFrames],
                          let loaded = try await loader.lanes(size, progress: progress) else { continue }
                    load = loaded.seconds
                    let set = try LaneSet(size: size, lanes: loaded.lanes, slots: loader.laneSlots(size), prefill: prefill,
                                          model: loaded.model,
                                          configuration: config, type: loader.interModelType)
                    _ = try timed("TextDecoder.\(VariantConfiguration.lanesFunction(size.crossFrames, lanes: loaded.lanes))",
                                  into: &first) {
                        let output = try MultiArrays.makeShared([1, 1, config.encoder.hiddenSize], loader.interModelType)
                        let token = try set.start(lane: 0, encoderOutput: output, validFrames: 1, prompt: prompt)
                        _ = try set.step([(lane: 0, token: token, position: prompt.count)])
                    }
                    laneArrivals.put(set)
                }
                lock.withLock {
                    seconds.load.merge(load) { $1 }
                    seconds.warmUps.merge(first) { $1 }
                    seconds.warmUp += first.values.reduce(0, +)
                }
            }
            lock.withLock { finished = true }
        }
    }
}
