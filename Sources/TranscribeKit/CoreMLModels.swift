import CoreML
import Foundation
import Synchronization

/// The compute units of each of the three models.
package struct ModelComputeUnits: Hashable, Sendable, CustomStringConvertible {
    package var encoder: ComputeUnits
    package var crossKV: ComputeUnits
    package var decoder: ComputeUnits

    package init(encoder: ComputeUnits, crossKV: ComputeUnits, decoder: ComputeUnits) {
        self.encoder = encoder
        self.crossKV = crossKV
        self.decoder = decoder
    }

    /// Every `.recommended` replaced: by the variant's `runtime` setting for `platform` when it names that model,
    /// otherwise by the library's platform default. Units given explicitly are kept.
    ///
    /// On iOS a recommendation of the GPU (`gpu` or `all`) is not followed, whoever makes it: the Neural Engine
    /// takes its place for a float16 variant and the CPU for a float32 one (the Neural Engine runs float16 only).
    /// Core ML's GPU path needs more address space than an iPhone app has and stops the app when it runs out
    /// (`AddressSpace`); the variants published before this was measured name the GPU for iOS.
    package func resolved(for configuration: VariantConfiguration,
                          platform: String = VariantConfiguration.currentPlatform) -> ModelComputeUnits {
        let fallback = Transcriber.Configuration.platformDefault
        let recommended = configuration.recommendedComputeUnits(platform: platform)
        func resolve(_ units: ComputeUnits, _ model: VariantConfiguration.RuntimeModel, _ platformDefault: ComputeUnits)
            -> ComputeUnits
        {
            guard units == .recommended else { return units }
            let choice = recommended[model] ?? platformDefault
            guard platform == "ios", choice == .cpuAndGPU || choice == .all else { return choice }
            return configuration.precision == "fp16" ? .cpuAndNeuralEngine : .cpuOnly
        }
        return ModelComputeUnits(encoder: resolve(encoder, .encoder, fallback.encoderComputeUnits),
                                 crossKV: resolve(crossKV, .crossKV, fallback.crossKVComputeUnits),
                                 decoder: resolve(decoder, .decoder, fallback.decoderComputeUnits))
    }

    package var isResolved: Bool { ![encoder, crossKV, decoder].contains(.recommended) }

    /// `encoder=…,crosskv=…,decoder=…` in the config's names (`cpu`, `gpu`, `ne`, `all`).
    package var description: String {
        "encoder=\(encoder.configName),crosskv=\(crossKV.configName),decoder=\(decoder.configName)"
    }
}

extension ComputeUnits {
    var coreML: MLComputeUnits {
        switch kind {
        case .cpuOnly: .cpuOnly
        case .cpuAndGPU: .cpuAndGPU
        case .cpuAndNeuralEngine: .cpuAndNeuralEngine
        case .all: .all
        case .recommended: preconditionFailure("compute units .recommended must be resolved before loading")
        }
    }

    /// The name `config.json` uses (`cpu`, `gpu`, `ne`, `all`), or `recommended`.
    package var configName: String {
        switch kind {
        case .cpuOnly: "cpu"
        case .cpuAndGPU: "gpu"
        case .cpuAndNeuralEngine: "ne"
        case .all: "all"
        case .recommended: "recommended"
        }
    }
}

/// Seconds spent making the models ready: compiling each package (absent when a compiled copy was cached or the
/// folder holds `.mlmodelc`), loading each compiled model, and the first prediction of all three.
package struct ModelLoadTimings: Sendable, Hashable, Codable {
    package var compile: [String: TimeInterval] = [:]
    package var load: [String: TimeInterval] = [:]
    package var warmUp: TimeInterval = 0
    /// The warm-up by model (in format 2, by function): the first prediction of each.
    package var warmUps: [String: TimeInterval] = [:]

    package var total: TimeInterval { compile.values.reduce(0, +) + load.values.reduce(0, +) + warmUp }
}

/// Reports `ModelLoadingProgress` steps in order, counting them against the number of steps the load will take.
package final class LoadingProgressReporter: Sendable {
    private let handler: @Sendable (ModelLoadingProgress) -> Void
    private let stepCount: Int
    private let completed = Mutex(0)

    /// A reporter for a load of `folder`: a compile step for each package without a cached compiled copy in
    /// `compiledModelCache`, a load step for each model (in format 2, for each function the load waits for: all
    /// that this platform uses, lane functions included, or with `essentialsOnly` the full window and the largest
    /// decoder size), and the
    /// warm-up. `followsWindowRecommendations`: as for `WindowedLoader`.
    package init(folder: ModelFolder, compiledModelCache: URL, essentialsOnly: Bool = false,
                 followsWindowRecommendations: Bool = true, handler: @escaping @Sendable (ModelLoadingProgress) -> Void) {
        let compiles = folder.modelURLs.values.filter {
            $0.pathExtension == "mlpackage" && !CompiledModelCache.isCached($0, in: compiledModelCache)
        }.count
        self.handler = handler
        let configuration = folder.configuration
        let platform = VariantConfiguration.currentPlatform
        let windows = configuration.windows(platform: platform, followingRecommendation: followsWindowRecommendations)
        let sizes = configuration.decoderSizes(platform: platform).count
        let lanes = configuration.decoder.lanes == nil ? 0 : sizes
        let functions = essentialsOnly ? 3 : windows.count + 2 * sizes + lanes
        let loads = configuration.isWindowed ? functions : folder.models.count
        stepCount = compiles + loads + 1
    }

    /// Reports that `step` is starting.
    package func report(_ step: ModelLoadingProgress.Step, model: String?) {
        let done = completed.withLock { count in
            defer { count += 1 }
            return count
        }
        handler(ModelLoadingProgress(step: step, model: model, fractionCompleted: min(1, Double(done) / Double(stepCount))))
    }
}

/// Compiling and loading one model of a variant folder, with the times and the progress steps recorded.
enum ModelLoader {
    /// The compiled form of `model`: the folder's `.mlmodelc`, or its package compiled once into
    /// `compiledModelCache` (a `.compiling` step and a compile time when that happens now).
    static func compiled(_ model: ModelFolder.Model, of folder: ModelFolder, compiledModelCache: URL,
                         progress: LoadingProgressReporter?, timings: inout ModelLoadTimings)
        async throws(TranscriptionError) -> URL
    {
        let name = model.rawValue
        guard let source = folder.modelURLs[model] else { throw .modelNotFound(folder.directory) }
        guard source.pathExtension == "mlpackage" else { return source }
        if !CompiledModelCache.isCached(source, in: compiledModelCache) {
            progress?.report(.compiling, model: name)
        }
        let start = ContinuousClock.now
        let compiled: URL
        do {
            compiled = try await CompiledModelCache.compiledModel(for: source, in: compiledModelCache)
        } catch {
            throw .modelLoadingFailed(model: name, reason: "compiling \(source.lastPathComponent): \(error.localizedDescription)")
        }
        timings.compile[name] = start.duration(to: .now).seconds
        return compiled
    }

    /// Loads the compiled model at `compiled` (its function `function`, for a model with several) on `units`.
    /// `name` is the model's name in errors and progress steps; the load time is recorded under `name`, or
    /// `name.function`.
    static func load(_ compiled: URL, name: String, function: String? = nil, units: ComputeUnits,
                     progress: LoadingProgressReporter?, timings: inout ModelLoadTimings)
        async throws(TranscriptionError) -> MLModel
    {
        let loaded = try await load(compiled, name: name, function: function, units: units, progress: progress)
        timings.load[loaded.name] = loaded.seconds
        return loaded.model
    }

    /// A loaded model with the name its time is recorded under and the seconds the load took.
    struct Loaded {
        let model: MLModel
        let name: String
        let seconds: TimeInterval
    }

    /// As `load(_:name:function:units:progress:timings:)`, the time coming back with the model.
    static func load(_ compiled: URL, name: String, function: String? = nil, units: ComputeUnits,
                     progress: LoadingProgressReporter?) async throws(TranscriptionError) -> Loaded
    {
        let configuration = MLModelConfiguration()
        configuration.computeUnits = units.coreML
        if let function { configuration.functionName = function }
        progress?.report(.loading, model: name)
        let start = ContinuousClock.now
        do {
            let loaded = try await MLModel.load(contentsOf: compiled, configuration: configuration)
            return Loaded(model: loaded, name: function.map { "\(name).\($0)" } ?? name,
                          seconds: start.duration(to: .now).seconds)
        } catch {
            let what = function.map { " function \($0)" } ?? ""
            throw .modelLoadingFailed(model: name, reason: "\(error.localizedDescription) (\(what.isEmpty ? "" : what.dropFirst() + ", ")compute units \(units))")
        }
    }

    typealias Expected = (name: String, shape: [Int], type: MLMultiArrayDataType)

    /// Every input and output of `model` whose name, shape or type differs from `inputs` and `outputs`, and every
    /// one it has beyond them (empty when all match). `modelName` names the model in the messages.
    static func interfaceProblems(_ model: MLModel, _ modelName: String, inputs: [Expected], outputs: [Expected]) -> [String] {
        func compare(_ descriptions: [String: MLFeatureDescription], _ expected: [Expected], _ kind: String) -> [String] {
            var problems = expected.compactMap { item -> String? in
                guard let constraint = descriptions[item.name]?.multiArrayConstraint else {
                    return "\(modelName) has no \(kind) \(item.name)"
                }
                let shape = constraint.shape.map(\.intValue)
                guard shape == item.shape, constraint.dataType == item.type else {
                    return "\(modelName) \(kind) \(item.name) is \(shape) \(constraint.dataType.name), expected \(item.shape) \(item.type.name)"
                }
                return nil
            }
            let extra = Set(descriptions.keys).subtracting(expected.map(\.name))
            problems += extra.sorted().map { "\(modelName) has an unexpected \(kind) \($0)" }
            return problems
        }
        var problems = compare(model.modelDescription.inputDescriptionsByName, inputs, "input")
            + compare(model.modelDescription.outputDescriptionsByName, outputs, "output")
        if !model.modelDescription.stateDescriptionsByName.isEmpty {
            problems.append("\(modelName) has state; this runtime drives explicit-cache decoders")
        }
        return problems
    }
}

/// The loaded pieces of a format-2 variant (docs/windows.md): an AudioEncoder function per window, and per decoder
/// size the function that starts a chunk and the step.
package enum WindowedModels {
    package struct Window: @unchecked Sendable {
        /// The window's length in feature frames, and the encoder frames it gives.
        package let featureFrames: Int
        package let encoderFrames: Int
        package let model: MLModel
        package let units: ComputeUnits
    }

    package struct Decoder: @unchecked Sendable {
        package let size: VariantConfiguration.DecoderSize
        package let prefill: MLModel
        package let step: MLModel
    }
}

/// Loads the pieces of a format-2 variant one at a time, each checked against the variant's config.
///
/// One at a time because a piece is costly to load and not every piece is needed at once: the full window and the
/// largest decoder size run any chunk, and the others only make shorter audio faster. Measured on an M5 Pro with
/// the 8-bit Nano, the first time an app loads the variant: 10 to 12 s for a window on the Neural Engine, 2.2 s
/// for one on the GPU, 2.4 and 3.2 s for the two functions of a decoder size; 52 s for all thirteen. Later loads
/// take 0.5 s, 0.3 s and 0.2 s, 3.1 s for all.
///
/// And one after another: two loads at the same time take as long as one after the other (measured: the Neural
/// Engine prepares one function at a time, and two functions of a decoder size loaded side by side took 4.7 and
/// 7.8 s where they take 2.4 and 3.2 s in turn).
package final class WindowedLoader: Sendable {
    package let configuration: VariantConfiguration
    /// The type of the tensors that travel between models and of the decoder's cache: float16 in fp16 builds.
    package let interModelType: MLMultiArrayDataType
    /// The windows this platform uses, in feature frames, ascending; the last is the full window.
    package let windowLengths: [Int]
    /// The decoder sizes this platform uses, ascending; the last has the full cross-attention length and cache.
    package let decoderSizes: [VariantConfiguration.DecoderSize]
    package let decoderUnits: ComputeUnits
    /// The bytes of the compiled encoder and decoder: the most a further window, or one function of a further
    /// decoder size, can take in memory (`MemoryRoom`).
    package let encoderBytes: UInt64
    package let decoderBytes: UInt64
    private let directory: URL
    private let encoderURL: URL
    private let decoderURL: URL
    private let windowUnits: [Int: ComputeUnits]

    /// Compiles (or finds compiled) the folder's two models. With `followsWindowRecommendations`, a window for
    /// which the variant's `runtime` names units of its own (`encoder_<frames>`) runs there; otherwise every
    /// window runs on `computeUnits.encoder`.
    package init(_ folder: ModelFolder, computeUnits: ModelComputeUnits, followsWindowRecommendations: Bool,
                 compiledModelCache: URL, progress: LoadingProgressReporter? = nil, timings: inout ModelLoadTimings)
        async throws(TranscriptionError)
    {
        let config = folder.configuration
        let platform = VariantConfiguration.currentPlatform
        configuration = config
        directory = folder.directory
        interModelType = config.precision == "fp16" ? .float16 : .float32
        windowLengths = config.windows(platform: platform, followingRecommendation: followsWindowRecommendations)
        decoderSizes = config.decoderSizes(platform: platform)
        decoderUnits = computeUnits.decoder
        var units: [Int: ComputeUnits] = [:]
        for frames in windowLengths {
            units[frames] = computeUnits.encoder
            guard followsWindowRecommendations, let named = config.encoderUnits(window: frames, platform: platform) else {
                continue
            }
            // As for the models (`ModelComputeUnits.resolved`): the GPU is not followed on iOS.
            let onGPU = named == .cpuAndGPU || named == .all
            units[frames] = platform == "ios" && onGPU ? (config.precision == "fp16" ? .cpuAndNeuralEngine : .cpuOnly) : named
        }
        windowUnits = units
        encoderURL = try await ModelLoader.compiled(.audioEncoder, of: folder, compiledModelCache: compiledModelCache,
                                                    progress: progress, timings: &timings)
        decoderURL = try await ModelLoader.compiled(.textDecoder, of: folder, compiledModelCache: compiledModelCache,
                                                    progress: progress, timings: &timings)
        encoderBytes = AddressSpace.sizeOfFiles(in: encoderURL)
        decoderBytes = AddressSpace.sizeOfFiles(in: decoderURL)
    }

    /// The compute units the window of `frames` feature frames runs on.
    package func units(window frames: Int) -> ComputeUnits {
        windowUnits[frames] ?? decoderUnits
    }

    /// Loads the window of `frames` feature frames. `seconds` is the load's time by `AudioEncoder.<function>`.
    package func window(_ frames: Int, progress: LoadingProgressReporter? = nil)
        async throws(TranscriptionError) -> (window: WindowedModels.Window, seconds: [String: TimeInterval])
    {
        let function = VariantConfiguration.windowFunction(frames)
        let units = units(window: frames)
        let loaded = try await ModelLoader.load(encoderURL, name: "AudioEncoder", function: function, units: units,
                                                progress: progress)
        let encoderFrames = VariantConfiguration.encoderFrameCount(featureFrames: frames)
        let melBins = configuration.encoder.numMelBins, width = configuration.encoder.hiddenSize
        try check(ModelLoader.interfaceProblems(
            loaded.model, "AudioEncoder \(function)",
            inputs: [("input_features", [1, frames, melBins], .float32), ("feature_mask", [1, frames], .float32)],
            outputs: [("encoder_output", [1, encoderFrames, width], interModelType)]))
        return (WindowedModels.Window(featureFrames: frames, encoderFrames: encoderFrames, model: loaded.model, units: units),
                [loaded.name: loaded.seconds])
    }

    /// Loads the two functions of the decoder size `size`. `seconds` is each load's time by
    /// `TextDecoder.<function>`.
    package func decoder(_ size: VariantConfiguration.DecoderSize, progress: LoadingProgressReporter? = nil)
        async throws(TranscriptionError) -> (decoder: WindowedModels.Decoder, seconds: [String: TimeInterval])
    {
        let d = configuration.decoder
        let width = configuration.encoder.hiddenSize
        let promptTokens = d.promptTokens ?? Tokenizer.promptTokenCount
        let prefillName = VariantConfiguration.prefillFunction(size.crossFrames)
        let stepName = VariantConfiguration.stepFunction(size.crossFrames)
        let prefill = try await ModelLoader.load(decoderURL, name: "TextDecoder", function: prefillName,
                                                 units: decoderUnits, progress: progress)
        let step = try await ModelLoader.load(decoderURL, name: "TextDecoder", function: stepName,
                                              units: decoderUnits, progress: progress)
        let cross = [d.numLayers, d.numHeads, size.crossFrames, d.headDim]
        let cache = [d.numLayers, d.numKVHeads, size.cacheSlots, d.headDim]
        let slot = [d.numLayers, d.numKVHeads, 1, d.headDim]
        try check(ModelLoader.interfaceProblems(
            prefill.model, "TextDecoder \(prefillName)",
            inputs: [("input_ids", [promptTokens], .int32),
                     ("encoder_output", [1, size.crossFrames, width], interModelType),
                     ("encoder_mask", [1, size.crossFrames], .float32)],
            outputs: [("logits", [1, d.vocabSize], .float32),
                      ("new_keys", [d.numLayers, d.numKVHeads, promptTokens, d.headDim], interModelType),
                      ("new_values", [d.numLayers, d.numKVHeads, promptTokens, d.headDim], interModelType),
                      ("cross_keys", cross, interModelType), ("cross_values", cross, interModelType)])
            + ModelLoader.interfaceProblems(
                step.model, "TextDecoder \(stepName)",
                inputs: [("input_ids", [1, 1], .int32), ("position", [1], .int32),
                         ("self_keys", cache, interModelType), ("self_values", cache, interModelType),
                         ("cross_keys", cross, interModelType), ("cross_values", cross, interModelType),
                         ("encoder_mask", [1, size.crossFrames], .float32)],
                outputs: [("logits", [1, d.vocabSize], .float32), ("new_keys", slot, interModelType),
                          ("new_values", slot, interModelType)]))
        return (WindowedModels.Decoder(size: size, prefill: prefill.model, step: step.model),
                [prefill.name: prefill.seconds, step.name: step.seconds])
    }

    /// Loads the lane function of the decoder size `size` (`lanes<B>_<S>`), or nil when the variant has none.
    package func lanes(_ size: VariantConfiguration.DecoderSize, progress: LoadingProgressReporter? = nil)
        async throws(TranscriptionError) -> (model: MLModel, lanes: Int, seconds: [String: TimeInterval])?
    {
        let d = configuration.decoder
        guard let lanes = d.lanes, lanes >= 2 else { return nil }
        let name = VariantConfiguration.lanesFunction(size.crossFrames, lanes: lanes)
        let loaded = try await ModelLoader.load(decoderURL, name: "TextDecoder", function: name, units: decoderUnits,
                                                progress: progress)
        let cross = [lanes, d.numLayers, d.numHeads, size.crossFrames, d.headDim]
        let slots = laneSlots(size)
        let cache = [lanes, d.numLayers, d.numKVHeads, slots, d.headDim]
        let slot = [lanes, d.numLayers, d.numKVHeads, 1, d.headDim]
        try check(ModelLoader.interfaceProblems(
            loaded.model, "TextDecoder \(name)",
            inputs: [("input_ids", [lanes, 1], .int32), ("position", [lanes], .int32),
                     ("self_keys", cache, interModelType), ("self_values", cache, interModelType),
                     ("cross_keys", cross, interModelType), ("cross_values", cross, interModelType),
                     ("encoder_mask", [lanes, size.crossFrames], .float32)],
            outputs: [("logits", [lanes, d.vocabSize], .float32), ("new_keys", slot, interModelType),
                      ("new_values", slot, interModelType)]))
        return (loaded.model, lanes, [loaded.name: loaded.seconds])
    }

    /// The cache slots of the lane function of `size`.
    package func laneSlots(_ size: VariantConfiguration.DecoderSize) -> Int {
        let d = configuration.decoder
        guard let frames = d.crossFrames, let slots = d.laneCacheSlots, let index = frames.firstIndex(of: size.crossFrames),
              index < slots.count else { return size.cacheSlots }
        return slots[index]
    }

    /// The full window and the largest decoder size: what runs any chunk.
    package func essentials(progress: LoadingProgressReporter? = nil) async throws(TranscriptionError)
        -> (window: WindowedModels.Window, decoder: WindowedModels.Decoder, seconds: [String: TimeInterval])
    {
        guard let full = windowLengths.last, let largest = decoderSizes.last else {
            throw .invalidModel(directory, reason: "a format-2 variant without windows or decoder sizes")
        }
        let window = try await window(full, progress: progress)
        let decoder = try await decoder(largest, progress: progress)
        return (window.window, decoder.decoder, window.seconds.merging(decoder.seconds) { $1 })
    }

    private func check(_ problems: [String]) throws(TranscriptionError) {
        guard problems.isEmpty else {
            throw .invalidModel(directory, reason: "models do not match format 2 and config.json: "
                + problems.joined(separator: "; "))
        }
    }
}

/// Things made on one thread and picked up on another, in the order they were put.
///
/// The things are not `Sendable` (loaded models and their arrays): whoever puts one in no longer touches it.
final class Mailbox<Item>: @unchecked Sendable {
    private let lock = NSLock()
    private var items: [Item] = []

    func put(_ item: Item) {
        lock.withLock { items.append(item) }
    }

    /// Everything put since the last call, oldest first.
    func takeAll() -> [Item] {
        lock.withLock {
            defer { items.removeAll() }
            return items
        }
    }
}

/// The three Core ML models of a variant, loaded and checked against the contract (docs/model-contract.md
/// section 2) and the variant's config.
package final class CoreMLModels {
    package let encoder: MLModel
    package let crossKV: MLModel
    package let decoder: MLModel
    /// The type of the tensors that travel between models and of the decoder's cache: float16 in fp16 builds.
    package let interModelType: MLMultiArrayDataType

    private init(encoder: MLModel, crossKV: MLModel, decoder: MLModel, interModelType: MLMultiArrayDataType) {
        self.encoder = encoder
        self.crossKV = crossKV
        self.decoder = decoder
        self.interModelType = interModelType
    }

    /// Compiles (or finds compiled) and loads the folder's three models, then checks every input and output.
    /// `progress` gets a `.compiling` step for each package without a cached compiled copy and a `.loading` step for
    /// each model; the caller reports the warm-up.
    package static func load(_ folder: ModelFolder, computeUnits: ModelComputeUnits, compiledModelCache: URL,
                             progress: LoadingProgressReporter? = nil)
        async throws(TranscriptionError) -> (CoreMLModels, ModelLoadTimings)
    {
        var timings = ModelLoadTimings()
        func load(_ model: ModelFolder.Model, _ units: ComputeUnits) async throws(TranscriptionError) -> MLModel {
            let compiled = try await ModelLoader.compiled(model, of: folder, compiledModelCache: compiledModelCache,
                                                          progress: progress, timings: &timings)
            return try await ModelLoader.load(compiled, name: model.rawValue, units: units, progress: progress,
                                              timings: &timings)
        }
        let encoder = try await load(.audioEncoder, computeUnits.encoder)
        let crossKV = try await load(.crossKV, computeUnits.crossKV)
        let decoder = try await load(.textDecoder, computeUnits.decoder)

        let config = folder.configuration
        let interModelType: MLMultiArrayDataType = config.precision == "fp16" ? .float16 : .float32
        let problems = interfaceProblems(encoder: encoder, crossKV: crossKV, decoder: decoder, config: config,
                                         interModelType: interModelType)
        guard problems.isEmpty else {
            throw .invalidModel(folder.directory, reason: "models do not match the contract and config.json: "
                + problems.joined(separator: "; "))
        }
        return (CoreMLModels(encoder: encoder, crossKV: crossKV, decoder: decoder, interModelType: interModelType),
                timings)
    }

    /// Every input and output whose name, shape or type differs from docs/model-contract.md section 2 for this
    /// config (empty when all match).
    private static func interfaceProblems(encoder: MLModel, crossKV: MLModel, decoder: MLModel,
                                          config: VariantConfiguration, interModelType: MLMultiArrayDataType) -> [String] {
        let frames = config.encoder.maxFeatureFrames, melBins = config.encoder.numMelBins
        let encoderFrames = config.encoder.maxEncoderFrames, width = config.encoder.hiddenSize
        let d = config.decoder
        let cross = [d.numLayers, d.numHeads, encoderFrames, d.headDim]
        func check(_ model: MLModel, _ name: String, inputs: [ModelLoader.Expected], outputs: [ModelLoader.Expected]) -> [String] {
            ModelLoader.interfaceProblems(model, name, inputs: inputs, outputs: outputs)
        }
        var problems = check(encoder, "AudioEncoder",
                             inputs: [("input_features", [1, frames, melBins], .float32), ("feature_mask", [1, frames], .float32)],
                             outputs: [("encoder_output", [1, encoderFrames, width], interModelType)])
        problems += check(crossKV, "CrossKV",
                          inputs: [("encoder_output", [1, encoderFrames, width], interModelType)],
                          outputs: [("cross_keys", cross, interModelType), ("cross_values", cross, interModelType)])
        let cache = [d.numLayers, d.numKVHeads, d.maxTokens, d.headDim]
        let slot = [d.numLayers, d.numKVHeads, 1, d.headDim]
        problems += check(decoder, "TextDecoder",
                          inputs: [("input_ids", [1, 1], .int32), ("position", [1], .int32),
                                   ("self_keys", cache, interModelType), ("self_values", cache, interModelType),
                                   ("cross_keys", cross, interModelType), ("cross_values", cross, interModelType),
                                   ("encoder_mask", [1, encoderFrames], .float32)],
                          outputs: [("logits", [1, d.vocabSize], .float32), ("new_keys", slot, interModelType),
                                    ("new_values", slot, interModelType)])
        return problems
    }
}

/// The inputs of a prediction, held as feature values that stay the same objects from call to call: the arrays
/// behind them are refilled in place.
final class FixedFeatureProvider: NSObject, MLFeatureProvider {
    private let values: [String: MLFeatureValue]

    init(_ arrays: [String: MLMultiArray]) {
        values = arrays.mapValues(MLFeatureValue.init(multiArray:))
    }

    var featureNames: Set<String> { Set(values.keys) }

    func featureValue(for featureName: String) -> MLFeatureValue? { values[featureName] }
}

extension MLModel {
    /// A prediction inside its own autorelease pool: Core ML returns autoreleased objects, and a loop of
    /// predictions without a pool grows until allocations fail (seen in another port, FluidAudio #1245).
    /// `body` reads the outputs inside the pool; its errors pass through unchanged, Core ML's become
    /// `TranscriptionError.predictionFailed`.
    func predict<R>(_ name: String, _ inputs: MLFeatureProvider, options: MLPredictionOptions,
                    _ body: (MLFeatureProvider) throws -> R) throws -> R {
        try autoreleasepool {
            let outputs: MLFeatureProvider
            do {
                outputs = try prediction(from: inputs, options: options)
            } catch {
                throw TranscriptionError.predictionFailed(model: name, reason: error.localizedDescription)
            }
            return try body(outputs)
        }
    }
}

extension MLFeatureProvider {
    /// The multi-array output `name`; a missing one is a model that does not match the contract.
    func array(_ name: String, of model: String) throws(TranscriptionError) -> MLMultiArray {
        guard let array = featureValue(for: name)?.multiArrayValue else {
            throw .predictionFailed(model: model, reason: "no output \(name)")
        }
        return array
    }
}

extension MLMultiArrayDataType {
    var name: String {
        switch self {
        case .float16: "float16"
        case .float32: "float32"
        case .double: "float64"
        case .int32: "int32"
        default: "type \(rawValue)"
        }
    }

    var byteCount: Int {
        switch self {
        case .float16: 2
        case .float32, .int32: 4
        case .double: 8
        default: preconditionFailure("MLMultiArrayDataType \(rawValue) is not used by these models")
        }
    }
}

extension Duration {
    /// The duration in seconds.
    package var seconds: TimeInterval {
        let (seconds, attoseconds) = components
        return TimeInterval(seconds) + TimeInterval(attoseconds) * 1e-18
    }
}
