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

    package var total: TimeInterval { compile.values.reduce(0, +) + load.values.reduce(0, +) + warmUp }
}

/// Reports `ModelLoadingProgress` steps in order, counting them against the number of steps the load will take.
package final class LoadingProgressReporter: Sendable {
    private let handler: @Sendable (ModelLoadingProgress) -> Void
    private let stepCount: Int
    private let completed = Mutex(0)

    /// A reporter for a load of `folder`: a compile step for each package without a cached compiled copy in
    /// `compiledModelCache`, a load step for each of the three models, and the warm-up.
    package init(folder: ModelFolder, compiledModelCache: URL, handler: @escaping @Sendable (ModelLoadingProgress) -> Void) {
        let compiles = folder.modelURLs.values.filter {
            $0.pathExtension == "mlpackage" && !CompiledModelCache.isCached($0, in: compiledModelCache)
        }.count
        self.handler = handler
        stepCount = compiles + ModelFolder.Model.allCases.count + 1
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
            let name = model.rawValue
            guard let source = folder.modelURLs[model] else { throw .modelNotFound(folder.directory) }
            var compiled = source
            if source.pathExtension == "mlpackage" {
                if !CompiledModelCache.isCached(source, in: compiledModelCache) {
                    progress?.report(.compiling, model: name)
                }
                let start = ContinuousClock.now
                do {
                    compiled = try await CompiledModelCache.compiledModel(for: source, in: compiledModelCache)
                } catch {
                    throw .modelLoadingFailed(model: name, reason: "compiling \(source.lastPathComponent): \(error.localizedDescription)")
                }
                timings.compile[name] = start.duration(to: .now).seconds
            }
            let configuration = MLModelConfiguration()
            configuration.computeUnits = units.coreML
            progress?.report(.loading, model: name)
            let start = ContinuousClock.now
            do {
                let loaded = try await MLModel.load(contentsOf: compiled, configuration: configuration)
                timings.load[name] = start.duration(to: .now).seconds
                return loaded
            } catch {
                throw .modelLoadingFailed(model: name, reason: "\(error.localizedDescription) (compute units \(units))")
            }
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
        typealias Expected = (name: String, shape: [Int], type: MLMultiArrayDataType)
        func check(_ model: MLModel, _ modelName: String, inputs: [Expected], outputs: [Expected]) -> [String] {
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
            return compare(model.modelDescription.inputDescriptionsByName, inputs, "input")
                + compare(model.modelDescription.outputDescriptionsByName, outputs, "output")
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
        if !decoder.modelDescription.stateDescriptionsByName.isEmpty {
            problems.append("TextDecoder has state; this runtime drives the explicit-cache decoder")
        }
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
