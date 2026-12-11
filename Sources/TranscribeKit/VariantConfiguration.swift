import Foundation

/// The `config.json` of a variant folder (docs/model-contract.md section 6), checked against what this runtime
/// implements. Every key of the contract is read, so a file that lacks one is rejected rather than half-used.
package struct VariantConfiguration: Decodable, Sendable, Equatable {
    package struct Encoder: Decodable, Sendable, Equatable {
        package let hiddenSize: Int
        package let numLayers: Int
        package let maxFeatureFrames: Int
        package let maxEncoderFrames: Int
        package let numMelBins: Int
    }

    package struct Decoder: Decodable, Sendable, Equatable {
        package let kind: String
        package let numLayers: Int
        package let hiddenSize: Int
        package let numHeads: Int
        package let numKVHeads: Int
        package let headDim: Int
        package let vocabSize: Int
        /// Decoder positions, prompt included (the reference's `max_length`).
        package let maxTokens: Int

        enum CodingKeys: String, CodingKey {
            case kind, numLayers, hiddenSize, numHeads, headDim, vocabSize, maxTokens
            case numKVHeads = "numKvHeads"
        }
    }

    package struct Frontend: Decodable, Sendable, Equatable {
        package let sampleRate: Int
        package let nFft: Int
        package let winLength: Int
        package let hopLength: Int
        package let preemphasis: Double
        package let dither: Double
        package let maxAudioClipS: Double
        package let overlapChunkSecond: Double
        package let minEnergyWindowSamples: Int
    }

    package struct Tokens: Decodable, Sendable, Equatable {
        package let decoderStart: Int
        package let startOfContext: Int
        package let startOfTranscript: Int
        package let pnc: Int
        package let verbatim: Int
        package let clean: Int
        package let unklang: Int
        package let eos: Int
        package let pad: Int
        package let lastSpecialId: Int
        /// Language code to prompt token id.
        package let languages: [String: Int]
    }

    package let formatVersion: Int
    package let variant: String
    package let sourceRepo: String
    package let sourceRevision: String
    /// `"fp32"` or `"fp16"`: the precision of the tensors that travel between the models.
    package let precision: String
    package let encoder: Encoder
    package let decoder: Decoder
    package let frontend: Frontend
    package let tokens: Tokens
    /// Optional (contract section 6): per platform (`macos`, `ios`), per model (`encoder`, `crosskv`, `decoder`),
    /// the compute units the conversion measured best for this variant (`cpu`, `gpu`, `ne`, `all`). Platforms and
    /// models this runtime does not know are ignored, so that a later conversion can add them; a unit name it does
    /// not know is an incompatibility.
    package let runtime: [String: [String: String]]?

    /// The models a `runtime` entry names.
    package enum RuntimeModel: String, CaseIterable, Sendable {
        case encoder, crossKV = "crosskv", decoder
    }

    /// The `runtime` key of the platform this code runs on: `macos` (Mac Catalyst included: same hardware) or
    /// `ios`.
    package static var currentPlatform: String {
        #if os(macOS) || targetEnvironment(macCatalyst)
        "macos"
        #elseif os(iOS)
        "ios"
        #elseif os(visionOS)
        "visionos"
        #else
        "other"
        #endif
    }

    /// The compute units `runtime` names for `platform`, by model; empty when it names none.
    package func recommendedComputeUnits(platform: String) -> [RuntimeModel: ComputeUnits] {
        guard let entry = runtime?[platform] else { return [:] }
        var units: [RuntimeModel: ComputeUnits] = [:]
        for model in RuntimeModel.allCases {
            if let name = entry[model.rawValue], let value = ComputeUnits(configName: name) {
                units[model] = value
            }
        }
        return units
    }

    /// The only `format_version` this runtime reads.
    package static let supportedFormatVersion = 1

    /// Parses `config.json` (snake_case keys).
    package init(data: Data) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        self = try decoder.decode(Self.self, from: data)
    }

    /// The reasons this runtime cannot run the variant, empty when it can. The front end is written in Swift for
    /// the contract's fixed parameters, and the decoding loop for the explicit-cache decoder, so a config that
    /// says otherwise describes models this code would run wrongly.
    package func incompatibilities() -> [String] {
        var problems: [String] = []
        func require(_ condition: Bool, _ problem: @autoclosure () -> String) {
            if !condition { problems.append(problem()) }
        }
        require(formatVersion == Self.supportedFormatVersion,
                "format_version \(formatVersion) (this runtime reads \(Self.supportedFormatVersion))")
        require(precision == "fp32" || precision == "fp16", "precision \"\(precision)\" (expected fp32 or fp16)")
        require(decoder.kind == "explicit",
                "decoder.kind \"\(decoder.kind)\" (this runtime drives the explicit-cache TextDecoder only)")
        require(encoder.maxFeatureFrames == FeatureExtractor.maximumFrameCount,
                "encoder.max_feature_frames \(encoder.maxFeatureFrames) (expected \(FeatureExtractor.maximumFrameCount))")
        require(encoder.maxEncoderFrames == Self.encoderFrameCount(featureFrames: encoder.maxFeatureFrames),
                "encoder.max_encoder_frames \(encoder.maxEncoderFrames) does not follow from \(encoder.maxFeatureFrames) feature frames")
        require(encoder.numMelBins == FeatureExtractor.melBinCount,
                "encoder.num_mel_bins \(encoder.numMelBins) (expected \(FeatureExtractor.melBinCount))")
        require(frontend.sampleRate == AudioFormat.sampleRate, "frontend.sample_rate \(frontend.sampleRate)")
        require(frontend.nFft == FeatureExtractor.fftLength, "frontend.n_fft \(frontend.nFft)")
        require(frontend.winLength == FeatureExtractor.windowLength, "frontend.win_length \(frontend.winLength)")
        require(frontend.hopLength == FeatureExtractor.hopLength, "frontend.hop_length \(frontend.hopLength)")
        require(frontend.preemphasis == 0.97, "frontend.preemphasis \(frontend.preemphasis)")
        let longestChunk = Int((frontend.maxAudioClipS * Double(AudioFormat.sampleRate)).rounded(.toNearestOrEven))
        require(longestChunk / FeatureExtractor.hopLength <= encoder.maxFeatureFrames,
                "frontend.max_audio_clip_s \(frontend.maxAudioClipS) gives chunks longer than the encoder's input")
        require(frontend.overlapChunkSecond >= 0 && frontend.overlapChunkSecond < frontend.maxAudioClipS,
                "frontend.overlap_chunk_second \(frontend.overlapChunkSecond)")
        require(frontend.minEnergyWindowSamples > 0, "frontend.min_energy_window_samples \(frontend.minEnergyWindowSamples)")
        require(decoder.maxTokens > 6, "decoder.max_tokens \(decoder.maxTokens) leaves no room after the prompt")
        require(tokens.eos >= 0 && tokens.eos < decoder.vocabSize, "tokens.eos \(tokens.eos) outside the vocabulary")
        for (platform, entry) in (runtime ?? [:]).sorted(by: { $0.key < $1.key }) {
            for model in RuntimeModel.allCases {
                if let name = entry[model.rawValue] {
                    require(ComputeUnits(configName: name) != nil,
                            "runtime.\(platform).\(model.rawValue) \"\(name)\" (expected cpu, gpu, ne or all)")
                }
            }
        }
        return problems
    }

    /// Valid encoder frames for `n` valid feature frames: each of the three stride-2 stages maps `n` to
    /// `ceil(n / 2)` (docs/model-contract.md section 1).
    package static func encoderFrameCount(featureFrames n: Int) -> Int {
        var frames = n
        for _ in 0 ..< 3 {
            frames = (frames + 1) / 2
        }
        return frames
    }
}
