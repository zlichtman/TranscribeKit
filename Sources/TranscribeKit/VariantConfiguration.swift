import Foundation

/// The `config.json` of a variant folder (docs/model-contract.md section 6), checked against what this runtime
/// implements. Every key of the contract is read, so a file that lacks one is rejected rather than half-used.
///
/// Two formats (`format_version`):
/// - 1: three models, AudioEncoder (one 35 s window), CrossKV and an explicit-cache TextDecoder.
/// - 2: two models with several functions each (docs/windows.md): an AudioEncoder with one function per input
///   window (`encoder.windows`), and a TextDecoder with, per cross-attention length (`decoder.cross_frames`), a
///   function that starts a chunk in one call (`prefill_<S>`: CrossKV's work and the whole prompt) and an
///   explicit-cache step (`step_<S>`) whose cache has `decoder.cache_slots` slots.
package struct VariantConfiguration: Decodable, Sendable, Equatable {
    package struct Encoder: Decodable, Sendable, Equatable {
        package let hiddenSize: Int
        package let numLayers: Int
        package let maxFeatureFrames: Int
        package let maxEncoderFrames: Int
        package let numMelBins: Int
        /// Format 2: the input lengths of the encoder's functions in feature frames, ascending; the last is
        /// `maxFeatureFrames`.
        package let windows: [Int]?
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
        /// Format 2: the tokens `prefill_<S>` feeds (the prompt's length).
        package let promptTokens: Int?
        /// Format 2: the lengths S of the decoder's cross-attention inputs in encoder frames, ascending; the last is
        /// the encoder's `maxEncoderFrames`.
        package let crossFrames: [Int]?
        /// Format 2: the cache slots of `step_<S>`, one per entry of `crossFrames`, ascending; the last is
        /// `maxTokens`.
        package let cacheSlots: [Int]?
        /// Format 2, optional: the sequences each `lanes<B>_<S>` function steps in one call (B); nil when the
        /// variant has no lane functions (`LaneSet`).
        package let lanes: Int?
        /// Format 2 with `lanes`: the cache slots of `lanes<B>_<S>`, one per entry of `crossFrames` (nil: those of
        /// `step_<S>`).
        package let laneCacheSlots: [Int]?

        enum CodingKeys: String, CodingKey {
            case kind, numLayers, hiddenSize, numHeads, headDim, vocabSize, maxTokens, promptTokens, crossFrames, cacheSlots
            case lanes, laneCacheSlots
            case numKVHeads = "numKvHeads"
        }
    }

    /// One size of a format-2 decoder: the functions `prefill_<crossFrames>` and `step_<crossFrames>`.
    package struct DecoderSize: Sendable, Equatable {
        package let crossFrames: Int
        package let cacheSlots: Int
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

    /// The `format_version`s this runtime reads.
    package static let supportedFormatVersions = [1, 2]

    /// Whether the variant is of format 2: an encoder with several windows and a decoder with a prefill function.
    package var isWindowed: Bool { formatVersion == 2 }

    /// Format 2: the decoder's sizes, ascending; empty in format 1 or when the config lacks them.
    package var decoderSizes: [DecoderSize] {
        guard let frames = decoder.crossFrames, let slots = decoder.cacheSlots, frames.count == slots.count else { return [] }
        return zip(frames, slots).map { DecoderSize(crossFrames: $0, cacheSlots: $1) }
    }

    /// The names of a format-2 variant's functions (`ctk.windows`).
    package static func windowFunction(_ featureFrames: Int) -> String { "window_\(featureFrames)" }
    package static func prefillFunction(_ crossFrames: Int) -> String { "prefill_\(crossFrames)" }
    package static func stepFunction(_ crossFrames: Int) -> String { "step_\(crossFrames)" }
    package static func lanesFunction(_ crossFrames: Int, lanes: Int) -> String { "lanes\(lanes)_\(crossFrames)" }

    /// Format 2: the windows to load on `platform`: those `runtime.<platform>.windows` names (a comma-separated
    /// list; the full window is always among them), or all of the variant's. The list belongs to the compute
    /// units the variant recommends for its encoder (on a Mac, few windows where the long ones run on the GPU), so
    /// with `followingRecommendation` false, for a caller who chose the encoder's units, the answer is all.
    package func windows(platform: String, followingRecommendation: Bool = true) -> [Int] {
        guard let all = encoder.windows else { return [] }
        guard followingRecommendation, let named = runtime?[platform]?["windows"] else { return all }
        let chosen = Set(named.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
        return all.filter { chosen.contains($0) || $0 == encoder.maxFeatureFrames }
    }

    /// Format 2: the decoder sizes to load on `platform`: those `runtime.<platform>.decoder_sizes` names (a
    /// comma-separated list of cross-attention lengths; the largest is always among them), or all.
    package func decoderSizes(platform: String) -> [DecoderSize] {
        let all = decoderSizes
        guard let named = runtime?[platform]?["decoder_sizes"] else { return all }
        let chosen = Set(named.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) })
        return all.filter { chosen.contains($0.crossFrames) || $0.crossFrames == encoder.maxEncoderFrames }
    }

    /// Format 2: the compute units `runtime.<platform>` names for the window of `featureFrames` alone
    /// (`encoder_<frames>`), when it runs best elsewhere than the other windows; nil when it names none.
    package func encoderUnits(window featureFrames: Int, platform: String) -> ComputeUnits? {
        runtime?[platform]?["encoder_\(featureFrames)"].flatMap { ComputeUnits(configName: $0) }
    }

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
        require(Self.supportedFormatVersions.contains(formatVersion),
                "format_version \(formatVersion) (this runtime reads \(Self.supportedFormatVersions.map(String.init).joined(separator: " and ")))")
        require(precision == "fp32" || precision == "fp16", "precision \"\(precision)\" (expected fp32 or fp16)")
        if formatVersion == 2 {
            require(decoder.kind == "prefill",
                    "decoder.kind \"\(decoder.kind)\" (format 2 has a prefill decoder)")
            let windows = encoder.windows ?? []
            require(!windows.isEmpty && windows == Set(windows).sorted() && windows.first! > 0
                    && windows.last == encoder.maxFeatureFrames,
                    "encoder.windows \(windows) (expected ascending lengths ending in \(encoder.maxFeatureFrames))")
            let frames = decoder.crossFrames ?? [], slots = decoder.cacheSlots ?? []
            require(!frames.isEmpty && frames == Set(frames).sorted() && frames.first! > 0
                    && frames.last == encoder.maxEncoderFrames,
                    "decoder.cross_frames \(frames) (expected ascending lengths ending in \(encoder.maxEncoderFrames))")
            let promptTokens = decoder.promptTokens ?? 0
            require(promptTokens == Tokenizer.promptTokenCount,
                    "decoder.prompt_tokens \(promptTokens) (the prompt has \(Tokenizer.promptTokenCount) tokens)")
            require(slots.count == frames.count && slots == slots.sorted() && (slots.first ?? 0) > promptTokens
                    && slots.last == decoder.maxTokens,
                    "decoder.cache_slots \(slots) (expected one per cross-attention length, ascending, ending in \(decoder.maxTokens))")
        } else {
            require(decoder.kind == "explicit",
                    "decoder.kind \"\(decoder.kind)\" (this runtime drives the explicit-cache TextDecoder only)")
        }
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
            for (key, name) in entry.sorted(by: { $0.key < $1.key }) where key.hasPrefix("encoder_") {
                require(ComputeUnits(configName: name) != nil,
                        "runtime.\(platform).\(key) \"\(name)\" (expected cpu, gpu, ne or all)")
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
