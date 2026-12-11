import Foundation

/// The result file of an evaluation run (docs/research/17-evaluation-plan.md, section 6.4), the same format
/// `python -m ctk.reference --manifest` writes and `python -m ctk.eval.score` reads (`ctk.eval.formats`).
///
/// JSON Lines in UTF-8, append-only: a `"run"` header, one `"result"` per utterance, a `"summary"` when a pass
/// ends. A resumed run appends a new header whose `system`, `decoding` and `manifest.sha256` must equal the first
/// one's. Keys are snake_case; absent values are written as `null`, as the Python side writes them. Token ids
/// exclude the prompt and the end-of-text token; chunk bounds are `[start, end)` in samples at 16 kHz; times are
/// seconds; memory is bytes.
package enum EvalResults {
    package static let formatVersion = 1

    package struct System: Codable, Sendable, Equatable {
        package var kind: String
        package var variant: String
        package var model: String
        package var precision: String
        package var sourceRevision: String
        package var modelDirDigest: String?
        package var units: String
        package var runtime: String
        package var torchThreads: Int?

        package init(kind: String, variant: String, model: String, precision: String, sourceRevision: String, modelDirDigest: String?, units: String, runtime: String, torchThreads: Int?) {
            self.kind = kind
            self.variant = variant
            self.model = model
            self.precision = precision
            self.sourceRevision = sourceRevision
            self.modelDirDigest = modelDirDigest
            self.units = units
            self.runtime = runtime
            self.torchThreads = torchThreads
        }

        enum CodingKeys: String, CodingKey {
            case kind, variant, model, precision, units, runtime
            case sourceRevision = "source_revision", modelDirDigest = "model_dir_digest", torchThreads = "torch_threads"
        }

        package func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(kind, forKey: .kind)
            try c.encode(variant, forKey: .variant)
            try c.encode(model, forKey: .model)
            try c.encode(precision, forKey: .precision)
            try c.encode(sourceRevision, forKey: .sourceRevision)
            try c.encode(modelDirDigest, forKey: .modelDirDigest)
            try c.encode(units, forKey: .units)
            try c.encode(runtime, forKey: .runtime)
            try c.encode(torchThreads, forKey: .torchThreads)
        }
    }

    package struct Decoding: Codable, Sendable, Equatable {
        /// `verbatim` or `clean`.
        package var mode: String
        /// `given` (the manifest's language) or `auto` (the model detects it).
        package var language: String
        package var dither: Double
        package var maxTokensPerChunk: Int?
        /// The runtime's guards (`TranscriptionOptions`), or `none` for the reference.
        package var guards: String

        package init(mode: String, language: String, dither: Double, maxTokensPerChunk: Int?, guards: String) {
            self.mode = mode
            self.language = language
            self.dither = dither
            self.maxTokensPerChunk = maxTokensPerChunk
            self.guards = guards
        }

        enum CodingKeys: String, CodingKey {
            case mode, language, dither, guards
            case maxTokensPerChunk = "max_tokens_per_chunk"
        }

        package func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(mode, forKey: .mode)
            try c.encode(language, forKey: .language)
            try c.encode(dither, forKey: .dither)
            try c.encode(maxTokensPerChunk, forKey: .maxTokensPerChunk)
            try c.encode(guards, forKey: .guards)
        }
    }

    package struct ManifestRef: Codable, Sendable, Equatable {
        package var name: String
        package var sha256: String

        package init(name: String, sha256: String) {
            self.name = name
            self.sha256 = sha256
        }
    }

    package struct LoadTiming: Codable, Sendable, Equatable {
        package var compileS: Double
        package var loadS: Double
        package var warmupS: Double?

        package init(compileS: Double, loadS: Double, warmupS: Double?) {
            self.compileS = compileS
            self.loadS = loadS
            self.warmupS = warmupS
        }

        enum CodingKeys: String, CodingKey {
            case compileS = "compile_s", loadS = "load_s", warmupS = "warmup_s"
        }

        package func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(compileS, forKey: .compileS)
            try c.encode(loadS, forKey: .loadS)
            try c.encode(warmupS, forKey: .warmupS)
        }
    }

    package struct RunHeader: Codable, Sendable {
        package var type = "run"
        package var formatVersion = EvalResults.formatVersion
        package var system: System
        package var decoding: Decoding
        package var manifest: ManifestRef
        package var host: SystemSnapshot
        package var timing: LoadTiming
        package var startedAt: String

        enum CodingKeys: String, CodingKey {
            case type, system, decoding, manifest, host, timing
            case formatVersion = "format_version", startedAt = "started_at"
        }

        package init(system: System, decoding: Decoding, manifest: ManifestRef, host: SystemSnapshot,
                     timing: LoadTiming, startedAt: String) {
            self.system = system
            self.decoding = decoding
            self.manifest = manifest
            self.host = host
            self.timing = timing
            self.startedAt = startedAt
        }

        /// The header fields that differ from `other`'s where a resumed run must match.
        package func resumeMismatches(_ other: RunHeader) -> [String] {
            [("system", system == other.system), ("decoding", decoding == other.decoding),
             ("manifest.sha256", manifest.sha256 == other.manifest.sha256)].filter { !$0.1 }.map(\.0)
        }
    }

    package struct Chunk: Codable, Sendable, Equatable {
        package var start: Int
        package var end: Int
        package var tokenIds: [Int]
        package var endedWithEos: Bool
        package var reachedTokenLimit: Bool
        package var repetitionDetected: Bool

        package init(start: Int, end: Int, tokenIds: [Int], endedWithEos: Bool, reachedTokenLimit: Bool, repetitionDetected: Bool) {
            self.start = start
            self.end = end
            self.tokenIds = tokenIds
            self.endedWithEos = endedWithEos
            self.reachedTokenLimit = reachedTokenLimit
            self.repetitionDetected = repetitionDetected
        }

        enum CodingKeys: String, CodingKey {
            case start, end
            case tokenIds = "token_ids", endedWithEos = "ended_with_eos", reachedTokenLimit = "reached_token_limit"
            case repetitionDetected = "repetition_detected"
        }
    }

    package struct Timing: Codable, Sendable, Equatable {
        package var audioLoadingS: Double
        package var featuresS: Double
        package var encoderS: Double
        package var crosskvS: Double
        package var decodingS: Double
        package var detokenizationS: Double
        package var totalS: Double
        package var decoderSteps: Int
        package var generatedTokens: Int

        package init(audioLoadingS: Double, featuresS: Double, encoderS: Double, crosskvS: Double, decodingS: Double, detokenizationS: Double, totalS: Double, decoderSteps: Int, generatedTokens: Int) {
            self.audioLoadingS = audioLoadingS
            self.featuresS = featuresS
            self.encoderS = encoderS
            self.crosskvS = crosskvS
            self.decodingS = decodingS
            self.detokenizationS = detokenizationS
            self.totalS = totalS
            self.decoderSteps = decoderSteps
            self.generatedTokens = generatedTokens
        }

        enum CodingKeys: String, CodingKey {
            case audioLoadingS = "audio_loading_s", featuresS = "features_s", encoderS = "encoder_s"
            case crosskvS = "crosskv_s", decodingS = "decoding_s", detokenizationS = "detokenization_s"
            case totalS = "total_s", decoderSteps = "decoder_steps", generatedTokens = "generated_tokens"
        }
    }

    package struct Memory: Codable, Sendable, Equatable {
        package var footprintBytes: UInt64?
        package var footprintPeakBytes: UInt64?

        package init(footprintBytes: UInt64?, footprintPeakBytes: UInt64?) {
            self.footprintBytes = footprintBytes
            self.footprintPeakBytes = footprintPeakBytes
        }

        enum CodingKeys: String, CodingKey {
            case footprintBytes = "footprint_bytes", footprintPeakBytes = "footprint_peak_bytes"
        }

        package func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(footprintBytes, forKey: .footprintBytes)
            try c.encode(footprintPeakBytes, forKey: .footprintPeakBytes)
        }
    }

    package struct Result: Codable, Sendable, Equatable {
        package var type = "result"
        package var id: String
        /// The language given to the model, or nil when it detected the language.
        package var language: String?
        package var languageDetected: String?
        package var text: String
        package var chunks: [Chunk]
        package var timing: Timing?
        package var memory: Memory?
        package var thermalState: String?
        package var error: String?

        enum CodingKeys: String, CodingKey {
            case type, id, language, text, chunks, timing, memory, error
            case languageDetected = "language_detected", thermalState = "thermal_state"
        }

        package init(id: String, language: String?, text: String, chunks: [Chunk], timing: Timing?, memory: Memory?,
                     thermalState: String?, error: String?) {
            self.id = id
            self.language = language
            self.text = text
            self.chunks = chunks
            self.timing = timing
            self.memory = memory
            self.thermalState = thermalState
            self.error = error
        }

        package func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(type, forKey: .type)
            try c.encode(id, forKey: .id)
            try c.encode(language, forKey: .language)
            try c.encode(languageDetected, forKey: .languageDetected)
            try c.encode(text, forKey: .text)
            try c.encode(chunks, forKey: .chunks)
            try c.encode(timing, forKey: .timing)
            try c.encode(memory, forKey: .memory)
            try c.encode(thermalState, forKey: .thermalState)
            try c.encode(error, forKey: .error)
        }
    }

    package struct Summary: Codable, Sendable {
        package var type = "summary"
        package var utterances: Int
        package var errors: Int
        package var audioS: Double
        package var wallS: Double
        package var footprintPeakBytes: UInt64?
        package var finishedAt: String

        enum CodingKeys: String, CodingKey {
            case type, utterances, errors
            case audioS = "audio_s", wallS = "wall_s", footprintPeakBytes = "footprint_peak_bytes"
            case finishedAt = "finished_at"
        }

        package init(utterances: Int, errors: Int, audioS: Double, wallS: Double, footprintPeakBytes: UInt64?,
                     finishedAt: String) {
            self.utterances = utterances
            self.errors = errors
            self.audioS = audioS
            self.wallS = wallS
            self.footprintPeakBytes = footprintPeakBytes
            self.finishedAt = finishedAt
        }

        package func encode(to encoder: any Encoder) throws {
            var c = encoder.container(keyedBy: CodingKeys.self)
            try c.encode(type, forKey: .type)
            try c.encode(utterances, forKey: .utterances)
            try c.encode(errors, forKey: .errors)
            try c.encode(audioS, forKey: .audioS)
            try c.encode(wallS, forKey: .wallS)
            try c.encode(footprintPeakBytes, forKey: .footprintPeakBytes)
            try c.encode(finishedAt, forKey: .finishedAt)
        }
    }

    /// An ISO 8601 timestamp with the local offset, as the header's `started_at`.
    package static func timestamp(_ date: Date = Date()) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.timeZone = .current
        return formatter.string(from: date)
    }
}

/// Appends to a result file, starting it or resuming it.
///
/// Without `resume`, an existing file is an error: results are never overwritten. With `resume`, the existing
/// first header must match `header` (`RunHeader.resumeMismatches`), a partial last line left by an interrupted
/// write is cut off, and `done` holds the ids already present, so an interrupted run loses at most one utterance.
package final class EvalResultWriter {
    package enum WriteError: Error, Equatable, CustomStringConvertible {
        case exists(String)
        case headerMismatch(path: String, fields: [String])
        case noHeader(String)

        package var description: String {
            switch self {
            case .exists(let path): "\(path) exists; pass --resume to continue it"
            case .headerMismatch(let path, let fields): "\(path): cannot resume, the existing run differs in \(fields)"
            case .noHeader(let path): "\(path): the first line is not a run header"
            }
        }
    }

    package let url: URL
    package private(set) var done: Set<String> = []
    private let handle: FileHandle
    private let encoder: JSONEncoder
    private var closed = false

    package init(url: URL, header: EvalResults.RunHeader, resume: Bool) throws {
        self.url = url
        encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        let fileManager = FileManager.default
        if fileManager.fileExists(atPath: url.path) {
            guard resume else { throw WriteError.exists(url.path) }
            let (existing, ids, completeLength) = try Self.read(url)
            guard let existing else { throw WriteError.noHeader(url.path) }
            let mismatches = existing.resumeMismatches(header)
            guard mismatches.isEmpty else { throw WriteError.headerMismatch(path: url.path, fields: mismatches) }
            done = ids
            let handle = try FileHandle(forUpdating: url)
            try handle.truncate(atOffset: UInt64(completeLength))
            // A complete last line written without its newline gets one before anything is appended.
            try handle.seek(toOffset: UInt64(completeLength - 1))
            if try handle.read(upToCount: 1) != Data([UInt8(ascii: "\n")]) {
                try handle.write(contentsOf: Data([UInt8(ascii: "\n")]))
            }
            try handle.close()
        } else {
            try fileManager.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            fileManager.createFile(atPath: url.path, contents: nil)
        }
        handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try append(header)
    }

    deinit {
        if !closed { try? handle.close() }
    }

    /// The first header, the result ids and the byte length of the complete lines of an existing file. A last
    /// line that does not parse (an interrupted write) is left out of that length.
    package static func read(_ url: URL) throws -> (EvalResults.RunHeader?, Set<String>, Int) {
        struct Line: Decodable { let type: String; let id: String? }
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        var header: EvalResults.RunHeader?
        var ids = Set<String>()
        var offset = 0
        var length = 0
        while offset < data.count {
            let end = data[offset...].firstIndex(of: UInt8(ascii: "\n")) ?? data.count
            let line = data[offset ..< end]
            let isComplete = end < data.count
            if !line.isEmpty {
                guard let kind = try? decoder.decode(Line.self, from: line) else {
                    if isComplete && data[(end + 1)...].contains(where: { $0 != 10 && $0 != 32 }) {
                        throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "\(url.path): a bad line before the end"))
                    }
                    break
                }
                if kind.type == "run", header == nil { header = try decoder.decode(EvalResults.RunHeader.self, from: line) }
                if kind.type == "result", let id = kind.id { ids.insert(id) }
            }
            length = isComplete ? end + 1 : end
            offset = end + 1
        }
        return (header, ids, length)
    }

    private func append(_ value: some Encodable) throws {
        var line = try encoder.encode(value)
        line.append(UInt8(ascii: "\n"))
        try handle.write(contentsOf: line)
    }

    package func write(_ result: EvalResults.Result) throws {
        try append(result)
        done.insert(result.id)
    }

    package func finish(_ summary: EvalResults.Summary) throws {
        try append(summary)
        try handle.close()
        closed = true
    }
}
