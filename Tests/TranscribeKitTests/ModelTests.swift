@preconcurrency import AVFoundation
@testable import TranscribeKit
import Foundation
import ParityKit
import Testing

/// A variant folder (`CTK_MODEL_DIR`) and the parity dumps of its model (`CTK_PARITY_DIR`), for the tests that
/// run the models. Without them those tests are skipped with this message.
enum ModelEnvironment {
    static let modelDirectory = ProcessInfo.processInfo.environment["CTK_MODEL_DIR"].map { URL(fileURLWithPath: $0) }
    static let parityDirectory = ProcessInfo.processInfo.environment["CTK_PARITY_DIR"].map { URL(fileURLWithPath: $0) }
    static let isAvailable = modelDirectory != nil && parityDirectory != nil
    static let skipMessage: Comment = "set CTK_MODEL_DIR to a variant folder (e.g. work.nosync/coreml/nano-fp16) and CTK_PARITY_DIR to its parity dumps (e.g. work.nosync/parity/nano) to run this test"

    /// One clip, short and with a clean reference (no near-tie on its path).
    static func parityCase(_ name: String = "en_us-1671__row_000110__verbatim") throws -> ParityCase {
        let root = try #require(parityDirectory)
        return try ParityCase(name: name, directory: root.appendingPathComponent(name))
    }
}

/// Serialized: each test loads the models, and loading them in parallel only adds memory and contention.
@Suite("Models", .serialized, .enabled(if: ModelEnvironment.isAvailable, ModelEnvironment.skipMessage))
struct ModelTests {
    static func transcriber() async throws -> Transcriber {
        try await Transcriber(modelDirectory: try #require(ModelEnvironment.modelDirectory))
    }

    @Test func transcribesSamplesToTheReferenceTokens() async throws {
        let testCase = try ModelEnvironment.parityCase()
        let audio = try testCase.array("audio.npy").floats()
        let transcriber = try await Self.transcriber()
        let progress = ProgressLog()
        let result = try await transcriber.transcribe(
            samples: audio, options: TranscriptionOptions(language: .english, progress: { progress.append($0) }))
        #expect(result.text == testCase.meta.text)
        #expect(result.chunks.count == 1)
        #expect(result.chunks[0].tokenIDs + [3] == testCase.meta.tokenIds)
        #expect(result.chunks[0].sampleRange == 0 ..< audio.count)
        #expect(!result.chunks[0].reachedTokenLimit)
        let timings = result.timings
        #expect(timings.decoderSteps == 6 + result.chunks[0].tokenIDs.count)
        #expect(timings.generatedTokens == result.chunks[0].tokenIDs.count + 1)
        #expect(timings.encoder > 0 && timings.decoding > 0 && timings.total >= timings.encoder + timings.decoding)
        let events = progress.events
        #expect(events.first == TranscriptionProgress(chunkIndex: 0, chunkCount: 1, tokenCount: 0, fractionCompleted: 0))
        #expect(events.last?.fractionCompleted == 1)
        #expect(events.map(\.tokenCount).max() == result.chunks[0].tokenIDs.count)
        print("transcribed \(testCase.name): \(timings)")
    }

    @Test func reportsLoadingSteps() async throws {
        let directory = try #require(ModelEnvironment.modelDirectory)
        _ = try await Self.transcriber()  // so that any package is compiled and cached before the measured load
        let events = LoadingLog()
        _ = try await Transcriber(modelDirectory: directory, progress: { events.append($0) })
        let steps = events.events
        #expect(steps.map(\.step) == [.loading, .loading, .loading, .warmingUp], "\(steps)")
        #expect(steps.map(\.model) == ["AudioEncoder", "CrossKV", "TextDecoder", nil])
        #expect(steps.map(\.fractionCompleted) == [0, 0.25, 0.5, 0.75])
    }

    @Test func transcribesAFileWithTheOneCallFunction() async throws {
        let testCase = try ModelEnvironment.parityCase()
        let url = try Self.writeWAV(try testCase.array("audio.npy").floats())
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let text = try await transcribe(url, modelDirectory: try #require(ModelEnvironment.modelDirectory),
                                        options: TranscriptionOptions(language: .english))
        #expect(text == testCase.meta.text)
    }

    @Test func limitsTokensAndAppliesThePostProcessor() async throws {
        let audio = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let transcriber = try await Self.transcriber()
        let result = try await transcriber.transcribe(
            samples: audio,
            options: TranscriptionOptions(language: .english, maximumTokensPerChunk: 3, postProcessor: Uppercase()))
        #expect(result.chunks[0].tokenIDs.count == 3)
        #expect(result.chunks[0].reachedTokenLimit)
        #expect(result.unprocessedText == "Congress began funding")
        #expect(result.text == "CONGRESS BEGAN FUNDING")
    }

    @Test func rejectsWhatItCannotTranscribe() async throws {
        let transcriber = try await Self.transcriber()
        await #expect(throws: TranscriptionError.audioTooShort(sampleCount: 319, minimum: 320)) {
            try await transcriber.transcribe(samples: [Float](repeating: 0, count: 319))
        }
        let swahili = Language(rawValue: "sw")
        await #expect(throws: TranscriptionError.unsupportedLanguage(swahili)) {
            try await transcriber.transcribe(samples: [Float](repeating: 0, count: 16000), options: TranscriptionOptions(language: swahili))
        }
        await #expect(throws: TranscriptionError.self) {
            try await transcriber.transcribe(samples: [0.1, .nan] + [Float](repeating: 0, count: 1000))
        }
        #expect(transcriber.supportedLanguages.count == 14)
    }

    /// Compute units from config.json (contract section 6): a copy of the variant folder (models linked, not copied)
    /// whose config names units for this platform loads with them by default, and explicit units still win.
    @Test func loadsWithTheUnitsTheConfigRecommends() async throws {
        let source = try #require(ModelEnvironment.modelDirectory)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-runtime-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        for name in try FileManager.default.contentsOfDirectory(atPath: source.path)
        where name.hasSuffix(".mlpackage") || name.hasSuffix(".mlmodelc") {
            try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent(name),
                                                       withDestinationURL: source.appendingPathComponent(name))
        }
        try FileManager.default.copyItem(at: source.appendingPathComponent("tokenizer.json"),
                                         to: folder.appendingPathComponent("tokenizer.json"))
        var config = try JSONSerialization.jsonObject(with: Data(contentsOf: source.appendingPathComponent("config.json")))
            as! [String: Any]
        config["runtime"] = [VariantConfiguration.currentPlatform: ["encoder": "cpu", "crosskv": "cpu", "decoder": "cpu"],
                             "elsewhere": ["encoder": "all"]]
        try JSONSerialization.data(withJSONObject: config).write(to: folder.appendingPathComponent("config.json"))

        #expect(try ModelDescription(directory: folder).recommendedConfiguration
            == Transcriber.Configuration(encoderComputeUnits: .cpuOnly, crossKVComputeUnits: .cpuOnly, decoderComputeUnits: .cpuOnly))
        let audio = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let recommended = try await Transcriber(modelDirectory: folder)
        #expect(recommended.model.hasRecommendedComputeUnits)
        #expect(recommended.model.configuration == Transcriber.Configuration(
            encoderComputeUnits: .cpuOnly, crossKVComputeUnits: .cpuOnly, decoderComputeUnits: .cpuOnly))
        #expect(try await recommended.transcribe(samples: audio, options: TranscriptionOptions(language: .english))
            .text.hasPrefix("Congress began funding"))
        let overridden = try await Transcriber(modelDirectory: folder,
                                               configuration: Transcriber.Configuration(encoderComputeUnits: .cpuAndGPU))
        #expect(overridden.model.configuration == Transcriber.Configuration(
            encoderComputeUnits: .cpuAndGPU, crossKVComputeUnits: .cpuOnly, decoderComputeUnits: .cpuOnly))
        // The original folder names no units: the platform defaults, as before the field existed.
        let plain = try await Self.transcriber()
        #expect(plain.model.configuration == .platformDefault || plain.model.hasRecommendedComputeUnits)
    }

    /// Guard (a), report 14 section 3.2: on a fraction of a second of silence the model invents a sentence; padded
    /// to 1 s, it returns nothing. The chunk keeps its own sample range.
    @Test func padsShortAudioAgainstInventedSentences() async throws {
        let transcriber = try await Self.transcriber()
        let off = TranscriptionOptions(language: .english, padsShortAudio: false)
        for count in [320, 3200] {
            let silence = [Float](repeating: 0, count: count)
            let padded = try await transcriber.transcribe(samples: silence, options: TranscriptionOptions(language: .english))
            #expect(padded.text == "", "\(count) zeros, padded")
            #expect(padded.chunks.map(\.sampleRange) == [0 ..< count])
            #expect(padded.timings.audioDuration == Double(count) / 16000)
            let unpadded = try await transcriber.transcribe(samples: silence, options: off)
            #expect(!unpadded.text.isEmpty, "\(count) zeros, not padded: the hallucination the guard removes")
            print("\(count) zeros: padded \"\(padded.text)\", not padded \"\(unpadded.text)\"")
        }
    }

    /// Guards (b) and (c), report 14 section 3.4: the word "funding" looped 60 times makes the model loop until its
    /// 506-token limit. The repetition stop ends it after 8 repeats; the budget alone ends it at 16 + 12 per second.
    @Test func stopsTheRepetitionLoop() async throws {
        let audio = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let word = Array(audio[Int(1.23 * 16000) ..< Int(1.59 * 16000)])
        let looped = Array(Array(repeating: word, count: 60).joined())
        #expect(looped.count == 345_600)
        let transcriber = try await Self.transcriber()

        let guarded = try await transcriber.transcribe(samples: looped, options: TranscriptionOptions(language: .english))
        let chunk = try #require(guarded.chunks.first)
        #expect(chunk.repetitionDetected && !chunk.reachedTokenLimit)
        #expect(chunk.tokenIDs.count < 40, "stopped early: \(chunk.tokenIDs.count) tokens")
        #expect(guarded.timings.generatedTokens == chunk.tokenIDs.count, "no end-of-text was generated")
        #expect(RepetitionStop().endsInRepetition(chunk.tokenIDs))

        let budgetOnly = try await transcriber.transcribe(
            samples: looped, options: TranscriptionOptions(language: .english, stopsRepetitionLoops: false))
        #expect(budgetOnly.chunks[0].tokenIDs.count == TranscriptionOptions.tokenBudget(sampleCount: looped.count))
        #expect(budgetOnly.chunks[0].reachedTokenLimit && !budgetOnly.chunks[0].repetitionDetected)

        let unguarded = try await transcriber.transcribe(samples: looped, options: TranscriptionOptions(
            language: .english, stopsRepetitionLoops: false, limitsTokensToAudioLength: false))
        #expect(unguarded.chunks[0].tokenIDs.count == 506 && unguarded.chunks[0].reachedTokenLimit)
        // The guards only cut generation short: both guarded outputs are prefixes of the unguarded one.
        #expect(Array(unguarded.chunks[0].tokenIDs.prefix(chunk.tokenIDs.count)) == chunk.tokenIDs)
        #expect(Array(unguarded.chunks[0].tokenIDs.prefix(276)) == budgetOnly.chunks[0].tokenIDs)
        print("looped word: \(chunk.tokenIDs.count) tokens with the stop, \(budgetOnly.chunks[0].tokenIDs.count) with the budget only, 506 without: \(chunk.text)")
    }

    /// A file that does not exist, a file that is not audio, and audio with no samples: three different errors.
    @Test func tellsAudioFileProblemsApart() async throws {
        let transcriber = try await Self.transcriber()
        let missing = URL(fileURLWithPath: "/nonexistent/clip.wav")
        await #expect(throws: TranscriptionError.audioFileNotFound(missing)) {
            try await transcriber.transcribe(contentsOf: missing)
        }
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-model-errors-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let text = folder.appendingPathComponent("notes.m4a")
        try Data("hello".utf8).write(to: text)
        await #expect {
            try await transcriber.transcribe(contentsOf: text)
        } throws: { error in
            if case .audioUnreadable(let url, _) = error as? TranscriptionError { return url == text }
            return false
        }
        let empty = folder.appendingPathComponent("empty.wav")
        try AVAudioFile(forWriting: empty, settings: [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000.0,
                                                      AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16]).close()
        await #expect(throws: TranscriptionError.emptyAudio(empty)) { try await transcriber.transcribe(contentsOf: empty) }
        await #expect(throws: TranscriptionError.emptyAudio(nil)) { try await transcriber.transcribe(samples: []) }
        await #expect(throws: TranscriptionError.emptyAudio(nil)) { try await transcriber.transcribe(samples: [], sampleRate: 48_000) }
    }

    @Test func cancels() async throws {
        let audio = try ModelEnvironment.parityCase().array("audio.npy").floats()
        let transcriber = try await Self.transcriber()
        let task = Task { try await transcriber.transcribe(samples: audio, options: TranscriptionOptions(language: .english)) }
        task.cancel()
        await #expect(throws: CancellationError.self) { try await task.value }
        // Still usable afterwards.
        #expect(try await transcriber.transcribe(samples: audio, options: TranscriptionOptions(language: .english)).text.hasPrefix("Congress"))
    }

    @Test func stagesPassOnOneClip() async throws {
        let folder = try ModelFolder(directory: try #require(ModelEnvironment.modelDirectory))
        let engine = try await TranscriptionEngine.load(
            folder, computeUnits: ModelComputeUnits(encoder: .cpuAndGPU, crossKV: .cpuAndGPU, decoder: .cpuOnly),
            compiledModelCache: CompiledModelCache.defaultDirectory)
        let run = ParityRun.run(engine: engine, units: "test", cases: [try ModelEnvironment.parityCase()],
                                stages: Set(ParityStage.allCases)) { print($0) }
        #expect(run.passed, "\(run.markdown)")
    }

    static func writeWAV(_ samples: [Float]) throws -> URL {
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-wav-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let url = directory.appendingPathComponent("clip.wav")
        let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16000, channels: 1, interleaved: false)!
        let file = try AVAudioFile(forWriting: url, settings: format.settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
        buffer.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        try file.write(from: buffer)
        return url
    }
}

/// Collects progress events from the transcriber's queue.
final class ProgressLog: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [TranscriptionProgress] = []

    func append(_ event: TranscriptionProgress) { lock.withLock { stored.append(event) } }
    var events: [TranscriptionProgress] { lock.withLock { stored } }
}

final class LoadingLog: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: [ModelLoadingProgress] = []

    func append(_ event: ModelLoadingProgress) { lock.withLock { stored.append(event) } }
    var events: [ModelLoadingProgress] { lock.withLock { stored } }
}

struct Uppercase: TranscriptPostProcessor {
    func process(_ transcript: String) async throws -> String { transcript.uppercased() }
}
