import Foundation
import Testing
@testable import TranscribeKit

@Suite("Word timing without a model")
struct WordTimingTests {
    @Test func skipsBlanksExceptBetweenIdenticalLabels() throws {
        // A A B with high scores on both sides of the required blank. The two
        // columns for A are identical, just as when gathered from a model output.
        let spans = try WordTiming.labelSpans(labels: [4, 4, 9], frames: 48, scores: [
             5, 0, 0, 0,
             0, 5, 5, 0,
             5, 0, 0, 0,
             0, 5, 5, 0,
             0, 0, 0, 5,
             0, 0, 0, 5,
        ])
        #expect(spans == [8 ..< 16, 24 ..< 32, 32 ..< 48])
    }

    @Test func duplicateFramesOnlyWhenNeeded() throws {
        let scores: [Float] = [0, 2, 1, 0, 0, 0, 1, 2]
        let spans = try WordTiming.labelSpans(labels: [1, 2, 3], frames: 16, scores: scores)
        #expect(spans.count == 3)
        #expect(spans[0].lowerBound == 0)
        #expect(spans[2].upperBound == 16)
        #expect(spans.allSatisfy { !$0.isEmpty && $0.count.isMultiple(of: 4) })
        #expect(throws: TranscriptionError.self) {
            try WordTiming.labelSpans(labels: [1, 1, 1], frames: 16, scores: scores)
        }
        #expect(throws: TranscriptionError.self) {
            try WordTiming.labelSpans(labels: [1, 2], frames: 4, scores: [0, 2, 1])
        }
    }

    @Test func placesBoundariesJointly() throws {
        var logits = [Float](repeating: -10, count: 50 * 2)
        logits[2 * 3] = 5
        logits[2 * 19 + 1] = 5
        logits[2 * 16] = 10  // would overlap the first word
        logits[2 * 21] = 5
        logits[2 * 37 + 1] = 5
        let spans = try WordTiming.refine([0 ..< 16, 16 ..< 40], logits: logits)
        #expect(spans == [3 ..< 19, 21 ..< 37])
        #expect(try WordTiming.refine([0 ..< 8, 8 ..< 16], logits: Array(logits.prefix(22))) == nil)
    }

    @Test func clipsTheLastWordAndOffsetsEvenWhenRefinementFails() throws {
        let targets = [AlignmentTarget(text: "one", labels: [2], caption: "one"),
                       AlignmentTarget(text: "two", labels: [3], caption: " two")]
        let result = try WordTiming.align(targets, frames: 11, scores: [0, 3, 0, 0, 0, 3],
                                         boundaries: Array(repeating: 0, count: 22), sampleOffset: 16_001)
        #expect(result.ctcOnly)
        let starts: [Double] = [16_001.0 / 16_000, 17_281.0 / 16_000]  // typed: Swift 6.3 gives up on it inside #expect
        #expect(result.words.map(\.start) == starts)
        #expect(result.words.last?.end == 17_761.0 / 16_000)
    }

    @Test func badPredictionsThrow() {
        #expect(throws: TranscriptionError.self) {
            try WordTiming.labelSpans(labels: [1], frames: 8, scores: [0, .nan])
        }
        #expect(throws: TranscriptionError.self) {
            try WordTiming.refine([0 ..< 8], logits: [.infinity, 0])
        }
    }

    @Test func normalizesWordsForTheCTCHead() {
        #expect(AlignmentTokenizer.normalizedLabelText("Straße!") == "strasse")
        #expect(AlignmentTokenizer.normalizedLabelText("３.１４%") == "3.14")
        #expect(AlignmentTokenizer.normalizedLabelText("١٫٥") == "١.٥")
        #expect(AlignmentTokenizer.normalizedLabelText("L’heure…") == "lheure")
        #expect(AlignmentTokenizer.normalizedLabelText("—!?") == "")
    }

    @Test func validatesChunkRangesBeforeSlicing() throws {
        func chunk(_ range: Range<Int>) -> ChunkTranscription {
            ChunkTranscription(sampleRange: range, text: "", tokenIDs: [], reachedTokenLimit: false)
        }
        try WordAligner.check([chunk(0 ..< 2000), chunk(2000 ..< 4000)], sampleCount: 4000)
        for ranges in [[-1 ..< 10], [0 ..< 0], [0 ..< 5000], [0 ..< 3000, 1000 ..< 4000],
                       [0 ..< 1000, 1001 ..< 4000], [0 ..< 3999]] {
            #expect(throws: TranscriptionError.self) { try WordAligner.check(ranges.map(chunk), sampleCount: 4000) }
        }
        #expect(throws: TranscriptionError.self) {
            try WordAligner.check([chunk(0 ..< 560_001)], sampleCount: 560_001)
        }
    }

    /// The store is asked for the folder by name, and that folder is the one loaded.
    @Test func loadsFromTheFolderAStoreGives() async {
        struct Store: ModelStore {
            func directory(for name: String) async throws -> URL { URL(fileURLWithPath: "/nonexistent-store/\(name)") }
        }
        let package = URL(fileURLWithPath: "/nonexistent-store/word-aligner").appendingPathComponent("WordAligner.mlpackage")
        await #expect(throws: TranscriptionError.modelNotFound(package)) { try await WordAligner(store: Store()) }
    }

    @Test func missingDirectoryIsReported() async {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        await #expect(throws: TranscriptionError.modelNotFound(url.appendingPathComponent("WordAligner.mlpackage"))) {
            _ = try await WordAligner(modelDirectory: url)
        }
    }
}

private let alignerDirectory = ProcessInfo.processInfo.environment["CTK_ALIGNER_DIR"].map { URL(fileURLWithPath: $0) }

@Suite("Nano alignment against Cohere's published timings", .serialized,
       .enabled(if: alignerDirectory != nil && Snapshot.isAvailable, "set CTK_ALIGNER_DIR and CTK_SNAPSHOT_DIR"))
struct WordAlignerTests {
    /// Exercise the phone's processor choice on Apple silicon as well as the default Mac path.
    private func loadAligner() async throws -> WordAligner {
        let name = ProcessInfo.processInfo.environment["CTK_ALIGNER_UNITS"]
        let units: ComputeUnits
        if let name {
            units = try #require(ComputeUnits(configName: name), "CTK_ALIGNER_UNITS must be cpu, gpu, ne or all")
        } else {
            units = .recommended
        }
        return try await WordAligner(modelDirectory: #require(alignerDirectory), computeUnits: units)
    }

    @Test func originalChunkWordsKeepAbsoluteSampleTimes() async throws {
        let url = try #require(Snapshot.directory).appendingPathComponent("tests/audio/en_us-1852__row_000300.wav")
        let clip = Array(try AudioLoader.load(contentsOf: url).prefix(225_600))
        let reference = try #require(try Self.samples().first { $0.audio.hasSuffix(url.lastPathComponent) })
        let text = try #require(reference.outputs["verbatim"]).words.prefix { $0.end <= 14.1 }
            .map(\.text).joined(separator: " ")
        let aligner = try await loadAligner()
        let baseline = try await aligner.align(text: text, samples: clip, language: .english)
        try #require(!baseline.words.isEmpty)
        // A silence between two utterances deliberately ends off the 10 ms frame grid.
        let offset = clip.count + 16_003
        let samples = clip + Array(repeating: Float(0), count: offset - clip.count) + clip
        let chunks = [(0 ..< clip.count, text), (clip.count ..< offset, ""), (offset ..< samples.count, text)].map {
            ChunkTranscription(sampleRange: $0.0, text: $0.1, tokenIDs: [], reachedTokenLimit: false)
        }
        let transcription = Transcription(text: "Rewritten.", unprocessedText: text + " " + text,
                                          chunks: chunks, language: .english, mode: .verbatim,
                                          timings: TranscriptionTimings())
        let log = ProgressLogOf<Int>()
        let aligned = try await aligner.align(transcription, samples: samples) { done, count in
            if count == 3 { log.append(done) }
        }
        #expect(log.events == [1, 2, 3])
        #expect(aligned.words.map(\.caption).joined() == transcription.unprocessedText)
        #expect(aligned.words.map(\.text) == baseline.words.map(\.text) + baseline.words.map(\.text))
        for (first, second) in zip(baseline.words, aligned.words.dropFirst(baseline.words.count)) {
            #expect(abs(second.start - first.start - Double(offset) / 16_000) < 0.000001)
            #expect(abs(second.end - first.end - Double(offset) / 16_000) < 0.000001)
        }
        #expect(aligned.subtitles.flatMap(\.wordRange) == Array(aligned.words.indices))
    }

    @Test func rejectsUnusableAudioAndImpossibleLabels() async throws {
        let aligner = try await loadAligner()
        let samples = [Float](repeating: 0, count: 16_000)
        let empty = try await aligner.align(text: "   …!? ", samples: samples, sampleRate: 48_000)
        #expect(empty.words.isEmpty && empty.subtitles.isEmpty)
        let unsupported = Language(rawValue: "xx")
        await #expect(throws: TranscriptionError.unsupportedLanguage(unsupported)) {
            try await aligner.align(text: "hello", samples: samples, language: unsupported)
        }
        await #expect(throws: TranscriptionError.emptyAudio(nil)) {
            try await aligner.align(text: "hello", samples: [])
        }
        await #expect(throws: TranscriptionError.self) {
            try await aligner.align(text: "hello", samples: samples, sampleRate: .nan)
        }
        await #expect(throws: TranscriptionError.self) {
            try await aligner.align(text: "hello", samples: [Float.nan] + samples)
        }
        await #expect(throws: TranscriptionError.self) {
            try await aligner.align(text: "hello", samples: [0, 1])
        }
        await #expect(throws: TranscriptionError.self) {
            try await aligner.align(text: "far too many words to fit this audio", samples: Array(samples.prefix(400)))
        }
        let task = Task {
            withUnsafeCurrentTask { $0?.cancel() }
            return try await aligner.align(text: "hello", samples: samples)
        }
        await #expect(throws: CancellationError.self) { try await task.value }
    }

    struct Samples: Decodable {
        struct Sample: Decodable {
            struct Output: Decodable {
                struct Word: Decodable {
                    let text: String
                    let start: Double
                    let end: Double

                    init(from decoder: any Decoder) throws {
                        var row = try decoder.unkeyedContainer()
                        text = try row.decode(String.self)
                        start = try row.decode(Double.self)
                        end = try row.decode(Double.self)
                    }
                }
                let transcript: String
                let words: [Word]
            }
            let audio: String
            let language: String
            let outputs: [String: Output]
        }
        let samples: [Sample]
    }

    private static func samples() throws -> [Samples.Sample] {
        let root = try #require(Snapshot.directory).appendingPathComponent("tests")
        let data = try Data(contentsOf: root.appendingPathComponent("samples.json"))
        return try JSONDecoder().decode(Samples.self, from: data).samples
    }

    @Test(.enabled(if: ModelEnvironment.modelDirectory != nil, "set CTK_MODEL_DIR to run both models"))
    func generatesTimedCaptionsFromSpeechInAllLanguages() async throws {
        let root = try #require(Snapshot.directory).appendingPathComponent("tests")
        let transcriber = try await Transcriber(modelDirectory: #require(ModelEnvironment.modelDirectory),
                                               configuration: Transcriber.Configuration(loading: .complete))
        let aligner = try await loadAligner()
        var languages = Set<String>()
        var clips = 0, words = 0, cues = 0
        for sample in try Self.samples() {
            let source = try await CaptionAudio(contentsOf: root.appendingPathComponent(sample.audio))
            for mode in [TranscriptMode.verbatim, .clean] {
                let options = TranscriptionOptions(language: Language(rawValue: sample.language), mode: mode)
                let result = try await transcriber.transcribe(samples: source.samples, options: options)
                let timed = try await aligner.align(result, samples: source.samples)
                let captions = timed.subtitles
                let duration = result.timings.audioDuration
                try #require(!captions.isEmpty, "\(sample.audio) \(mode)")
                #expect(timed.words.map(\.caption).joined() == result.unprocessedText.precomposedStringWithCompatibilityMapping)
                #expect(captions.flatMap(\.wordRange) == Array(timed.words.indices))
                #expect(captions.allSatisfy { $0.start >= 0 && $0.start < $0.end && $0.end <= duration })
                #expect(zip(captions, captions.dropFirst()).allSatisfy { $0.end <= $1.start })
                for format in SubtitleFormat.allCases {
                    #expect(format.render(captions).components(separatedBy: " --> ").count - 1 == captions.count)
                }
                languages.insert(sample.language)
                clips += 1
                words += timed.words.count
                cues += captions.count
            }
        }
        #expect(languages.count == 14)
        #expect(clips == 56)
        print("End to end: \(languages.count) languages, \(clips) runs, \(words) words or pieces, \(cues) subtitles")
    }

    @Test func matchesReferenceWordTimes() async throws {
        let root = try #require(Snapshot.directory).appendingPathComponent("tests")
        let cases = try Self.samples()
        let aligner = try await loadAligner()
        var errors: [Int] = []
        #expect(cases.count == 28)
        for sample in cases {
            let url = root.appendingPathComponent(sample.audio)
            for mode in ["verbatim", "clean"] {
                let output = try #require(sample.outputs[mode])
                let aligned = try await aligner.align(text: output.transcript, contentsOf: url,
                                                      language: Language(rawValue: sample.language))
                #expect(aligned.words.map(\.text) == output.words.map(\.text), "\(sample.audio) \(mode)")
                #expect(aligned.ctcOnlyChunks.isEmpty)
                #expect(aligned.words.map(\.caption).joined() == output.transcript.precomposedStringWithCompatibilityMapping)
                #expect(zip(aligned.words, aligned.words.dropFirst()).allSatisfy { $0.end <= $1.start })
                var differences: [Int] = []
                for (actual, expected) in zip(aligned.words, output.words) {
                    differences.append(Int((abs(actual.start - expected.start) * 1000).rounded()))
                    differences.append(Int((abs(actual.end - expected.end) * 1000).rounded()))
                }
                errors += differences
                if let largest = differences.max(), largest > 0 {
                    print("\(sample.audio) \(mode) largest difference \(largest) ms, \(differences.filter { $0 > 0 }.count) changed")
                }
            }
        }
        let exact = errors.count(where: { $0 == 0 })
        print("Word boundaries: \(exact)/\(errors.count) identical, largest difference \(errors.max() ?? 0) ms")
        #expect(errors.count == 3812)
        #expect(exact * 100 >= errors.count * 99)
        #expect((errors.max() ?? 0) <= 40)
    }
}
