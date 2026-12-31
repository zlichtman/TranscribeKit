import Foundation
import ParityKit
import Testing

/// The evaluation manifest and result files of ParityKit (the formats `ctk.eval.formats` defines in Python).
@Suite("Evaluation formats")
struct EvalFormatTests {
    let folder: URL

    init() throws {
        folder = FileManager.default.temporaryDirectory.appendingPathComponent("EvalFormatTests-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    }

    func manifestText(utterances: [String], count: Int? = nil, root: String = "../audio/s") -> String {
        let header = #"{"type": "manifest", "format_version": 1, "name": "s-q", "set": "s", "audio_root": "\#(root)", "#
            + #""num_utterances": \#(count ?? utterances.count), "total_duration_s": 3.0}"#
        let lines = utterances.map {
            #"{"type": "utterance", "id": "\#($0)", "audio": "\#($0).wav", "language": "de", "text": "Grüße", "#
                + #""sha256": "ab", "num_samples": 16000, "duration_s": 1.0, "group": "g", "tags": {"x": 1}}"#
        }
        return ([header] + lines).joined(separator: "\n") + "\n"
    }

    @Test func readsAManifest() throws {
        let text = manifestText(utterances: ["u1", "u2"])
        let url = folder.appendingPathComponent("manifests/s-q.jsonl")
        let manifest = try EvalManifest(data: Data(text.utf8), url: url)
        #expect(manifest.name == "s-q")
        #expect(manifest.utterances.map(\.id) == ["u1", "u2"])
        let first = manifest.utterances[0]
        #expect(first.audio == "u1.wav" && first.language == "de" && first.sha256 == "ab")
        #expect(first.numSamples == 16000 && first.durationS == 1.0)
        #expect(manifest.audioURL(manifest.utterances[1]).path == folder.appendingPathComponent("manifests/../audio/s/u2.wav").path)
        #expect(manifest.sha256 == SHA256Digest.hex(of: Data(text.utf8)))
        let absolute = try EvalManifest(data: Data(manifestText(utterances: ["u1"], root: "/data").utf8), url: url)
        #expect(absolute.audioURL(absolute.utterances[0]).path == "/data/u1.wav")
    }

    @Test func rejectsBadManifests() throws {
        let url = folder.appendingPathComponent("m.jsonl")
        #expect(throws: EvalManifest.ReadError.duplicateID("u1")) {
            try EvalManifest(data: Data(manifestText(utterances: ["u1", "u1"]).utf8), url: url)
        }
        #expect(throws: EvalManifest.ReadError.countMismatch(header: 3, lines: 1)) {
            try EvalManifest(data: Data(manifestText(utterances: ["u1"], count: 3).utf8), url: url)
        }
        let noHeader = manifestText(utterances: ["u1"]).split(separator: "\n").dropFirst().joined(separator: "\n")
        #expect(throws: EvalManifest.ReadError.noHeader) { try EvalManifest(data: Data(noHeader.utf8), url: url) }
    }

    @Test func sha256OfAFileMatchesTheDataDigest() throws {
        let url = folder.appendingPathComponent("blob")
        let data = Data((0 ..< 3_000_000).map { UInt8($0 % 251) })
        try data.write(to: url)
        #expect(try SHA256Digest.hex(ofFile: url) == SHA256Digest.hex(of: data))
        #expect(SHA256Digest.hex(of: Data("abc".utf8)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
    }

    func header(variant: String = "nano-fp16", mode: String = "verbatim", load: Double = 1.0) -> EvalResults.RunHeader {
        EvalResults.RunHeader(
            system: EvalResults.System(kind: "swift", variant: variant, model: "nano", precision: "fp16",
                                       sourceRevision: "rev", modelDirDigest: "digest",
                                       units: "encoder=gpu,crosskv=ne,decoder=ne", runtime: "TranscribeKit test",
                                       torchThreads: nil),
            decoding: EvalResults.Decoding(mode: mode, language: "given", dither: 1e-5, maxTokensPerChunk: nil,
                                           guards: "pad short audio on, repetition stop on, token budget on"),
            manifest: EvalResults.ManifestRef(name: "s-q", sha256: "abc"),
            host: SystemSnapshot(model: "Mac", chip: "chip", os: "macOS", power: "AC", lowPowerMode: false,
                                 thermalState: "nominal", loadAvg1m: load, quiet: true),
            timing: EvalResults.LoadTiming(compileS: 0, loadS: 1.5, warmupS: nil), startedAt: "2026-12-10T10:00:00-06:00")
    }

    func result(_ id: String, text: String = "Grüße, 你好") -> EvalResults.Result {
        EvalResults.Result(
            id: id, language: "de", text: text,
            chunks: [EvalResults.Chunk(start: 0, end: 16000, tokenIds: [5, 6], endedWithEos: true, reachedTokenLimit: false,
                                       repetitionDetected: false)],
            timing: EvalResults.Timing(audioLoadingS: 0.001, featuresS: 0.002, encoderS: 0.01, crosskvS: 0.001,
                                       decodingS: 0.1, detokenizationS: 0, totalS: 0.12, decoderSteps: 8, generatedTokens: 3),
            memory: EvalResults.Memory(footprintBytes: 1, footprintPeakBytes: 2), thermalState: "nominal", error: nil)
    }

    func lines(_ url: URL) throws -> [[String: Any]] {
        try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map {
            try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any]
        }
    }

    @Test func writesTheResultFormat() throws {
        let url = folder.appendingPathComponent("results/r.jsonl")
        let writer = try EvalResultWriter(url: url, header: header(), resume: false)
        try writer.write(result("u1"))
        try writer.finish(EvalResults.Summary(utterances: 1, errors: 0, audioS: 1, wallS: 0.2, footprintPeakBytes: nil,
                                              finishedAt: "now"))
        let records = try lines(url)
        #expect(records.map { $0["type"] as? String } == ["run", "result", "summary"])
        let run = records[0], line = records[1]
        #expect(run["format_version"] as? Int == 1)
        let system = run["system"] as! [String: Any]
        #expect(system["torch_threads"] is NSNull)  // absent values are written as null, as Python writes them
        #expect((run["host"] as! [String: Any])["load_avg_1m"] as? Double == 1.0)
        #expect(Set(line.keys).isSuperset(of: ["id", "text", "chunks", "error", "language_detected", "timing", "memory"]))
        let chunk = (line["chunks"] as! [[String: Any]])[0]
        #expect(chunk["token_ids"] as? [Int] == [5, 6])
        #expect(chunk["ended_with_eos"] as? Bool == true)
        #expect(line["text"] as? String == "Grüße, 你好")
        #expect(try String(contentsOf: url, encoding: .utf8).contains("你好"))  // UTF-8, not escaped
        #expect(throws: EvalResultWriter.WriteError.exists(url.path)) {
            try EvalResultWriter(url: url, header: header(), resume: false)
        }
    }

    @Test func resumesAndDropsAPartialLine() throws {
        let url = folder.appendingPathComponent("r.jsonl")
        let writer = try EvalResultWriter(url: url, header: header(), resume: false)
        try writer.write(result("u1"))
        try writer.finish(EvalResults.Summary(utterances: 1, errors: 0, audioS: 1, wallS: 1, footprintPeakBytes: nil,
                                              finishedAt: "now"))
        let handle = try FileHandle(forWritingTo: url)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data(#"{"type":"result","id":"u2","te"#.utf8))  // an interrupted write
        try handle.close()

        // Host conditions may change between sessions; system, decoding and the manifest may not.
        let resumed = try EvalResultWriter(url: url, header: header(load: 3.5), resume: true)
        #expect(resumed.done == ["u1"])
        try resumed.write(result("u2"))
        try resumed.finish(EvalResults.Summary(utterances: 1, errors: 0, audioS: 1, wallS: 1, footprintPeakBytes: nil,
                                               finishedAt: "later"))
        let records = try lines(url)
        #expect(records.compactMap { $0["type"] as? String == "result" ? $0["id"] as? String : nil } == ["u1", "u2"])
        #expect(records.filter { $0["type"] as? String == "run" }.count == 2)
    }

    @Test func refusesToResumeAnotherRun() throws {
        let url = folder.appendingPathComponent("r.jsonl")
        _ = try EvalResultWriter(url: url, header: header(), resume: false)
        #expect(throws: EvalResultWriter.WriteError.headerMismatch(path: url.path, fields: ["system"])) {
            try EvalResultWriter(url: url, header: header(variant: "nano-fp32"), resume: true)
        }
        #expect(throws: EvalResultWriter.WriteError.headerMismatch(path: url.path, fields: ["decoding"])) {
            try EvalResultWriter(url: url, header: header(mode: "clean"), resume: true)
        }
    }

    @Test func digestOfAModelFolder() throws {
        let model = folder.appendingPathComponent("variant")
        try FileManager.default.createDirectory(at: model.appendingPathComponent("A.mlpackage"), withIntermediateDirectories: true)
        try Data("{}".utf8).write(to: model.appendingPathComponent("config.json"))
        try Data("spec".utf8).write(to: model.appendingPathComponent("A.mlpackage/Manifest.json"))
        let first = try ModelDirectoryDigest.compute(model)
        #expect(try ModelDirectoryDigest.compute(model) == first)
        try Data("{\"a\": 1}".utf8).write(to: model.appendingPathComponent("config.json"))
        #expect(try ModelDirectoryDigest.compute(model) != first)
    }
}
