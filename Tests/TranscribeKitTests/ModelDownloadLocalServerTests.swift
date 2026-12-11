import CryptoKit
import Darwin
import Foundation
import Testing
@testable import TranscribeKit

/// `HuggingFaceModelStore` against `LocalHub` on 127.0.0.1, with URLSession's real HTTP loader and, for the lock,
/// two real processes of `transcribekit-cli`. No network beyond the loopback interface.
@Suite("Model download, local server", .serialized)
struct ModelDownloadLocalServerTests {
    /// `transcribekit-cli`, built next to the test bundle by `swift build` / `swift test`.
    static let cli: URL? = {
        let url = Bundle(for: LocalHub.self).bundleURL.deletingLastPathComponent().appendingPathComponent("transcribekit-cli")
        return FileManager.default.isExecutableFile(atPath: url.path) ? url : nil
    }()

    /// A variant written as a release folder in a temporary folder: `<root>/nano-fp16/...`.
    static func release(_ variant: FakeVariant) throws -> URL {
        let root = FakeHub.temporaryDirectory()
        try variant.write(to: root)
        return root
    }

    /// Text that gzip halves, as JSON does.
    static let compressible = Data((0 ..< 30_000).map { String(format: "%064x", $0 &* 2_654_435_761) }.joined().utf8)

    /// The control for the next test: the server really sends gzip to a client that accepts it (a default
    /// URLSession), and URLSession decodes it.
    @Test func theServerCompressesForAClientThatAcceptsGzip() async throws {
        try await withTimeLimit {
            let variant = FakeVariant(files: [("config.json", Self.compressible)])
            let root = try Self.release(variant)
            defer { try? FileManager.default.removeItem(at: root) }
            let server = try await LocalHub(root: root, options: .init(compressedWhenAccepted: ["nano-fp16/config.json"]))
            defer { server.stop() }
            let url = server.endpoint.appending(path: "\(LocalHub.repository)/resolve/main/nano-fp16/config.json")
            let (data, response) = try await URLSession(configuration: .ephemeral).data(from: url)
            #expect((response as? HTTPURLResponse)?.value(forHTTPHeaderField: "Content-Encoding") == "gzip")
            #expect(data == Self.compressible)
        }
    }

    /// (review R8, M1) A server that compresses when the client accepts it, and whose transfer of that file is cut
    /// off: the store asks for `identity`, gets the file's own bytes, and resumes them with a range of the file.
    @Test func aCompressingServerDoesNotWedgeAResume() async throws {
        try await withTimeLimit {
            let variant = FakeVariant(files: [("config.json", Self.compressible), ("tokenizer.json", Data("{}".utf8))])
            let root = try Self.release(variant)
            defer { try? FileManager.default.removeItem(at: root) }
            let half = Self.compressible.count / 2
            let server = try await LocalHub(root: root, options: .init(cut: ("nano-fp16/config.json", half),
                                                                       compressedWhenAccepted: ["nano-fp16/config.json"]))
            defer { server.stop() }
            let directory = FakeHub.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let store = HuggingFaceModelStore(repository: LocalHub.repository, directory: directory, endpoint: server.endpoint)

            let folder = try await store.directory(for: "nano-fp16")
            #expect(try Data(contentsOf: folder.appendingPathComponent("config.json")) == Self.compressible)
            #expect(server.requests.allSatisfy { $0.acceptEncoding == "identity" }, "\(server.requests.map(\.acceptEncoding))")
            let config = server.requests.filter { $0.path.hasSuffix("config.json") && $0.host == "localhost" }
            #expect(config.map(\.status) == [200, 206], "\(config)")
            let resumedFrom = config.last?.range.flatMap { Int($0.dropFirst(6).dropLast()) } ?? 0
            #expect(resumedFrom > 0 && resumedFrom <= half)
        }
    }

    /// (review C1) Two `transcribekit-cli download` processes on the same models folder, the second started while
    /// the first is in the middle of the large file, against a server that ignores Range (the case where two writers
    /// would truncate each other's partial file). The second waits for the first's lock, then finds the copy
    /// complete: one transfer of each file, both processes print the same folder, and the files equal the source.
    @Test(.enabled(if: cli != nil, "transcribekit-cli is not built next to the test bundle"))
    func twoProcessesTakeTurns() async throws {
        try await withTimeLimit(spawns: true) {
            let big = Data((0 ..< 8_000_000).map { UInt8(truncatingIfNeeded: $0 &* 2_654_435_761 >> 7) })
            let variant = FakeVariant(files: [(FakeHub.bigFile, big), ("config.json", Data("{}".utf8)),
                                              ("tokenizer.json", Data("{\"t\": 1}".utf8))])
            let root = try Self.release(variant)
            defer { try? FileManager.default.removeItem(at: root) }
            let bigPath = "nano-fp16/\(FakeHub.bigFile)"
            let server = try await LocalHub(root: root, options: .init(pause: (bigPath, 1 << 20, 1.5), ignoresRange: true))
            defer { server.stop() }
            let models = FakeHub.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: models) }

            let first = try CLIProcess(Self.cli!, endpoint: server.endpoint, models: models)
            let deadline = ContinuousClock.now + .seconds(20)
            while !server.requests.contains(where: { $0.path.hasSuffix(bigPath) && $0.host == "localhost" }), ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            let secondStarted = ContinuousClock.now
            let second = try CLIProcess(Self.cli!, endpoint: server.endpoint, models: models)
            let (a, b) = (try await first.result(), try await second.result())

            #expect(a.status == 0 && b.status == 0, "stderr: \(a.stderr) | \(b.stderr)")
            #expect(a.stdout == b.stdout && !a.stdout.isEmpty)
            let bigEnd = try #require(server.transferEnds.first { $0.0 == bigPath }?.1)
            #expect(secondStarted < bigEnd, "the second process started while the first was downloading")
            #expect(server.requests.filter { $0.path.hasSuffix("manifest.json") }.count == 1, "the second made no request")
            #expect(server.requests.filter { $0.path.hasSuffix(bigPath) && $0.host == "localhost" }.count == 1)
            let folder = URL(fileURLWithPath: a.stdout.trimmingCharacters(in: .whitespacesAndNewlines))
            for (path, data) in variant.files {
                #expect(SHA256.hash(data: try Data(contentsOf: folder.appendingPathComponent(path))) == SHA256.hash(data: data))
            }
            print("two processes: second started \(secondStarted.duration(to: bigEnd)) before the first finished the large file")
        }
    }
}

extension ModelDownloadLocalServerTests {
    /// (ReviewTests2) A real `transcribekit-cli download` killed (SIGKILL) while it holds the lock in the middle of
    /// the large file: the system releases the lock, and a store in this process then downloads the variant at once,
    /// resuming from the bytes kept.
    @Test(.enabled(if: cli != nil, "transcribekit-cli is not built next to the test bundle"))
    func aProcessKilledWhileHoldingTheLock() async throws {
        try await withTimeLimit(spawns: true) {
            let big = Data((0 ..< 8_000_000).map { UInt8(truncatingIfNeeded: $0 &* 2_654_435_761 >> 7) })
            let variant = FakeVariant(files: [(FakeHub.bigFile, big), ("config.json", Data("{}".utf8))])
            let root = try Self.release(variant)
            defer { try? FileManager.default.removeItem(at: root) }
            let bigPath = "nano-fp16/\(FakeHub.bigFile)"
            let server = try await LocalHub(root: root, options: .init(pause: (bigPath, 3 << 20, 30)))
            defer { server.stop() }
            let models = FakeHub.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: models) }
            let process = try CLIProcess(Self.cli!, endpoint: server.endpoint, models: models)
            let store = HuggingFaceModelStore(repository: LocalHub.repository, directory: models, endpoint: server.endpoint)
            let layout = HuggingFaceModelStore.Layout(store: store, name: "nano-fp16")
            let partial = layout.parts.appendingPathComponent(variant.sha(FakeHub.bigFile) + ".part")
            // The server pauses after 3 MiB; what reaches the disk before the pause can be a little less.
            let deadline = ContinuousClock.now + .seconds(20)
            while (regularFileSize(partial) ?? 0) < 2 << 20, ContinuousClock.now < deadline {
                try await Task.sleep(for: .milliseconds(5))
            }
            print("killed process: partial \(regularFileSize(partial) ?? 0) bytes at the kill")
            #expect(try VariantLock.acquireNow(layout.lock) == nil, "the process holds the lock")
            try await process.kill()
            let start = ContinuousClock.now
            let directory = try await store.directory(for: "nano-fp16")
            #expect(start.duration(to: .now) < .seconds(5))
            #expect(try Data(contentsOf: directory.appendingPathComponent(FakeHub.bigFile)) == big)
            let ranges = server.requests.filter { $0.path.hasSuffix(bigPath) && $0.host == "localhost" }.map { $0.range ?? "whole" }
            #expect(ranges.count == 2 && ranges.last != "whole", "resumed from the kept bytes: \(ranges)")
        }
    }
}

extension ModelDownloadLocalServerTests {
    /// (review-2 N1) A real `transcribekit-cli download` of a variant with a 1 GiB file, in a process of its own (so
    /// that no other test's memory counts), measured with `/usr/bin/time -l`: the peak memory footprint stays well
    /// under 100 MB. Before the fix, hashing the file from disk alone grew the footprint by the file's size.
    @Test(.enabled(if: cli != nil, "transcribekit-cli is not built next to the test bundle"))
    func downloadingAGigabyteFileKeepsMemoryConstant() async throws {
        try await withTimeLimit(60, spawns: true) {
            // A release folder whose large file is sparse (it takes no disk space to serve).
            let root = FakeHub.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: root) }
            let folder = root.appendingPathComponent("nano-fp16")
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let big = folder.appendingPathComponent("weights.bin")
            #expect(FileManager.default.createFile(atPath: big.path, contents: nil))
            let handle = try FileHandle(forWritingTo: big)
            try handle.truncate(atOffset: 1 << 30)
            try handle.close()
            try Data("{}".utf8).write(to: folder.appendingPathComponent("config.json"))
            let (size, sha) = try await hashFileOnDisk(big)
            let files: [[String: Any]] = [["path": "weights.bin", "size": size, "sha256": sha],
                                          ["path": "config.json", "size": 2, "sha256": SHA256.hash(data: Data("{}".utf8)).hexadecimal]]
            let manifest: [String: Any] = ["format_version": 1, "variant": "nano-fp16", "total_size": size + 2, "files": files]
            try JSONSerialization.data(withJSONObject: manifest).write(to: folder.appendingPathComponent("manifest.json"))
            let server = try await LocalHub(root: root)
            defer { server.stop() }
            let models = FakeHub.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: models) }

            let process = Process()
            let output = Pipe()
            process.executableURL = URL(fileURLWithPath: "/usr/bin/time")
            process.arguments = ["-l", Self.cli!.path, "download", "--model", "nano-fp16", "--repo", LocalHub.repository,
                                 "--models-dir", models.path]
            process.environment = ["HF_ENDPOINT": server.endpoint.absoluteString, "PATH": "/usr/bin:/bin"]
            process.standardOutput = FileHandle.nullDevice
            process.standardError = output
            try process.run()
            let report = String(decoding: output.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
            while process.isRunning { try await Task.sleep(for: .milliseconds(5)) }
            #expect(process.terminationStatus == 0, "\(report.suffix(500))")
            let peak = report.split(separator: "\n").first { $0.contains("peak memory footprint") }
                .flatMap { Int64($0.split(separator: " ").first ?? "") }
            print("1 GiB download: peak memory footprint \(peak.map { "\($0 >> 20) MB" } ?? "not reported")")
            #expect((peak ?? .max) < 100 << 20)
        }
    }
}

/// `transcribekit-cli download` running in its own process.
final class CLIProcess: @unchecked Sendable {
    struct Result: Sendable {
        let status: Int32
        let stdout: String
        let stderr: String
    }

    private let process: Process
    private let stdout = Pipe()
    private let stderr = Pipe()

    init(_ executable: URL, endpoint: URL, models: URL) throws {
        process = Process()
        process.executableURL = executable
        process.arguments = ["download", "--model", "nano-fp16", "--repo", LocalHub.repository,
                             "--models-dir", models.path]
        process.environment = ["HF_ENDPOINT": endpoint.absoluteString, "PATH": "/usr/bin:/bin"]
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
    }

    /// Ends the process at once (SIGKILL), as a crash would, and waits until it is gone.
    func kill() async throws {
        Darwin.kill(process.processIdentifier, SIGKILL)
        try await exited()
    }

    /// Waits for the process to end, polling: `Process.waitUntilExit()` waits on a run loop, which stalled at
    /// times when called from a concurrency thread.
    private func exited() async throws {
        while process.isRunning { try await Task.sleep(for: .milliseconds(5)) }
    }

    func result() async throws -> Result {
        let out = stdout.fileHandleForReading.readDataToEndOfFile()
        let err = stderr.fileHandleForReading.readDataToEndOfFile()
        try await exited()
        return Result(status: process.terminationStatus, stdout: String(decoding: out, as: UTF8.self),
                      stderr: String(decoding: err, as: UTF8.self))
    }
}
