import CryptoKit
import Foundation
import ParityKit
import Synchronization
import Testing
@testable import TranscribeKit

/// The release folder (`CTK_RELEASE_DIR`, for example work.nosync/release/huggingface) served over HTTP on the
/// loopback interface, for the end-to-end download test; with the parity dumps (`CTK_PARITY_DIR`) for the clip and
/// its reference text. Without both the test is skipped with this message.
enum ReleaseEnvironment {
    static let releaseDirectory = ProcessInfo.processInfo.environment["CTK_RELEASE_DIR"].map { URL(fileURLWithPath: $0) }
    static let isAvailable = releaseDirectory != nil && ModelEnvironment.parityDirectory != nil
    static let skipMessage: Comment = "set CTK_RELEASE_DIR to the release folder (work.nosync/release/huggingface) and CTK_PARITY_DIR to the Nano parity dumps (work.nosync/parity/nano) to run the end-to-end download test"
}

@Suite("Model download, end to end", .serialized, .enabled(if: ReleaseEnvironment.isAvailable, ReleaseEnvironment.skipMessage))
struct ModelDownloadEndToEndTests {
    /// Serves the release folder as Hugging Face would (large files redirected to another host, where the transfer
    /// of the encoder's weights breaks off once), downloads nano-fp16 through the store with URLSession's real HTTP
    /// loader, loads it, transcribes the English clip, and compares the text with the PyTorch reference.
    @Test func downloadsLoadsAndTranscribesNanoFP16() async throws {
        let release = try #require(ReleaseEnvironment.releaseDirectory)
        let weightsPath = "nano-fp16/AudioEncoder.mlmodelc/weights/weight.bin"
        let cut = 100 << 20
        let server = try await LocalHub(root: release, options: .init(cut: (weightsPath, cut)))
        defer { server.stop() }
        let directory = FakeHub.temporaryDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let store = HuggingFaceModelStore(repository: LocalHub.repository, directory: directory,
                                          endpoint: server.endpoint, token: "e2e-test-token")

        let events = TimedLoadingLog()
        let start = ContinuousClock.now
        let transcriber = try await Transcriber(model: "nano-fp16", store: store, progress: { events.append($0) })
        let elapsed = start.duration(to: .now)
        let manifest = try ModelManifest(data: Data(contentsOf: release.appendingPathComponent("nano-fp16/manifest.json")))
        let all = events.events
        #expect(all.compactMap(\.0.download).last?.completedBytes == manifest.totalSize)
        #expect(all.map(\.0.step).filter { $0 != .downloading } == [.loading, .loading, .loading, .warmingUp])
        #expect(transcriber.model.variant == "nano-fp16")

        let testCase = try ModelEnvironment.parityCase()
        let text = try await transcriber.transcribe(
            samples: try testCase.array("audio.npy").floats(), options: TranscriptionOptions(language: .english)).text
        #expect(text == testCase.meta.text)

        // The real loader: the token went to the endpoint's host only.
        let log = server.requests
        #expect(log.filter { $0.host == "127.0.0.1" }.allSatisfy { $0.authorization == "Bearer e2e-test-token" })
        #expect(log.filter { $0.host == "localhost" }.allSatisfy { $0.authorization == nil })
        #expect(log.allSatisfy { $0.acceptEncoding == "identity" })

        // The resume of the cut transfer. Its offset is what reached the disk: at least the last progress reported
        // for the file before the second request, at most what the server sent before cutting off (URLSession may
        // drop the last bytes it buffered before reporting the dropped connection), and more than nothing. The 206
        // starts exactly there, If-Range was sent, and the installed file's SHA-256 is the manifest's.
        let weights = log.filter { $0.path.hasSuffix(weightsPath) && $0.host == "localhost" }
        #expect(weights.map(\.status) == [200, 206], "\(weights)")
        let resumedFrom = weights.last?.range.flatMap { Int64($0.dropFirst(6).dropLast()) } ?? 0
        let sent = Int64(try #require(server.sentBeforeCut))
        let file = "AudioEncoder.mlmodelc/weights/weight.bin"
        let fileEvents = all.filter { $0.0.download?.currentFile == file }
        let base = try #require(fileEvents.first?.0.download?.completedBytes, "the file's first event is its start")
        let retryTime = try #require(weights.last?.time)
        let lastBefore = (fileEvents.last { $0.1 < retryTime }?.0.download?.completedBytes ?? base) - base
        #expect(resumedFrom > 0 && lastBefore <= resumedFrom && resumedFrom <= sent,
                "last progress \(lastBefore), resumed from \(resumedFrom), sent \(sent)")
        #expect(weights.last?.contentRange?.hasPrefix("bytes \(resumedFrom)-") == true, "\(weights)")
        #expect(weights.last?.ifRange == "\"\(manifest.files.first { $0.path == file }!.sha256)\"")
        let version = try #require(try store.downloadedModels().first { $0.isCurrent })
        #expect(transcriber.model.directory == version.directory)
        let installed = try await hashFileOnDisk(version.directory.appendingPathComponent(file))
        #expect(installed.sha256 == manifest.files.first { $0.path == file }?.sha256)
        print("end to end: downloaded \(manifest.totalSize) bytes and loaded in \(elapsed); \(log.count) requests; "
              + "the cut transfer: \(sent) bytes sent, last progress \(lastBefore), resumed from \(resumedFrom)")

        // Later calls use the folder on disk: the one-call function makes no request.
        let before = server.requests.count
        let url = try ModelTests.writeWAV(try testCase.array("audio.npy").floats())
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let again = try await transcribe(url, model: "nano-fp16", store: store, options: TranscriptionOptions(language: .english))
        #expect(again == testCase.meta.text)
        #expect(server.requests.count == before)
    }
}

/// Loading progress events with the time each arrived.
final class TimedLoadingLog: Sendable {
    private let stored = Mutex<[(ModelLoadingProgress, ContinuousClock.Instant)]>([])
    func append(_ event: ModelLoadingProgress) { stored.withLock { $0.append((event, .now)) } }
    var events: [(ModelLoadingProgress, ContinuousClock.Instant)] { stored.withLock { $0 } }
}

/// One GET of one small public file from huggingface.co, through the store's HTTP client and URL scheme: the
/// real redirects and headers. Opt-in with `CTK_LIVE_HF_CHECK=1`; it needs the network and sends no token.
@Suite("Model download, live check", .enabled(if: ProcessInfo.processInfo.environment["CTK_LIVE_HF_CHECK"] == "1",
                                               "set CTK_LIVE_HF_CHECK=1 to GET one small public file from huggingface.co"))
struct ModelDownloadLiveCheck {
    @Test func getsOnePublicFileThroughTheResolveScheme() async throws {
        // config.json of the Nano model at the revision the variants were converted from (1.6 kB).
        let revision = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
        let endpoint = URL(string: "https://huggingface.co")!
        var url = endpoint
        for component in ["CohereLabs", "cohere-transcribe-2.0-nano", "resolve", revision, "config.json"] {
            url.append(component: component)
        }
        let (response, data) = try await HTTPClient.shared.data(
            for: URLRequest(url: url), origin: try #require(HTTPClient.Origin(endpoint)), authorization: nil,
            maximumSize: 100_000)
        let folder = FakeHub.temporaryDirectory()
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try data.write(to: folder.appendingPathComponent("config.json"))
        print("live check: status \(response.statusCode), \(data.count) bytes, final URL \(response.url?.absoluteString ?? "-"), "
              + "X-Repo-Commit \(response.value(forHTTPHeaderField: "X-Repo-Commit") ?? "-"), "
              + "ETag \(response.value(forHTTPHeaderField: "ETag") ?? "-"), SHA-256 \(SHA256.hash(data: data).hexadecimal)")
        #expect(response.statusCode == 200)
        #expect(response.value(forHTTPHeaderField: "X-Repo-Commit") == revision)
        #expect(try JSONSerialization.jsonObject(with: data) is [String: Any])
    }
}
