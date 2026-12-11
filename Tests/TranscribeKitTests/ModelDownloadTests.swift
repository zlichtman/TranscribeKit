import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import TranscribeKit

/// `HuggingFaceModelStore` against a fake Hugging Face server (`FakeHub`, a `URLProtocol`): no network.
///
/// Tests marked "(review Rn)" bring in the reviewer's failing tests of commit 1a65694; "(review Mn)" protect a check
/// that the review's mutation run found unprotected (work.nosync/experiments/model-download-review/review.md).
@Suite("Model download")
struct ModelDownloadTests {
    static let name = "nano-fp16"

    static func layout(_ store: HuggingFaceModelStore, _ name: String = name) -> HuggingFaceModelStore.Layout {
        .init(store: store, name: name)
    }

    static func partial(_ store: HuggingFaceModelStore, _ hub: FakeHub, _ path: String = FakeHub.bigFile) -> URL {
        layout(store).parts.appendingPathComponent(hub.variant.sha(path) + ".part")
    }

    static func waitUntil(_ condition: () -> Bool) async throws {
        let deadline = ContinuousClock.now + .seconds(10)
        while !condition() {
            guard ContinuousClock.now < deadline else { Issue.record("timed out"); return }
            try await Task.sleep(for: .milliseconds(2))
        }
    }

    // MARK: Downloading

    @Test func downloadsAndVerifiesAMultiFileVariant() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let events = Mutex<[ModelDownloadProgress]>([])
            let directory = try await store.directory(for: Self.name) { event in events.withLock { $0.append(event) } }

            // One copy per repository and variant.
            // One folder per version: <repository>/<variant>/<the manifest's SHA-256, 64 hex digits>.
            let version = SHA256.hash(data: hub.variant.manifest()).hexadecimal
            #expect(directory == store.directory.appendingPathComponent("owner--transcribe-coreml/nano-fp16/\(version)", isDirectory: true))
            // The branch's ref names it, and repeats the revision.
            #expect(store.readRef(Self.name) == HuggingFaceModelStore.Ref(revision: "main", version: version))
            for (path, data) in hub.variant.files {
                #expect(try Data(contentsOf: directory.appendingPathComponent(path)) == data, "\(path)")
            }
            #expect(FileManager.default.fileExists(atPath: directory.appendingPathComponent("manifest.json").path))
            let receipt = try DownloadReceipt(contentsOf: directory.appendingPathComponent(DownloadReceipt.fileName))
            #expect(receipt.format == 1 && receipt.repository == FakeHub.repository && receipt.variant == Self.name)
            #expect(receipt.revision == "main" && receipt.commits == [FakeHub.commit])
            #expect(receipt.manifestSHA256 == SHA256.hash(data: hub.variant.manifest()).hexadecimal)
            // Nothing is left in staging or partial files, and the request list is the manifest then each file once.
            #expect(!FileManager.default.fileExists(atPath: Self.layout(store).staging.path))
            #expect(!FileManager.default.fileExists(atPath: Self.layout(store).parts.path))
            #expect(try store.unfinishedDownloads().isEmpty)
            #expect(hub.requestedPaths.sorted() == (["manifest.json"] + hub.variant.files.map(\.0)).sorted())
            // Every request asks for the bytes as they are (no compression: sizes, ranges and hashes are of the file).
            #expect(hub.requests.allSatisfy { $0.value(forHTTPHeaderField: "Accept-Encoding") == "identity" })
            // The manifest at the branch, every file at the commit the manifest response named.
            #expect(hub.requests(for: "manifest.json").allSatisfy { $0.url!.path().contains("/resolve/main/") })
            #expect(hub.requests.filter { hub.path(of: $0) != "manifest.json" }
                        .allSatisfy { $0.url!.path().contains("/resolve/\(FakeHub.commit)/") })
            // The variant folder is excluded from backups.
            #expect(try directory.resourceValues(forKeys: [.isExcludedFromBackupKey]).isExcludedFromBackup == true)

            let all = events.withLock { $0 }
            #expect(all.first?.completedBytes == 0)
            #expect(all.last == ModelDownloadProgress(name: Self.name, completedBytes: hub.variant.totalSize,
                                                      verifiedBytes: hub.variant.totalSize, totalBytes: hub.variant.totalSize,
                                                      currentFile: nil))
            #expect(zip(all, all.dropFirst()).allSatisfy { $0.verifiedBytes <= $1.verifiedBytes })
            #expect(all.contains { $0.verifiedBytes > 0 && $0.verifiedBytes < hub.variant.totalSize })
            #expect(zip(all, all.dropFirst()).allSatisfy { $0.completedBytes <= $1.completedBytes })
            #expect(Set(all.compactMap(\.currentFile)) == Set(hub.variant.files.map(\.0)))

            let models = try store.downloadedModels()
            #expect(models.map(\.name) == [Self.name])
            #expect(models.first?.size == hub.variant.totalSize && models.first?.directory == directory)
            #expect(models.first?.manifestSHA256 == receipt.manifestSHA256)
        }
    }

    @Test func anotherCallFindsTheVariantOnDiskWithoutAnyRequest() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let installed = try await store.directory(for: Self.name)
            let before = hub.requests.count

            // A fresh store over the same folder whose server fails every request: main's version is used, with no
            // request (only update(_:) looks for another).
            let offline = FakeHub()
            offline.handler = { _ in .failure(URLError(.notConnectedToInternet)) }
            let local = offline.store(directory: store.directory)
            let called = Mutex(false)
            let start = ContinuousClock.now
            let directory = try await local.directory(for: Self.name) { _ in called.withLock { $0 = true } }
            print("local-first check: \(start.duration(to: .now))")
            #expect(directory == installed)
            #expect(!called.withLock { $0 })
            #expect(offline.requests.isEmpty && hub.requests.count == before)

            // (review-3 F1) A store on another branch has no version of its own yet: it asks the server (here, offline)
            // instead of being handed main's.
            await #expect(throws: ModelDownloadError.offline) {
                try await offline.store(directory: store.directory, revision: "v2").directory(for: Self.name)
            }
        }
    }

    @Test func resumesAnInterruptedFileWithRangeAndIfRange() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let half = hub.variant.data(big).count / 2
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1
                    ? .interrupted(after: half, URLError(.networkConnectionLost)) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)

            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
            let requests = hub.requests(for: big)
            #expect(requests.count == 2)
            #expect(requests[1].value(forHTTPHeaderField: "Range") == "bytes=\(half)-")
            #expect(requests[1].value(forHTTPHeaderField: "If-Range") == hub.etag(big))
            #expect(hub.responses(for: big) == [200, 206])
        }
    }

    @Test func resumesFromAPartialFileLeftByAnEarlierRun() async throws {
        try await withTimeLimit {
            // A first run that fails for good (no retries) leaves the partial file; a second run continues it.
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1
                    ? .interrupted(after: 100_000, URLError(.networkConnectionLost)) : nil
            }
            let store = hub.store(retryDelays: [])
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.offline) { try await store.directory(for: Self.name) }
            #expect(try store.downloadedModels().isEmpty)
            // The unfinished download is visible, with the bytes it holds.
            let unfinished = try store.unfinishedDownloads()
            #expect(unfinished.map(\.name) == [Self.name])
            #expect((unfinished.first?.size ?? 0) >= 100_000)

            _ = try await store.directory(for: Self.name)
            #expect(hub.requests(for: big).last?.value(forHTTPHeaderField: "Range") == "bytes=100000-")
            #expect(hub.responses(for: big) == [200, 206])
            #expect(try store.unfinishedDownloads().isEmpty)
        }
    }

    @Test func worksWithAServerThatIgnoresRange() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.ignoresRange = true
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1
                    ? .interrupted(after: 123_456, URLError(.networkConnectionLost)) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let events = Mutex<[ModelDownloadProgress]>([])
            let directory = try await store.directory(for: Self.name) { event in events.withLock { $0.append(event) } }
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
            #expect(hub.requests(for: big)[1].value(forHTTPHeaderField: "Range") == "bytes=123456-")
            #expect(hub.responses(for: big) == [200, 200])
            #expect(events.withLock { $0 }.last?.completedBytes == hub.variant.totalSize)
        }
    }

    @Test func retriesTransientServerErrors() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { request in
                hub.path(of: request) == "config.json" && hub.requests(for: "config.json").count <= 2
                    ? .status(503, headers: [:]) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)
            #expect(hub.responses(for: "config.json") == [503, 503, 200])

            // A server that keeps failing gives up after the retries, with an error that says so.
            let failing = FakeHub()
            failing.handler = { _ in .status(500, headers: [:]) }
            let other = failing.store(retryDelays: [.zero, .zero])
            defer { failing.cleanUp(other) }
            await #expect(throws: ModelDownloadError.serverError(statusCode: 500)) { try await other.directory(for: Self.name) }
            #expect(failing.requests.count == 3)
        }
    }

    @Test func retriesADroppedConnectionThenReportsOffline() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { _ in .failure(URLError(.networkConnectionLost)) }
            let store = hub.store(retryDelays: [.zero, .zero])
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.offline) { try await store.directory(for: Self.name) }
            #expect(hub.requests.count == 3)
        }
    }

    /// (review M21) A flaky connection that drops four times, each time after delivering some bytes, with two
    /// retries allowed: the count starts again after each attempt that made progress, so the download succeeds.
    @Test func theRetryCountStartsAgainAfterProgress() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count <= 4
                    ? .interrupted(after: 20_000, URLError(.networkConnectionLost)) : nil
            }
            let store = hub.store(retryDelays: [.zero, .zero])
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
            // Five requests: the first whole, each resume at or after the last by at most the 20,000 bytes sent
            // (usually exactly 20,000 further; URLSession may drop the bytes it buffered before reporting the dropped
            // connection, as in the end-to-end test, and under load once dropped all of them, giving the same offset).
            let starts = hub.requests(for: big).map { request in
                request.value(forHTTPHeaderField: "Range").flatMap { Int($0.dropFirst(6).dropLast()) } ?? 0
            }
            #expect(starts.count == 5 && starts.first == 0, "\(starts)")
            #expect(zip(starts, starts.dropFirst()).allSatisfy { $1 >= $0 && $1 <= $0 + 20_000 }, "\(starts)")
        }
    }

    /// A server that keeps sending the same short body (no Content-Length, so each transfer ends cleanly) gives up
    /// after the retries: only an attempt that gets further than any before resets the count.
    @Test func aServerThatKeepsSendingAShortBodyGivesUp() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.ignoresRange = true
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big ? .body(hub.variant.data(big).prefix(1000), contentLength: false) : nil
            }
            let store = hub.store(retryDelays: [.zero, .zero])
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.transferFailed(.networkConnectionLost)) {
                try await store.directory(for: Self.name)
            }
            #expect(hub.requests(for: big).count == 3)
        }
    }

    /// (review M28) Cancelling while the store waits before a retry stops at once.
    @Test func cancellingDuringARetryWaitStopsPromptly() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { _ in .status(503, headers: [:]) }
            let store = hub.store(retryDelays: [.seconds(60)])
            defer { hub.cleanUp(store) }
            let task = Task { try await store.directory(for: Self.name) }
            try await Self.waitUntil { hub.requests.count == 1 }
            try await Task.sleep(for: .milliseconds(50))
            let start = ContinuousClock.now
            task.cancel()
            await #expect(throws: CancellationError.self) { try await task.value }
            #expect(start.duration(to: .now) < .seconds(1))
            // The caller's wait ends at once in any case; the download itself must stop too, which releases the variant
            // (remove refuses while a download runs).
            while (try? store.remove(Self.name)) == nil, start.duration(to: .now) < .seconds(5) {
                try await Task.sleep(for: .milliseconds(10))
            }
            #expect(start.duration(to: .now) < .seconds(1), "the download kept waiting before its retry")
        }
    }

    /// (review M8) A 206 whose Content-Range does not continue the partial file (another start, another total, or a
    /// range past the file) is not appended: the partial file is discarded and the file fetched from byte 0.
    @Test(arguments: ["bytes 0-299999/300000", "bytes 50000-299999/300001", "bytes 50000-300009/300010"])
    func a206ThatDoesNotFitTheFileRestartsIt(contentRange: String) async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                switch hub.requests(for: big).count {
                case 1: return .interrupted(after: 50_000, URLError(.networkConnectionLost))
                case 2: return .custom(status: 206, headers: ["Content-Range": contentRange], body: Data(count: 1000), ending: .finish)
                default: return nil
                }
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
            #expect(hub.requests(for: big).map { $0.value(forHTTPHeaderField: "Range") } == [nil, "bytes=50000-", nil])
        }
    }

    /// (review m11) A 206 that sends less than the rest of the file keeps the bytes it delivered: the next request
    /// continues after them.
    @Test func aShort206KeepsItsBytes() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let data = hub.variant.data(big)
            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                switch hub.requests(for: big).count {
                case 1: return .interrupted(after: 50_000, URLError(.networkConnectionLost))
                case 2: return .custom(status: 206, headers: ["Content-Range": "bytes 50000-59999/\(data.count)"],
                                       body: data.subdata(in: 50_000 ..< 60_000), ending: .finish)
                default: return nil
                }
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == data)
            #expect(hub.requests(for: big).map { $0.value(forHTTPHeaderField: "Range") } == [nil, "bytes=50000-", "bytes=60000-"])
        }
    }

    /// (review M11) A weak ETag cannot validate a range: the resume sends no If-Range.
    @Test func aWeakETagIsNotUsedForIfRange() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.weakETag = true
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1
                    ? .interrupted(after: 50_000, URLError(.networkConnectionLost)) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)
            let resumed = try #require(hub.requests(for: big).last)
            #expect(resumed.value(forHTTPHeaderField: "Range") == "bytes=50000-")
            #expect(resumed.value(forHTTPHeaderField: "If-Range") == nil)
        }
    }

    /// (review M22) An `X-Repo-Commit` that is not a commit hash is not used in file URLs.
    @Test func anInvalidRepoCommitIsIgnored() async throws {
        try await withTimeLimit {
            let hub = FakeHub(commit: "../x")
            let store = hub.store()
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)
            #expect(hub.requests.allSatisfy { $0.url!.path().contains("/resolve/main/") })
            #expect(try store.downloadedModels().first?.commits == [])
        }
    }

    /// (review M19) Staging left by a download of another manifest (a crash before install, then the branch moved)
    /// is cleared: a file of the same path but other content is not taken from it.
    @Test func stagingLeftByAnotherManifestIsCleared() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { request in
                hub.path(of: request) == "tokenizer.json" ? .failure(URLError(.notConnectedToInternet)) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.offline) { try await store.directory(for: Self.name) }
            let staged = Self.layout(store).staging.appendingPathComponent("config.json")
            #expect(try Data(contentsOf: staged) == hub.variant.data("config.json"), "the first run staged config.json")

            // The branch moves on: config.json changes and model.mil (staged by the first run) is no longer listed.
            var moved = hub.variant.replacing("config.json", with: Data("{\"v\": 22}".utf8))
            moved.files.removeAll { $0.0 == "A.mlmodelc/model.mil" }
            hub.variant = moved
            hub.handler = nil
            let directory = try await store.directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent("config.json")) == Data("{\"v\": 22}".utf8))
            #expect(!FileManager.default.fileExists(atPath: directory.appendingPathComponent("A.mlmodelc/model.mil").path),
                    "a file of the old manifest was carried into the copy")
        }
    }

    // MARK: Verification

    @Test func aChecksumMismatchLeavesNothingComplete() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                var damaged = hub.variant.data(big)
                damaged[1000] ^= 0xFF
                return .body(damaged)
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.checksumMismatch(path: big)) {
                try await store.directory(for: Self.name)
            }
            #expect(hub.requests(for: big).count == 1, "a mismatch of a file fetched from byte 0 is not retried")
            #expect(!FileManager.default.fileExists(atPath: Self.layout(store).variantFolder.path))
            #expect(try store.downloadedModels().isEmpty)
            #expect(regularFileSize(Self.partial(store, hub)) == nil, "the damaged bytes were deleted")
            // The next attempt fetches the file from its first byte.
            hub.handler = nil
            _ = try await store.directory(for: Self.name)
            #expect(hub.requests(for: big).last?.value(forHTTPHeaderField: "Range") == nil)
        }
    }

    /// (review R6, m3) A mismatch after a resume (here 100 kB of wrong bytes left as the partial file, with no
    /// validator) is recovered from by fetching the file once more from byte 0. A server that keeps sending wrong
    /// bytes is reported after that one restart.
    @Test func aMismatchAfterAResumeIsRetriedOnceFromTheFirstByte() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let partial = Self.partial(store, hub)
            try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(repeating: 0xAB, count: 100_000).write(to: partial)
            let directory = try await store.directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
            #expect(hub.requests(for: big).map { $0.value(forHTTPHeaderField: "Range") } == ["bytes=100000-", nil])

            let bad = FakeHub()
            bad.handler = { request in
                guard bad.path(of: request) == big else { return nil }
                var damaged = bad.variant.data(big)
                damaged[200_000] ^= 0xFF
                return .body(damaged)
            }
            let other = bad.store()
            defer { bad.cleanUp(other) }
            let otherPartial = Self.partial(other, bad)
            try FileManager.default.createDirectory(at: otherPartial.deletingLastPathComponent(), withIntermediateDirectories: true)
            try bad.variant.data(big).prefix(100_000).write(to: otherPartial)
            await #expect(throws: ModelDownloadError.checksumMismatch(path: big)) { try await other.directory(for: Self.name) }
            #expect(bad.requests(for: big).count == 2)
        }
    }

    /// One byte too many (no Content-Length, so the stream itself must be stopped) and one too few. (review M7) The
    /// too-long stream is cut off at the chunk that crosses the size: no more than one 64 kB chunk past it is ever
    /// received, and the partial file never exceeds the size.
    @Test func aSizeMismatchLeavesNothingComplete() async throws {
        try await withTimeLimit {
            let big = FakeHub.bigFile
            for extra in [1_000_000, -1] {
                let hub = FakeHub()
                let size = Int64(hub.variant.data(big).count)
                hub.handler = { request in
                    guard hub.path(of: request) == big else { return nil }
                    let data = hub.variant.data(big)
                    return extra > 0 ? .body(data + Data(count: extra), contentLength: false) : .body(data.dropLast())
                }
                let store = hub.store()
                defer { hub.cleanUp(store) }
                var thrown: ModelDownloadError?
                do { _ = try await store.directory(for: Self.name) } catch { thrown = error as? ModelDownloadError }
                guard case .sizeMismatch(let path, let expected, let received) = thrown else {
                    Issue.record("not a size mismatch: \(String(describing: thrown))")
                    continue
                }
                #expect(path == big && expected == size)
                if extra > 0 {
                    #expect(received > size, "received \(received)")
                } else {
                    #expect(received == size - 1)
                }
                #expect(!FileManager.default.fileExists(atPath: Self.layout(store).variantFolder.path))
                let models = try store.downloadedModels()
                #expect(models.isEmpty)
                #expect(((try? FileManager.default.contentsOfDirectory(atPath: Self.layout(store).parts.path)) ?? []).isEmpty)
            }
        }
    }

    /// (review M7) A stream longer than the file that never ends (no Content-Length, then a stall): only the size
    /// cap applied to each piece as it arrives can stop it, before the partial file grows past the size.
    @Test func aStreamPastTheSizeIsCutOffWhileItArrives() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let size = Int64(hub.variant.data(big).count)
            hub.handler = { request in
                hub.path(of: request) == big
                    ? .custom(status: 200, headers: [:], body: hub.variant.data(big) + Data(count: 10), ending: .stall) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let task = Task { try await store.directory(for: Self.name) }
            let timeout = Task {
                try await Task.sleep(for: .seconds(5))
                task.cancel()
            }
            await #expect(throws: ModelDownloadError.sizeMismatch(path: big, expected: size, received: size + 10)) {
                try await task.value
            }
            timeout.cancel()
            #expect(regularFileSize(Self.partial(store, hub)) == nil)
        }
    }

    /// (review M9) A 200 whose declared length is not the file's is refused at its head: here the body would stall
    /// after its first bytes, so only the head check can end the transfer.
    @Test func aDeclaredLengthThatDiffersIsRefusedBeforeTheBody() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let size = Int64(hub.variant.data(big).count)
            hub.handler = { request in
                hub.path(of: request) == big
                    ? .custom(status: 200, headers: ["Content-Length": String(size + 10)], body: Data(count: 1000), ending: .stall)
                    : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let task = Task { try await store.directory(for: Self.name) }
            let timeout = Task {
                try await Task.sleep(for: .seconds(5))
                task.cancel()
            }
            await #expect(throws: ModelDownloadError.sizeMismatch(path: big, expected: size, received: size + 10)) {
                try await task.value
            }
            timeout.cancel()
        }
    }

    @Test(arguments: ["../outside.bin", "/etc/outside.bin", "a/../../outside.bin", "a//b", "./a", "a\\b", "manifest.json",
                      ".transcribekit-download.json", "", "Manifest.json", "MANIFEST.JSON", ".TranscribeKit-Download.json"])
    func refusesAManifestPathOutsideTheVariant(path: String) async throws {
        try await withTimeLimit {
            // (review R2, m1) Reserved names are refused in any case: the default volumes do not tell them apart.
            let hub = FakeHub(variant: FakeVariant(files: [("config.json", Data("{}".utf8)), (path, Data("x".utf8))]))
            let store = hub.store()
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.invalidManifest(.badPath(path))) {
                try await store.directory(for: Self.name)
            }
            #expect(hub.requests.count == 1, "only the manifest was requested")
            #expect(!FileManager.default.fileExists(atPath: store.directory.deletingLastPathComponent()
                                                        .appendingPathComponent("outside.bin").path))
        }
    }

    @Test func validatesTheManifest() throws {
        func manifest(_ files: [(String, Int64, String)], total: Int64? = nil, version: Int = 1) -> Data {
            let entries = files.map { ["path": $0.0, "size": $0.1, "sha256": $0.2] as [String: Any] }
            let object: [String: Any] = ["format_version": version, "variant": "v", "files": entries,
                                         "total_size": total ?? files.reduce(0) { $0 + $1.1 }]
            return try! JSONSerialization.data(withJSONObject: object)
        }
        let hash = String(repeating: "a", count: 64)
        #expect(try ModelManifest(data: manifest([("a/b", 3, hash), ("c", 4, hash)])).totalSize == 7)
        // (review R3) NFC and NFD of "é" are one file on APFS.
        let nfc = "caf\u{E9}.bin", nfd = "cafe\u{301}.bin"
        let invalid: [(Data, ModelDownloadError.ManifestProblem)] = [
            (manifest([("a", 1, hash)], version: 2), .unsupportedFormat(2)),
            (manifest([("a", 1, hash)], total: 2), .wrongTotal(declared: 2, sum: 1)),
            (manifest([("a", 1, hash), ("A", 1, hash)]), .duplicatePath("A")),
            (manifest([(nfc, 1, hash), (nfd, 1, hash)]), .duplicatePath(nfd)),
            (manifest([("a", 1, hash), ("a/b", 1, hash)]), .fileAndFolder("a")),
            (manifest([("x/A", 1, hash), ("x/a/b", 1, hash)]), .fileAndFolder("x/A")),
            (manifest([("a", -1, hash)], total: -1), .negativeSize("a")),
            (manifest([("a", 1, String(repeating: "A", count: 64))]), .badHash("a")),
            (manifest([]), .noFiles),
            (Data("not json".utf8), .unreadable),
            (Data(count: ModelManifest.maximumSize + 1), .tooLarge),
        ]
        for (data, problem) in invalid {
            #expect(throws: ModelDownloadError.invalidManifest(problem)) { try ModelManifest(data: data) }
        }
    }

    /// (review M25) A manifest over 1 MB is refused while it streams, not read into memory whole.
    @Test func aManifestOverOneMegabyteIsRefused() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            // The body never ends: only the limit applied while it streams can stop it.
            hub.handler = { request in
                hub.path(of: request) == "manifest.json"
                    ? .custom(status: 200, headers: [:], body: Data(count: ModelManifest.maximumSize + 1), ending: .stall) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let task = Task { try await store.directory(for: Self.name) }
            let timeout = Task {
                try await Task.sleep(for: .seconds(5))
                task.cancel()
            }
            await #expect(throws: ModelDownloadError.invalidManifest(.tooLarge)) { try await task.value }
            timeout.cancel()
        }
    }

    @Test func aManifestForAnotherVariantIsRefused() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { request in
                hub.path(of: request) == "manifest.json" ? .body(hub.variant.manifest(variant: "2b-fp16")) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.invalidManifest(.otherVariant("2b-fp16"))) {
                try await store.directory(for: Self.name)
            }
        }
    }

    /// (review M13) The receipt binds the manifest: a copy whose manifest.json was edited afterwards is not
    /// complete, and the next call downloads again.
    @Test func anEditedManifestOnDiskIsNotTrusted() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            let manifestURL = directory.appendingPathComponent("manifest.json")
            try (Data(contentsOf: manifestURL) + Data(" ".utf8)).write(to: manifestURL)
            #expect(try store.downloadedModels().isEmpty)
            let before = hub.requests.count
            _ = try await store.directory(for: Self.name)
            #expect(hub.requests.count > before)
            #expect(try store.downloadedModels().map(\.name) == [Self.name])
        }
    }

    /// A receipt of another format version does not count (the library that wrote it may mean other things).
    @Test func aReceiptOfAnotherFormatIsNotTrusted() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            let receiptURL = directory.appendingPathComponent(DownloadReceipt.fileName)
            let text = try String(contentsOf: receiptURL, encoding: .utf8).replacingOccurrences(of: "\"format\" : 1", with: "\"format\" : 2")
            try text.write(to: receiptURL, atomically: true, encoding: .utf8)
            #expect(try store.downloadedModels().isEmpty)
        }
    }

    /// (review M16, M3) Copies are kept per repository: a store for another repository does not use, list or
    /// remove this one's copy; and a receipt naming another repository is not trusted.
    @Test func aCopyFromAnotherRepositoryIsNotUsed() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)

            let fork = hub.store(directory: store.directory, repository: "other/fork")
            #expect(try fork.downloadedModels().isEmpty)
            try fork.remove(Self.name)
            #expect(try store.downloadedModels().map(\.name) == [Self.name], "the other repository's remove left it alone")
            #expect(fork.repositoryDirectory.lastPathComponent == "other--fork")

            // The receipt itself is checked too, not only the folder it is in.
            let receiptURL = try #require(try store.downloadedModels().first).directory.appendingPathComponent(DownloadReceipt.fileName)
            let text = try String(contentsOf: receiptURL, encoding: .utf8)
                .replacingOccurrences(of: FakeHub.repository, with: "other/repository")
            try text.write(to: receiptURL, atomically: true, encoding: .utf8)
            #expect(try store.downloadedModels().isEmpty)
        }
    }

    /// The optional pin: a manifest with another SHA-256 is refused; the right one is accepted; a copy on disk with
    /// another manifest is replaced.
    @Test func aPinnedManifestIsEnforced() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let actual = SHA256.hash(data: hub.variant.manifest()).hexadecimal
            let wrong = String(repeating: "0", count: 64)
            let pinnedWrong = hub.store(manifestSHA256: [Self.name: wrong])
            defer { hub.cleanUp(pinnedWrong) }
            await #expect(throws: ModelDownloadError.invalidManifest(.notThePinnedManifest(expected: wrong, actual: actual))) {
                try await pinnedWrong.directory(for: Self.name)
            }
            #expect(hub.requests.count == 1, "nothing but the manifest was fetched")

            let unpinned = hub.store(directory: pinnedWrong.directory)
            _ = try await unpinned.directory(for: Self.name)
            let pinned = hub.store(directory: pinnedWrong.directory, manifestSHA256: [Self.name: actual.uppercased()])
            let before = hub.requests.count
            _ = try await pinned.directory(for: Self.name)
            #expect(hub.requests.count == before, "the pinned copy on disk is used")

            // The repository moves on; an app pinned to the new manifest replaces the old copy.
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 3}".utf8))
            let newer = SHA256.hash(data: hub.variant.manifest()).hexadecimal
            let directory = try await hub.store(directory: pinnedWrong.directory, manifestSHA256: [Self.name: newer]).directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent("config.json")) == Data("{\"v\": 3}".utf8))
        }
    }

    // MARK: Errors

    @Test func mapsHTTPStatusesToErrorsAPersonCanActOn() async throws {
        try await withTimeLimit {
            let repository = FakeHub.repository
            let cases: [(FakeHub.Response, ModelDownloadError)] = [
                (.status(404, headers: [:]), .modelNotFound(name: Self.name, repository: repository, revision: "main")),
                (.status(404, headers: ["X-Error-Code": "EntryNotFound"]),
                 .modelNotFound(name: Self.name, repository: repository, revision: "main")),
                (.status(404, headers: ["X-Error-Code": "RevisionNotFound"]),
                 .revisionNotFound(repository: repository, revision: "main")),
                (.status(401, headers: ["X-Error-Code": "RepoNotFound"]), .repositoryNotFound(repository: repository)),
                (.status(401, headers: [:]), .accessDenied(repository: repository)),
                (.status(401, headers: ["X-Error-Message": "Invalid credentials in Authorization header"]),
                 .accessDenied(repository: repository)),
                (.status(403, headers: [:]), .accessDenied(repository: repository)),
                (.status(403, headers: ["X-Error-Code": "GatedRepo"]), .accessDenied(repository: repository)),
                (.status(418, headers: [:]), .serverError(statusCode: 418)),
                (.failure(URLError(.notConnectedToInternet)), .offline),
                (.failure(URLError(.cannotConnectToHost)), .offline),
                (.failure(URLError(.cannotFindHost)), .offline),
                (.failure(URLError(.userAuthenticationRequired)), .transferFailed(.userAuthenticationRequired)),
            ]
            for (response, expected) in cases {
                let hub = FakeHub()
                hub.handler = { _ in response }
                let store = hub.store()
                defer { hub.cleanUp(store) }
                await #expect(throws: expected) { try await store.directory(for: Self.name) }
                #expect(hub.requests.count == 1, "\(expected) is not retried")
                #expect(!(expected.errorDescription ?? "").isEmpty)
            }

            // A file the manifest lists but the server does not have.
            let hub = FakeHub()
            hub.handler = { request in hub.path(of: request) == "config.json" ? .status(404, headers: [:]) : nil }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.fileNotFound(path: "config.json")) {
                try await store.directory(for: Self.name)
            }
        }
    }

    @Test func refusesInsecureEndpointsAndBadNames() async throws {
        try await withTimeLimit {
            let directory = FakeHub.temporaryDirectory()
            defer { try? FileManager.default.removeItem(at: directory) }
            let insecure = HuggingFaceModelStore(repository: FakeHub.repository, directory: directory,
                                                 endpoint: URL(string: "http://example.com")!)
            await #expect(throws: ModelDownloadError.insecureURL(URL(string: "http://example.com")!)) {
                try await insecure.directory(for: Self.name)
            }
            #expect(HTTPClient.Origin.isAllowed(URL(string: "http://127.0.0.1:8080/x")!))
            #expect(HTTPClient.Origin.isAllowed(URL(string: "http://localhost:8080/x")!))
            #expect(!HTTPClient.Origin.isAllowed(URL(string: "ftp://example.com/x")!))
            // (review m7) Names: letters, digits, ".", "_", "-", no leading dot.
            for name in ["", ".downloads", "..", "a/b", "a b", "caf\u{E9}", "x\0"] {
                await #expect(throws: ModelDownloadError.invalidModelName(name)) { try await insecure.directory(for: name) }
            }
            for name in ["nano-fp16", "2b_fp32", "x.parts", "A.b-c_9"] { #expect(throws: Never.self) { try HuggingFaceModelStore.validate(name) } }
            // (review-2 N8) Every operation refuses a repository that is not owner/name with plain parts, before any file
            // operation: "--" would make two repositories share the folder <owner>--<name>.
            for repository in ["no-slash", "a/b/c", "../b", "a/b c", "..", "a--b/c", "a/b--c", ".x/y", "x/.y", "/b", "a/"] {
                let hub = FakeHub()
                let store = hub.store(repository: repository)
                defer { hub.cleanUp(store) }
                let expected = ModelDownloadError.invalidRepositoryName(repository)
                await #expect(throws: expected) { try await store.directory(for: Self.name) }
                await #expect(throws: expected) { try await store.update(Self.name) }
                #expect(throws: expected) { try store.remove(Self.name) }
                #expect(throws: expected) { try store.downloadedModels() }
                #expect(throws: expected) { try store.unfinishedDownloads() }
                #expect(throws: expected) { try store.removeUnusedFiles() }
                #expect(hub.requests.isEmpty)
                #expect(!FileManager.default.fileExists(atPath: store.directory.path), "nothing was created")
            }
        }
    }

    @Test func refusesTooLittleFreeSpaceBeforeDownloadingFiles() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store(capacity: 1_000)
            defer { hub.cleanUp(store) }
            let required = hub.variant.totalSize + VariantDownload.spaceMargin(totalSize: hub.variant.totalSize)
            await #expect(throws: ModelDownloadError.insufficientSpace(required: required, available: 1_000)) {
                try await store.directory(for: Self.name)
            }
            #expect(hub.requestedPaths == ["manifest.json"])
            #expect(required == hub.variant.totalSize + 256 << 20)
        }
    }

    /// (review M2) A full disk is told apart from other file failures, however Foundation wraps ENOSPC.
    @Test func recognizesAFullDisk() {
        #expect(StorageError.isOutOfSpace(CocoaError(.fileWriteOutOfSpace)))
        #expect(StorageError.isOutOfSpace(NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC))))
        #expect(StorageError.isOutOfSpace(NSError(domain: NSCocoaErrorDomain, code: NSFileWriteUnknownError,
                                                  userInfo: [NSUnderlyingErrorKey: NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC))])))
        #expect(!StorageError.isOutOfSpace(CocoaError(.fileWriteNoPermission)))
    }

    /// (review R7, M2) The disk fills during the download (a 40 MB disk image, a 60 MB file, free space reported as
    /// plenty, as when another app writes meanwhile): `insufficientSpace`, and the bytes received are kept. Opt-in
    /// with `CTK_DISK_IMAGE_TESTS=1`, because it creates and mounts a disk image with `hdiutil` (and removes it).
    @Test(.enabled(if: ProcessInfo.processInfo.environment["CTK_DISK_IMAGE_TESTS"] == "1",
                   "set CTK_DISK_IMAGE_TESTS=1 to run the full-disk test on a 40 MB disk image"))
    func aDiskThatFillsDuringTheDownloadKeepsTheBytes() async throws {
        try await withTimeLimit(spawns: true) {
            let scratch = FakeHub.temporaryDirectory()
            try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: scratch) }
            let image = scratch.appendingPathComponent("full.dmg"), mount = scratch.appendingPathComponent("mnt")
            try Self.hdiutil(["create", "-size", "40m", "-fs", "APFS", "-volname", "ctk-full", image.path])
            try Self.hdiutil(["attach", "-nobrowse", "-mountpoint", mount.path, image.path])
            defer { try? Self.hdiutil(["detach", mount.path, "-force"]) }

            let big = Data((0 ..< 60_000_000).map { UInt8(truncatingIfNeeded: $0 &* 31) })
            let hub = FakeHub(variant: FakeVariant(files: [(FakeHub.bigFile, big), ("config.json", Data("{}".utf8))]))
            let store = hub.store(directory: mount.appendingPathComponent("models"))
            var thrown: (any Error)?
            do { _ = try await store.directory(for: Self.name) } catch { thrown = error }
            let kept = regularFileSize(Self.partial(store, hub)) ?? 0
            print("full disk: \(String(describing: thrown)); \((thrown as? LocalizedError)?.errorDescription ?? "-"); kept \(kept) bytes")
            // `available` is what the (here injected) capacity reports at that moment; the volume itself was full.
            guard case .insufficientSpace(let required, _) = thrown as? ModelDownloadError else {
                Issue.record("not insufficientSpace: \(String(describing: thrown))")
                return
            }
            #expect(kept > 0, "the bytes received were kept")
            #expect(required >= Int64(big.count) - kept)
        }
    }

    static func hdiutil(_ arguments: [String]) throws {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/hdiutil")
        process.arguments = arguments
        process.standardOutput = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw CocoaError(.fileWriteUnknown) }
    }

    // MARK: Concurrency and cancellation

    @Test func concurrentCallersShareOneDownload() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { request in
                // Slow enough that every caller arrives while the download runs.
                if hub.path(of: request) == "manifest.json" { Thread.sleep(forTimeInterval: 0.3) }
                return nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let events = Mutex(0)
            let directories = try await withThrowingTaskGroup(of: URL.self) { group in
                for _ in 0 ..< 4 {
                    group.addTask { try await store.directory(for: Self.name) { _ in events.withLock { $0 += 1 } } }
                }
                return try await group.reduce(into: [URL]()) { $0.append($1) }
            }
            #expect(Set(directories).count == 1 && directories.count == 4)
            #expect(hub.requests(for: "manifest.json").count == 1)
            #expect(hub.requestedPaths.count == 1 + hub.variant.files.count)
            #expect(events.withLock { $0 } > 0)
        }
    }

    /// (review R1, C1) Two stores with their own coordinators (as two processes have) on the same folder, against a
    /// server that ignores Range: the second waits for the first's lock instead of truncating its partial file, then
    /// finds the copy complete. What is installed is byte-identical to the manifest. The test with two real
    /// processes is `ModelDownloadLocalServerTests.twoProcessesTakeTurns`.
    @Test func twoStoresWithTheirOwnCoordinatorsTakeTurns() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.ignoresRange = true
            let big = FakeHub.bigFile
            let gate = DispatchSemaphore(value: 0)
            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                return hub.requests(for: big).count == 1 ? .gated(after: 200_000, gate: gate) : .stall(after: 1_000)
            }
            let a = hub.store()
            let b = hub.store(directory: a.directory)
            defer { hub.cleanUp(a) }
            let partial = Self.partial(a, hub)

            let first = Task { try await a.directory(for: Self.name) }
            try await Self.waitUntil { regularFileSize(partial) == 200_000 }
            let second = Task { try await b.directory(for: Self.name) }
            try await Task.sleep(for: .milliseconds(300))
            #expect(regularFileSize(partial) == 200_000, "the second store did not touch the partial file")
            #expect(hub.requests(for: "manifest.json").count == 1, "the second store is waiting for the lock")
            gate.signal()
            let directory = try await first.value
            #expect(try await second.value == directory)

            let installed = try Data(contentsOf: directory.appendingPathComponent(big))
            #expect(SHA256.hash(data: installed).hexadecimal == hub.variant.sha(big))
            #expect(hub.requests(for: big).count == 1)
        }
    }

    @Test func oneCallerCancellingDoesNotStopTheOthers() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { request in
                if hub.path(of: request) == "manifest.json" { Thread.sleep(forTimeInterval: 0.3) }
                return nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let staying = Task { try await store.directory(for: Self.name) }
            let leaving = Task { try await store.directory(for: Self.name) }
            try await Task.sleep(for: .milliseconds(100))
            leaving.cancel()
            await #expect(throws: CancellationError.self) { try await leaving.value }
            _ = try await staying.value
            #expect(hub.requests(for: "manifest.json").count == 1)
        }
    }

    /// Cancelling the only caller returns at once and (review M17) cancels the transfer itself within a second; the
    /// bytes received are kept and the next call resumes from them.
    @Test func cancellingStopsPromptlyAndKeepsWhatWasReceived() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1 ? .stall(after: 50_000) : nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let task = Task { try await store.directory(for: Self.name) }
            let partial = Self.partial(store, hub)
            try await Self.waitUntil { regularFileSize(partial) == 50_000 }
            let start = ContinuousClock.now
            task.cancel()
            await #expect(throws: CancellationError.self) { try await task.value }
            #expect(start.duration(to: .now) < .seconds(1))
            try await Self.waitUntil { hub.stopped.contains { hub.path(of: $0.0) == big } }
            let stoppedAt = try #require(hub.stopped.first { hub.path(of: $0.0) == big }?.1)
            #expect(start.duration(to: stoppedAt) < .seconds(1), "the stalled transfer was cancelled")
            #expect(try store.downloadedModels().isEmpty)

            _ = try await store.directory(for: Self.name)
            #expect(hub.requests(for: big).last?.value(forHTTPHeaderField: "Range") == "bytes=50000-")
        }
    }

    // MARK: Credentials and redirects

    @Test func theTokenGoesToTheEndpointOnlyNeverToARedirectTarget() async throws {
        try await withTimeLimit {
            let cdn = FakeHub()
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                switch hub.path(of: request) {
                // Large files go to the content server, as Hugging Face does; (review M5) the tokenizer to the endpoint's
                // own host on another port, which is another origin.
                case big: return .redirect(to: cdn.endpoint.appending(path: "blob/\(hub.variant.sha(big))"))
                case "tokenizer.json": return .redirect(to: URL(string: "https://\(hub.host):8443/cdn/tokenizer.json")!)
                case nil where request.url?.port == 8443: return .body(hub.variant.data("tokenizer.json"))
                default: return nil
                }
            }
            cdn.handler = { _ in .body(hub.variant.data(big)) }
            let store = hub.store(token: "hf_secret")
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)

            let (otherPort, endpoint) = hub.requests.partitioned { $0.url?.port == 8443 }
            #expect(!endpoint.isEmpty && endpoint.allSatisfy { $0.value(forHTTPHeaderField: "Authorization") == "Bearer hf_secret" })
            #expect(otherPort.count == 1 && otherPort.allSatisfy { $0.value(forHTTPHeaderField: "Authorization") == nil })
            #expect(cdn.requests.count == 1 && cdn.requests.allSatisfy { $0.value(forHTTPHeaderField: "Authorization") == nil })
            // Neither the store's description nor a dump shows the token.
            var dumped = ""
            dump(store, to: &dumped)
            #expect(!String(describing: store).contains("hf_secret") && !dumped.contains("hf_secret"))
        }
    }

    /// A redirect from HTTPS to plain HTTP is refused, (review R4, m2) also to the loopback interface; the error's URL
    /// has no query (a redirect target can be a signed link).
    @Test(arguments: ["http://cdn.example.com/config.json?X-Amz-Signature=secret", "http://127.0.0.1:9/config.json"])
    func aRedirectToPlainHTTPIsRefused(target: String) async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            hub.handler = { request in hub.path(of: request) == "config.json" ? .redirect(to: URL(string: target)!) : nil }
            let store = hub.store(token: "hf_secret", retryDelays: [])
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.insecureURL(URL(string: target.components(separatedBy: "?")[0])!)) {
                try await store.directory(for: Self.name)
            }
        }
    }

    // MARK: Managing downloads

    @Test func listsAndRemovesDownloadedVariants() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            #expect(try store.downloadedModels().isEmpty)
            _ = try await store.directory(for: Self.name)
            let second = FakeHub(variant: FakeVariant(name: "2b-fp16"))
            _ = try await second.store(directory: store.directory).directory(for: "2b-fp16")
            // An unrelated folder is not a downloaded model.
            try FileManager.default.createDirectory(at: store.repositoryDirectory.appendingPathComponent("notes"),
                                                    withIntermediateDirectories: true)
            #expect(try store.downloadedModels().map(\.name) == ["2b-fp16", Self.name])

            try store.remove(Self.name)
            #expect(try store.downloadedModels().map(\.name) == ["2b-fp16"])
            #expect(!FileManager.default.fileExists(atPath: Self.layout(store).variantFolder.path))
            try store.remove(Self.name)  // nothing left: no error
            #expect(throws: ModelDownloadError.invalidModelName("../x")) { try store.remove("../x") }
        }
    }

    /// (review m7) `remove` takes the variant's lock: it refuses while a download holds it, in another process (a
    /// lock held here stands for one) or in this one, also when the name is spelled in another case.
    @Test func removeRefusesWhileTheVariantIsBeingDownloaded() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in hub.path(of: request) == big ? .stall(after: 1_000) : nil }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            var held = try VariantLock.acquireNow(Self.layout(store, "2b-fp16").lock)
            #expect(held != nil)
            #expect(throws: ModelDownloadError.downloadInProgress(name: "2b-fp16")) { try store.remove("2b-fp16") }
            held = nil
            try store.remove("2b-fp16")

            let task = Task { try await store.directory(for: Self.name) }
            try await Self.waitUntil { regularFileSize(Self.partial(store, hub)) == 1_000 }
            #expect(throws: ModelDownloadError.downloadInProgress(name: "NANO-FP16")) { try store.remove("NANO-FP16") }
            #expect(throws: ModelDownloadError.downloadInProgress(name: Self.name)) { try store.remove(Self.name) }
            task.cancel()
            _ = try? await task.value
        }
    }

    /// (review m9) Unfinished downloads are listed with their size and can be removed, except one that runs now.
    @Test func listsAndRemovesUnfinishedDownloads() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                hub.path(of: request) == big ? .interrupted(after: 70_000, URLError(.networkConnectionLost)) : nil
            }
            let store = hub.store(retryDelays: [])
            defer { hub.cleanUp(store) }
            await #expect(throws: ModelDownloadError.offline) { try await store.directory(for: Self.name) }
            // A crash between the swap and the deletion of an old copy leaves it in staging of another variant.
            let leftover = Self.layout(store, "2b-fp16").staging
            try FileManager.default.createDirectory(at: leftover, withIntermediateDirectories: true)
            try Data(count: 5_000).write(to: leftover.appendingPathComponent("weight.bin"))

            let unfinished = try store.unfinishedDownloads()
            #expect(unfinished.map(\.name) == ["2b-fp16", Self.name])
            #expect(unfinished.first?.size == 5_000)
            #expect((unfinished.last?.size ?? 0) >= 70_000)

            var held = try VariantLock.acquireNow(Self.layout(store, "2b-fp16").lock)
            #expect(held != nil)
            try store.removeUnusedFiles()
            #expect(try store.unfinishedDownloads().map(\.name) == ["2b-fp16"], "the locked one was kept")
            held = nil
            try store.removeUnusedFiles()
            #expect(try store.unfinishedDownloads().isEmpty)
        }
    }

    @Test func aFileRemovedOrTruncatedLaterIsDownloadedAgainAlone() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            let big = FakeHub.bigFile
            let handle = try FileHandle(forUpdating: directory.appendingPathComponent(big))
            try handle.truncate(atOffset: 10)
            try handle.close()
            try FileManager.default.removeItem(at: directory.appendingPathComponent("config.json"))
            #expect(try store.downloadedModels().isEmpty)

            let before = hub.requestedPaths.count
            #expect(try await store.directory(for: Self.name) == directory)
            #expect(Array(hub.requestedPaths.dropFirst(before)).sorted() == ["config.json", "manifest.json", big].sorted())
            for (path, data) in hub.variant.files {
                #expect(try Data(contentsOf: directory.appendingPathComponent(path)) == data, "\(path)")
            }
        }
    }

    /// (review m4) Files reused from another version are hashed from the disk before the new receipt vouches for
    /// them: a file damaged without a change of size is fetched again rather than carried into the new version.
    @Test func aDamagedFileIsNotCarriedIntoANewVersion() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let old = try await store.directory(for: Self.name)
            let handle = try FileHandle(forUpdating: old.appendingPathComponent(FakeHub.bigFile))
            try handle.seek(toOffset: 1234)
            try handle.write(contentsOf: Data([0xEE]))
            try handle.close()

            hub.variant = hub.variant.replacing("tokenizer.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "1111111111111111111111111111111111111111"
            let before = hub.requests.count
            #expect(try await store.update(Self.name))
            #expect(hub.requests.dropFirst(before).compactMap(hub.path(of:)).sorted() == [FakeHub.bigFile, "manifest.json", "tokenizer.json"])
            let new = try await store.directory(for: Self.name)
            #expect(new != old)
            for (path, data) in hub.variant.files {
                #expect(try Data(contentsOf: new.appendingPathComponent(path)) == data, "\(path)")
            }
        }
    }

    // MARK: Updates and versions

    /// `directory(for:)` never looks for a newer revision; `update(_:)` does, installs the new version beside the old
    /// one (downloading only the changed files, with progress through both passes), and makes it current; an update
    /// when nothing changed fetches only the manifest and returns `false`.
    @Test func updateFetchesWhatChangedAndDirectoryForDoesNot() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let old = try await store.directory(for: Self.name)
            let before = hub.requests.count
            #expect(try await store.update(Self.name) == false)
            #expect(hub.requests.dropFirst(before).compactMap(hub.path(of:)) == ["manifest.json"])

            // The branch moves on: a new commit with one changed file.
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "2222222222222222222222222222222222222222"
            let local = hub.requests.count
            #expect(try await store.directory(for: Self.name) == old)
            #expect(hub.requests.count == local, "directory(for:) stays local")

            let events = Mutex<[ModelDownloadProgress]>([])
            #expect(try await store.update(Self.name) { event in events.withLock { $0.append(event) } })
            #expect(hub.requests.dropFirst(local).compactMap(hub.path(of:)).sorted() == ["config.json", "manifest.json"])
            let new = try await store.directory(for: Self.name)
            #expect(new != old && new.deletingLastPathComponent() == old.deletingLastPathComponent())
            #expect(try Data(contentsOf: new.appendingPathComponent("config.json")) == Data("{\"v\": 2}".utf8))
            // The old version was not touched; this process still uses it (it was handed out), so it is kept.
            #expect(try Data(contentsOf: old.appendingPathComponent("config.json")) == FakeVariant().data("config.json"))
            let current = try #require(try store.downloadedModels().first { $0.isCurrent })
            #expect(current.directory == new && current.commits == ["2222222222222222222222222222222222222222"])
            // (review-2 N6) Progress moved through the verification of the reused files too, and ended at the total.
            let all = events.withLock { $0 }
            #expect(all.last?.completedBytes == hub.variant.totalSize && all.last?.verifiedBytes == hub.variant.totalSize)
            #expect(all.contains { $0.currentFile == FakeHub.bigFile && $0.verifiedBytes > 0 && $0.completedBytes < hub.variant.totalSize })
            #expect(try store.unfinishedDownloads().isEmpty)

            // Another commit with the same manifest: nothing to download, the receipt records the commit.
            hub.commit = "3333333333333333333333333333333333333333"
            #expect(try await store.update(Self.name) == false)
            #expect(try store.downloadedModels().first { $0.isCurrent }?.commits.contains("3333333333333333333333333333333333333333") == true)
        }
    }

    @Test func updateDownloadsAVariantThatIsNotThereYet() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let changed = try await store.update(Self.name)
            #expect(changed)
            let names = try store.downloadedModels().map(\.name)
            #expect(names == [Self.name])
        }
    }

    /// (review-2 N3) A caller that got a folder and reads its files one after another (as loading three Core ML
    /// models does) while `update` installs another version: every file it reads comes from one version, because
    /// that folder is never changed.
    @Test func filesReadDuringAnUpdateAllComeFromOneVersion() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let configBefore = try Data(contentsOf: folder.appendingPathComponent("config.json"))
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
                .replacing("tokenizer.json", with: Data("{\"t\": 2}".utf8))
            hub.commit = "4444444444444444444444444444444444444444"
            #expect(try await store.update(Self.name))
            let tokenizerAfter = try Data(contentsOf: folder.appendingPathComponent("tokenizer.json"))
            #expect(configBefore == FakeVariant().data("config.json"))
            #expect(tokenizerAfter == FakeVariant().data("tokenizer.json"), "the folder handed out changed under its reader")
            for (path, data) in FakeVariant().files {
                #expect(try Data(contentsOf: folder.appendingPathComponent(path)) == data, "\(path)")
            }
        }
    }

    /// (review-2 N2) A store pinned to a commit never returns another commit's files: with another commit's version
    /// on disk it asks the server (one manifest request at that commit) and installs the pinned version; once that
    /// is installed it works offline; and offline before that, it says so instead of returning the other version.
    @Test func aCommitPinNeverReturnsAnotherCommitsFiles() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let mainFolder = try await store.directory(for: Self.name)

            let pinnedCommit = "fedcba9876543210fedcba9876543210fedcba98"
            let offline = FakeHub(variant: hub.variant, revision: pinnedCommit, commit: pinnedCommit)
            offline.handler = { _ in .failure(URLError(.notConnectedToInternet)) }
            await #expect(throws: ModelDownloadError.offline) {
                try await offline.store(directory: store.directory, revision: pinnedCommit).directory(for: Self.name)
            }

            let pinned = FakeHub(variant: hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8)),
                                 revision: pinnedCommit, commit: pinnedCommit)
            let pinnedStore = pinned.store(directory: store.directory, revision: pinnedCommit)
            let folder = try await pinnedStore.directory(for: Self.name)
            #expect(folder != mainFolder)
            #expect(try Data(contentsOf: folder.appendingPathComponent("config.json")) == Data("{\"v\": 2}".utf8))
            #expect(pinned.requests.first.map { pinned.path(of: $0) } == "manifest.json")
            #expect(pinned.requestedPaths.sorted() == ["config.json", "manifest.json"], "the other files were reused")

            // Installed: no network needed any more.
            let again = offline.store(directory: store.directory, revision: pinnedCommit)
            #expect(try await again.directory(for: Self.name) == folder)
            #expect(offline.requests.count == 1, "only the first, failed attempt asked the server")

            // A commit whose manifest equals an installed version: one manifest request, no file, the commit recorded.
            let sameCommit = "abcabcabcabcabcabcabcabcabcabcabcabcabca"
            let same = FakeHub(variant: hub.variant, revision: sameCommit, commit: sameCommit)
            let sameStore = same.store(directory: store.directory, revision: sameCommit)
            #expect(try await sameStore.directory(for: Self.name) == mainFolder)
            #expect(same.requestedPaths == ["manifest.json"])
            #expect(try store.downloadedModels().first { $0.directory == mainFolder }?.commits.contains(sameCommit) == true)
        }
    }

    /// (review-2 N5) The manifest pin is per variant: a store that pins one variant gives another one by its revision.
    @Test func theManifestPinIsPerVariant() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let other = FakeHub(variant: FakeVariant(name: "2b-fp16"))
            let wrong = String(repeating: "0", count: 64)
            let store = other.store(manifestSHA256: [Self.name: wrong])
            defer { other.cleanUp(store) }
            _ = try await store.directory(for: "2b-fp16")
            await #expect(throws: ModelDownloadError.invalidManifest(.notThePinnedManifest(
                expected: wrong, actual: SHA256.hash(data: hub.variant.manifest()).hexadecimal))) {
                try await hub.store(directory: store.directory, manifestSHA256: [Self.name: wrong]).directory(for: Self.name)
            }
        }
    }

    /// (review-2 N3) Old versions: one this process was handed is kept; once no process holds its lease (a real
    /// second process holds one in the second half), `removeUnusedFiles()` and the next install delete it. `remove`
    /// is not stopped by this process's own leases, but is by another process's.
    @Test func oldVersionsAreDeletedOnlyWhenNoProcessUsesThem() async throws {
        try await withTimeLimit(spawns: true) {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let v1 = try await store.directory(for: Self.name)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "5555555555555555555555555555555555555555"
            try await store.update(Self.name)
            let v2 = try await store.directory(for: Self.name)
            try store.removeUnusedFiles()
            #expect(FileManager.default.fileExists(atPath: v1.path), "this process uses v1: kept")

            // Drop this process's leases (as a new process would start without any): v1 is now unused and goes.
            VersionLeases.shared.release(under: Self.layout(store).variantFolder)
            try store.removeUnusedFiles()
            #expect(!FileManager.default.fileExists(atPath: v1.path))
            #expect(FileManager.default.fileExists(atPath: v2.path), "the current version is kept")

            // Another process holds a lease on v2 (a real one, holding a shared flock): remove refuses, then succeeds.
            let holder = try LeaseHolder(Self.layout(store).manifest(v2.lastPathComponent))
            #expect(throws: ModelDownloadError.modelInUse(name: Self.name)) { try store.remove(Self.name) }
            #expect(FileManager.default.fileExists(atPath: v2.path))
            try await holder.stop()
            try store.remove(Self.name)
            #expect(!FileManager.default.fileExists(atPath: Self.layout(store).variantFolder.path))
        }
    }

    /// (review-2 N3) After an update, a non-current version that another process uses is kept, and one nobody uses
    /// is deleted by the install itself.
    @Test func anInstallDeletesOnlyUnusedOldVersions() async throws {
        try await withTimeLimit(spawns: true) {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let v1 = try await store.directory(for: Self.name)
            VersionLeases.shared.release(under: Self.layout(store).variantFolder)
            let holder = try LeaseHolder(Self.layout(store).manifest(v1.lastPathComponent))
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "6666666666666666666666666666666666666666"
            try await store.update(Self.name)
            #expect(FileManager.default.fileExists(atPath: v1.path), "in use by another process: kept")
            let v2 = try await store.directory(for: Self.name)
            try await holder.stop()
            VersionLeases.shared.release(under: Self.layout(store).variantFolder)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 3}".utf8))
            hub.commit = "7777777777777777777777777777777777777777"
            try await store.update(Self.name)
            #expect(!FileManager.default.fileExists(atPath: v1.path) && !FileManager.default.fileExists(atPath: v2.path),
                    "unused old versions are deleted after the install")
        }
    }

    // MARK: Small parts

    @Test func buildsHuggingFaceURLs() {
        let store = HuggingFaceModelStore(repository: "owner/repo", revision: "refs/pr/1",
                                          endpoint: URL(string: "https://mirror.example/hf")!)
        let url = VariantDownload(store: store, name: Self.name, mode: .ifMissing).fileURL("A.mlmodelc/weights/weight.bin")
        #expect(url.absoluteString
                == "https://mirror.example/hf/owner/repo/resolve/refs%2Fpr%2F1/nano-fp16/A.mlmodelc/weights/weight.bin")
        #expect(URL(string: "https://u:p@cdn.example/a/b?sig=1#f")!.withoutQuery.absoluteString == "https://cdn.example/a/b")
    }

    @Test func parsesContentRange() {
        #expect(ContentRange("bytes 10-99/100")?.first == 10 && ContentRange("bytes 10-99/100")?.last == 99)
        #expect(ContentRange("bytes 10-99/100")?.total == 100)
        #expect(ContentRange("bytes 10-99/*")?.total == nil)
        #expect(ContentRange("bytes 99-10/100") == nil && ContentRange("items 1-2/3") == nil && ContentRange(nil) == nil)
    }
}

extension Array {
    /// The elements that satisfy `condition`, and the others.
    func partitioned(by condition: (Element) -> Bool) -> ([Element], [Element]) {
        (filter(condition), filter { !condition($0) })
    }
}

/// Another process (`/usr/bin/python3`) holding a `flock` on a file: shared on a version's `manifest.json`, as a
/// process using the version does, or exclusive (on a variant's lock file, as a process downloading it does).
final class LeaseHolder: @unchecked Sendable {
    private let process = Process()
    private let input = Pipe()

    init(_ lease: URL, exclusive: Bool = false) throws {
        let ready = Pipe()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-I", "-c", """
            import fcntl, sys
            f = open(sys.argv[1], "rb")
            fcntl.flock(f, fcntl.LOCK_EX if sys.argv[2] == "x" else fcntl.LOCK_SH)
            print("locked", flush=True)
            sys.stdin.read()
            """, lease.path, exclusive ? "x" : "s"]
        process.standardInput = input
        process.standardOutput = ready
        try process.run()
        _ = ready.fileHandleForReading.availableData  // "locked"
    }

    /// Ends the other process and waits until it is gone (polling, as `CLIProcess` does).
    func stop() async throws {
        try? input.fileHandleForWriting.close()
        while process.isRunning { try await Task.sleep(for: .milliseconds(5)) }
    }
}
