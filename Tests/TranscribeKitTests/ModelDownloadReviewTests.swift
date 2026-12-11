import CryptoKit
import Darwin
import Foundation
import Synchronization
import Testing
@testable import TranscribeKit

/// Tests for the second review's findings (work.nosync/experiments/model-download-review/review-2.md), with the
/// reviewer's ReviewTests2 cases brought in. Part of the "Model download" suite.
extension ModelDownloadTests {
    /// (review-2 N4) The lock file replaced while a download holds the lock (an app's "clear cache", a user). No file
    /// lock can stop a second store from locking the new file; what keeps one writer is that a partial file is locked
    /// too while it is written. The second store fails at the partial file before requesting it, and the first
    /// installs a correct copy.
    @Test func aLockFileReplacedWhileHeldStillKeepsOneWriter() async throws {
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
            let b = hub.store(directory: a.directory, retryDelays: [])
            defer { hub.cleanUp(a) }
            let partial = Self.partial(a, hub)
            let first = Task { try await a.directory(for: Self.name) }
            try await Self.waitUntil { regularFileSize(partial) == 200_000 }
            let lockURL = Self.layout(a).lock
            try FileManager.default.removeItem(at: lockURL)
            #expect(FileManager.default.createFile(atPath: lockURL.path, contents: nil))
            let second = Task { try await b.directory(for: Self.name) }
            var secondError: (any Error)?
            do { _ = try await second.value } catch { secondError = error }
            #expect(secondError as? ModelDownloadError == .storageFailed(
                operation: .lock, path: b.relativePath(Self.partial(b, hub))), "\(String(describing: secondError))")
            #expect(hub.requests(for: big).count == 1, "the second store never requested the file")
            #expect(regularFileSize(partial) == 200_000, "nor touched the partial file")
            gate.signal()
            let directory = try await first.value
            #expect(SHA256.hash(data: try Data(contentsOf: directory.appendingPathComponent(big))).hexadecimal == hub.variant.sha(big))
        }
    }

    /// (review-2 N9, L7 and L8, without a disk image) A write that fails as a full disk does: `insufficientSpace`
    /// with no free-space figure (N7), a message that does not contradict itself, and the bytes received kept.
    @Test func aWriteFailingForAFullDiskKeepsTheBytesAndSaysSo() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let written = Mutex(0)
            // The disk takes 120,000 bytes, then is full: a write gets what fits, then fails.
            let store = hub.store(retryDelays: [], write: { handle, data in
                let room = written.withLock { written in
                    let room = max(0, min(data.count, 120_000 - written))
                    written += room
                    return room
                }
                try handle.write(contentsOf: data.prefix(room))
                guard room == data.count else { throw NSError(domain: NSPOSIXErrorDomain, code: Int(ENOSPC)) }
            })
            defer { hub.cleanUp(store) }
            var thrown: (any Error)?
            do { _ = try await store.directory(for: Self.name) } catch { thrown = error }
            guard case .insufficientSpace(let required, let available) = thrown as? ModelDownloadError else {
                Issue.record("not insufficientSpace: \(String(describing: thrown))")
                return
            }
            #expect(available == nil)
            #expect(required >= 300_000 - 120_000)
            let message = (thrown as? LocalizedError)?.errorDescription ?? ""
            #expect(message.contains("full") && !message.contains("available"), "\(message)")
            #expect((regularFileSize(Self.partial(store, hub)) ?? 0) > 0, "the bytes received were kept")
        }
    }

    /// (review-2 N9, L6) A 206 whose body is content-encoded is not a range of the file: the transfer is refused at
    /// its head and the file fetched from byte 0. (The encoded body here never ends, so appending it would hang.)
    @Test func anEncoded206IsRefusedAtItsHead() async throws {
        try await withTimeLimit(10) {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                switch hub.requests(for: big).count {
                case 1: return .interrupted(after: 50_000, URLError(.networkConnectionLost))
                case 2: return .custom(status: 206, headers: ["Content-Encoding": "gzip", "Content-Range": "bytes 50000-299999/300000"],
                                       body: Data(count: 1000), ending: .stall)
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

    /// (review-2 N9, L6b) A partial file received with a content encoding is not resumed with a range (its offsets
    /// are not the file's): the next attempt starts from byte 0. (A range request would stall here.)
    @Test func anEncodedResponseIsNotResumed() async throws {
        try await withTimeLimit(10) {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                if request.value(forHTTPHeaderField: "Range") != nil { return .stall(after: 0) }
                if hub.requests(for: big).count == 1 {
                    return .custom(status: 200, headers: ["Content-Encoding": "gzip"], body: hub.variant.data(big).prefix(50_000),
                                   ending: .fail(URLError(.networkConnectionLost)))
                }
                return nil
            }
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let directory = try await store.directory(for: Self.name)
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
            #expect(hub.requests(for: big).map { $0.value(forHTTPHeaderField: "Range") } == [nil, nil])
        }
    }

    /// (review-2 N9, L24) The receipt names its variant: a version folder copied into another variant's folder is
    /// not a complete copy of that variant.
    @Test func aVersionCopiedIntoAnotherVariantIsNotTrusted() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let other = Self.layout(store, "2b-fp16")
            try FileManager.default.createDirectory(at: other.variantFolder, withIntermediateDirectories: true)
            try FileManager.default.copyItem(at: folder, to: other.version(folder.lastPathComponent))
            try store.writeRef("2b-fp16", folder.lastPathComponent)
            #expect(store.installedVersion("2b-fp16", folder.lastPathComponent) == nil)
            #expect(store.localCopy("2b-fp16") == nil)
            #expect(try store.downloadedModels().map(\.name) == [Self.name])
        }
    }

    /// (ReviewTests2) A caller waiting for another store's lock is cancelled: it returns at once and leaves the lock
    /// free.
    @Test func aCallerWaitingForTheLockCanBeCancelled() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let gate = DispatchSemaphore(value: 0)
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1 ? .gated(after: 100_000, gate: gate) : nil
            }
            let a = hub.store()
            let b = hub.store(directory: a.directory)
            defer { hub.cleanUp(a) }
            let first = Task { try await a.directory(for: Self.name) }
            try await Self.waitUntil { regularFileSize(Self.partial(a, hub)) == 100_000 }
            let second = Task { try await b.directory(for: Self.name) }
            try await Task.sleep(for: .milliseconds(100))
            let start = ContinuousClock.now
            second.cancel()
            await #expect(throws: CancellationError.self) { try await second.value }
            #expect(start.duration(to: .now) < .milliseconds(500))
            gate.signal()
            _ = try await first.value
            #expect(try VariantLock.acquireNow(Self.layout(a).lock) != nil)
        }
    }

    /// (ReviewTests2) An update cancelled half way, and one that fails: the version in use stays complete and
    /// unchanged.
    @Test func anUpdateCancelledOrFailingLeavesTheVersionInUse() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let big = FakeHub.bigFile
            let original = hub.variant.data(big)
            var changed = original
            changed[0] ^= 0xFF
            let newBig = changed
            hub.variant = hub.variant.replacing(big, with: newBig)
            hub.commit = "8888888888888888888888888888888888888888"
            hub.handler = { request in hub.path(of: request) == big ? .stall(after: 50_000) : nil }
            let task = Task { try await store.update(Self.name) }
            try await Self.waitUntil { regularFileSize(Self.partial(store, hub)) == 50_000 }
            task.cancel()
            _ = try? await task.value
            #expect(try await store.directory(for: Self.name) == folder)
            #expect(try Data(contentsOf: folder.appendingPathComponent(big)) == original)

            hub.handler = { request in
                guard hub.path(of: request) == big else { return nil }
                var damaged = newBig
                damaged[10] ^= 1
                return .body(damaged)
            }
            await #expect(throws: ModelDownloadError.self) { try await store.update(Self.name) }
            #expect(try await store.directory(for: Self.name) == folder)
            #expect(try Data(contentsOf: folder.appendingPathComponent(big)) == original)
        }
    }

    /// (ReviewTests2) `removeUnusedFiles()` from another store while a download runs: the running download keeps its
    /// files and completes.
    @Test func removeUnusedFilesSkipsARunningDownload() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let big = FakeHub.bigFile
            let gate = DispatchSemaphore(value: 0)
            hub.handler = { request in
                hub.path(of: request) == big && hub.requests(for: big).count == 1 ? .gated(after: 100_000, gate: gate) : nil
            }
            let a = hub.store()
            let b = hub.store(directory: a.directory)
            defer { hub.cleanUp(a) }
            let first = Task { try await a.directory(for: Self.name) }
            try await Self.waitUntil { regularFileSize(Self.partial(a, hub)) == 100_000 }
            #expect(try b.unfinishedDownloads().map(\.name) == [Self.name])
            try b.removeUnusedFiles()
            #expect(regularFileSize(Self.partial(a, hub)) == 100_000)
            gate.signal()
            let directory = try await first.value
            #expect(try Data(contentsOf: directory.appendingPathComponent(big)) == hub.variant.data(big))
        }
    }

    /// (ReviewTests2) A caller on the main actor: the download's progress callbacks do not run on the main thread.
    @MainActor @Test func theDownloadDoesNotRunOnTheMainActor() async throws {
        let hub = FakeHub()
        let store = hub.store()
        defer { hub.cleanUp(store) }
        let onMain = Mutex<[Bool]>([])
        _ = try await store.directory(for: Self.name) { _ in onMain.withLock { $0.append(Thread.isMainThread) } }
        #expect(!onMain.withLock { $0.isEmpty || $0.contains(true) })
    }

    /// (N3) `ModelDescription` names a version folder by its variant, not by the folder's (version) name.
    @Test func aVersionFolderIsDescribedByItsVariantName() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            // The fake variant is not a loadable model; the name is what matters here.
            let receipt = try DownloadReceipt(contentsOf: folder.appendingPathComponent(DownloadReceipt.fileName))
            #expect(receipt.variant == Self.name && folder.lastPathComponent != Self.name)
            let loadable = try ModelFolderTests.makeFolder(compiled: true)
            defer { try? FileManager.default.removeItem(at: loadable) }
            try FileManager.default.copyItem(at: folder.appendingPathComponent(DownloadReceipt.fileName),
                                             to: loadable.appendingPathComponent(DownloadReceipt.fileName))
            #expect(try ModelDescription(directory: loadable).name == Self.name)
        }
    }

    /// (review-2 N6) Verifying a large reused file reports progress as it goes, not only at its start and end:
    /// an update reuses a 24 MB file (three 8 MB reads), and every report is seen (no throttling in this test).
    @Test func verifyingAReusedFileReportsProgressAsItGoes() async throws {
        try await withTimeLimit {
            let big = Data((0 ..< 24_000_000).map { UInt8(truncatingIfNeeded: $0 &* 2_654_435_761 >> 9) })
            let hub = FakeHub(variant: FakeVariant(files: [(FakeHub.bigFile, big), ("config.json", Data("{}".utf8))]))
            let store = hub.store(progressInterval: .zero)
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "9999999999999999999999999999999999999999"
            let events = Mutex<[ModelDownloadProgress]>([])
            #expect(try await store.update(Self.name) { event in events.withLock { $0.append(event) } })
            let during = events.withLock { $0 }.filter {
                $0.currentFile == FakeHub.bigFile && $0.verifiedBytes > 0 && $0.verifiedBytes < Int64(big.count)
            }
            #expect(!during.isEmpty, "no report while the reused file was verified")
        }
    }

    /// (review-2 N3) An update whose revision resolves to a version that is installed but not current (the branch
    /// moved back) makes that version current without downloading, and says the version in use changed.
    @Test func anUpdateBackToAnInstalledVersionMakesItCurrent() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let original = hub.variant
            let v1 = try await store.directory(for: Self.name)
            hub.variant = original.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "aaaa000000000000000000000000000000000000"
            try await store.update(Self.name)
            let v2 = try await store.directory(for: Self.name)
            #expect(v2 != v1)

            hub.variant = original
            hub.commit = "bbbb000000000000000000000000000000000000"
            let before = hub.requests.count
            #expect(try await store.update(Self.name))
            #expect(hub.requests.dropFirst(before).compactMap(hub.path(of:)) == ["manifest.json"])
            #expect(try await store.directory(for: Self.name) == v1)

            // (review-3 F1) A store pinned to v2's commit resolves to v2 (its receipt lists that commit, so an update
            // changes nothing), and it does not move the branch store.
            let pinned = hub.store(directory: store.directory, revision: "aaaa000000000000000000000000000000000000")
            hub.variant = original.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "aaaa000000000000000000000000000000000000"
            #expect(try await pinned.update(Self.name) == false)
            #expect(try await pinned.directory(for: Self.name) == v2)
            #expect(try await store.directory(for: Self.name) == v1, "a pinned update moved the branch store")
        }
    }
}
