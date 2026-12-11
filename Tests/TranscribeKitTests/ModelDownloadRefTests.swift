import CryptoKit
import Darwin
import Foundation
import Synchronization
import Testing
@testable import TranscribeKit

/// Tests for the third review's findings (work.nosync/experiments/model-download-review/review-3.md): refs per
/// revision, pinned versions, leases on the version folder, full-hash versions; with the reviewer's ReviewTests3 cases.
/// Part of the "Model download" suite.
extension ModelDownloadTests {
    static func read(_ folder: URL, _ path: String) throws -> String {
        String(decoding: try Data(contentsOf: folder.appendingPathComponent(path)), as: UTF8.self)
    }

    /// A store over `directory` whose server fails every request.
    static func offline(_ directory: URL, revision: String = "main", pin: [String: String] = [:]) -> (FakeHub, HuggingFaceModelStore) {
        let hub = FakeHub()
        hub.handler = { _ in .failure(URLError(.notConnectedToInternet)) }
        return (hub, hub.store(directory: directory, revision: revision, manifestSHA256: pin, retryDelays: []))
    }

    static let commit2 = "fedcba9876543210fedcba9876543210fedcba98"
    static let commit3 = "aaaaaaaaaabbbbbbbbbbccccccccccdddddddddd"

    // MARK: F1, refs per revision

    /// (review-3 F1, ReviewTests3 `twoBranchesShareOneCurrent`) Two branches do not share a version: a store on "beta"
    /// gets beta's files (asking the server, since beta has no ref yet), and its update does not move the main store.
    @Test func twoBranchesDoNotShareAVersion() async throws {
        try await withTimeLimit {
            let main = FakeHub()
            let mainStore = main.store()
            defer { main.cleanUp(mainStore) }
            let mainFolder = try await mainStore.directory(for: Self.name)
            let beta = FakeHub(variant: main.variant.replacing("config.json", with: Data("{\"beta\": 1}".utf8)),
                               revision: "beta", commit: Self.commit2)
            let betaStore = beta.store(directory: mainStore.directory, revision: "beta")
            let betaFolder = try await betaStore.directory(for: Self.name)
            #expect(try Self.read(betaFolder, "config.json") == "{\"beta\": 1}")
            #expect(beta.requestedPaths.sorted() == ["config.json", "manifest.json"], "beta reused main's other files")
            beta.variant = beta.variant.replacing("config.json", with: Data("{\"beta\": 2}".utf8))
            beta.commit = Self.commit3
            #expect(try await betaStore.update(Self.name))
            let before = main.requests.count
            #expect(try await mainStore.directory(for: Self.name) == mainFolder)
            #expect(main.requests.count == before)
            #expect(try Self.read(try await betaStore.directory(for: Self.name), "config.json") == "{\"beta\": 2}")
        }
    }

    /// (review-3 F1, ReviewTests3 `aPinnedInstallDoesNotMoveCurrent`) A store pinned by manifest, then one pinned by
    /// commit, install their versions; a branch store sharing the folder keeps its version, and the pinned versions are
    /// marked pinned.
    @Test func aPinnedInstallDoesNotMoveABranchStore() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let floating = hub.store()
            defer { hub.cleanUp(floating) }
            let before = try await floating.directory(for: Self.name)
            for label in ["manifest pin", "commit pin"] {
                let commit = label == "commit pin" ? Self.commit3 : Self.commit2
                let other = FakeHub(variant: hub.variant.replacing("config.json", with: Data("{\"\(label)\": 1}".utf8)),
                                    revision: commit, commit: commit)
                let pinned = label == "commit pin"
                    ? other.store(directory: floating.directory, revision: commit)
                    : other.store(directory: floating.directory, revision: commit,
                                  manifestSHA256: [Self.name: SHA256.hash(data: other.variant.manifest()).hexadecimal])
                let pinnedFolder = try await pinned.directory(for: Self.name)
                #expect(try Self.read(pinnedFolder, "config.json") == "{\"\(label)\": 1}")
                #expect(try await floating.directory(for: Self.name) == before, "a \(label) install moved the branch store")
                #expect(try floating.downloadedModels().first { $0.directory == pinnedFolder }?.isPinned == true)
            }
            // A pinned store reads and writes no ref: only main's ref exists.
            #expect(floating.refs(of: Self.name).map(\.revision) == ["main"])
        }
    }

    /// (review-3 F1) Refs of revisions that differ only in case are two files, also on a case-insensitive volume, and
    /// each repeats its revision.
    @Test func refsAreKeptApartByRevision() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store(revision: "Beta")
            defer { hub.cleanUp(store) }
            let lower = hub.store(directory: store.directory, revision: "beta")
            let version = String(repeating: "a", count: 64)
            try store.writeRef(Self.name, version)
            #expect(lower.readRef(Self.name) == nil)
            try lower.writeRef(Self.name, String(repeating: "b", count: 64))
            #expect(store.readRef(Self.name) == HuggingFaceModelStore.Ref(revision: "Beta", version: version))
            #expect(Set(store.refs(of: Self.name).map(\.revision)) == ["Beta", "beta"])
        }
    }

    // MARK: F2, a missing or bad ref

    /// (review-3 F2, ReviewTests3 `aMissingCurrentFileWithAVersionOnDisk`) A missing or unreadable ref with a complete
    /// version on disk that was resolved for this revision: it is used offline, and the ref is rewritten.
    @Test func aMissingRefWithAVersionOnDiskWorksOffline() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let refURL = Self.layout(store).ref("main")
            for damage in ["delete", "garbage"] {
                if damage == "delete" { try FileManager.default.removeItem(at: refURL) } else { try Data("{x".utf8).write(to: refURL) }
                let (offlineHub, offline) = Self.offline(store.directory)
                #expect(try await offline.directory(for: Self.name) == folder, "\(damage)")
                #expect(offlineHub.requests.isEmpty)
                #expect(store.readRef(Self.name)?.version == folder.lastPathComponent, "the ref was rewritten (\(damage))")
            }
        }
    }

    /// (ReviewTests3 `aBadCurrentIsNeverHandedOut`) A ref that names another revision, another variant's version, a
    /// missing version or garbage is never handed out; offline the store says so (the only version on disk was
    /// resolved for another revision, so there is no fallback).
    @Test func aBadRefIsNeverHandedOut() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store(revision: "beta")
            defer { hub.cleanUp(store) }
            let other = FakeHub(variant: FakeVariant(name: "2b-fp16"))
            let otherFolder = try await other.store(directory: store.directory).directory(for: "2b-fp16")
            let main = FakeHub()
            let mainFolder = try await main.store(directory: store.directory).directory(for: Self.name)
            // Copy the 2b version into nano-fp16's folder (as a misplaced folder).
            try FileManager.default.copyItem(at: otherFolder, to: Self.layout(store).version(otherFolder.lastPathComponent))
            let refURL = Self.layout(store).ref("beta")
            try FileManager.default.createDirectory(at: refURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let (_, offline) = Self.offline(store.directory, revision: "beta")
            let contents = [
                #"{"revision": "main", "version": "\#(mainFolder.lastPathComponent)"}"#,
                #"{"revision": "beta", "version": "\#(otherFolder.lastPathComponent)"}"#,
                #"{"revision": "beta", "version": "\#(String(repeating: "c", count: 64))"}"#,
                #"{"revision": "beta", "version": "../../x"}"#,
                "garbage",
            ]
            for content in contents {
                try Data(content.utf8).write(to: refURL)
                await #expect(throws: ModelDownloadError.offline, "\(content)") { try await offline.directory(for: Self.name) }
            }
        }
    }

    // MARK: Clean-up and pinned versions

    /// (review-3 F1) A version handed to a pinned store is never deleted automatically, also once no process uses it;
    /// a superseded branch version is. `removeOtherVersions(of:)` then deletes everything but what the store gives,
    /// skipping a version another process uses, and the refs naming deleted versions.
    @Test func pinnedVersionsStayUntilRemoveOtherVersions() async throws {
        try await withTimeLimit(spawns: true) {
            let hub = FakeHub()
            let floating = hub.store()
            defer { hub.cleanUp(floating) }
            let pinnedHub = FakeHub(variant: hub.variant.replacing("config.json", with: Data("{\"pinned\": 1}".utf8)),
                                    revision: Self.commit2, commit: Self.commit2)
            let pinnedStore = pinnedHub.store(directory: floating.directory, revision: Self.commit2)
            let pinned = try await pinnedStore.directory(for: Self.name)
            let v1 = try await floating.directory(for: Self.name)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = "1212121212121212121212121212121212121212"
            try await floating.update(Self.name)
            let v2 = try await floating.directory(for: Self.name)

            // As a new process: no leases held by this one.
            VersionLeases.shared.release(under: Self.layout(floating).variantFolder)
            try floating.removeUnusedFiles()
            #expect(!FileManager.default.fileExists(atPath: v1.path), "the superseded branch version went")
            #expect(FileManager.default.fileExists(atPath: pinned.path), "the pinned version stays")
            #expect(FileManager.default.fileExists(atPath: v2.path), "the version main's ref names stays")

            // The pinned app reclaims the rest; a version another process uses is skipped.
            let holder = try LeaseHolder(Self.layout(floating).manifest(v2.lastPathComponent))
            try pinnedStore.removeOtherVersions(of: Self.name)
            #expect(FileManager.default.fileExists(atPath: v2.path), "in use by another process")
            try await holder.stop()
            // This process uses v2 again (main's store hands it out): its own lease does not stop the app's request.
            #expect(try await floating.directory(for: Self.name) == v2)
            try pinnedStore.removeOtherVersions(of: Self.name)
            #expect(!FileManager.default.fileExists(atPath: v2.path))
            #expect(FileManager.default.fileExists(atPath: pinned.path))
            // The pinned markers: the kept version's stays, and no marker outlives its version.
            let pins = (try? FileManager.default.contentsOfDirectory(atPath: Self.layout(floating).pins.path)) ?? []
            #expect(pins == [pinned.lastPathComponent], "\(pins)")
            #expect(floating.refs(of: Self.name).isEmpty, "main's ref named a deleted version")
            #expect(try floating.downloadedModels().map(\.directory) == [pinned])
            try pinnedStore.remove(Self.name)
            #expect(!FileManager.default.fileExists(atPath: Self.layout(floating).variantFolder.path), "versions, refs and markers went")
        }
    }

    /// (Pinned marker) A pinned store's local hit while another process holds the variant lock (a real process, as a
    /// download elsewhere would): the version is marked pinned anyway, with no lock, and a later clean-up keeps it
    /// once the version is superseded for the branch and no process uses it.
    @Test func aPinnedLocalHitWhileTheLockIsHeldStaysProtected() async throws {
        try await withTimeLimit(spawns: true) {
            let hub = FakeHub()
            let floating = hub.store()
            defer { hub.cleanUp(floating) }
            let v1 = try await floating.directory(for: Self.name)
            let layout = Self.layout(floating)
            let holder = try LeaseHolder(layout.lock, exclusive: true)
            #expect(try VariantLock.acquireNow(layout.lock) == nil, "another process holds the variant lock")
            let pinnedStore = hub.store(directory: floating.directory, manifestSHA256: [Self.name: v1.lastPathComponent])
            let before = hub.requests.count
            #expect(try await pinnedStore.directory(for: Self.name) == v1)
            #expect(hub.requests.count == before, "a local hit")
            #expect(FileManager.default.fileExists(atPath: layout.pin(v1.lastPathComponent).path))
            try await holder.stop()

            // The branch moves on; v1 is superseded for it. As a new process (no leases), clean-up keeps v1.
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = Self.commit2
            try await floating.update(Self.name)
            VersionLeases.shared.release(under: layout.variantFolder)
            try floating.removeUnusedFiles()
            #expect(FileManager.default.fileExists(atPath: v1.path), "the pinned version was deleted")
            #expect(try floating.downloadedModels().first { $0.directory == v1 }?.isPinned == true)

            // A later release pins v2 and reclaims the rest: v1 goes, and its marker with it.
            let v2 = try await floating.directory(for: Self.name)
            let laterRelease = hub.store(directory: floating.directory, manifestSHA256: [Self.name: v2.lastPathComponent])
            #expect(try await laterRelease.directory(for: Self.name) == v2)
            try laterRelease.removeOtherVersions(of: Self.name)
            #expect(!FileManager.default.fileExists(atPath: v1.path))
            #expect((try? FileManager.default.contentsOfDirectory(atPath: layout.pins.path)) == [v2.lastPathComponent])
        }
    }

    // MARK: F3, leases on the version folder

    /// (review-3 F3, ReviewTests3 `aLeaseFileDeletedWhileHeld`) The lease is on the version's own manifest.json:
    /// deleting `.downloads` while this process holds it does not let clean-up delete the version; with the lease
    /// given up, it does.
    @Test func aLeaseOnTheVersionSurvivesDeletionOfDownloads() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let old = try await store.directory(for: Self.name)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = Self.commit2
            try await store.update(Self.name)
            #expect(FileManager.default.fileExists(atPath: old.path))
            try FileManager.default.removeItem(at: store.repositoryDirectory.appendingPathComponent(".downloads"))
            try store.removeUnusedFiles()
            #expect(FileManager.default.fileExists(atPath: old.path), "a version in use was deleted")
            VersionLeases.shared.release(under: Self.layout(store).variantFolder)
            try store.removeUnusedFiles()
            #expect(!FileManager.default.fileExists(atPath: old.path))
        }
    }

    // MARK: F4, full-hash versions

    /// (review-3 F4, F7/V13) A version folder is named by its manifest's full SHA-256, and only a folder whose name is
    /// that hash counts: the same files under another 64-digit name, or under a name that only shares a prefix, are
    /// not a version.
    @Test func aVersionFolderIsBoundToItsManifestsFullHash() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let version = folder.lastPathComponent
            #expect(version == SHA256.hash(data: hub.variant.manifest()).hexadecimal)
            for other in [String(version.prefix(20)) + String(repeating: "0", count: 44), String(repeating: "f", count: 64)] {
                try FileManager.default.copyItem(at: folder, to: Self.layout(store).version(other))
                #expect(store.installedVersion(Self.name, other) == nil, "\(other)")
            }
            #expect(store.installedVersion(Self.name, String(version.prefix(20))) == nil)
            #expect(try store.downloadedModels().map(\.version) == [version])
        }
    }

    // MARK: F7, the remaining unprotected checks

    /// (review-3 F7/V4) The completeness re-check after the lease: a version that was complete when it was chosen and
    /// is damaged just before the lease (as another process could) is not handed out; the store repairs it.
    @Test func aVersionDamagedJustBeforeTheLeaseIsNotHandedOut() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let first = hub.store()
            defer { hub.cleanUp(first) }
            _ = try await first.directory(for: Self.name)
            VersionLeases.shared.release(under: Self.layout(first).variantFolder)
            let damaged = Mutex(false)
            let store = hub.store(directory: first.directory, beforeLease: { folder in
                guard damaged.withLock({ done in defer { done = true }; return !done }) else { return }
                try? FileManager.default.removeItem(at: folder.appendingPathComponent("config.json"))
            })
            let before = hub.requests.count
            let folder = try await store.directory(for: Self.name)
            #expect(try Self.read(folder, "config.json") == FakeVariant().data("config.json").string)
            #expect(hub.requests.dropFirst(before).compactMap(hub.path(of:)).sorted() == ["config.json", "manifest.json"])
        }
    }

    /// (review-3 F7/V5) A version being deleted (another process holds the exclusive lock on its manifest) is not
    /// handed out: the store takes the locked path and asks the server, and gets the version once the deleter is gone.
    @Test func aVersionBeingDeletedIsNotHandedOut() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let first = hub.store()
            defer { hub.cleanUp(first) }
            _ = try await first.directory(for: Self.name)
            VersionLeases.shared.release(under: Self.layout(first).variantFolder)
            let deleter = Mutex<Int32?>(nil)
            let calls = Mutex(0)
            let store = hub.store(directory: first.directory, beforeLease: { folder in
                let call = calls.withLock { $0 += 1; return $0 }
                if call == 1 {
                    // Another process starts deleting the version: it holds the exclusive lock.
                    let manifest = folder.appendingPathComponent(ModelManifest.fileName)
                    let descriptor = open(manifest.path, O_RDONLY)
                    if descriptor >= 0, flock(descriptor, LOCK_EX | LOCK_NB) == 0 { deleter.withLock { $0 = descriptor } }
                } else if call >= 3, let descriptor = deleter.withLock({ $0 }) {
                    // It still holds the lock at the re-check under the variant lock (call 2), then gives up (the
                    // version is kept, its lease free again).
                    close(descriptor)
                    deleter.withLock { $0 = nil }
                }
            })
            let before = hub.requests.count
            let folder = try await store.directory(for: Self.name)
            #expect(deleter.withLock { $0 } == nil && calls.withLock { $0 } == 3)
            #expect(hub.requests.dropFirst(before).compactMap(hub.path(of:)) == ["manifest.json"], "the refusal sent it to the server")
            #expect(try Self.read(folder, "config.json") == FakeVariant().data("config.json").string)
        }
    }

    /// (review-3 F7/V8) A ref is replaced atomically: a reader that opened the old ref reads the old content whole,
    /// whatever the update writes.
    @Test func aRefIsReplacedAtomically() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let old = try await store.directory(for: Self.name)
            let reader = try FileHandle(forReadingFrom: Self.layout(store).ref("main"))
            defer { try? reader.close() }
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = Self.commit2
            #expect(try await store.update(Self.name))
            let seen = try JSONDecoder().decode(HuggingFaceModelStore.Ref.self, from: try reader.readToEnd() ?? Data())
            #expect(seen == HuggingFaceModelStore.Ref(revision: "main", version: old.lastPathComponent))
            #expect(store.readRef(Self.name)?.version != old.lastPathComponent)
        }
    }

    /// (review-3 F7/V9) A manifest-pinned store finds its version on disk with no request on the second call.
    @Test func aPinnedVersionOnDiskNeedsNoRequest() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let pin = SHA256.hash(data: hub.variant.manifest()).hexadecimal
            let store = hub.store(manifestSHA256: [Self.name: pin])
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let before = hub.requests.count
            #expect(try await store.directory(for: Self.name) == folder)
            #expect(hub.requests.count == before)
            let (offlineHub, offline) = Self.offline(store.directory, pin: [Self.name: pin])
            #expect(try await offline.directory(for: Self.name) == folder)
            #expect(offlineHub.requests.isEmpty)
        }
    }

    // MARK: F8

    /// (review-3 F8) A receipt keeps the most recent 32 commits.
    @Test func aReceiptKeepsTheMostRecentCommits() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let commits = (0 ..< 40).map { String(format: "%040x", $0 + 1) }
            for commit in commits { try store.record(Self.name, folder.lastPathComponent, commit: commit) }
            let receipt = try DownloadReceipt(contentsOf: folder.appendingPathComponent(DownloadReceipt.fileName))
            #expect(receipt.commits == Array(commits.suffix(32)))
        }
    }
}

extension Data {
    var string: String { String(decoding: self, as: UTF8.self) }
}
