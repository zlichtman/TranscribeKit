import CryptoKit
import Darwin
import Foundation
import Synchronization
import Testing
@testable import TranscribeKit

/// Tests for a fourth round of findings: locks that look
/// held for a moment (G2), a repair's new manifest (G1), and the two unprotected checks (G4). Part of the "Model
/// download" suite.
extension ModelDownloadTests {
    /// Holds a `flock` on `url` through its own open file, as another holder would, until `release` or a delay.
    final class MomentaryHolder: Sendable {
        private let descriptor: Int32

        init(_ url: URL, _ operation: Int32 = LOCK_EX) throws {
            descriptor = open(url.path, O_RDONLY | O_CLOEXEC)
            guard descriptor >= 0, flock(descriptor, operation | LOCK_NB) == 0 else { throw CocoaError(.fileLocking) }
        }

        /// Releases the lock after `milliseconds`, on a thread of its own (a dispatch queue can lag behind by more than
        /// the retry window when many tests run at once).
        func release(after milliseconds: Int) {
            let descriptor = descriptor
            Thread.detachNewThread {
                usleep(useconds_t(milliseconds * 1000))
                close(descriptor)
            }
        }

        func release() { close(descriptor) }
    }

    // MARK: G2, a lock held only for a moment

    /// The retry itself, with the "still held" condition injected: a lock that is freed 5 ms after the
    /// first attempt is taken; one held throughout is refused after the bounded wait (a few attempts, at most about
    /// 80 ms), and at once when the task is cancelled.
    @Test func aLockHeldForAMomentIsTakenAndOneHeldThroughoutIsRefusedSoon() async throws {
        try await withTimeLimit {
            let folder = FakeHub.temporaryDirectory()
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            defer { try? FileManager.default.removeItem(at: folder) }
            let url = folder.appendingPathComponent("x")
            #expect(FileManager.default.createFile(atPath: url.path, contents: nil))

            let momentary = try MomentaryHolder(url)
            momentary.release(after: 5)
            let descriptor = open(url.path, O_RDONLY | O_CLOEXEC)
            defer { close(descriptor) }
            #expect(LockRetry.lock(descriptor, LOCK_SH), "a lock held for 5 ms was not taken")
            flock(descriptor, LOCK_UN)

            let held = try MomentaryHolder(url)
            defer { held.release() }
            let start = ContinuousClock.now
            #expect(!LockRetry.lock(descriptor, LOCK_SH))
            let waited = start.duration(to: .now)
            #expect(waited >= .milliseconds(60) && waited < .milliseconds(500), "waited \(waited)")

            let cancelled = Task {
                withUnsafeCurrentTask { $0?.cancel() }
                let start = ContinuousClock.now
                let taken = LockRetry.lock(descriptor, LOCK_SH)
                return (taken, start.duration(to: .now))
            }
            let (taken, cancelledWait) = await cancelled.value
            #expect(!taken && cancelledWait < .milliseconds(15), "a cancelled task waited \(cancelledWait)")
        }
    }

    /// Each place that takes a non-blocking lock this process may itself just have released retries:
    /// a lease, a deletion's exclusive lease, the variant lock, and a partial file. Each lock is held by another open
    /// file and freed 5 ms later.
    @Test func everyNonBlockingLockToleratesAMomentaryHolder() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let layout = Self.layout(store)
            let manifest = layout.manifest(folder.lastPathComponent)
            VersionLeases.shared.release(under: layout.variantFolder)

            // A lease.
            let deleter = try MomentaryHolder(manifest)
            deleter.release(after: 5)
            #expect(VersionLeases.shared.take(manifest), "the lease was refused")
            VersionLeases.shared.release(under: layout.variantFolder)

            // A deletion's exclusive lease.
            let reader = try MomentaryHolder(manifest, LOCK_SH)
            reader.release(after: 5)
            #expect(VersionLeases.whileUnused([manifest]) {}, "the version counted as in use")

            // The variant lock.
            let downloader = try MomentaryHolder(layout.lock)
            downloader.release(after: 5)
            #expect(try VariantLock.acquireNow(layout.lock) != nil, "the variant lock was refused")

            // A partial file: the next download of a changed file finds its partial file locked for a moment.
            hub.variant = hub.variant.replacing(FakeHub.bigFile, with: Data(repeating: 9, count: 300_000))
            hub.commit = Self.commit2
            let partial = Self.partial(store, hub)
            try FileManager.default.createDirectory(at: partial.deletingLastPathComponent(), withIntermediateDirectories: true)
            #expect(FileManager.default.createFile(atPath: partial.path, contents: nil))
            let writer = try MomentaryHolder(partial)
            writer.release(after: 5)
            #expect(try await store.update(Self.name))
        }
    }

    /// Keep the manifest locked for the entire first handout attempt, even on a busy machine.
    /// Release it when `finish()` retries so the second attempt can take the lease.
    @Test func aFreshVersionsLeaseRefusedForAMomentIsRetried() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let attempts = Mutex<(calls: Int, holder: MomentaryHolder?)>((0, nil))
            let store = hub.store(beforeLease: { folder in
                attempts.withLock { state in
                    state.calls += 1
                    if state.calls == 1 {
                        do {
                            state.holder = try MomentaryHolder(folder.appendingPathComponent(ModelManifest.fileName))
                        } catch {
                            Issue.record(error)
                        }
                    } else {
                        state.holder?.release()
                        state.holder = nil
                    }
                }
            })
            defer {
                attempts.withLock { $0.holder?.release() }
                hub.cleanUp(store)
            }
            let folder = try await store.directory(for: Self.name)
            #expect(attempts.withLock { $0.calls } >= 2, "the first lease was refused and tried again")
            #expect(try Data(contentsOf: folder.appendingPathComponent("config.json")) == hub.variant.data("config.json"))
        }
    }

    // MARK: G1, a repair's new manifest

    /// A repair replaces the version folder, and so its
    /// manifest, with identical bytes in new files; the version handed out again must be leased on the new manifest, so
    /// that a later update in the same process does not delete it.
    @Test func aRepairDoesNotLoseTheLease() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let folder = try await store.directory(for: Self.name)
            let manifest = folder.appendingPathComponent(ModelManifest.fileName)
            var before = stat()
            stat(manifest.path, &before)
            let handle = try FileHandle(forUpdating: folder.appendingPathComponent(FakeHub.bigFile))
            try handle.truncate(atOffset: 10)
            try handle.close()
            let repaired = try await store.directory(for: Self.name)
            var after = stat()
            stat(manifest.path, &after)
            #expect(repaired == folder && after.st_ino != before.st_ino, "the repair put a new manifest in place")
            let probe = open(manifest.path, O_RDONLY | O_CLOEXEC)
            #expect(flock(probe, LOCK_EX | LOCK_NB) != 0, "the repaired manifest carries no lease")
            close(probe)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = Self.commit2
            try await store.update(Self.name)
            #expect(FileManager.default.fileExists(atPath: repaired.path), "the version this process was handed was deleted")
        }
    }

    // MARK: G4, the two unprotected checks

    /// A ref counts only under the file name its own revision gives: a ref copied under another
    /// revision's name is ignored, so it neither resolves that revision nor keeps its version.
    @Test func aRefUnderAnotherNameIsIgnored() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            _ = try await store.directory(for: Self.name)
            let layout = Self.layout(store)
            try FileManager.default.copyItem(at: layout.ref("main"), to: layout.ref("beta"))
            #expect(store.refs(of: Self.name).map(\.revision) == ["main"])
            #expect(hub.store(directory: store.directory, revision: "beta").localCopy(Self.name) == nil)
        }
    }

    /// Only a manifest that does not exist counts as "no lease". One that cannot be opened for another reason (here
    /// unreadable; too many open files would do the same) counts as in use: the superseded version is kept, and
    /// deleted once its manifest can be opened again.
    @Test func aManifestThatCannotBeOpenedKeepsItsVersion() async throws {
        try await withTimeLimit {
            let hub = FakeHub()
            let store = hub.store()
            defer { hub.cleanUp(store) }
            let old = try await store.directory(for: Self.name)
            hub.variant = hub.variant.replacing("config.json", with: Data("{\"v\": 2}".utf8))
            hub.commit = Self.commit2
            try await store.update(Self.name)
            VersionLeases.shared.release(under: Self.layout(store).variantFolder)
            let manifest = old.appendingPathComponent(ModelManifest.fileName)
            try FileManager.default.setAttributes([.posixPermissions: 0], ofItemAtPath: manifest.path)
            try store.removeUnusedFiles()
            #expect(FileManager.default.fileExists(atPath: old.path), "a version whose lease could not be checked was deleted")
            try FileManager.default.setAttributes([.posixPermissions: 0o644], ofItemAtPath: manifest.path)
            try store.removeUnusedFiles()
            #expect(!FileManager.default.fileExists(atPath: old.path))
        }
    }

    // MARK: G2, under real spawning (opt-in stress)

    /// Spawns `/usr/bin/true` in a loop on a background thread until `stop` (a process spawner).
    final class Spawner: @unchecked Sendable {
        private let running = Mutex(true)
        private let done = DispatchSemaphore(value: 0)
        let count = Mutex(0)

        init() {
            Thread.detachNewThread { [self] in
                while running.withLock({ $0 }) {
                    let process = Process()
                    process.executableURL = URL(fileURLWithPath: "/usr/bin/true")
                    try? process.run()
                    process.waitUntilExit()
                    count.withLock { $0 += 1 }
                }
                done.signal()
            }
        }

        func stop() {
            running.withLock { $0 = false }
            done.wait()
        }
    }

    static let spawnStress = ProcessInfo.processInfo.environment["CTK_SPAWN_STRESS"] == "1"

    /// `aVersionBeingDeletedIsNotHandedOut`'s logic 600 times while a thread of this process
    /// launches processes. Opt-in with `CTK_SPAWN_STRESS=1`.
    @Test(.enabled(if: spawnStress, "set CTK_SPAWN_STRESS=1 to run the spawning stress loops"))
    func theDeleterHookLoopUnderSpawning() async throws {
        try await withTimeLimit(300, spawns: true) {
            let spawner = Spawner()
            defer { spawner.stop() }
            var outcomes: [String: Int] = [:]
            for _ in 0 ..< 600 {
                let hub = FakeHub()
                let first = hub.store()
                _ = try await first.directory(for: Self.name)
                VersionLeases.shared.release(under: Self.layout(first).variantFolder)
                let deleter = Mutex<Int32?>(nil)
                let calls = Mutex(0)
                let store = hub.store(directory: first.directory, beforeLease: { folder in
                    let call = calls.withLock { $0 += 1; return $0 }
                    if call == 1 {
                        let descriptor = open(folder.appendingPathComponent(ModelManifest.fileName).path, O_RDONLY | O_CLOEXEC)
                        if descriptor >= 0, flock(descriptor, LOCK_EX | LOCK_NB) == 0 { deleter.withLock { $0 = descriptor } }
                    } else if call >= 3, let descriptor = deleter.withLock({ $0 }) {
                        close(descriptor)
                        deleter.withLock { $0 = nil }
                    }
                })
                do {
                    _ = try await store.directory(for: Self.name)
                    outcomes["ok", default: 0] += 1
                } catch {
                    outcomes["\(error)", default: 0] += 1
                }
                VersionLeases.shared.release(under: Self.layout(first).variantFolder)
                hub.cleanUp(first)
            }
            print("spawn stress, deleter hook: \(outcomes), \(spawner.count.withLock { $0 }) processes spawned meanwhile")
            #expect(outcomes == ["ok": 600])
        }
    }

    /// `remove(_:)` right after this process was handed the version, 600 times while a thread of
    /// this process launches processes: never refused by this process's own just-released lease. Opt-in with
    /// `CTK_SPAWN_STRESS=1`.
    @Test(.enabled(if: spawnStress, "set CTK_SPAWN_STRESS=1 to run the spawning stress loops"))
    func removeUnderSpawning() async throws {
        try await withTimeLimit(300, spawns: true) {
            let spawner = Spawner()
            defer { spawner.stop() }
            let hub = FakeHub()
            var outcomes: [String: Int] = [:]
            for _ in 0 ..< 600 {
                let store = hub.store()
                _ = try await store.directory(for: Self.name)
                do {
                    try store.remove(Self.name)
                    outcomes["removed", default: 0] += 1
                } catch {
                    outcomes["\(error)", default: 0] += 1
                }
                hub.cleanUp(store)
            }
            print("spawn stress, remove: \(outcomes), \(spawner.count.withLock { $0 }) processes spawned meanwhile")
            #expect(outcomes == ["removed": 600])
        }
    }
}
