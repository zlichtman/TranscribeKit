import CryptoKit
import Darwin
import Foundation
import Synchronization

/// An exclusive lock on one variant's downloads, held across processes: `flock` on a lock file. A store holds it
/// from before its last look at the disk until the version is installed and `current` written, so two processes
/// (two command-line runs, an app and a tool) never write the same partial or staged files.
///
/// `flock` locks belong to an open file, so two stores in one process that open the lock file separately also
/// exclude each other. The lock goes with the process: if it dies, the system releases it. The lock file itself is
/// never deleted by the store; if something else deletes or replaces it while it is held, the next taker would lock
/// another file, so every taker checks after locking that the path still names the file it locked, and starts again
/// if not.
final class VariantLock: Sendable {
    private let descriptor: Int32

    private init(descriptor: Int32) {
        self.descriptor = descriptor
    }

    deinit {
        flock(descriptor, LOCK_UN)
        close(descriptor)
    }

    /// Waits for the lock on `url` (creating the file), checking every 20 ms so that cancelling the calling task
    /// stops the wait (a blocking `flock` would hold a thread of the cooperative pool and ignore cancellation).
    static func acquire(_ url: URL) async throws -> VariantLock {
        while true {
            if let lock = try acquireNow(url, retrying: false) { return lock }
            try await Task.sleep(for: .milliseconds(20))
        }
    }

    /// The lock on `url` if no one holds it, else `nil`. With `retrying`, a lock found held is tried again for a
    /// moment (`LockRetry`), since this process may itself have released it just before.
    static func acquireNow(_ url: URL, retrying: Bool = true) throws -> VariantLock? {
        while true {
            let descriptor = try openFile(url)
            guard LockRetry.lock(descriptor, LOCK_EX, attempts: retrying ? LockRetry.attempts : 1) else {
                let error = errno
                close(descriptor)
                if error == EWOULDBLOCK || error == EINTR || error == 0 { return nil }
                throw StorageError(.lock, url)
            }
            if namesSameFile(descriptor, url) { return VariantLock(descriptor: descriptor) }
            // The file was deleted or replaced after it was opened: the lock is on a file no one else will find.
            flock(descriptor, LOCK_UN)
            close(descriptor)
        }
    }
}

/// Non-blocking `flock`s that tolerate a lock this process has itself just released.
///
/// On macOS a `flock` belongs to the open file, not to the descriptor. While any thread of the process launches a
/// child (Foundation's `Process`, `posix_spawn`), the child holds copies of all the parent's descriptors for a moment,
/// until it execs, so a lock this process has just closed can still be held; a non-blocking lock taken at once then
/// fails although no one uses the file. (Measured by the fourth review: 208 of 20,000 such locks failed with a thread
/// spawning processes, none without.) So a failed attempt is retried a few times over a short time before the lock
/// is taken to be held: long enough to outlast a spawn, too short to matter when another process really holds it.
/// The wait stops at once when the calling task is cancelled.
enum LockRetry {
    /// Attempts in all, and the pause between two of them: at most 80 ms of waiting.
    static let attempts = 5
    static let pause: useconds_t = 20_000

    /// `flock(descriptor, operation | LOCK_NB)`, tried up to `attempts` times while it fails because the lock is
    /// held. `false` leaves `errno` as the last attempt set it (0 if cancelled before an attempt failed otherwise).
    static func lock(_ descriptor: Int32, _ operation: Int32, attempts: Int = attempts) -> Bool {
        for attempt in 1 ... max(1, attempts) {
            if flock(descriptor, operation | LOCK_NB) == 0 { return true }
            guard errno == EWOULDBLOCK || errno == EINTR, attempt < attempts, !Task.isCancelled else { return false }
            usleep(pause)
        }
        return false
    }
}

/// The leases on installed versions. A process that is handed a version folder holds a shared `flock` on that
/// version's `manifest.json` (a file inside the folder that is never rewritten) until it exits, so that no process
/// deletes a version another one may be reading. A version is deleted only by whoever can take an exclusive,
/// non-blocking lock on that same file, and only while holding it. Because the locked file is part of the version,
/// deleting the store's other folders (`.downloads`) cannot defeat a lease.
///
/// One lease per version per process, kept in a process-wide table: a version handed out stays protected until the
/// process exits (or until the app removes the variant), so a long-running process keeps the old versions it used
/// until it restarts. `release(under:)` gives up this process's leases of a variant when the app itself removes it.
final class VersionLeases: Sendable {
    static let shared = VersionLeases()

    private struct Table {
        /// Open lease files by path, each holding a shared lock on the file the path named when it was taken.
        var held: [String: Int32] = [:]
        /// Leases on files a path no longer names (a repair put a new `manifest.json` there), kept until release:
        /// harmless, and closing them is not worth a separate rule.
        var replaced: [String: [Int32]] = [:]
    }

    private let table = Mutex(Table())

    /// Takes (or already holds) a shared lease on the version whose manifest is `manifest`. `false` when the file
    /// does not exist (the version is gone), someone holds the exclusive lock (it is being deleted), or the path no
    /// longer names the file locked.
    ///
    /// A lease already held counts only while the path still names the file it locked (device and inode): a repair
    /// replaces the folder, and so `manifest.json`, with identical bytes in a new file, and the lease must then be
    /// taken on the new file too, or the repaired version could be deleted while it is handed out.
    func take(_ manifest: URL) -> Bool {
        if let cached = table.withLock({ $0.held[manifest.path] }), namesSameFile(cached, manifest) { return true }
        guard let descriptor = openExisting(manifest) else { return false }
        guard LockRetry.lock(descriptor, LOCK_SH), namesSameFile(descriptor, manifest) else {
            close(descriptor)
            return false
        }
        table.withLock { table in
            if let previous = table.held[manifest.path] { table.replaced[manifest.path, default: []].append(previous) }
            table.held[manifest.path] = descriptor
        }
        return true
    }

    /// Gives up this process's leases on the files under `folder`, except those of `keep`.
    func release(under folder: URL, keeping keep: Set<String> = []) {
        let prefix = folder.path + "/"
        let released = table.withLock { table in
            let paths = Set(table.held.keys).union(table.replaced.keys).filter { $0.hasPrefix(prefix) && !keep.contains($0) }
            return paths.flatMap { path in
                [table.held.removeValue(forKey: path)].compactMap { $0 } + (table.replaced.removeValue(forKey: path) ?? [])
            }
        }
        for descriptor in released { close(descriptor) }
    }

    /// Runs `body` while holding the exclusive locks on every one of `manifests`, if no process holds a lease on any
    /// of them (this one included); returns whether it ran. A manifest that does not exist (`ENOENT`: an incomplete
    /// folder, which no one can have been handed) holds no lease; one that cannot be opened for another reason (too
    /// many open files, permissions) counts as in use, since its lease cannot be checked.
    static func whileUnused(_ manifests: [URL], _ body: () throws -> Void) rethrows -> Bool {
        var descriptors: [Int32] = []
        defer { for descriptor in descriptors { close(descriptor) } }
        for manifest in manifests {
            guard let descriptor = openExisting(manifest) else {
                if errno == ENOENT { continue }
                return false
            }
            descriptors.append(descriptor)
            guard LockRetry.lock(descriptor, LOCK_EX), namesSameFile(descriptor, manifest) else { return false }
        }
        try body()
        return true
    }

    /// The file at `url` opened for reading, or `nil` if it does not exist or cannot be opened (never created).
    private static func openExisting(_ url: URL) -> Int32? {
        let descriptor = url.withUnsafeFileSystemRepresentation { Darwin.open($0!, O_RDONLY | O_CLOEXEC) }
        return descriptor >= 0 ? descriptor : nil
    }

    private func openExisting(_ url: URL) -> Int32? { Self.openExisting(url) }
}

/// Opens (creating) the file at `url` for locking.
private func openFile(_ url: URL) throws -> Int32 {
    try createFolder(url.deletingLastPathComponent())
    let descriptor = url.withUnsafeFileSystemRepresentation { Darwin.open($0!, O_RDWR | O_CREAT | O_CLOEXEC, 0o644) }
    guard descriptor >= 0 else { throw StorageError(.lock, url) }
    return descriptor
}

/// Whether the path `url` still names the file open as `descriptor` (same device and inode).
private func namesSameFile(_ descriptor: Int32, _ url: URL) -> Bool {
    var open = stat()
    var named = stat()
    guard fstat(descriptor, &open) == 0,
          url.withUnsafeFileSystemRepresentation({ stat($0!, &named) }) == 0
    else { return false }
    return open.st_dev == named.st_dev && open.st_ino == named.st_ino
}

/// A file operation that failed, with the file's absolute URL; the store turns it into
/// `ModelDownloadError.storageFailed` with the path relative to its folder, or `insufficientSpace` when the disk is
/// full.
struct StorageError: Error {
    let operation: ModelDownloadError.StorageOperation
    let url: URL
    /// Whether it failed because the volume is full.
    let isOutOfSpace: Bool

    init(_ operation: ModelDownloadError.StorageOperation, _ url: URL, underlying: (any Error)? = nil) {
        self.operation = operation
        self.url = url
        isOutOfSpace = underlying.map(Self.isOutOfSpace) ?? (errno == ENOSPC)
    }

    /// `ENOSPC` however Foundation wraps it.
    static func isOutOfSpace(_ error: any Error) -> Bool {
        let error = error as NSError
        if error.domain == NSCocoaErrorDomain, error.code == NSFileWriteOutOfSpaceError { return true }
        if error.domain == NSPOSIXErrorDomain, error.code == Int(ENOSPC) { return true }
        if let underlying = error.userInfo[NSUnderlyingErrorKey] as? NSError { return isOutOfSpace(underlying) }
        return false
    }
}

/// Creates `url` and its parents if needed.
func createFolder(_ url: URL) throws {
    do {
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
    } catch {
        throw StorageError(.createFolder, url, underlying: error)
    }
}

/// The size and SHA-256 of the file at `url`, read from the disk after making its contents durable
/// (`F_BARRIERFSYNC`: written before anything written later, such as the receipt).
///
/// Memory stays constant whatever the file's size: the file is read with `read(2)` into one buffer of 8 MB that
/// is reused for every piece (reading into `Data` instead creates autoreleased storage that a long async job does
/// not drain, which grew the footprint by the size of the file). Checks for cancellation between pieces, and calls
/// `progress` with the bytes hashed so far after each piece.
func hashFileOnDisk(_ url: URL, progress: ((Int64) -> Void)? = nil) async throws -> (size: Int64, sha256: String) {
    let descriptor = url.withUnsafeFileSystemRepresentation { Darwin.open($0!, O_RDONLY | O_CLOEXEC) }
    guard descriptor >= 0 else { throw StorageError(.read, url) }
    defer { close(descriptor) }
    makeDurable(descriptor)
    let capacity = 8 << 20
    let buffer = UnsafeMutableRawBufferPointer.allocate(byteCount: capacity, alignment: 16)
    defer { buffer.deallocate() }
    var hasher = SHA256()
    var size: Int64 = 0
    while true {
        try Task.checkCancellation()
        let count = Darwin.read(descriptor, buffer.baseAddress, capacity)
        if count < 0 {
            if errno == EINTR { continue }
            throw StorageError(.read, url)
        }
        if count == 0 { break }
        hasher.update(bufferPointer: UnsafeRawBufferPointer(rebasing: buffer[0 ..< count]))
        size += Int64(count)
        progress?(size)
    }
    return (size, hasher.finalize().hexadecimal)
}

/// Asks the system to write the file's data before anything written after it (a barrier, much cheaper than
/// `F_FULLFSYNC`), falling back to `fsync` where the barrier is not supported.
func makeDurable(_ descriptor: Int32) {
    if fcntl(descriptor, F_BARRIERFSYNC) != 0 { fsync(descriptor) }
}

/// `makeDurable` for the file or folder at `url`.
func makeDurable(_ url: URL) {
    let descriptor = url.withUnsafeFileSystemRepresentation { Darwin.open($0!, O_RDONLY | O_CLOEXEC) }
    guard descriptor >= 0 else { return }
    makeDurable(descriptor)
    close(descriptor)
}

/// Writes `data` to `url` through a temporary file in the same folder, made durable, then renamed over it: readers
/// see the old contents or the new, never a mix.
func writeAtomically(_ data: Data, to url: URL) throws {
    let temporary = url.deletingLastPathComponent().appendingPathComponent(".\(url.lastPathComponent).\(UUID().uuidString)")
    do {
        try data.write(to: temporary)
        makeDurable(temporary)
        guard rename(temporary.path, url.path) == 0 else { throw StorageError(.move, url) }
    } catch let error as StorageError {
        try? FileManager.default.removeItem(at: temporary)
        throw error
    } catch {
        try? FileManager.default.removeItem(at: temporary)
        throw StorageError(.write, url, underlying: error)
    }
}

/// The size of the regular file at `url` (a symbolic link is not followed), or `nil`.
func regularFileSize(_ url: URL) -> Int64? {
    guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path),
          attributes[.type] as? FileAttributeType == .typeRegular
    else { return nil }
    return (attributes[.size] as? NSNumber)?.int64Value
}

/// The bytes of all regular files under `url` (0 if it does not exist).
func bytesOnDisk(under url: URL) -> Int64 {
    guard let enumerator = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey, .isRegularFileKey])
    else { return 0 }
    var total: Int64 = 0
    for case let file as URL in enumerator {
        let values = try? file.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
        if values?.isRegularFile == true { total += Int64(values?.fileSize ?? 0) }
    }
    return total
}

/// The names of the folders directly in `url` (hidden ones left out), or none.
func subfolders(of url: URL) -> [String] {
    ((try? FileManager.default.contentsOfDirectory(at: url, includingPropertiesForKeys: [.isDirectoryKey],
                                                   options: [.skipsHiddenFiles])) ?? [])
        .filter { (try? $0.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true }
        .map(\.lastPathComponent)
}

/// Marks `url` as not to be backed up (it can be downloaded again).
func excludeFromBackup(_ url: URL) {
    var url = url
    var values = URLResourceValues()
    values.isExcludedFromBackup = true
    try? url.setResourceValues(values)
}
