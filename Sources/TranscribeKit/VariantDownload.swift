import CryptoKit
import Darwin
import Foundation
import Synchronization

/// One download of one variant by `HuggingFaceModelStore`: under the variant's lock, the manifest, then the version it
/// names: found installed, or assembled from verified files and installed beside the other versions; then what the
/// store resolved is recorded (the version's receipt, and for a branch or tag its ref).
/// Runs inside `DownloadCoordinator`, so only one runs per variant folder in a process; the lock makes processes take
/// turns.
struct VariantDownload: Sendable {
    /// `.ifMissing` for `directory(for:)` (nothing to do if the version the store gives is installed once the lock is
    /// held); `.update` for `update(_:)` (ask the server, and resolve to its version).
    enum Mode: String, Sendable {
        case ifMissing, update
    }

    let store: HuggingFaceModelStore
    let name: String
    let mode: Mode

    /// Room kept free beyond the download itself: a tenth of the variant, at least 256 MB.
    static func spaceMargin(totalSize: Int64) -> Int64 { max(totalSize / 10, 256 << 20) }

    func run(report: @escaping DownloadCoordinator.Progress) async throws -> DownloadOutcome {
        try HuggingFaceModelStore.validate(repository: store.repository)
        try HuggingFaceModelStore.validate(name)
        guard HTTPClient.Origin.isAllowed(store.endpoint), let origin = HTTPClient.Origin(store.endpoint) else {
            throw ModelDownloadError.insecureURL(store.endpoint.withoutQuery)
        }
        guard !store.revision.isEmpty else {
            throw ModelDownloadError.revisionNotFound(repository: store.repository, revision: store.revision)
        }
        let layout = HuggingFaceModelStore.Layout(store: store, name: name)
        do {
            let lock = try await VariantLock.acquire(layout.lock)
            defer { withExtendedLifetime(lock) {} }
            return try await locked(layout, origin: origin, report: report)
        } catch let error as StorageError {
            throw self.error(for: error)
        }
    }

    /// The download, with the lock held.
    private func locked(_ layout: HuggingFaceModelStore.Layout, origin: HTTPClient.Origin,
                        report: @escaping DownloadCoordinator.Progress) async throws -> DownloadOutcome {
        // Another process (or job) may have installed the version while this one waited for the lock.
        let previous = store.localCopy(name)
        if mode == .ifMissing, let model = previous, let directory = store.handOut(model) {
            try store.record(name, model.version, commit: nil)
            return DownloadOutcome(directory: directory, changed: false)
        }
        let authorization = store.token.map { "Bearer \($0.value)" }

        // The manifest: the list of files, and the proof of what a complete folder holds.
        let manifestURL = fileURL(ModelManifest.fileName)
        let (response, manifestData) = try await retrying(path: nil) {
            let (response, data) = try await store.environment.client.data(
                for: URLRequest(url: manifestURL), origin: origin, authorization: authorization,
                maximumSize: ModelManifest.maximumSize)
            guard response.statusCode == 200 else { throw HTTPStatusError(response: response) }
            return (response, data)
        }
        let manifestSHA256 = SHA256.hash(data: manifestData).hexadecimal
        if let pinned = store.manifestSHA256[name], pinned != manifestSHA256 {
            throw ModelDownloadError.invalidManifest(.notThePinnedManifest(expected: pinned, actual: manifestSHA256))
        }
        let manifest = try ModelManifest(data: manifestData)
        guard manifest.variant == name else { throw ModelDownloadError.invalidManifest(.otherVariant(manifest.variant)) }
        // The files are fetched at the commit the manifest came from, so that a branch moving on during the
        // download cannot mix two versions (Hugging Face's own client does the same).
        let commit = response.value(forHTTPHeaderField: "X-Repo-Commit").flatMap { commit in
            ModelManifest.isLowercaseHex(commit, length: 40) ? commit : nil
        }
        // The version is the manifest's full SHA-256, compared in full wherever it is looked up or reused.
        let version = manifestSHA256
        let changed = previous?.version != version

        if store.installedVersion(name, version) != nil {
            try store.record(name, version, commit: commit)
            return try await finish(version, layout, changed: changed)
        }

        // A new version, or the repair of a damaged one to the same bytes.
        let progress = ProgressReporter(name: name, totalBytes: manifest.totalSize,
                                        interval: store.environment.progressInterval, report: report)
        try prepareStaging(layout, manifestData: manifestData)
        salvage(manifest, layout: layout)
        // Every file to be installed is hashed from the disk while the lock is held: the ones already staged (by an
        // earlier attempt, or copied from another version) now, the downloaded ones as each completes.
        var completed: Int64 = 0
        var verified: Int64 = 0
        var pending: [ModelManifest.File] = []
        for file in manifest.files {
            let staged = layout.staging.appendingPathComponent(file.path)
            guard regularFileSize(staged) == file.size else {
                try? FileManager.default.removeItem(at: staged)
                pending.append(file)
                continue
            }
            completed += file.size
            let base = verified
            progress.send(completed: completed, verified: base, file: file.path, force: true)
            if try await hashFileOnDisk(staged, progress: { progress.send(verified: base + $0, file: file.path, force: false) })
                .sha256 == file.sha256 {
                verified += file.size
            } else {
                completed -= file.size
                try? FileManager.default.removeItem(at: staged)
                pending.append(file)
            }
            progress.send(completed: completed, verified: verified, file: file.path, force: true)
        }
        try checkSpace(for: pending, layout: layout, totalSize: manifest.totalSize)

        progress.send(completed: completed, verified: verified, file: nil, force: true)
        for file in pending {
            let download = FileDownload(file: file, url: fileURL(file.path, revision: commit ?? store.revision),
                                        destination: layout.staging.appendingPathComponent(file.path),
                                        parts: layout.parts)
            let (base, verifiedBase) = (completed, verified)
            progress.send(completed: base, verified: verifiedBase, file: file.path, force: true)
            // The furthest this file has got on disk, and how far it had got when the current attempt started: an
            // attempt made progress only if it got further than any before (a server that keeps sending the same
            // short or wrong body must not reset the retry count forever).
            let reach = Mutex((furthest: Int64(0), atStart: Int64(0)))
            var restartedAfterMismatch = false
            while true {
                do {
                    try await retrying(path: file.path, remaining: { pendingBytes(pending, layout) },
                                       madeProgress: { reach.withLock { $0.furthest > $0.atStart } }) {
                        let onDisk = regularFileSize(download.partialURL) ?? 0
                        reach.withLock { $0.atStart = max($0.furthest, onDisk) }
                        try await download.run(
                            client: store.environment.client, origin: origin, authorization: authorization,
                            write: store.environment.write,
                            progress: { bytes in
                                reach.withLock { $0.furthest = max($0.furthest, bytes) }
                                progress.send(completed: base + bytes, file: file.path, force: false)
                            },
                            verified: { bytes in progress.send(verified: verifiedBase + bytes, file: file.path, force: false) })
                    }
                    break
                } catch let mismatch as FileDownload.MismatchAfterResume {
                    // The bytes from before the resume may be the bad ones: once more, from the first byte.
                    guard !restartedAfterMismatch else { throw mismatch.error }
                    restartedAfterMismatch = true
                }
            }
            completed += file.size
            verified += file.size
            progress.send(completed: completed, verified: verified, file: file.path, force: true)
        }

        let receipt = DownloadReceipt(repository: store.repository, variant: name, revision: store.revision,
                                      commits: [], revisions: [:], manifestSHA256: manifestSHA256,
                                      downloadedAt: Date())
        try install(layout, version: version, receipt: receipt)
        try store.record(name, version, commit: commit)
        progress.send(completed: manifest.totalSize, verified: manifest.totalSize, file: nil, force: true)
        return try await finish(version, layout, changed: changed)
    }

    /// Hands `version` out to this process (its lease), then deletes the superseded versions nobody uses. The version
    /// was just found complete under the variant lock, so a lease refused here is a lock held only for a moment (see
    /// `LockRetry`): it is tried again a few times before the download fails.
    private func finish(_ version: String, _ layout: HuggingFaceModelStore.Layout, changed: Bool) async throws -> DownloadOutcome {
        for attempt in 1 ... 5 {
            if let model = store.installedVersion(name, version), let directory = store.handOut(model) {
                try store.removeSupersededVersions(name)
                return DownloadOutcome(directory: directory, changed: changed)
            }
            if attempt < 5 { try await Task.sleep(for: .milliseconds(50)) }
        }
        throw StorageError(.lock, layout.manifest(version))
    }

    /// `<endpoint>/<repository>/resolve/<revision>/<name>/<path>`, each part percent-encoded (a revision such as
    /// `refs/pr/1` becomes one path component); the store's revision unless another is given.
    func fileURL(_ path: String, revision: String? = nil) -> URL {
        var url = store.endpoint
        for component in store.repository.split(separator: "/") { url.append(component: component) }
        url.append(component: "resolve")
        url.append(component: revision ?? store.revision)
        url.append(component: name)
        for component in path.split(separator: "/") { url.append(component: component) }
        return url
    }

    /// Makes the staging folder hold this manifest: a staging folder left by a download of another manifest (the
    /// branch moved on) is emptied first. Partial files are kept either way; they are named by their hash.
    private func prepareStaging(_ layout: HuggingFaceModelStore.Layout, manifestData: Data) throws {
        let manifestURL = layout.staging.appendingPathComponent(ModelManifest.fileName)
        if FileManager.default.fileExists(atPath: layout.staging.path),
           (try? Data(contentsOf: manifestURL)) != manifestData {
            try? FileManager.default.removeItem(at: layout.staging)
        }
        try createFolder(layout.staging)
        try createFolder(layout.parts)
        // The staging folder becomes a version folder; both can be downloaded again, so neither is backed up.
        for url in [layout.staging, layout.parts] { excludeFromBackup(url) }
        do {
            try manifestData.write(to: manifestURL, options: .atomic)
        } catch {
            throw StorageError(.write, manifestURL, underlying: error)
        }
        makeDurable(manifestURL)
    }

    /// Copies into staging, from the installed versions of the variant, every file the manifest lists whose size and
    /// SHA-256 one of them lists too (whatever its path), unless staging has it already. They are hashed from the
    /// disk before use like every other file. The copies are clones on APFS: instant, and taking no space until one
    /// side changes; the versions they come from are not modified.
    private func salvage(_ manifest: ModelManifest, layout: HuggingFaceModelStore.Layout) {
        var sources: [String: URL] = [:]
        for version in store.versionFolders(name) {
            let folder = layout.version(version)
            guard let (_, other) = HuggingFaceModelStore.verifiedReceipt(in: folder) else { continue }
            for file in other.files where sources[file.sha256] == nil {
                let url = folder.appendingPathComponent(file.path)
                if regularFileSize(url) == file.size { sources[file.sha256] = url }
            }
        }
        for file in manifest.files {
            let destination = layout.staging.appendingPathComponent(file.path)
            guard let source = sources[file.sha256], regularFileSize(destination) != file.size else { continue }
            try? FileManager.default.createDirectory(at: destination.deletingLastPathComponent(),
                                                     withIntermediateDirectories: true)
            try? FileManager.default.removeItem(at: destination)
            try? FileManager.default.copyItem(at: source, to: destination)
        }
    }

    /// The bytes still to fetch: the pending files' sizes, less what their partial files and staged copies hold.
    private func pendingBytes(_ pending: [ModelManifest.File], _ layout: HuggingFaceModelStore.Layout) -> Int64 {
        pending.reduce(0) { sum, file in
            let staged = regularFileSize(layout.staging.appendingPathComponent(file.path)) == file.size
            let partial = min(file.size, regularFileSize(layout.parts.appendingPathComponent(file.sha256 + ".part")) ?? 0)
            return sum + (staged ? 0 : file.size - partial)
        }
    }

    /// Free space for what is still to come, plus a margin.
    private func checkSpace(for pending: [ModelManifest.File], layout: HuggingFaceModelStore.Layout,
                            totalSize: Int64) throws {
        let required = pendingBytes(pending, layout) + Self.spaceMargin(totalSize: totalSize)
        let available: Int64
        do {
            available = try store.environment.availableCapacity(store.directory)
        } catch {
            throw ModelDownloadError.storageFailed(operation: .readFreeSpace, path: "")
        }
        guard available >= required else {
            throw ModelDownloadError.insufficientSpace(required: required, available: available)
        }
    }

    /// Writes the receipt into the staging folder (after every file's hash was checked from the disk) and installs
    /// the folder as `<variant folder>/<version>` in one step. A version folder already there is an incomplete or
    /// damaged copy of the same version: it is swapped out atomically (the repaired folder holds the same bytes) and
    /// deleted.
    private func install(_ layout: HuggingFaceModelStore.Layout, version: String, receipt: DownloadReceipt) throws {
        try receipt.write(to: layout.staging.appendingPathComponent(DownloadReceipt.fileName))
        makeDurable(layout.staging)
        try createFolder(layout.variantFolder)
        let target = layout.version(version)
        let exists = FileManager.default.fileExists(atPath: target.path)
        let status = layout.staging.withUnsafeFileSystemRepresentation { from in
            target.withUnsafeFileSystemRepresentation { to in
                renamex_np(from!, to!, exists ? UInt32(RENAME_SWAP) : UInt32(RENAME_EXCL))
            }
        }
        guard status == 0 else { throw StorageError(.move, target) }
        makeDurable(layout.variantFolder)
        // After a swap the staging path holds the damaged copy.
        if exists { try? FileManager.default.removeItem(at: layout.staging) }
        try? FileManager.default.removeItem(at: layout.parts)
    }

    /// Runs `attempt`, retrying transient failures (a dropped connection, a timeout, a short response, HTTP 408, 429
    /// and 5xx) after the environment's delays. The count of failures starts again after an attempt that
    /// `madeProgress`. Everything else is thrown at once, as a `ModelDownloadError`, `CancellationError` or
    /// `FileDownload.MismatchAfterResume`. `remaining` gives the bytes still to fetch, for the error of a full disk.
    private func retrying<T: Sendable>(path: String?, remaining: () -> Int64 = { 0 }, madeProgress: () -> Bool = { false },
                                       _ attempt: () async throws -> T) async throws -> T {
        let delays = store.environment.retryDelays
        var failures = 0
        while true {
            let finalError: ModelDownloadError
            do {
                return try await attempt()
            } catch is CancellationError {
                throw CancellationError()
            } catch let error as FileDownload.MismatchAfterResume {
                throw error
            } catch is FileDownload.RestartNeeded {
                // The partial file was discarded; try again at once, still counting toward the limit.
                guard failures < delays.count else { throw ModelDownloadError.transferFailed(.badServerResponse) }
                failures += 1
                continue
            } catch is FileDownload.Incomplete {
                finalError = .transferFailed(.networkConnectionLost)
            } catch let error as HTTPStatusError {
                guard Self.isTransient(statusCode: error.statusCode) else { throw self.error(for: error, path: path) }
                finalError = self.error(for: error, path: path)
            } catch let error as URLError {
                guard let transient = Self.transientError(error) else { throw Self.permanentError(error) }
                finalError = transient
            } catch let error as StorageError {
                throw self.error(for: error, remaining: remaining())
            } catch let error as ModelDownloadError {
                throw error
            }
            if madeProgress() { failures = 0 }
            guard failures < delays.count else { throw finalError }
            try await Task.sleep(for: delays[failures])
            failures += 1
        }
    }

    /// A full disk as `insufficientSpace` with the bytes still to fetch plus the margin, and no free-space figure (one
    /// read after the failure can be larger than what is needed, since the system frees purgeable space in its own
    /// time, which would make the message contradict itself); any other file failure as `storageFailed` with the
    /// path relative to the models folder.
    private func error(for error: StorageError, remaining: Int64 = 0) -> ModelDownloadError {
        guard error.isOutOfSpace else {
            return .storageFailed(operation: error.operation, path: store.relativePath(error.url))
        }
        return .insufficientSpace(required: remaining + Self.spaceMargin(totalSize: remaining), available: nil)
    }

    static func isTransient(statusCode: Int) -> Bool {
        statusCode == 408 || statusCode == 429 || (500 ..< 600).contains(statusCode)
    }

    /// The error to report if a transient transport failure persists; `nil` when it is not transient. A connection
    /// lost mid-transfer is transient (Wi-Fi coming back); a host that cannot be found or reached at all is reported
    /// at once, so that an app without network says so without waiting through the retries.
    static func transientError(_ error: URLError) -> ModelDownloadError? {
        switch error.code {
        case .networkConnectionLost: .offline
        case .timedOut, .badServerResponse, .resourceUnavailable, .secureConnectionFailed: .transferFailed(error.code)
        default: nil
        }
    }

    static func permanentError(_ error: URLError) -> ModelDownloadError {
        switch error.code {
        case .notConnectedToInternet, .dataNotAllowed, .internationalRoamingOff, .cannotConnectToHost, .cannotFindHost,
             .dnsLookupFailed:
            .offline
        case .dataLengthExceedsMaximum: .invalidManifest(.tooLarge)
        default: .transferFailed(error.code)
        }
    }

    /// What an HTTP status means for this download. `path` is the file requested, `nil` for the manifest.
    func error(for status: HTTPStatusError, path: String?) -> ModelDownloadError {
        let repository = store.repository
        switch (status.errorCode, status.statusCode) {
        case ("RevisionNotFound", _): return .revisionNotFound(repository: repository, revision: store.revision)
        case ("RepoNotFound", _): return .repositoryNotFound(repository: repository)
        case ("GatedRepo", _), (_, 401), (_, 403): return .accessDenied(repository: repository)
        case ("EntryNotFound", _), (_, 404):
            return path.map { .fileNotFound(path: $0) }
                ?? .modelNotFound(name: name, repository: repository, revision: store.revision)
        default: return .serverError(statusCode: status.statusCode)
        }
    }
}

/// Sends download progress at most once per interval (0.1 s), and whenever forced (a file's start and end). Keeps the bytes on disk
/// and the bytes verified, which the download raises as it goes.
private final class ProgressReporter: Sendable {
    private struct State {
        var lastSent: ContinuousClock.Instant?
        var completed: Int64 = 0
        var verified: Int64 = 0
        var file: String?
    }

    private let name: String
    private let totalBytes: Int64
    private let interval: Duration
    private let report: DownloadCoordinator.Progress
    private let state = Mutex(State())

    init(name: String, totalBytes: Int64, interval: Duration, report: @escaping DownloadCoordinator.Progress) {
        self.name = name
        self.totalBytes = totalBytes
        self.interval = interval
        self.report = report
    }

    /// Sets what is given, then reports if due (or `force`d).
    func send(completed: Int64? = nil, verified: Int64? = nil, file: String?, force: Bool) {
        let now = ContinuousClock.now
        let event: ModelDownloadProgress? = state.withLock { state in
            if let completed { state.completed = completed }
            if let verified { state.verified = verified }
            state.file = file
            guard force || state.lastSent.map({ $0.duration(to: now) >= interval }) ?? true else { return nil }
            state.lastSent = now
            return ModelDownloadProgress(name: name, completedBytes: state.completed, verifiedBytes: state.verified,
                                         totalBytes: totalBytes, currentFile: file)
        }
        if let event { report(event) }
    }
}
