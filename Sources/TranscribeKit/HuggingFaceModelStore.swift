import CryptoKit
import Foundation

/// Models downloaded from a Hugging Face repository on first use, then loaded from disk with no network.
///
/// The repository holds one folder per variant as `python -m ctk.package` writes it, each with a `manifest.json`
/// that lists every file with its size and SHA-256 (docs/model-download.md).
///
/// On disk, every downloaded version of a variant is a folder of its own,
/// `<directory>/<owner>--<name>/<variant>/<version>/`, where `<version>` is the SHA-256 (64 hexadecimal digits) of
/// the version's `manifest.json`. The contents of a version's files never change once it is installed: a repair may
/// replace a damaged folder with identical bytes, and the receipt is rewritten when a commit or revision is recorded.
/// A folder handed to a caller therefore keeps its files for as long as the caller reads them, also while an update
/// installs another version beside it.
///
/// Which version `directory(for:)` gives, with no network when it is on disk. Only a full commit hash and a manifest
/// pin are exact; a tag is treated like a branch.
/// - with a pinned manifest (`manifestSHA256` for that variant): that version;
/// - with a full commit hash as `revision`: the version whose receipt lists that commit (if none does, one request
///   asks the server for the commit's manifest; files are downloaded only if no installed version has it). Another
///   commit's files are never returned, and without network the error is `offline`;
/// - with a branch or tag (`"main"`): the version this revision's ref names (`<variant>/refs/`), the one it resolved
///   to at first use. It moves only when the app calls `update(_:progress:)` on a store of the same revision. Each
///   branch or tag has a ref of its own, and a pinned store never reads or writes one.
///
/// A missing version is downloaded: the manifest, then every file it lists, at the commit the manifest came from,
/// into a staging folder; each file's SHA-256 is computed from the disk; the folder is installed in one step. Files
/// identical to those of an installed version are copied from it (APFS clones) and re-hashed, not downloaded. An
/// interrupted download resumes where it stopped. Concurrent requests for one variant in a process share one
/// download; across processes, a lock file makes them take turns.
///
/// "Complete" means: the version folder holds the receipt that the store writes only after it has verified the
/// SHA-256 of every file from the disk, for this repository and variant; the receipt's manifest hash is the folder's
/// name and matches `manifest.json`; and every listed file exists with its listed size. That check reads two small
/// files and the sizes of about twenty files, about a millisecond; it does not re-hash gigabytes. A file removed or
/// truncated afterwards fails it, and the next call repairs the version to the same bytes. A file damaged without a
/// change of size is not noticed until Core ML fails to load it; `remove(_:)` then clears the variant.
///
/// Old versions. A process that is handed a version keeps a shared lease on it until it exits (so a long-running
/// process keeps the old versions it used until it restarts). A version installed only for branches or tags, that no
/// ref names any more, is deleted when no process holds a lease on it, at the next install or update and in
/// `removeUnusedFiles()`, not at once. A version handed to a pinned store is never deleted automatically, since a
/// pinned app that is not running still wants it: it goes with `remove(_:)`, or with `removeOtherVersions(of:)`.
///
/// The manifest is trusted because it comes over TLS from the endpoint and the repository's owner is trusted; the
/// SHA-256 values protect against damage, not against a malicious repository or mirror. An app that wants the exact
/// files it was tested with pins each variant's manifest SHA-256 (`manifestSHA256`).
///
/// ```swift
/// let store = HuggingFaceModelStore(repository: "OWNER/NAME", revision: "<commit>")
/// let transcriber = try await Transcriber(model: "nano-fp16", store: store)
/// ```
public struct HuggingFaceModelStore: ModelStore {
    /// The repository, `"owner/name"`.
    public let repository: String
    /// A branch, a tag, or a full commit hash (40 hexadecimal digits), which pins the files exactly.
    public let revision: String
    /// The models folder: one folder per repository, `<owner>--<name>`.
    public let directory: URL
    /// The server, `https://huggingface.co` unless a mirror or a test server is given.
    public let endpoint: URL
    /// The SHA-256 each variant's `manifest.json` must have, by variant name, for variants the app pins; others
    /// follow `revision`.
    public let manifestSHA256: [String: String]

    let token: AccessToken?
    let environment: Environment

    /// - Parameters:
    ///   - repository: the Hugging Face repository holding the variant folders, `"owner/name"`: letters, digits,
    ///     `.`, `_` and `-` in each part, not starting with `.`, without `--`. Every call checks it and throws
    ///     `ModelDownloadError.invalidRepositoryName` for another value.
    ///   - revision: a branch, a tag or a full commit hash. Only a full commit hash pins the files; a branch or tag
    ///     is resolved when a variant is first used and when `update(_:progress:)` is called, never otherwise.
    ///   - directory: the models folder; `defaultDirectory` unless given.
    ///   - endpoint: the server. It must be HTTPS; plain HTTP is accepted only for the loopback interface (tests).
    ///   - token: a Hugging Face access token, for a private or gated repository. It is sent only to `endpoint`'s
    ///     own origin, never to the content servers it redirects to, and never appears in errors or descriptions.
    ///   - manifestSHA256: pins variants to exact manifests, and so to the exact files they list (each by SHA-256),
    ///     by variant name: a manifest with another hash is refused, and the pinned version on disk is found with
    ///     no network. Use it when the app ships knowing which files it was tested with.
    public init(repository: String, revision: String = "main", directory: URL = Self.defaultDirectory,
                endpoint: URL = URL(string: "https://huggingface.co")!, token: String? = nil,
                manifestSHA256: [String: String] = [:]) {
        self.init(repository: repository, revision: revision, directory: directory, endpoint: endpoint, token: token,
                  manifestSHA256: manifestSHA256, environment: .standard)
    }

    init(repository: String, revision: String, directory: URL, endpoint: URL, token: String?,
         manifestSHA256: [String: String] = [:], environment: Environment) {
        self.repository = repository
        self.revision = revision
        self.directory = directory
        self.endpoint = endpoint
        self.manifestSHA256 = manifestSHA256.mapValues { $0.lowercased() }
        self.token = token.map(AccessToken.init)
        self.environment = environment
    }

    /// `Application Support/TranscribeKit/Models` in the user's (on iOS and in a sandbox, the app's) Library.
    ///
    /// Not Caches: iOS deletes caches when storage runs low, even while the app is not running, which would turn
    /// the next transcription into a download of up to several gigabytes at an unforeseen moment. The versions are
    /// excluded from device backups (`isExcludedFromBackup`), since they can be downloaded again. Apps should offer
    /// `remove(_:)` to give the space back.
    public static var defaultDirectory: URL {
        URL.applicationSupportDirectory.appending(path: "TranscribeKit/Models", directoryHint: .isDirectory)
    }

    /// This repository's folder in `directory`: `<owner>--<name>`. Meaningful only for a valid repository name.
    public var repositoryDirectory: URL {
        directory.appendingPathComponent(repository.replacingOccurrences(of: "/", with: "--"), isDirectory: true)
    }

    public func directory(for name: String) async throws -> URL {
        try await directory(for: name, progress: nil)
    }

    /// The folder of variant `name` (a version folder, whose files never change), downloading it first if it is not
    /// on disk (see the type's documentation for which version that is). Call it ahead of time to download a model
    /// before it is needed.
    ///
    /// `progress` is called while downloading and verifying, at most about ten times a second and at each file's
    /// start and end, on the download's thread; it must return quickly. It is never called when the version is
    /// already on disk. Cancelling the calling task stops this caller's wait at once, and the download when no
    /// other caller waits for it; the bytes already received are kept for the next attempt.
    ///
    /// - Throws: `ModelDownloadError` (no network, repository, revision or variant not found, access denied, a
    ///   damaged file, not enough space, ...), or `CancellationError`.
    public func directory(for name: String, progress: (@Sendable (ModelDownloadProgress) -> Void)?) async throws -> URL {
        try Self.validate(repository: repository)
        try Self.validate(name)
        if let model = localCopy(name), let directory = handOut(model) {
            settle(model)
            return directory
        }
        return try await run(.ifMissing, name, progress: progress).directory
    }

    /// Asks the server for variant `name` at the store's revision and, if that is not the version this store gives,
    /// installs it beside the others (downloading only the files that changed); for a branch or tag, it then becomes
    /// what that revision's ref names. Returns whether the version this store gives changed. Folders already handed
    /// out are not touched; a superseded version is deleted at the next install, update or `removeUnusedFiles()` once
    /// no process uses it.
    ///
    /// This is the only call that looks for a newer revision: a branch such as `"main"` moves on disk only when the
    /// app calls it.
    /// - Throws: as `directory(for:progress:)`.
    @discardableResult
    public func update(_ name: String, progress: (@Sendable (ModelDownloadProgress) -> Void)? = nil) async throws -> Bool {
        try Self.validate(repository: repository)
        try Self.validate(name)
        return try await run(.update, name, progress: progress).changed
    }

    private func run(_ mode: VariantDownload.Mode, _ name: String,
                     progress: (@Sendable (ModelDownloadProgress) -> Void)?) async throws -> DownloadOutcome {
        let job = VariantDownload(store: self, name: name, mode: mode)
        let pin = manifestSHA256[name] ?? "-"
        return try await environment.coordinator.run(
            key: coordinationKey(name), identity: "\(mode) \(repository.lowercased()) \(revision) \(pin)",
            progress: progress) { report in
            try await job.run(report: report)
        }
    }

    /// One installed, complete version of a variant.
    public struct DownloadedModel: Sendable, Hashable, Identifiable {
        /// The variant's name, which `directory(for:)` takes.
        public let name: String
        /// The version: the SHA-256 of its manifest.
        public let version: String
        /// Its folder, which `Transcriber(modelDirectory:)` and `ModelDescription(directory:)` take.
        public let directory: URL
        /// Whether it is the version this store gives for the variant without network.
        public let isCurrent: Bool
        /// Whether a pinned store (by commit or manifest) was handed it (its marker `<variant>/pins/<version>` exists);
        /// such a version is never deleted automatically.
        public let isPinned: Bool
        /// Bytes of its files (the manifest's total).
        public let size: Int64
        /// The repository it was downloaded from.
        public let repository: String
        /// The revision the store asked for when it was downloaded.
        public let revision: String
        /// The branches and tags that resolved to it.
        public let revisions: [String]
        /// The commits known to have this manifest, as the server reported them (the most recent few dozen).
        public let commits: [String]
        /// The SHA-256 of its `manifest.json` (the value for `manifestSHA256` to pin exactly these files).
        public var manifestSHA256: String { version }
        public let downloadedAt: Date
        /// When each branch or tag last resolved to it.
        let resolvedAt: [String: Date]

        public var id: URL { directory }
    }

    /// The complete versions of this repository's variants on disk, sorted by name, the one this store gives first.
    /// Makes no network request.
    /// - Throws: `ModelDownloadError.invalidRepositoryName`.
    public func downloadedModels() throws -> [DownloadedModel] {
        try Self.validate(repository: repository)
        return variantNames().flatMap { name in
            let current = localCopy(name)?.version
            return installedVersions(name).map { $0.with(isCurrent: $0.version == current) }
        }
        .sorted { ($0.name.lowercased(), $0.isCurrent ? 0 : 1, $0.version) < ($1.name.lowercased(), $1.isCurrent ? 0 : 1, $1.version) }
    }

    /// What an unfinished download of a variant left on disk: verified files waiting in staging, partial files, or
    /// a damaged copy that a crash kept from being deleted after a repair.
    public struct UnfinishedDownload: Sendable, Hashable, Identifiable {
        public let name: String
        /// Bytes on disk.
        public let size: Int64
        public var id: String { name }
    }

    /// The unfinished downloads of this repository, sorted by name. A later download of the same variant resumes from
    /// them; `removeUnusedFiles()` deletes them.
    /// - Throws: `ModelDownloadError.invalidRepositoryName`.
    public func unfinishedDownloads() throws -> [UnfinishedDownload] {
        try Self.validate(repository: repository)
        let layout = Layout(store: self, name: "_")
        let names = Set(subfolders(of: layout.stagingRoot) + subfolders(of: layout.partsRoot))
        return names.filter { (try? Self.validate($0)) != nil }.map { name in
            let layout = Layout(store: self, name: name)
            return UnfinishedDownload(name: name, size: bytesOnDisk(under: layout.staging) + bytesOnDisk(under: layout.parts))
        }
        .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// Deletes, for this repository, what unfinished downloads left, and the versions installed only for branches or
    /// tags that no ref names any more and that no process uses (this one included). Versions handed to a pinned
    /// store are kept (see `removeOtherVersions(of:)`). Variants being downloaded now (in any process) are skipped.
    /// - Throws: `ModelDownloadError.invalidRepositoryName`, or `.storageFailed` when a folder cannot be deleted.
    public func removeUnusedFiles() throws {
        try Self.validate(repository: repository)
        let names = Set(variantNames() + (try unfinishedDownloads()).map(\.name))
        for name in names {
            let layout = Layout(store: self, name: name)
            guard let lock = try lockNow(layout) else { continue }
            try withExtendedLifetime(lock) {
                try delete([layout.staging, layout.parts])
                try removeSupersededVersions(name)
            }
        }
    }

    /// Deletes every version of variant `name` except the one this store gives for it without network, including
    /// versions pinned by earlier releases of the app, and skipping versions another process uses. This process's own
    /// use of the other versions does not stop it (a `Transcriber` that loaded one keeps working). Nothing is deleted
    /// if this store gives no version on disk.
    ///
    /// An app that owns its models folder, as every iOS app does, calls it after a successful load to reclaim the
    /// versions earlier releases of the app pinned.
    /// - Throws: `ModelDownloadError.invalidRepositoryName`, `.invalidModelName`, `.downloadInProgress` when it is
    ///   being downloaded, or `.storageFailed` when a folder cannot be deleted.
    public func removeOtherVersions(of name: String) throws {
        try Self.validate(repository: repository)
        try Self.validate(name)
        let layout = Layout(store: self, name: name)
        guard !environment.coordinator.isRunning(coordinationKey(name)), let lock = try lockNow(layout) else {
            throw ModelDownloadError.downloadInProgress(name: name)
        }
        try withExtendedLifetime(lock) {
            guard let keep = localCopy(name)?.version else { return }
            VersionLeases.shared.release(under: layout.variantFolder,
                                         keeping: [layout.manifest(keep).path])
            for version in versionFolders(name) where version != keep {
                _ = try VersionLeases.whileUnused([layout.manifest(version)]) {
                    try delete([layout.version(version), layout.pin(version)])
                }
            }
            try removeRefs(of: name, except: Set(versionFolders(name)))
        }
    }

    /// Deletes every version of variant `name` of this repository, its refs, and anything left of an unfinished
    /// download of it. Nothing happens if there is none. This process's own use does not stop it (the app asked for
    /// it; a `Transcriber` that already loaded it keeps working, though a load still in progress may fail); another
    /// process's use does.
    /// - Throws: `ModelDownloadError.invalidRepositoryName`, `.invalidModelName`, `.downloadInProgress` when it is
    ///   being downloaded (in this or another process), `.modelInUse` when another process uses a version of it, or
    ///   `.storageFailed` when a file cannot be deleted.
    public func remove(_ name: String) throws {
        try Self.validate(repository: repository)
        try Self.validate(name)
        let layout = Layout(store: self, name: name)
        guard !environment.coordinator.isRunning(coordinationKey(name)), let lock = try lockNow(layout) else {
            throw ModelDownloadError.downloadInProgress(name: name)
        }
        try withExtendedLifetime(lock) {
            VersionLeases.shared.release(under: layout.variantFolder)
            let removed = try VersionLeases.whileUnused(versionFolders(name).map(layout.manifest)) {
                try delete([layout.variantFolder, layout.staging, layout.parts])
            }
            guard removed else { throw ModelDownloadError.modelInUse(name: name) }
        }
    }

    // MARK: Versions on disk

    /// Whether this store is exact for variant `name` (a manifest pin, or a full commit hash), and so never reads or
    /// writes a ref.
    func isPinned(_ name: String) -> Bool {
        manifestSHA256[name] != nil || Self.isCommit(revision)
    }

    /// The version `directory(for:)` would give without network, if it is installed and complete.
    func localCopy(_ name: String) -> DownloadedModel? {
        if let pinned = manifestSHA256[name] {
            return installedVersion(name, pinned)
        }
        if Self.isCommit(revision) {
            return installedVersions(name).filter { $0.commits.contains(revision) }.max { $0.downloadedAt < $1.downloadedAt }
        }
        if let ref = readRef(name), ref.revision == revision, let model = installedVersion(name, ref.version) {
            return model
        }
        // No usable ref (a crash before it was written, or it was deleted or damaged): the complete version most
        // recently resolved for this revision.
        return installedVersions(name)
            .compactMap { model in model.resolvedAt[revision].map { (model, $0) } }
            .max { $0.1 < $1.1 }?.0
    }

    /// Takes this process's lease on `model`'s version, then checks it is still complete; its folder, or `nil` if it
    /// is being deleted, gone, or no longer complete. A pinned store then marks the version pinned
    /// (`<variant>/pins/<version>`) before returning it.
    ///
    /// The marker needs no variant lock: it is created while this process holds its shared lease, and a deleter
    /// checks for it only after taking the exclusive lease. Either the deleter got the exclusive lease first (then
    /// this lease is refused and the caller takes the download path), or this lease came first (then the deleter is
    /// refused while this process runs, and finds the marker afterwards). No order deletes a version a pinned store was
    /// handed.
    func handOut(_ model: DownloadedModel) -> URL? {
        let layout = Layout(store: self, name: model.name)
        environment.beforeLease?(model.directory)
        guard VersionLeases.shared.take(layout.manifest(model.version)),
              let directory = installedVersion(model.name, model.version)?.directory
        else { return nil }
        if isPinned(model.name), !markPinned(layout, model.version) { return nil }
        return directory
    }

    /// Creates the pinned marker of `version` (an empty file; idempotent, atomic, no lock needed). `false` if it
    /// cannot be created, in which case the version is not handed out as pinned.
    private func markPinned(_ layout: Layout, _ version: String) -> Bool {
        let marker = layout.pin(version)
        guard (try? createFolder(layout.pins)) != nil else { return false }
        let descriptor = marker.withUnsafeFileSystemRepresentation { open($0!, O_WRONLY | O_CREAT | O_CLOEXEC, 0o644) }
        guard descriptor >= 0 else { return false }
        close(descriptor)
        return true
    }

    /// The bookkeeping of a version found on disk with no network by a branch or tag store: a missing or stale ref is
    /// rewritten. Done only if the variant lock is free at once, so that a local-first call never waits for another
    /// download; otherwise left for the next call (the ref is only a cache of what the receipts say). A pinned store
    /// needs none: `handOut` already marked the version pinned.
    func settle(_ model: DownloadedModel) {
        guard !isPinned(model.name), readRef(model.name)?.version != model.version else { return }
        guard let lock = try? VariantLock.acquireNow(Layout(store: self, name: model.name).lock, retrying: false) else { return }
        withExtendedLifetime(lock) {
            try? record(model.name, model.version, commit: nil)
        }
    }

    /// Records under the variant lock that this store resolved `version`: in its receipt, the commit (the most recent
    /// few dozen are kept) and, for a branch or tag store, the revision; and, for a branch or tag, the revision's ref.
    /// (A pinned store's mark is the marker `handOut` creates.)
    func record(_ name: String, _ version: String, commit: String?) throws {
        let layout = Layout(store: self, name: name)
        let url = layout.version(version).appendingPathComponent(DownloadReceipt.fileName)
        guard var receipt = try? DownloadReceipt(contentsOf: url) else { return }
        let before = receipt
        let commits = [commit, Self.isCommit(revision) ? revision : nil].compactMap { $0 }
        receipt.commits = Array((receipt.commits.filter { !commits.contains($0) } + commits).suffix(DownloadReceipt.maximumCommits))
        if !isPinned(name) {
            receipt.revisions[revision] = Date()
        }
        if receipt != before { try receipt.write(to: url) }
        if !isPinned(name) {
            try writeRef(name, version)
        }
    }

    /// The complete versions of variant `name`.
    func installedVersions(_ name: String) -> [DownloadedModel] {
        versionFolders(name).compactMap { installedVersion(name, $0) }
    }

    /// The names of the version folders of variant `name` (64 hexadecimal digits), complete or not.
    func versionFolders(_ name: String) -> [String] {
        subfolders(of: Layout(store: self, name: name).variantFolder).filter(Self.isVersion)
    }

    /// Version `version` of variant `name` if it is installed and complete: its receipt's full manifest hash must be
    /// the folder's name.
    func installedVersion(_ name: String, _ version: String) -> DownloadedModel? {
        guard Self.isVersion(version) else { return nil }
        let folder = Layout(store: self, name: name).version(version)
        guard let (receipt, manifest) = Self.verifiedReceipt(in: folder),
              receipt.manifestSHA256 == version,
              receipt.repository.lowercased() == repository.lowercased(),
              receipt.variant.lowercased() == name.lowercased(),
              manifest.files.allSatisfy({ regularFileSize(folder.appendingPathComponent($0.path)) == $0.size })
        else { return nil }
        return DownloadedModel(name: name, version: version, directory: folder, isCurrent: false,
                               isPinned: FileManager.default.fileExists(atPath: Layout(store: self, name: name).pin(version).path),
                               size: manifest.totalSize, repository: receipt.repository, revision: receipt.revision,
                               revisions: receipt.revisions.keys.sorted(), commits: receipt.commits,
                               downloadedAt: receipt.downloadedAt, resolvedAt: receipt.revisions)
    }

    /// Deletes the versions of `name` that no ref names, that no process uses, and that no pinned store was handed.
    /// Call with the variant lock held. The pinned marker is checked only once the exclusive lease is held (see
    /// `handOut` for why that order leaves no window).
    func removeSupersededVersions(_ name: String) throws {
        let layout = Layout(store: self, name: name)
        let named = Set(refs(of: name).map(\.version))
        for version in versionFolders(name) where !named.contains(version) {
            _ = try VersionLeases.whileUnused([layout.manifest(version)]) {
                guard !FileManager.default.fileExists(atPath: layout.pin(version).path) else { return }
                try delete([layout.version(version)])
            }
        }
    }

    // MARK: Refs

    /// What a branch or tag resolved to: `<variant>/refs/<SHA-256 of the revision>`, holding the revision itself (so
    /// that a reader can check it) and the version.
    struct Ref: Codable, Equatable {
        let revision: String
        let version: String
    }

    /// This store's revision's ref of variant `name`, if it is readable and names a version.
    func readRef(_ name: String) -> Ref? {
        let url = Layout(store: self, name: name).ref(revision)
        guard let data = try? Data(contentsOf: url), data.count < 4096,
              let ref = try? JSONDecoder().decode(Ref.self, from: data), Self.isVersion(ref.version)
        else { return nil }
        return ref
    }

    /// Makes this store's revision's ref name `version` (atomically: readers see the old ref or the new).
    func writeRef(_ name: String, _ version: String) throws {
        let layout = Layout(store: self, name: name)
        try createFolder(layout.refs)
        let data = try JSONEncoder().encode(Ref(revision: revision, version: version))
        try writeAtomically(data, to: layout.ref(revision))
    }

    /// Every readable ref of variant `name`, whichever revision.
    func refs(of name: String) -> [Ref] {
        let folder = Layout(store: self, name: name).refs
        let files = (try? FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil,
                                                                  options: [.skipsHiddenFiles])) ?? []
        return files.compactMap { url in
            guard let data = try? Data(contentsOf: url), data.count < 4096,
                  let ref = try? JSONDecoder().decode(Ref.self, from: data),
                  url.lastPathComponent == Layout.refFileName(ref.revision)
            else { return nil }
            return ref
        }
    }

    /// Deletes the refs of `name` that name a version not in `versions`.
    private func removeRefs(of name: String, except versions: Set<String>) throws {
        let layout = Layout(store: self, name: name)
        for ref in refs(of: name) where !versions.contains(ref.version) {
            try delete([layout.ref(ref.revision)])
        }
    }

    // MARK: Names

    /// The receipt in `folder` and the manifest it vouches for, if both are readable and the manifest's hash is the
    /// receipt's.
    static func verifiedReceipt(in folder: URL) -> (DownloadReceipt, ModelManifest)? {
        guard let receipt = try? DownloadReceipt(contentsOf: folder.appendingPathComponent(DownloadReceipt.fileName)),
              let data = try? Data(contentsOf: folder.appendingPathComponent(ModelManifest.fileName)),
              SHA256.hash(data: data).hexadecimal == receipt.manifestSHA256,
              let manifest = try? ModelManifest(data: data)
        else { return nil }
        return (receipt, manifest)
    }

    /// A version folder name: the full SHA-256 of a manifest, 64 lowercase hexadecimal digits.
    static func isVersion(_ text: String) -> Bool { ModelManifest.isSHA256(text) }

    /// Whether `revision` is a full commit hash, which pins the files.
    static func isCommit(_ revision: String) -> Bool { ModelManifest.isLowercaseHex(revision, length: 40) }

    /// A variant name: letters, digits, `.`, `_` and `-`, not starting with `.`.
    static func validate(_ name: String) throws(ModelDownloadError) {
        guard isNamePart(name) else { throw .invalidModelName(name) }
    }

    /// A repository name: `owner/name`, each part letters, digits, `.`, `_` and `-`, not starting with `.`, without
    /// `--` (so that the folder `<owner>--<name>` maps back to one repository).
    static func validate(repository: String) throws(ModelDownloadError) {
        let parts = repository.split(separator: "/", omittingEmptySubsequences: false)
        guard parts.count == 2, parts.allSatisfy({ isNamePart(String($0)) && !$0.contains("--") }) else {
            throw .invalidRepositoryName(repository)
        }
    }

    private static func isNamePart(_ text: String) -> Bool {
        guard let first = text.unicodeScalars.first, first != "." else { return false }
        return text.unicodeScalars.allSatisfy { $0.isASCII && (CharacterSet.alphanumerics.contains($0) || "._-".unicodeScalars.contains($0)) }
    }

    /// The variant folders of this repository.
    private func variantNames() -> [String] {
        subfolders(of: repositoryDirectory).filter { (try? Self.validate($0)) != nil }
    }

    /// The key under which downloads of `name` are coordinated in this process: the variant folder, lowercased
    /// because the default volumes do not tell `NANO-FP16` from `nano-fp16`.
    private func coordinationKey(_ name: String) -> String {
        Layout(store: self, name: name).variantFolder.standardizedFileURL.path.lowercased()
    }

    private func lockNow(_ layout: Layout) throws -> VariantLock? {
        do {
            return try VariantLock.acquireNow(layout.lock)
        } catch let error as StorageError {
            throw ModelDownloadError.storageFailed(operation: error.operation, path: relativePath(error.url))
        }
    }

    func delete(_ urls: [URL]) throws {
        for url in urls where FileManager.default.fileExists(atPath: url.path) {
            do {
                try FileManager.default.removeItem(at: url)
            } catch {
                throw ModelDownloadError.storageFailed(operation: .remove, path: relativePath(url))
            }
        }
    }

    /// `url` relative to the models folder, for error values.
    func relativePath(_ url: URL) -> String {
        let root = directory.standardizedFileURL.path + "/"
        let path = url.standardizedFileURL.path
        return path.hasPrefix(root) ? String(path.dropFirst(root.count)) : url.lastPathComponent
    }
}

extension HuggingFaceModelStore.DownloadedModel {
    func with(isCurrent: Bool) -> Self {
        Self(name: name, version: version, directory: directory, isCurrent: isCurrent, isPinned: isPinned, size: size,
             repository: repository, revision: revision, revisions: revisions, commits: commits,
             downloadedAt: downloadedAt, resolvedAt: resolvedAt)
    }
}

extension HuggingFaceModelStore {
    /// What the store depends on, replaceable in tests: the HTTP client, the free space of a volume, the waits
    /// between attempts, the coordinator of concurrent downloads, the writing of downloaded bytes, progress pacing, and
    /// a hook just before a lease is taken.
    struct Environment: Sendable {
        var client: HTTPClient
        /// Bytes available on the volume of the given folder.
        var availableCapacity: @Sendable (URL) throws -> Int64
        /// The wait before each further attempt after a transient failure; their count is the number of retries.
        var retryDelays: [Duration]
        var coordinator: DownloadCoordinator
        /// Writes a piece of a downloaded file (a test makes it fail as a full disk would).
        var write: FileDownload.Writer = { handle, data in try handle.write(contentsOf: data) }
        /// The least time between two progress reports that are not forced (a test sets 0 to see every one).
        var progressInterval: Duration = .milliseconds(100)
        /// Called with a version folder just before this process takes its lease on it (a test changes or deletes the
        /// version there, as another process could).
        var beforeLease: (@Sendable (URL) -> Void)?

        static let standard = Environment(
            client: .shared, availableCapacity: Self.volumeCapacity,
            retryDelays: [.seconds(1), .seconds(2), .seconds(4), .seconds(8), .seconds(16)], coordinator: .shared)

        /// "Available for important usage": what iOS would free for a download the user asked for, which counts
        /// purgeable data that the plain available capacity leaves out.
        @Sendable static func volumeCapacity(_ url: URL) throws -> Int64 {
            let values = try url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey,
                                                          .volumeAvailableCapacityKey])
            if let important = values.volumeAvailableCapacityForImportantUsage, important > 0 { return important }
            return Int64(values.volumeAvailableCapacity ?? 0)
        }
    }

    /// Where a variant's files are, under the repository's folder `<directory>/<owner>--<name>`.
    struct Layout {
        /// `<repository folder>/<name>`: one folder per installed version, and `refs`.
        let variantFolder: URL
        /// `<variant folder>/refs`: one file per branch or tag, naming the version it resolved to.
        let refs: URL
        /// `<variant folder>/pins`: an empty marker per version a pinned store was handed.
        let pins: URL
        /// `<repository folder>/.downloads/staging`, holding one folder per variant being assembled.
        let stagingRoot: URL
        /// `<repository folder>/.downloads/parts`, holding one folder of partial files per variant.
        let partsRoot: URL
        /// `stagingRoot/<name>`: the version folder being assembled from verified files.
        let staging: URL
        /// `partsRoot/<name>`: partial files and their validators.
        let parts: URL
        /// `<repository folder>/.downloads/locks/<name, lowercased>.lock`.
        let lock: URL

        init(store: HuggingFaceModelStore, name: String) {
            let repository = store.repositoryDirectory
            let downloads = repository.appendingPathComponent(".downloads", isDirectory: true)
            variantFolder = repository.appendingPathComponent(name, isDirectory: true)
            refs = variantFolder.appendingPathComponent("refs", isDirectory: true)
            pins = variantFolder.appendingPathComponent("pins", isDirectory: true)
            stagingRoot = downloads.appendingPathComponent("staging", isDirectory: true)
            partsRoot = downloads.appendingPathComponent("parts", isDirectory: true)
            staging = stagingRoot.appendingPathComponent(name, isDirectory: true)
            parts = partsRoot.appendingPathComponent(name, isDirectory: true)
            lock = downloads.appendingPathComponent("locks", isDirectory: true).appendingPathComponent(name.lowercased() + ".lock")
        }

        /// `<variant folder>/<version>`.
        func version(_ version: String) -> URL { variantFolder.appendingPathComponent(version, isDirectory: true) }

        /// A version's `manifest.json`, which also carries the leases on it.
        func manifest(_ version: String) -> URL { self.version(version).appendingPathComponent(ModelManifest.fileName) }

        /// The pinned marker of a version.
        func pin(_ version: String) -> URL { pins.appendingPathComponent(version) }

        /// The ref file of `revision`.
        func ref(_ revision: String) -> URL { refs.appendingPathComponent(Self.refFileName(revision)) }

        /// A ref's file name: the SHA-256 of the revision, in hexadecimal. Free of collisions in practice, of any
        /// character a file name cannot hold, and of case: two revisions that differ only in case (Git tells them
        /// apart) get two files also on a case-insensitive volume.
        static func refFileName(_ revision: String) -> String { SHA256.hash(data: Data(revision.utf8)).hexadecimal }
    }

    /// An access token that never shows in descriptions, dumps or mirrors.
    struct AccessToken: Sendable, CustomStringConvertible, CustomDebugStringConvertible, CustomReflectable {
        let value: String
        var description: String { "<token>" }
        var debugDescription: String { "<token>" }
        var customMirror: Mirror { Mirror(self, children: []) }
    }
}

/// What a download gives back: the version folder, and whether the version this store gives changed.
package struct DownloadOutcome: Sendable {
    package let directory: URL
    package let changed: Bool
}

/// What the store writes into a version folder after verifying every file from the disk: the proof that the folder
/// is complete, and what it was resolved for.
struct DownloadReceipt: Codable, Sendable, Equatable {
    static let fileName = ".transcribekit-download.json"
    /// The only receipt format this runtime reads; a folder with another one counts as incomplete.
    static let currentFormat = 1
    /// How many commits a receipt keeps (the most recent).
    static let maximumCommits = 32

    let format: Int
    let repository: String
    let variant: String
    /// The revision the store asked for when it downloaded the version.
    let revision: String
    /// The commits known to have this manifest (Hugging Face's `X-Repo-Commit`, and pinned commits whose manifest
    /// turned out to be this one), oldest first, at most `maximumCommits`.
    var commits: [String]
    /// The branches and tags that resolved to this version, with when they last did.
    var revisions: [String: Date]
    /// The SHA-256 of the folder's `manifest.json`, which is also the folder's name.
    let manifestSHA256: String
    let downloadedAt: Date

    init(repository: String, variant: String, revision: String, commits: [String], revisions: [String: Date],
         manifestSHA256: String, downloadedAt: Date) {
        format = Self.currentFormat
        self.repository = repository
        self.variant = variant
        self.revision = revision
        self.commits = Array(commits.suffix(Self.maximumCommits))
        self.revisions = revisions
        self.manifestSHA256 = manifestSHA256
        self.downloadedAt = downloadedAt
    }

    init(contentsOf url: URL) throws {
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        self = try decoder.decode(Self.self, from: Data(contentsOf: url))
        guard format == Self.currentFormat else { throw CocoaError(.fileReadCorruptFile) }
    }

    /// Writes the receipt atomically (readers see the old one or the new) and durably.
    func write(to url: URL) throws {
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        let data: Data
        do {
            data = try encoder.encode(self)
        } catch {
            throw StorageError(.write, url, underlying: error)
        }
        try writeAtomically(data, to: url)
    }
}
