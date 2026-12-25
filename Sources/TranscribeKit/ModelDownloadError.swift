import Foundation

/// Why a model could not be downloaded (see `HuggingFaceModelStore`). Each case says what to do.
///
/// A type of its own rather than more cases of `TranscriptionError`: downloading fails for reasons of the network,
/// the repository and the disk, which `TranscriptionError` (a model folder or the audio is wrong) does not cover,
/// and new cases there would break every exhaustive `switch` over it in apps. A cancelled download throws the
/// standard `CancellationError`. The associated values are structured (codes, paths, byte counts) rather than
/// free text, so that comparing errors does not depend on wording. No case carries the access token, and no URL in
/// a case carries a query string (a redirect target can be a signed link).
public enum ModelDownloadError: Error, Equatable, Sendable {
    /// There is no network connection, or the server could not be reached. Try again when online.
    case offline
    /// The repository does not exist, or it is private or gated and no valid token was given (Hugging Face answers
    /// both the same way, so as not to reveal private repositories).
    case repositoryNotFound(repository: String)
    /// The repository has no such branch, tag or commit.
    case revisionNotFound(repository: String, revision: String)
    /// The repository has no variant of this name at this revision (no `<name>/manifest.json`).
    case modelNotFound(name: String, repository: String, revision: String)
    /// The token was refused, it lacks access to the repository, or the repository is gated and its terms have not
    /// been accepted on the website with the token's account.
    case accessDenied(repository: String)
    /// A file listed in the manifest is not served by the repository (the published variant is incomplete).
    case fileNotFound(path: String)
    /// A downloaded file's SHA-256 differs from the manifest's, also after fetching it again from its first byte:
    /// the repository is inconsistent or the connection alters data. Nothing of the file was kept.
    case checksumMismatch(path: String)
    /// A downloaded file's size differs from the manifest's (the server sent more or fewer bytes than it should).
    /// Nothing of the file was kept.
    case sizeMismatch(path: String, expected: Int64, received: Int64)
    /// The manifest cannot be used (see `ManifestProblem`).
    case invalidManifest(ManifestProblem)
    /// The disk lacks room. Before the download: `required` bytes including a safety margin, `available` free. When
    /// the disk filled during the download, `available` is `nil` (a figure measured after the failure would not be
    /// meaningful) and `required` is what is still to fetch plus the margin. The bytes received are kept; free some
    /// space and try again.
    case insufficientSpace(required: Int64, available: Int64?)
    /// The server kept answering with this HTTP status after several attempts, or answered with one that has no
    /// other meaning here.
    case serverError(statusCode: Int)
    /// The transfer kept failing for this reason (a timeout, a response that cannot be decoded, ...) after several
    /// attempts.
    case transferFailed(URLError.Code)
    /// The endpoint, or a redirect, is not HTTPS. Plain HTTP is accepted only when the endpoint itself is a
    /// loopback address (for tests), and never after a redirect from HTTPS. The URL is given without its query.
    case insecureURL(URL)
    /// The repository name is not `owner/name` with each part made of letters, digits, `.`, `_` and `-`, not
    /// starting with `.` and without `--` (the store keeps a repository in the folder `<owner>--<name>`).
    case invalidRepositoryName(String)
    /// The model name cannot name a variant: it must be letters, digits, `.`, `_` and `-`, not starting with `.`.
    case invalidModelName(String)
    /// Another download of this variant holds its lock (in this or another process), so it cannot be removed now.
    case downloadInProgress(name: String)
    /// Another process is using a version of this model (it was handed its folder and has not exited), so it cannot
    /// be removed now. Quit the other app or tool and try again.
    case modelInUse(name: String)
    /// A file could not be written, moved or removed. `path` is relative to the store's folder.
    case storageFailed(operation: StorageOperation, path: String)

    /// What is wrong with a manifest.
    public enum ManifestProblem: Equatable, Sendable {
        /// Larger than a manifest can be (1 MB).
        case tooLarge
        /// Not JSON with the fields of a manifest.
        case unreadable
        /// A `format_version` this runtime does not read.
        case unsupportedFormat(Int)
        /// It describes another variant than the one asked for.
        case otherVariant(String)
        /// It lists no files.
        case noFiles
        /// A path that is absolute, has an empty, `.` or `..` component, a backslash or NUL, or names a file the store
        /// keeps itself (`manifest.json`, the receipt).
        case badPath(String)
        /// Two paths that are the same file on a case-insensitive file system.
        case duplicatePath(String)
        /// A path that is both a file and the folder of another.
        case fileAndFolder(String)
        case negativeSize(String)
        /// A SHA-256 that is not 64 lowercase hexadecimal digits.
        case badHash(String)
        /// `total_size` is not the sum of the sizes (`sum` is `nil` when the sum overflows).
        case wrongTotal(declared: Int64, sum: Int64?)
        /// Its SHA-256 is not the one the store was told to expect (`HuggingFaceModelStore.init(manifestSHA256:)`).
        case notThePinnedManifest(expected: String, actual: String)
    }

    /// The file operation that failed.
    public enum StorageOperation: String, Equatable, Sendable {
        case createFolder, write, read, move, remove, lock, readFreeSpace
    }
}

extension ModelDownloadError: LocalizedError {
    public var errorDescription: String? {
        switch self {
        case .offline:
            "No network connection: the model cannot be downloaded now. Try again when online."
        case .repositoryNotFound(let repository):
            "The Hugging Face repository \(repository) was not found. Check its name; if it is private or gated, "
                + "pass an access token that may read it."
        case .revisionNotFound(let repository, let revision):
            "The repository \(repository) has no revision \"\(revision)\"."
        case .modelNotFound(let name, let repository, let revision):
            "The repository \(repository) has no model \"\(name)\" at revision \"\(revision)\"."
        case .accessDenied(let repository):
            "Access to \(repository) was denied. Check the access token, and accept the repository's terms on the "
                + "Hugging Face website if it is gated."
        case .fileNotFound(let path):
            "The repository does not serve \(path), which its manifest lists: the published model is incomplete."
        case .checksumMismatch(let path):
            "\(path) arrived damaged twice (its SHA-256 differs from the manifest's). The repository may be "
                + "inconsistent; try again later."
        case .sizeMismatch(let path, let expected, let received):
            "\(path) has the wrong size: \(received) bytes received, \(expected) expected. Try again later."
        case .invalidManifest(let problem):
            "The model's manifest cannot be used: \(problem.description)."
        case .insufficientSpace(let required, let available?):
            "Not enough free space for the model: \(Self.bytes(required)) needed, \(Self.bytes(available)) "
                + "available. Free some space and try again."
        case .insufficientSpace(let required, nil):
            "The disk is full: about \(Self.bytes(required)) more is needed for the model. Free some space and try "
                + "again; what was downloaded so far is kept."
        case .serverError(let statusCode):
            "The server answered with HTTP status \(statusCode). Try again later."
        case .transferFailed(let code):
            "The download kept failing (\(URLError(code).localizedDescription)). Try again later."
        case .insecureURL(let url):
            "Refused to download over an insecure connection: \(url.scheme ?? "")://\(url.host ?? "") (HTTPS only)."
        case .invalidRepositoryName(let repository):
            "\"\(repository)\" is not a Hugging Face repository name (owner/name)."
        case .invalidModelName(let name):
            "\"\(name)\" is not a model name."
        case .downloadInProgress(let name):
            "\(name) is being downloaded; wait for the download to finish or cancel it first."
        case .modelInUse(let name):
            "\(name) is in use by another app or tool; quit it and try again."
        case .storageFailed(let operation, let path):
            "The model could not be stored: \(operation.rawValue) failed for \(path)."
        }
    }

    private static func bytes(_ count: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: count, countStyle: .file)
    }
}

extension ModelDownloadError.ManifestProblem: CustomStringConvertible {
    public var description: String {
        switch self {
        case .tooLarge: "it is larger than 1 MB"
        case .unreadable: "it is not a readable manifest"
        case .unsupportedFormat(let version): "format_version \(version), this runtime reads \(ModelManifest.formatVersion)"
        case .otherVariant(let variant): "it describes \"\(variant)\""
        case .noFiles: "it lists no files"
        case .badPath(let path): "the file path \"\(path)\" is not allowed"
        case .duplicatePath(let path): "\"\(path)\" is listed twice"
        case .fileAndFolder(let path): "\"\(path)\" is both a file and a folder"
        case .negativeSize(let path): "\(path) has a negative size"
        case .badHash(let path): "the SHA-256 of \(path) is not 64 lowercase hexadecimal digits"
        case .wrongTotal(let declared, let sum): "total_size \(declared) is not the sum of the sizes (\(sum.map(String.init) ?? "overflow"))"
        case .notThePinnedManifest(let expected, _): "it is not the manifest the app expects (SHA-256 \(expected))"
        }
    }
}

extension URL {
    /// This URL without user, password, query and fragment, for error values: a redirect target can be a signed link.
    var withoutQuery: URL {
        guard var components = URLComponents(url: self, resolvingAgainstBaseURL: false) else { return self }
        components.user = nil
        components.password = nil
        components.query = nil
        components.fragment = nil
        return components.url ?? self
    }
}
