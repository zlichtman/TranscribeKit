import Foundation
import Synchronization

/// One attempt at fetching one file of a manifest into place, resuming what an earlier attempt left. Runs only
/// while the variant's `VariantLock` is held, so no one else writes these files meanwhile.
///
/// The bytes go to `<parts>/<sha256>.part`, named by the expected hash so that a changed manifest entry never
/// continues an old partial file, next to `<sha256>.json`, which records the response's validator. A later attempt
/// asks for the rest with `Range` (and `If-Range` with that validator, so that a file that changed on the server is
/// sent whole rather than spliced). A `206` continues the partial file; a `200` (a server that ignores `Range`, or
/// a failed `If-Range`) starts it again from the first byte. The file never grows past the manifest's size. When
/// all its bytes are there, its SHA-256 is computed from the disk, and only a file whose size and hash match is
/// moved to its destination.
///
/// What is kept: a transfer that breaks, or a disk that fills, keeps the bytes received for the next attempt. Only a
/// wrong size or a wrong hash discards them.
struct FileDownload: Sendable {
    let file: ModelManifest.File
    let url: URL
    /// Where the verified file goes.
    let destination: URL
    /// The folder of partial files.
    let parts: URL

    var partialURL: URL { parts.appendingPathComponent(file.sha256 + ".part") }
    var validatorURL: URL { parts.appendingPathComponent(file.sha256 + ".json") }

    /// What a later attempt needs to resume safely.
    private struct Validator: Codable {
        /// A strong `ETag`, or else `Last-Modified`, of the response the partial file came from.
        let value: String?
        /// `false` when the response was content-encoded: its byte offsets are not the file's, so it cannot be
        /// continued with a range.
        let resumable: Bool
    }

    /// The partial file was discarded (the server's range did not fit it, or its encoding made it unusable); the
    /// caller retries at once, from the first byte.
    struct RestartNeeded: Error {}

    /// The response ended before the file was complete, without an error; the bytes are kept and the caller resumes.
    struct Incomplete: Error {}

    /// The hash did not match after a resume. The partial file was discarded; the caller fetches the file once more
    /// from its first byte before reporting `error`, because the bytes from before the resume may be the bad ones.
    struct MismatchAfterResume: Error {
        let error: ModelDownloadError
    }

    /// Writes a piece of the body to the partial file; replaceable in tests to make a write fail (a full disk).
    typealias Writer = @Sendable (FileHandle, Data) throws -> Void

    /// Fetches the file, calling `progress` with the bytes of this file on disk so far, then `verified` with the
    /// bytes of it hashed from the disk so far.
    /// - Throws: `ModelDownloadError.sizeMismatch` or `.checksumMismatch` (nothing kept), `MismatchAfterResume`,
    ///   `RestartNeeded`, `Incomplete`, `HTTPStatusError` for a response that is not the file, `StorageError`,
    ///   `URLError` for transport failures (the partial file is kept), `CancellationError`.
    func run(client: HTTPClient, origin: HTTPClient.Origin, authorization: String?, write: @escaping Writer,
             progress: @escaping @Sendable (Int64) -> Void, verified: @escaping @Sendable (Int64) -> Void) async throws {
        try createFolder(parts)
        var offset = regularFileSize(partialURL) ?? 0
        let validator = (try? Data(contentsOf: validatorURL)).flatMap { try? JSONDecoder().decode(Validator.self, from: $0) }
        if offset > file.size || validator?.resumable == false {
            discardPartial()
            offset = 0
        }
        if regularFileSize(partialURL) == nil {
            guard FileManager.default.createFile(atPath: partialURL.path, contents: nil) else {
                throw StorageError(.write, partialURL)
            }
        }
        let startedAt = offset
        progress(offset)

        if offset < file.size {
            let sink = try PartialFile(url: partialURL, offset: offset, expectedSize: file.size, path: file.path, write: write)
            defer { sink.close() }
            var request = URLRequest(url: url)
            if offset > 0 {
                request.setValue("bytes=\(offset)-", forHTTPHeaderField: "Range")
                if let value = validator?.value { request.setValue(value, forHTTPHeaderField: "If-Range") }
            }
            do {
                try await fetch(request, offset: offset, client: client, origin: origin, authorization: authorization,
                                sink: sink, progress: progress)
            } catch let error as ModelDownloadError {
                if case .sizeMismatch = error { discardPartial() }
                throw error
            } catch let restart as RestartNeeded {
                discardPartial()
                throw restart
            } catch let error as URLError where error.code == .cannotDecodeRawData || error.code == .cannotDecodeContentData {
                // A body that could not be decoded: its bytes on disk cannot be trusted to be a prefix of the file.
                discardPartial()
                throw RestartNeeded()
            }
            let written = sink.close()
            guard written == file.size else { throw Incomplete() }
        }

        let (size, digest) = try await hashFileOnDisk(partialURL, progress: verified)
        guard size == file.size else {
            discardPartial()
            throw ModelDownloadError.sizeMismatch(path: file.path, expected: file.size, received: size)
        }
        guard digest == file.sha256 else {
            discardPartial()
            let error = ModelDownloadError.checksumMismatch(path: file.path)
            if startedAt > 0 { throw MismatchAfterResume(error: error) }
            throw error
        }
        try createFolder(destination.deletingLastPathComponent())
        do {
            try? FileManager.default.removeItem(at: destination)
            try FileManager.default.moveItem(at: partialURL, to: destination)
        } catch {
            throw StorageError(.move, destination, underlying: error)
        }
        try? FileManager.default.removeItem(at: validatorURL)
    }

    /// Requests the bytes from `offset` on and streams them into `sink`.
    private func fetch(_ request: URLRequest, offset: Int64, client: HTTPClient, origin: HTTPClient.Origin,
                       authorization: String?, sink: PartialFile, progress: @escaping @Sendable (Int64) -> Void)
        async throws
    {
        let expected = file.size
        let validatorURL = validatorURL
        let path = file.path
        _ = try await client.send(request, origin: origin, authorization: authorization, onResponse: { response in
            let encoding = response.value(forHTTPHeaderField: "Content-Encoding")?.lowercased()
            let isEncoded = encoding != nil && encoding != "identity"
            switch response.statusCode {
            case 206:
                // Content-Range: bytes <first>-<last>/<total>; a range of an encoded body is not a range of the file.
                guard !isEncoded, let range = ContentRange(response.value(forHTTPHeaderField: "Content-Range")),
                      range.first == offset, range.last < expected, range.total == nil || range.total == expected
                else { throw RestartNeeded() }
            case 200:
                try sink.restart()
                if !isEncoded, response.expectedContentLength >= 0, response.expectedContentLength != expected {
                    throw ModelDownloadError.sizeMismatch(path: path, expected: expected,
                                                          received: response.expectedContentLength)
                }
            case 416:
                throw RestartNeeded()
            default:
                throw HTTPStatusError(response: response)
            }
            // Recorded for the next attempt; a weak ETag cannot be used with If-Range.
            let etag = response.value(forHTTPHeaderField: "ETag").flatMap { $0.hasPrefix("W/") ? nil : $0 }
            let validator = Validator(value: etag ?? response.value(forHTTPHeaderField: "Last-Modified"),
                                      resumable: !isEncoded)
            try? JSONEncoder().encode(validator).write(to: validatorURL, options: .atomic)
        }, onData: { data in
            progress(try sink.append(data))
        })
    }

    /// Deletes the partial file and its validator.
    func discardPartial() {
        try? FileManager.default.removeItem(at: partialURL)
        try? FileManager.default.removeItem(at: validatorURL)
    }
}

/// A response whose status is not the expected one; `VariantDownload` turns it into a `ModelDownloadError`.
struct HTTPStatusError: Error {
    let statusCode: Int
    /// Hugging Face's `X-Error-Code` (`RepoNotFound`, `RevisionNotFound`, `EntryNotFound`, `GatedRepo`, ...).
    let errorCode: String?
    /// Hugging Face's `X-Error-Message`.
    let errorMessage: String?

    init(response: HTTPURLResponse) {
        statusCode = response.statusCode
        errorCode = response.value(forHTTPHeaderField: "X-Error-Code")
        errorMessage = response.value(forHTTPHeaderField: "X-Error-Message")
    }
}

/// A `Content-Range: bytes <first>-<last>/<total or *>` header.
struct ContentRange: Equatable {
    let first: Int64
    let last: Int64
    let total: Int64?

    init?(_ header: String?) {
        guard let header, header.hasPrefix("bytes ") else { return nil }
        let parts = header.dropFirst(6).split(separator: "/", maxSplits: 1)
        guard parts.count == 2 else { return nil }
        let bounds = parts[0].split(separator: "-", maxSplits: 1)
        guard bounds.count == 2, let first = Int64(bounds[0]), let last = Int64(bounds[1]), first <= last else {
            return nil
        }
        self.first = first
        self.last = last
        if parts[1] == "*" {
            total = nil
        } else if let total = Int64(parts[1]) {
            self.total = total
        } else {
            return nil
        }
    }
}

/// The partial file being written, used from the session's delegate queue.
private final class PartialFile: Sendable {
    private struct State {
        var handle: FileHandle?
        var written: Int64
    }

    private let url: URL
    private let expectedSize: Int64
    private let path: String
    private let write: FileDownload.Writer
    private let state: Mutex<State>

    /// Opens the file for writing after its first `offset` bytes (anything after them is cut off).
    init(url: URL, offset: Int64, expectedSize: Int64, path: String, write: @escaping FileDownload.Writer) throws {
        self.url = url
        self.expectedSize = expectedSize
        self.path = path
        self.write = write
        do {
            let handle = try FileHandle(forWritingTo: url)
            // One writer per partial file, also if the variant lock was defeated (its file deleted while held): the
            // lock goes with the handle when it is closed. A lock found held is tried again for a moment, since this
            // process may itself have released it just before (`LockRetry`).
            guard LockRetry.lock(handle.fileDescriptor, LOCK_EX) else {
                try? handle.close()
                throw StorageError(.lock, url)
            }
            try handle.truncate(atOffset: UInt64(offset))
            try handle.seek(toOffset: UInt64(offset))
            state = Mutex(State(handle: handle, written: offset))
        } catch let error as StorageError {
            throw error
        } catch {
            throw StorageError(.write, url, underlying: error)
        }
    }

    /// Empties the file, for a response that sends it from the first byte.
    func restart() throws {
        try state.withLock { state in
            do {
                try state.handle?.truncate(atOffset: 0)
                try state.handle?.seek(toOffset: 0)
            } catch {
                throw StorageError(.write, url, underlying: error)
            }
            state.written = 0
        }
    }

    /// Appends `data`; returns the file's size after it.
    /// - Throws: `ModelDownloadError.sizeMismatch` if the file would grow past its expected size (nothing written),
    ///   `StorageError` if the write fails (a full disk among others; what was written stays).
    func append(_ data: Data) throws -> Int64 {
        try state.withLock { state in
            let total = state.written + Int64(data.count)
            guard total <= expectedSize else {
                throw ModelDownloadError.sizeMismatch(path: path, expected: expectedSize, received: total)
            }
            do {
                if let handle = state.handle { try write(handle, data) }
            } catch {
                throw StorageError(.write, url, underlying: error)
            }
            state.written = total
            return total
        }
    }

    /// Closes the file; returns the bytes it holds.
    @discardableResult
    func close() -> Int64 {
        state.withLock { state in
            try? state.handle?.close()
            state.handle = nil
            return state.written
        }
    }
}
