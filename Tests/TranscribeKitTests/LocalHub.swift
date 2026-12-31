import Compression
import Foundation
import Network
import Synchronization
@testable import TranscribeKit

/// A minimal HTTP/1.1 server on 127.0.0.1 that serves a release folder under Hugging Face's URL scheme, for tests
/// with URLSession's real HTTP loader (and with other processes): `/<repository>/resolve/<main, or the commit it
/// reports>/<path>`.
///
/// Files over 1 MB are redirected (302) to `http://localhost:<port>/cdn/<path>`, another host as far as the client
/// can tell, as Hugging Face redirects to its content servers. Byte ranges and `If-Range` are honoured unless told
/// otherwise; each file's ETag is its SHA-256 from the manifest. One request per connection. `Options` adds the
/// misbehaviours tests need: a transfer cut off, a transfer that pauses, ranges ignored, and gzip encoding.
final class LocalHub: Sendable {
    static let repository = "test-owner/test-repo"
    static let commit = "fedcba9876543210fedcba9876543210fedcba98"

    struct Options: Sendable {
        /// The first transfer of this path (relative to the release folder) is cut off after this many body bytes.
        var cut: (path: String, after: Int)?
        /// The first transfer of this path pauses after this many body bytes for this long.
        var pause: (path: String, after: Int, seconds: Double)?
        var ignoresRange = false
        /// These paths are sent gzip-encoded to a client that accepts gzip; ranges then apply to the encoded bytes,
        /// as RFC 9110 says.
        var compressedWhenAccepted: Set<String> = []
    }

    struct Request: Sendable, CustomStringConvertible {
        let time: ContinuousClock.Instant
        let host: String
        let path: String
        let authorization: String?
        let range: String?
        let ifRange: String?
        let acceptEncoding: String?
        let status: Int
        let contentRange: String?
        var description: String { "\(status) \(host)\(path) range=\(range ?? "-") content-range=\(contentRange ?? "-")" }
    }

    /// `http://127.0.0.1:<port>`.
    var endpoint: URL { URL(string: "http://127.0.0.1:\(listener.port!.rawValue)")! }
    private let root: URL
    private let options: Options
    private let listener: NWListener
    private let queue = DispatchQueue(label: "LocalHub")
    private let etags: [String: String]
    private let log = Mutex<[Request]>([])
    private let events = Mutex<(cutDone: Bool, pauseDone: Bool, sentBeforeCut: Int?, transferEnds: [(String, ContinuousClock.Instant)])>(
        (false, false, nil, []))

    var requests: [Request] { log.withLock { $0 } }
    /// The body bytes sent on the transfer that was cut off, once it was.
    var sentBeforeCut: Int? { events.withLock { $0.sentBeforeCut } }
    /// When each complete transfer of a file body ended, by path relative to the release folder.
    var transferEnds: [(String, ContinuousClock.Instant)] { events.withLock { $0.transferEnds } }

    init(root: URL, options: Options = Options()) async throws {
        self.root = root
        self.options = options
        var etags: [String: String] = [:]
        for folder in try FileManager.default.contentsOfDirectory(atPath: root.path) {
            let manifestURL = root.appendingPathComponent(folder).appendingPathComponent("manifest.json")
            guard let data = try? Data(contentsOf: manifestURL) else { continue }
            for file in try ModelManifest(data: data).files { etags["\(folder)/\(file.path)"] = "\"\(file.sha256)\"" }
        }
        self.etags = etags
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: .any)
        listener = try NWListener(using: parameters)
        let ready = AsyncStream<NWListener.State>.makeStream()
        listener.stateUpdateHandler = { ready.continuation.yield($0) }
        listener.newConnectionHandler = { [weak self] connection in self?.accept(connection) }
        listener.start(queue: queue)
        for await state in ready.stream {
            if case .ready = state { break }
            if case .failed(let error) = state { throw error }
        }
        listener.stateUpdateHandler = nil
    }

    func stop() { listener.cancel() }

    private func accept(_ connection: NWConnection) {
        connection.start(queue: queue)
        receiveHead(connection, buffer: Data())
    }

    private func receiveHead(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 65536) { [self] data, _, isComplete, error in
            var buffer = buffer
            if let data { buffer.append(data) }
            if let end = buffer.range(of: Data("\r\n\r\n".utf8)) {
                respond(connection, head: String(decoding: buffer[..<end.lowerBound], as: UTF8.self))
            } else if error == nil, !isComplete {
                receiveHead(connection, buffer: buffer)
            } else {
                connection.cancel()
            }
        }
    }

    private func respond(_ connection: NWConnection, head: String) {
        let lines = head.components(separatedBy: "\r\n")
        let requestLine = lines[0].split(separator: " ")
        var headers: [String: String] = [:]
        for line in lines.dropFirst() {
            guard let colon = line.firstIndex(of: ":") else { continue }
            headers[line[..<colon].lowercased()] = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
        }
        let host = (headers["host"] ?? "").split(separator: ":").first.map(String.init) ?? ""
        let target = requestLine.count > 1 ? String(requestLine[1]) : "/"
        let path = target.removingPercentEncoding ?? target
        func log(_ status: Int, contentRange: String? = nil) {
            self.log.withLock {
                $0.append(Request(time: .now, host: host, path: path, authorization: headers["authorization"],
                                  range: headers["range"], ifRange: headers["if-range"],
                                  acceptEncoding: headers["accept-encoding"], status: status, contentRange: contentRange))
            }
        }

        let prefixes = ["main", Self.commit].map { "/\(Self.repository)/resolve/\($0)/" }
        let relative: String
        let isContentHost: Bool
        if let prefix = prefixes.first(where: path.hasPrefix) {
            relative = String(path.dropFirst(prefix.count))
            isContentHost = false
        } else if path.hasPrefix("/cdn/") {
            relative = String(path.dropFirst(5))
            isContentHost = true
        } else {
            log(404)
            return send(connection, status: 404, headers: ["X-Error-Code": "RepoNotFound"])
        }
        let file = root.appendingPathComponent(relative)
        guard !relative.contains(".."), let fileSize = regularFileSize(file) else {
            log(404)
            return send(connection, status: 404, headers: ["X-Error-Code": "EntryNotFound"])
        }
        if !isContentHost, fileSize > 1 << 20 {
            log(302)
            return send(connection, status: 302, headers: ["Location": "http://localhost:\(endpoint.port!)/cdn/\(relative)",
                                                           "X-Repo-Commit": Self.commit])
        }
        var responseHeaders = ["X-Repo-Commit": Self.commit]
        let etag = etags[relative]
        if let etag { responseHeaders["ETag"] = etag }
        let body: Body
        if options.compressedWhenAccepted.contains(relative), (headers["accept-encoding"] ?? "").contains("gzip"),
           let data = try? Data(contentsOf: file) {
            body = .data(gzip(data))
            responseHeaders["Content-Encoding"] = "gzip"
        } else {
            body = .file(file, Int(fileSize))
        }
        var start = 0
        var status = 200
        if !options.ignoresRange, let range = headers["range"], range.hasPrefix("bytes="), range.hasSuffix("-"),
           let first = Int(range.dropFirst(6).dropLast()), first < body.size,
           headers["if-range"].map({ $0 == etag }) ?? true {
            start = first
            status = 206
            responseHeaders["Content-Range"] = "bytes \(first)-\(body.size - 1)/\(body.size)"
        }
        log(status, contentRange: responseHeaders["Content-Range"])
        let (cut, pause) = events.withLock { events -> (Int?, (Int, Double)?) in
            var cut: Int?
            var pause: (Int, Double)?
            if let option = options.cut, option.path == relative, !events.cutDone {
                events.cutDone = true
                cut = option.after
            }
            if let option = options.pause, option.path == relative, !events.pauseDone {
                events.pauseDone = true
                pause = (option.after, option.seconds)
            }
            return (cut, pause)
        }
        responseHeaders["Content-Length"] = String(body.size - start)
        send(connection, status: status, headers: responseHeaders,
             transfer: Transfer(path: relative, body: body, offset: start, sent: 0, cut: cut, pause: pause))
    }

    private enum Body {
        case file(URL, Int)
        case data(Data)

        var size: Int {
            switch self {
            case .file(_, let size): size
            case .data(let data): data.count
            }
        }

        func read(at offset: Int, count: Int) -> Data {
            switch self {
            case .file(let url, _):
                guard let handle = try? FileHandle(forReadingFrom: url) else { return Data() }
                defer { try? handle.close() }
                try? handle.seek(toOffset: UInt64(offset))
                return (try? handle.read(upToCount: count)) ?? Data()
            case .data(let data):
                return data.subdata(in: min(offset, data.count) ..< min(offset + count, data.count))
            }
        }
    }

    private struct Transfer {
        let path: String
        let body: Body
        var offset: Int
        var sent: Int
        let cut: Int?
        var pause: (after: Int, seconds: Double)?
    }

    private func send(_ connection: NWConnection, status: Int, headers: [String: String], transfer: Transfer? = nil) {
        var head = "HTTP/1.1 \(status) \(HTTPURLResponse.localizedString(forStatusCode: status))\r\nConnection: close\r\n"
        var headers = headers
        if transfer == nil { headers["Content-Length"] = "0" }
        for (field, value) in headers { head += "\(field): \(value)\r\n" }
        head += "\r\n"
        connection.send(content: Data(head.utf8), completion: .contentProcessed { [self] _ in
            guard let transfer else {
                return connection.send(content: nil, isComplete: true, completion: .contentProcessed { _ in connection.cancel() })
            }
            sendChunks(connection, transfer)
        })
    }

    /// Sends the body in pieces of at most 1 MB, pausing or cutting off where told.
    private func sendChunks(_ connection: NWConnection, _ transfer: Transfer) {
        var transfer = transfer
        if let pause = transfer.pause, transfer.sent >= pause.after {
            transfer.pause = nil
            let paused = transfer
            queue.asyncAfter(deadline: .now() + pause.seconds) { [self] in sendChunks(connection, paused) }
            return
        }
        var count = min(1 << 20, transfer.body.size - transfer.offset)
        if let cut = transfer.cut { count = min(count, cut - transfer.sent) }
        if let pause = transfer.pause { count = min(count, pause.after - transfer.sent) }
        let data = count > 0 ? transfer.body.read(at: transfer.offset, count: count) : Data()
        guard !data.isEmpty else {
            if transfer.cut != nil, transfer.offset < transfer.body.size {
                // Closed before the declared length: the client sees a dropped connection.
                let sent = transfer.sent
                events.withLock { $0.sentBeforeCut = sent }
                connection.cancel()
            } else {
                let path = transfer.path
                events.withLock { $0.transferEnds.append((path, .now)) }
                connection.send(content: nil, isComplete: true, completion: .contentProcessed { _ in connection.cancel() })
            }
            return
        }
        var next = transfer
        next.offset += data.count
        next.sent += data.count
        let following = next
        connection.send(content: data, completion: .contentProcessed { [self] error in
            guard error == nil else { return connection.cancel() }
            sendChunks(connection, following)
        })
    }
}

/// `data` in gzip format (RFC 1952): a header, the raw DEFLATE stream (the Compression framework's ZLIB algorithm
/// writes raw DEFLATE), the CRC-32 and the length.
func gzip(_ data: Data) -> Data {
    var output = Data([0x1F, 0x8B, 0x08, 0, 0, 0, 0, 0, 0, 0x03])
    let capacity = data.count + data.count / 2 + 1024
    let deflated = [UInt8](unsafeUninitializedCapacity: capacity) { buffer, count in
        count = data.withUnsafeBytes { source in
            compression_encode_buffer(buffer.baseAddress!, capacity, source.bindMemory(to: UInt8.self).baseAddress!,
                                      data.count, nil, COMPRESSION_ZLIB)
        }
    }
    output.append(contentsOf: deflated)
    var crc: UInt32 = 0xFFFF_FFFF
    for byte in data {
        crc ^= UInt32(byte)
        for _ in 0 ..< 8 { crc = (crc >> 1) ^ (0xEDB8_8320 & (0 &- (crc & 1))) }
    }
    crc ^= 0xFFFF_FFFF
    for value in [crc, UInt32(truncatingIfNeeded: data.count)] {
        withUnsafeBytes(of: value.littleEndian) { output.append(contentsOf: $0) }
    }
    return output
}
