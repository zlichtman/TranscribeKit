import CryptoKit
import Foundation
import Synchronization
import Testing
@testable import TranscribeKit

/// A variant's files and its manifest, as `ctk.package` writes it.
struct FakeVariant: Sendable {
    var name = "nano-fp16"
    var files: [(String, Data)]

    init(name: String = "nano-fp16", files: [(String, Data)]? = nil) {
        self.name = name
        self.files = files ?? [
            (FakeHub.bigFile, Data((0 ..< 300_000).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ $0 / 7) })),
            ("A.mlmodelc/model.mil", Data("program(1.0)\n".utf8)),
            ("A.mlmodelc/coremldata.bin", Data(repeating: 7, count: 243)),
            ("config.json", Data("{\"variant\": \"\(name)\"}".utf8)),
            ("tokenizer.json", Data("{}".utf8)),
        ]
    }

    var totalSize: Int64 { files.reduce(0) { $0 + Int64($1.1.count) } }

    func data(_ path: String) -> Data { files.first { $0.0 == path }!.1 }

    func sha(_ path: String) -> String { SHA256.hash(data: data(path)).hexadecimal }

    /// This variant with the file at `path` replaced by `data`.
    func replacing(_ path: String, with data: Data) -> FakeVariant {
        var copy = self
        copy.files[copy.files.firstIndex { $0.0 == path }!].1 = data
        return copy
    }

    func manifest(variant: String? = nil) -> Data {
        let entries = files.map { file -> [String: Any] in
            ["path": file.0, "size": file.1.count, "sha256": SHA256.hash(data: file.1).hexadecimal]
        }
        let object: [String: Any] = ["format_version": 1, "variant": variant ?? name, "total_size": totalSize,
                                     "files": entries, "precision": "fp16"]
        return try! JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    }

    /// Writes the variant as a release folder would hold it: `<root>/<name>/...` with its manifest.
    func write(to root: URL) throws {
        let folder = root.appendingPathComponent(name)
        for (path, data) in files {
            let url = folder.appendingPathComponent(path)
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try data.write(to: url)
        }
        try manifest().write(to: folder.appendingPathComponent("manifest.json"))
    }
}

/// A fake Hugging Face server at `https://<unique host>`, served through `FakeURLProtocol`. It serves its variant
/// at `/<repository>/resolve/<revision or commit>/<variant>/<path>` with an ETag and byte ranges, records every
/// request, and lets a test replace any response through `handler`. The variant and commit can be changed, as a
/// branch moving on would change them.
final class FakeHub: Sendable {
    static let repository = "owner/transcribe-coreml"
    static let commit = "0123456789abcdef0123456789abcdef01234567"
    static let bigFile = "A.mlmodelc/weights/weight.bin"

    /// How a custom response ends after its body.
    enum Ending: Sendable {
        case finish
        /// A transport error, a moment after the body (see `FakeURLProtocol`).
        case fail(URLError)
        /// Nothing more until the request is cancelled.
        case stall
    }

    enum Response: Sendable {
        /// The whole body with status 200 (and a Content-Length unless told otherwise).
        case body(Data, contentLength: Bool = true)
        case status(Int, headers: [String: String])
        case redirect(to: URL)
        /// The file's first bytes (as the server would send them, range included), then a transport error.
        case interrupted(after: Int, URLError)
        /// The file's first bytes, then nothing more until cancelled.
        case stall(after: Int)
        /// The file's first bytes, then the rest once `gate` is signalled.
        case gated(after: Int, gate: DispatchSemaphore)
        /// Exactly this status, headers and body, then `ending`.
        case custom(status: Int, headers: [String: String], body: Data, ending: Ending)
        case failure(URLError)
    }

    let host = "hub-\(UUID().uuidString.lowercased()).test"
    var endpoint: URL { URL(string: "https://\(host)")! }
    let revision: String

    private struct State {
        var variant: FakeVariant
        var commit: String?
        var requests: [URLRequest] = []
        var responses: [(path: String, status: Int)] = []
        var stopped: [(URLRequest, ContinuousClock.Instant)] = []
        var handler: (@Sendable (URLRequest) -> Response?)?
        var ignoresRange = false
        var weakETag = false
    }

    private let state: Mutex<State>

    init(variant: FakeVariant = FakeVariant(), revision: String = "main", commit: String? = FakeHub.commit) {
        self.revision = revision
        state = Mutex(State(variant: variant, commit: commit))
        FakeURLProtocol.register(self)
    }

    var variant: FakeVariant {
        get { state.withLock { $0.variant } }
        set { state.withLock { $0.variant = newValue } }
    }

    /// The `X-Repo-Commit` the server reports, or `nil` for none.
    var commit: String? {
        get { state.withLock { $0.commit } }
        set { state.withLock { $0.commit = newValue } }
    }

    /// Replaces the response to a request when it returns one; `nil` lets the server answer normally.
    var handler: (@Sendable (URLRequest) -> Response?)? {
        get { state.withLock { $0.handler } }
        set { state.withLock { $0.handler = newValue } }
    }

    var ignoresRange: Bool {
        get { state.withLock { $0.ignoresRange } }
        set { state.withLock { $0.ignoresRange = newValue } }
    }

    /// Whether ETags are weak (`W/"..."`), which cannot be used with If-Range.
    var weakETag: Bool {
        get { state.withLock { $0.weakETag } }
        set { state.withLock { $0.weakETag = newValue } }
    }

    var requests: [URLRequest] { state.withLock { $0.requests } }
    /// The variant-relative path of each request for a file of the variant, in order.
    var requestedPaths: [String] { requests.compactMap(path(of:)) }
    func requests(for path: String) -> [URLRequest] { requests.filter { self.path(of: $0) == path } }
    func responses(for path: String) -> [Int] { state.withLock { $0.responses.filter { $0.path == path }.map(\.status) } }
    /// When each cancelled request was stopped.
    var stopped: [(URLRequest, ContinuousClock.Instant)] { state.withLock { $0.stopped } }
    func etag(_ path: String) -> String { (weakETag ? "W/" : "") + "\"\(variant.sha(path))\"" }

    /// The variant-relative path a request asks for, or `nil` when it is not for this server's variant.
    func path(of request: URLRequest) -> String? {
        guard let url = request.url, url.host == host else { return nil }
        let path = url.path(percentEncoded: false)
        // The manifest is asked for at the revision, the files at the commit it reported.
        for revision in [revision, commit].compactMap({ $0 }) {
            let prefix = "/\(Self.repository)/resolve/\(revision)/\(variant.name)/"
            if path.hasPrefix(prefix) { return String(path.dropFirst(prefix.count)) }
        }
        return nil
    }

    func store(directory: URL? = nil, repository: String = FakeHub.repository, revision: String? = nil,
               token: String? = nil, manifestSHA256: [String: String] = [:], capacity: Int64 = 1 << 40,
               retryDelays: [Duration] = [.milliseconds(1), .milliseconds(1), .milliseconds(1)],
               coordinator: DownloadCoordinator = DownloadCoordinator(),
               write: FileDownload.Writer? = nil, progressInterval: Duration = .milliseconds(100),
               beforeLease: (@Sendable (URL) -> Void)? = nil) -> HuggingFaceModelStore {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.protocolClasses = [FakeURLProtocol.self]
        var environment = HuggingFaceModelStore.Environment(
            client: HTTPClient(configuration: configuration), availableCapacity: { _ in capacity },
            retryDelays: retryDelays, coordinator: coordinator)
        if let write { environment.write = write }
        environment.progressInterval = progressInterval
        environment.beforeLease = beforeLease
        return HuggingFaceModelStore(repository: repository, revision: revision ?? self.revision,
                                     directory: directory ?? Self.temporaryDirectory(), endpoint: endpoint,
                                     token: token, manifestSHA256: manifestSHA256, environment: environment)
    }

    static func temporaryDirectory() -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("ctk-models-\(UUID().uuidString)", isDirectory: true)
    }

    func cleanUp(_ store: HuggingFaceModelStore) {
        try? FileManager.default.removeItem(at: store.directory)
    }

    /// The response to `request`: the handler's, or the server's own.
    func respond(to request: URLRequest) -> Response {
        state.withLock { $0.requests.append(request) }
        if let response = handler?(request) { return response }
        guard let path = path(of: request) else { return .status(404, headers: [:]) }
        let variant = variant
        if path == ModelManifest.fileName { return .body(variant.manifest()) }
        guard variant.files.contains(where: { $0.0 == path }) else {
            return .status(404, headers: ["X-Error-Code": "EntryNotFound"])
        }
        return .body(variant.data(path))
    }

    func record(_ request: URLRequest, status: Int) {
        guard let path = path(of: request) else { return }
        state.withLock { $0.responses.append((path, status)) }
    }

    func recordStop(_ request: URLRequest) {
        state.withLock { $0.stopped.append((request, .now)) }
    }
}

/// Serves requests to `FakeHub` hosts: the host of a request names its hub.
final class FakeURLProtocol: URLProtocol, @unchecked Sendable {
    private static let hubs = Mutex<[String: FakeHub]>([:])

    static func register(_ hub: FakeHub) {
        hubs.withLock { $0[hub.host] = hub }
    }

    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    private var hub: FakeHub? { request.url.flatMap { url in Self.hubs.withLock { $0[url.host ?? ""] } } }

    override func startLoading() {
        guard let url = request.url, let hub else {
            return client!.urlProtocol(self, didFailWithError: URLError(.cannotFindHost))
        }
        switch hub.respond(to: request) {
        case .body(let data, let contentLength):
            send(data, hub: hub, contentLength: contentLength)
            client!.urlProtocolDidFinishLoading(self)
        case .status(let status, let headers):
            hub.record(request, status: status)
            reply(status, headers: headers)
            client!.urlProtocolDidFinishLoading(self)
        case .redirect(let target):
            let response = HTTPURLResponse(url: url, statusCode: 302, httpVersion: "HTTP/1.1",
                                           headerFields: ["Location": target.absoluteString])!
            client!.urlProtocol(self, wasRedirectedTo: URLRequest(url: target), redirectResponse: response)
        case .interrupted(let count, let error):
            send(hub.variant.data(hub.path(of: request)!), hub: hub, contentLength: true, limit: count)
            fail(error)
        case .stall(let count):
            send(hub.variant.data(hub.path(of: request)!), hub: hub, contentLength: true, limit: count)
        case .gated(let count, let gate):
            let data = hub.variant.data(hub.path(of: request)!)
            send(data, hub: hub, contentLength: true, limit: count)
            let client = client!
            let rest = data.subdata(in: count ..< data.count)
            DispatchQueue.global().async {
                gate.wait()
                client.urlProtocol(self, didLoad: rest)
                client.urlProtocolDidFinishLoading(self)
            }
        case .custom(let status, let headers, let body, let ending):
            hub.record(request, status: status)
            reply(status, headers: headers)
            if !body.isEmpty { client!.urlProtocol(self, didLoad: body) }
            switch ending {
            case .finish: client!.urlProtocolDidFinishLoading(self)
            case .fail(let error): fail(error)
            case .stall: break
            }
        case .failure(let error):
            client!.urlProtocol(self, didFailWithError: error)
        }
    }

    override func stopLoading() {
        hub?.recordStop(request)
    }

    /// URLSession drops body bytes that a URLProtocol sends just before failing in the same turn of its thread (seen
    /// in a probe not included here); a real connection that breaks has delivered
    /// them, so the failure comes a moment later.
    private func fail(_ error: URLError) {
        let client = client!
        DispatchQueue.global().asyncAfter(deadline: .now() + 0.05) { client.urlProtocol(self, didFailWithError: error) }
    }

    private func reply(_ status: Int, headers: [String: String]) {
        let response = HTTPURLResponse(url: request.url!, statusCode: status, httpVersion: "HTTP/1.1", headerFields: headers)!
        client!.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
    }

    /// Sends `data` as the server would: the requested range (status 206) unless the hub ignores ranges, in pieces;
    /// at most `limit` bytes of the body.
    private func send(_ data: Data, hub: FakeHub, contentLength: Bool, limit: Int? = nil) {
        var body = data
        var status = 200
        var headers: [String: String] = [:]
        if let commit = hub.commit { headers["X-Repo-Commit"] = commit }
        if let path = hub.path(of: request), path != ModelManifest.fileName,
           hub.variant.files.contains(where: { $0.0 == path && $0.1 == data }) {
            headers["ETag"] = hub.etag(path)
        }
        if !hub.ignoresRange, let range = request.value(forHTTPHeaderField: "Range"), range.hasPrefix("bytes="),
           let start = Int(range.dropFirst(6).dropLast()), start < data.count,
           request.value(forHTTPHeaderField: "If-Range").map({ $0 == headers["ETag"] }) ?? true {
            status = 206
            headers["Content-Range"] = "bytes \(start)-\(data.count - 1)/\(data.count)"
            body = data.subdata(in: start ..< data.count)
        }
        if contentLength { headers["Content-Length"] = String(body.count) }
        hub.record(request, status: status)
        reply(status, headers: headers)
        if let limit { body = body.prefix(limit) }
        var offset = 0
        while offset < body.count {
            let end = min(offset + 64 * 1024, body.count)
            client!.urlProtocol(self, didLoad: body.subdata(in: body.startIndex + offset ..< body.startIndex + end))
            offset = end
        }
    }
}

/// Runs `body`, and fails the test if it has not finished after `seconds`: the body is then cancelled and left
/// behind, so that a regression that hangs fails in seconds instead of stalling the run. (swift-testing's
/// `.timeLimit` counts in whole minutes.)
///
/// `spawns`: the test launches processes (the command-line tool, `python3`, `hdiutil`). While a process is being
/// launched it briefly holds copies of all of this process's descriptors, so a lock another test has just released
/// can look held for a moment (see `LockRetry`). Such tests therefore run alone among the download tests: they take
/// `SpawnGate` exclusively, every other test takes it shared. The time limit starts once the gate is entered.
func withTimeLimit(_ seconds: Double = 30, spawns: Bool = false, sourceLocation: SourceLocation = #_sourceLocation,
                   _ body: @escaping @Sendable () async throws -> Void) async throws {
    await SpawnGate.shared.enter(exclusive: spawns)
    defer { Task { await SpawnGate.shared.leave(exclusive: spawns) } }
    let outcome: Result<Void, any Error>? = await withCheckedContinuation { continuation in
        // Only the winner may resume the continuation. A timeout cancels the work only if it won.
        let finished = Mutex(false)
        let resume: @Sendable (Result<Void, any Error>?) -> Bool = { outcome in
            let first = finished.withLock { done in
                defer { done = true }
                return !done
            }
            if first { continuation.resume(returning: outcome) }
            return first
        }
        let work = Task {
            do {
                try await body()
                _ = resume(.success(()))
            } catch {
                _ = resume(.failure(error))
            }
        }
        Task {
            try? await Task.sleep(for: .seconds(seconds))
            if resume(nil) { work.cancel() }
        }
    }
    guard let outcome else {
        Issue.record("timed out after \(seconds) s", sourceLocation: sourceLocation)
        return
    }
    try outcome.get()
}

/// A readers-writer gate between the download tests: those that launch processes enter it exclusively, the others
/// shared, first come first served (a waiting exclusive entry holds back later shared ones, so it is not starved).
actor SpawnGate {
    static let shared = SpawnGate()

    private var shared = 0
    private var exclusive = false
    private var waiting: [(exclusive: Bool, continuation: CheckedContinuation<Void, Never>)] = []

    func enter(exclusive wantsExclusive: Bool) async {
        if waiting.isEmpty, canEnter(wantsExclusive) {
            admit(wantsExclusive)
            return
        }
        await withCheckedContinuation { waiting.append((wantsExclusive, $0)) }
    }

    func leave(exclusive wasExclusive: Bool) {
        if wasExclusive { exclusive = false } else { shared -= 1 }
        while let next = waiting.first, canEnter(next.exclusive) {
            waiting.removeFirst()
            admit(next.exclusive)
            next.continuation.resume()
        }
    }

    private func canEnter(_ wantsExclusive: Bool) -> Bool {
        wantsExclusive ? !exclusive && shared == 0 : !exclusive
    }

    private func admit(_ wantsExclusive: Bool) {
        if wantsExclusive { exclusive = true } else { shared += 1 }
    }
}
