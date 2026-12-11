import Foundation
import Synchronization

/// HTTP GETs whose bodies are handed over piece by piece as they arrive, so that a multi-gigabyte file is written
/// and hashed while it streams instead of being held in memory, with the redirect rules of `HTTPClient.Origin`.
///
/// It drives one `URLSession` through a session delegate (not the async `bytes(for:)`, whose byte-by-byte
/// iteration is far slower than a file download). The delegate calls a transfer's handlers in order, on the
/// session's serial delegate queue; a handler that throws cancels its transfer with that error, which is how a
/// file that grows past its declared size is stopped at once.
package final class HTTPClient: Sendable {
    /// Where a request's credentials may go: the scheme, host and port of the endpoint they belong to.
    package struct Origin: Sendable, Equatable {
        package let scheme: String
        package let host: String
        package let port: Int?

        package init?(_ url: URL) {
            guard let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased() else { return nil }
            self.scheme = scheme
            self.host = host
            port = url.port
        }

        /// Whether `url` may be an endpoint: HTTPS, or plain HTTP on the loopback interface so that tests can serve
        /// files locally.
        package static func isAllowed(_ url: URL) -> Bool {
            guard let origin = Origin(url) else { return false }
            return origin.scheme == "https" || (origin.scheme == "http" && origin.isLoopback)
        }

        /// Whether a request to this endpoint may be redirected to `url`: HTTPS always; plain HTTP only when this
        /// endpoint is itself plain HTTP on the loopback interface and so is the target. A redirect from HTTPS to
        /// plain HTTP is never followed, not even to the loopback interface.
        package func allowsRedirect(to url: URL) -> Bool {
            guard let target = Origin(url) else { return false }
            return target.scheme == "https" || (target.scheme == "http" && target.isLoopback && scheme == "http" && isLoopback)
        }

        var isLoopback: Bool { ["127.0.0.1", "::1", "[::1]", "localhost"].contains(host) }
    }

    /// The standard client: no URL cache (downloads are large and verified by hash), a one-minute idle timeout.
    package static let shared = HTTPClient(configuration: .ephemeral)

    private let session: URLSession
    private let delegate: SessionDelegate

    /// A client whose session uses `configuration` (tests pass one with a fake `URLProtocol`), with caching off.
    package init(configuration: URLSessionConfiguration) {
        let configuration = configuration.copy() as! URLSessionConfiguration
        configuration.urlCache = nil
        configuration.requestCachePolicy = .reloadIgnoringLocalCacheData
        configuration.timeoutIntervalForRequest = 60
        delegate = SessionDelegate()
        let queue = OperationQueue()
        queue.maxConcurrentOperationCount = 1
        queue.name = "TranscribeKit.HTTPClient"
        session = URLSession(configuration: configuration, delegate: delegate, delegateQueue: queue)
    }

    deinit {
        // The session keeps its delegate until it is invalidated.
        session.finishTasksAndInvalidate()
    }

    /// Sends `request` (a GET) and returns the final response once the body has been handed over.
    ///
    /// `authorization`, if given, is sent as the `Authorization` header to `origin` only: a redirect to another
    /// origin (a CDN) gets the request's other headers but not this one. A redirect the endpoint does not allow
    /// (`Origin.allowsRedirect(to:)`) fails with `ModelDownloadError.insecureURL`. Every request asks for
    /// `Accept-Encoding: identity`. `onResponse` sees the final response
    /// head before any of its body, and `onData` each piece of the body in order; both run on the delegate queue
    /// and must not block for long. Cancelling the calling task cancels the transfer, which then throws
    /// `CancellationError`. Transport failures throw the `URLError`.
    package func send(_ request: URLRequest, origin: Origin, authorization: String?,
                      onResponse: @escaping @Sendable (HTTPURLResponse) throws -> Void,
                      onData: @escaping @Sendable (Data) throws -> Void) async throws -> HTTPURLResponse {
        try Task.checkCancellation()
        guard let url = request.url, Origin.isAllowed(url) else {
            throw ModelDownloadError.insecureURL((request.url ?? URL(fileURLWithPath: "/")).withoutQuery)
        }
        var request = request
        // The bytes must be the file's, not a compressed form of it: sizes, ranges and hashes refer to the file.
        request.setValue("identity", forHTTPHeaderField: "Accept-Encoding")
        if let authorization, Origin(url) == origin {
            request.setValue(authorization, forHTTPHeaderField: "Authorization")
        }
        let task = session.dataTask(with: request)
        let transfer = Transfer(origin: origin, authorization: authorization, onResponse: onResponse, onData: onData)
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                transfer.state.withLock { $0.continuation = continuation }
                delegate.transfers.withLock { $0[task.taskIdentifier] = transfer }
                task.resume()
            }
        } onCancel: {
            task.cancel()
        }
    }

    /// GETs `request` and returns the response with its whole body, which may not exceed `maximumSize` bytes.
    package func data(for request: URLRequest, origin: Origin, authorization: String?, maximumSize: Int)
        async throws -> (HTTPURLResponse, Data)
    {
        let body = Mutex(Data())
        let response = try await send(request, origin: origin, authorization: authorization, onResponse: { _ in },
                                      onData: { piece in
            try body.withLock { body in
                guard body.count + piece.count <= maximumSize else { throw URLError(.dataLengthExceedsMaximum) }
                body.append(piece)
            }
        })
        return (response, body.withLock { $0 })
    }
}

/// One request in flight: its handlers, its redirect rule, and how it ends.
private final class Transfer: Sendable {
    struct State {
        var continuation: CheckedContinuation<HTTPURLResponse, any Error>?
        /// The first error a handler or the redirect rule raised; it replaces the cancellation it causes.
        var failure: (any Error)?
    }

    let origin: HTTPClient.Origin
    let authorization: String?
    let onResponse: @Sendable (HTTPURLResponse) throws -> Void
    let onData: @Sendable (Data) throws -> Void
    let state = Mutex(State())

    init(origin: HTTPClient.Origin, authorization: String?, onResponse: @escaping @Sendable (HTTPURLResponse) throws -> Void,
         onData: @escaping @Sendable (Data) throws -> Void) {
        self.origin = origin
        self.authorization = authorization
        self.onResponse = onResponse
        self.onData = onData
    }

    func fail(_ error: any Error) {
        state.withLock { if $0.failure == nil { $0.failure = error } }
    }

    var hasFailed: Bool { state.withLock { $0.failure != nil } }
}

private final class SessionDelegate: NSObject, URLSessionDataDelegate, Sendable {
    let transfers = Mutex<[Int: Transfer]>([:])

    private func transfer(_ task: URLSessionTask) -> Transfer? {
        transfers.withLock { $0[task.taskIdentifier] }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
        guard let transfer = transfer(task), let url = request.url else { return completionHandler(nil) }
        guard transfer.origin.allowsRedirect(to: url) else {
            transfer.fail(ModelDownloadError.insecureURL(url.withoutQuery))
            task.cancel()
            return completionHandler(nil)
        }
        // Built from the original request rather than taken as URLSession proposes, so that what is carried over
        // does not depend on the loader: every header (Range and If-Range matter for resuming) except
        // Authorization, which is added back only when the target is the endpoint's own origin.
        var redirected = URLRequest(url: url, cachePolicy: request.cachePolicy, timeoutInterval: request.timeoutInterval)
        for (field, value) in task.originalRequest?.allHTTPHeaderFields ?? [:]
            where field.caseInsensitiveCompare("Authorization") != .orderedSame {
            redirected.setValue(value, forHTTPHeaderField: field)
        }
        if let authorization = transfer.authorization, HTTPClient.Origin(url) == transfer.origin {
            redirected.setValue(authorization, forHTTPHeaderField: "Authorization")
        }
        completionHandler(redirected)
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive response: URLResponse,
                    completionHandler: @escaping @Sendable (URLSession.ResponseDisposition) -> Void) {
        guard let transfer = transfer(dataTask), !transfer.hasFailed else { return completionHandler(.cancel) }
        do {
            guard let response = response as? HTTPURLResponse else { throw URLError(.badServerResponse) }
            try transfer.onResponse(response)
            completionHandler(.allow)
        } catch {
            transfer.fail(error)
            completionHandler(.cancel)
        }
    }

    func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
        guard let transfer = transfer(dataTask), !transfer.hasFailed else { return }
        do {
            try transfer.onData(data)
        } catch {
            transfer.fail(error)
            dataTask.cancel()
        }
    }

    func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: (any Error)?) {
        guard let transfer = transfers.withLock({ $0.removeValue(forKey: task.taskIdentifier) }) else { return }
        let (continuation, failure) = transfer.state.withLock { state in
            defer { state.continuation = nil }
            return (state.continuation, state.failure)
        }
        if let failure {
            continuation?.resume(throwing: failure)
        } else if let error {
            // Only `send`'s cancellation handler cancels a transfer without recording a failure first.
            let cancelled = (error as? URLError)?.code == .cancelled
            continuation?.resume(throwing: cancelled ? CancellationError() : error)
        } else if let response = task.response as? HTTPURLResponse {
            continuation?.resume(returning: response)
        } else {
            continuation?.resume(throwing: URLError(.badServerResponse))
        }
    }
}
