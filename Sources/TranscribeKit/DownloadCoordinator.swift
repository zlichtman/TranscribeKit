import Foundation
import Synchronization

/// Runs at most one download per key (a variant folder) at a time in this process, shared by every caller that
/// asks for the same thing (the same identity: repository and revision) while it runs.
///
/// The download is an unstructured task of its own, so that one caller giving up does not stop it for the others.
/// Each caller waits on its own continuation: a cancelled caller gets `CancellationError` at once, and when the
/// last waiting caller is cancelled the download is cancelled too. A caller that cannot join the running download
/// (it was cancelled and is winding down, or it fetches another revision into the same folder) gets a new one,
/// which starts once the running one has finished touching the files. Progress goes to every waiting caller.
package final class DownloadCoordinator: Sendable {
    package typealias Progress = @Sendable (ModelDownloadProgress) -> Void

    /// The coordinator `HuggingFaceModelStore` uses, shared by all stores in the process.
    package static let shared = DownloadCoordinator()

    private struct Waiter {
        let continuation: CheckedContinuation<DownloadOutcome, any Error>
        let progress: Progress?
    }

    private struct Job {
        let identity: String
        var task: Task<Void, Never>?
        var waiters: [UUID: Waiter] = [:]
        var isCancelled = false
    }

    private struct State {
        var jobs: [UUID: Job] = [:]
        /// The newest job of each key: the one a caller may join, and the one a new job waits for.
        var newest: [String: UUID] = [:]
    }

    private let state = Mutex(State())

    package init() {}

    /// The result of `operation` for `key`, run now or joined if a job of the same `identity` already runs for
    /// it. `operation` gets a function that reports progress to all waiting callers.
    package func run(key: String, identity: String, progress: Progress?,
                     operation: @escaping @Sendable (_ report: @escaping Progress) async throws -> DownloadOutcome)
        async throws -> DownloadOutcome
    {
        let waiterID = UUID()
        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { continuation in
                state.withLock { state in
                    // Checked under the lock that `cancel` takes, so a cancellation is never missed.
                    if Task.isCancelled { return continuation.resume(throwing: CancellationError()) }
                    let waiter = Waiter(continuation: continuation, progress: progress)
                    if let id = state.newest[key], var job = state.jobs[id], !job.isCancelled, job.identity == identity {
                        job.waiters[waiterID] = waiter
                        state.jobs[id] = job
                        return
                    }
                    let previous = state.newest[key].flatMap { state.jobs[$0]?.task }
                    let id = UUID()
                    var job = Job(identity: identity)
                    job.waiters[waiterID] = waiter
                    job.task = Task {
                        await previous?.value
                        let result: Result<DownloadOutcome, any Error>
                        do {
                            result = .success(try await operation { self.report($0, jobID: id) })
                        } catch {
                            result = .failure(error)
                        }
                        self.finish(id, key: key, result: result)
                    }
                    state.jobs[id] = job
                    state.newest[key] = id
                }
            }
        } onCancel: {
            cancel(waiterID)
        }
    }

    /// Whether a download for `key` is running.
    package func isRunning(_ key: String) -> Bool {
        state.withLock { $0.newest[key] != nil }
    }

    /// Takes the same lock as `run` registering the waiter: either the waiter is found here, or `run` sees the task
    /// cancelled.
    private func cancel(_ waiterID: UUID) {
        let waiter: Waiter? = state.withLock { state in
            guard let jobID = state.jobs.first(where: { $0.value.waiters[waiterID] != nil })?.key,
                  var job = state.jobs[jobID], let waiter = job.waiters.removeValue(forKey: waiterID)
            else { return nil }
            if job.waiters.isEmpty {
                job.isCancelled = true
                job.task?.cancel()
            }
            state.jobs[jobID] = job
            return waiter
        }
        waiter?.continuation.resume(throwing: CancellationError())
    }

    private func report(_ progress: ModelDownloadProgress, jobID: UUID) {
        let handlers = state.withLock { $0.jobs[jobID]?.waiters.values.compactMap(\.progress) ?? [] }
        for handler in handlers { handler(progress) }
    }

    private func finish(_ jobID: UUID, key: String, result: Result<DownloadOutcome, any Error>) {
        let waiters = state.withLock { state in
            if state.newest[key] == jobID { state.newest[key] = nil }
            return state.jobs.removeValue(forKey: jobID).map { Array($0.waiters.values) } ?? []
        }
        for waiter in waiters { waiter.continuation.resume(with: result) }
    }
}
