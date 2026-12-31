import Foundation
import Testing
@testable import TranscribeKit

@Suite("Batch encoder queues")
struct LaneFeedTests {
    // Threads of their own: the other tests, run at the same time, can keep the global queues full for seconds.
    private typealias Feed = TranscriptionEngine.LaneFeed<Int>

    @Test func finishDrainsTheQueueForBothReaders() throws {
        let feed = Feed(capacity: 2)
        #expect(feed.takeIfReady() == nil)
        #expect(feed.put(.chunk(1)))
        #expect(feed.put(.chunk(2)))
        feed.finish()
        #expect(!feed.put(.chunk(3)))
        guard case .chunk(1) = feed.take(), case .chunk(2)? = feed.takeIfReady(),
              case .end = feed.take(), case .end? = feed.takeIfReady() else {
            Issue.record("The first two chunks must be followed by a permanent end")
            return
        }
    }

    @Test func cancellationWakesBothEncodersWithNoMoreWork() {
        let feed = Feed(capacity: 1)
        let started = DispatchGroup(), finished = DispatchGroup()
        for _ in 0 ..< 2 {
            started.enter()
            finished.enter()
            Thread.detachNewThread {
                defer { finished.leave() }
                started.leave()
                guard case .end = feed.take() else {
                    Issue.record("An encoder received work after cancellation")
                    return
                }
            }
        }
        #expect(started.wait(timeout: .now() + 30) == .success)
        feed.cancel()
        #expect(finished.wait(timeout: .now() + 30) == .success)
    }

    @Test func cancellationWithAFullBufferReleasesAllWriters() {
        let feed = Feed(capacity: 4)
        for index in 0 ..< 4 { #expect(feed.put(.chunk(index))) }
        let started = DispatchGroup(), finished = DispatchGroup()
        for index in 4 ..< 6 {
            started.enter()
            finished.enter()
            Thread.detachNewThread {
                defer { finished.leave() }
                started.leave()
                #expect(!feed.put(.chunk(index)))
            }
        }
        #expect(started.wait(timeout: .now() + 30) == .success)
        feed.cancel()
        feed.finish()
        #expect(finished.wait(timeout: .now() + 30) == .success)
        #expect(feed.isCancelled)
        guard case .end = feed.take(), case .end? = feed.takeIfReady() else {
            Issue.record("Cancelled queues must drop pending work")
            return
        }
        // The old semaphore-based queue trapped when released with unread entries.
    }
}
