import Foundation
import Testing
@testable import CaptionEditing

@Suite("Videos selected in Photos")
struct MediaTests {
    @Test func sameNamedVideosStayIndependentAndLeaveOriginalUntouched() throws {
        let files = FileManager.default
        let scratch = files.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try files.createDirectory(at: scratch, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: scratch) }
        let original = scratch.appendingPathComponent("Film 01.mov")
        try Data([1, 2, 3]).write(to: original)
        var first: PickedMovie? = try PickedMovie(copying: original)
        let copy = try #require(first?.url)
        #expect(copy != original)
        #expect(copy.lastPathComponent == original.lastPathComponent)
        try Data([4, 5]).write(to: original)
        let second = try PickedMovie(copying: original)
        #expect(copy != second.url)
        #expect(try Data(contentsOf: copy) == Data([1, 2, 3]))
        first = nil
        #expect(!files.fileExists(atPath: copy.path))
        #expect(try Data(contentsOf: original) == Data([4, 5]))
        #expect(try Data(contentsOf: second.url) == Data([4, 5]))
    }

    @Test func rejectsNonFiles() throws {
        let remote = try #require(URL(string: "https://example.invalid/clip.mov"))
        #expect(throws: CocoaError.self) { try PickedMovie(copying: remote) }
        #expect(throws: CocoaError.self) { try PickedMovie(copying: FileManager.default.temporaryDirectory) }
    }
}
