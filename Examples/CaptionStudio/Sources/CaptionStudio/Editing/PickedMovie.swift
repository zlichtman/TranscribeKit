import CoreTransferable
import Foundation
import UniformTypeIdentifiers

/// Photos owns its URL only for the duration of the import. Keep our own file
/// for the player and release it on cancellation, failure or project close.
final class PickedMovie: Transferable, Sendable {
    let url: URL
    private let directory: URL

    static var transferRepresentation: some TransferRepresentation {
        FileRepresentation(importedContentType: .movie) { received in
            try PickedMovie(copying: received.file)
        }
    }

    init(copying source: URL) throws {
        guard source.isFileURL, !source.hasDirectoryPath, !source.lastPathComponent.isEmpty,
              try source.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw CocoaError(.fileReadUnsupportedScheme)
        }
        try Task.checkCancellation()
        let files = FileManager.default
        directory = files.temporaryDirectory.appendingPathComponent("CaptionStudio-\(UUID().uuidString)", isDirectory: true)
        try files.createDirectory(at: directory, withIntermediateDirectories: false)
        url = directory.appendingPathComponent(source.lastPathComponent)
        do {
            try files.copyItem(at: source, to: url)
            try Task.checkCancellation()
        } catch {
            try? files.removeItem(at: directory)
            throw error
        }
    }

    deinit { try? FileManager.default.removeItem(at: directory) }
}
