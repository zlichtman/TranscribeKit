import CoreML
import CryptoKit
import Foundation

/// Compiles `.mlpackage` models to `.mlmodelc` once and keeps the result in a cache directory outside the model
/// folder (by default `Caches/TranscribeKit/CompiledModels` in the user's or app's caches directory).
///
/// A compiled model is found again by a key over the package's absolute path, the size and modification date of
/// every file in it, and the OS version: rebuilding a package in place, or an OS update (which can change the
/// compiler), gives a new key and so a fresh compile. Entries are never deleted by this type; the system may
/// purge the caches directory.
package enum CompiledModelCache {
    /// `<caches>/TranscribeKit/CompiledModels`.
    package static var defaultDirectory: URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        return caches.appendingPathComponent("TranscribeKit/CompiledModels", isDirectory: true)
    }

    /// The compiled form of the package at `packageURL`, compiling it into `cacheDirectory` if no compiled copy
    /// with the same key is there. Safe against another process compiling the same package at the same time: the
    /// compiled model is moved into place in one step, and a copy that got there first is kept.
    package static func compiledModel(for packageURL: URL, in cacheDirectory: URL) async throws -> URL {
        let fileManager = FileManager.default
        let destination = try location(for: packageURL, in: cacheDirectory)
        if fileManager.fileExists(atPath: destination.path) {
            return destination
        }
        try fileManager.createDirectory(at: cacheDirectory, withIntermediateDirectories: true)
        let temporary = try await MLModel.compileModel(at: packageURL)
        defer { try? fileManager.removeItem(at: temporary) }
        do {
            try fileManager.moveItem(at: temporary, to: destination)
        } catch where fileManager.fileExists(atPath: destination.path) {
            // Compiled concurrently by someone else; theirs is the same model.
        }
        return destination
    }

    /// Whether a compiled copy of the package at `packageURL` is already in `cacheDirectory`, so that
    /// `compiledModel(for:in:)` will not compile.
    package static func isCached(_ packageURL: URL, in cacheDirectory: URL) -> Bool {
        guard let destination = try? location(for: packageURL, in: cacheDirectory) else { return false }
        return FileManager.default.fileExists(atPath: destination.path)
    }

    /// Where the compiled copy of the package at `packageURL` is kept in `cacheDirectory`.
    private static func location(for packageURL: URL, in cacheDirectory: URL) throws -> URL {
        let name = packageURL.deletingPathExtension().lastPathComponent
        return cacheDirectory.appendingPathComponent("\(name)-\(try key(for: packageURL)).mlmodelc")
    }

    /// 32 hexadecimal digits of a SHA-256 over the package's identity (see the type's documentation).
    package static func key(for packageURL: URL) throws -> String {
        let root = packageURL.standardizedFileURL.resolvingSymlinksInPath()
        let keys: [URLResourceKey] = [.isRegularFileKey, .fileSizeKey, .contentModificationDateKey]
        guard let enumerator = FileManager.default.enumerator(at: root, includingPropertiesForKeys: keys) else {
            throw CocoaError(.fileReadUnknown, userInfo: [NSFilePathErrorKey: root.path])
        }
        var entries: [String] = []
        for case let file as URL in enumerator {
            let values = try file.resourceValues(forKeys: Set(keys))
            guard values.isRegularFile == true else { continue }
            let relative = String(file.resolvingSymlinksInPath().path.dropFirst(root.path.count))
            let modified = values.contentModificationDate?.timeIntervalSince1970 ?? 0
            entries.append("\(relative)\t\(values.fileSize ?? -1)\t\(modified)")
        }
        let identity = ([root.path, ProcessInfo.processInfo.operatingSystemVersionString] + entries.sorted())
            .joined(separator: "\n")
        let digest = SHA256.hash(data: Data(identity.utf8))
        return digest.prefix(16).map { String(format: "%02x", $0) }.joined()
    }
}
