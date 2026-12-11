import CryptoKit
import Foundation

/// The download list of a published variant: `manifest.json` in its folder, as `python -m ctk.package` writes it
/// (conversion/ctk/package.py, format 1).
///
/// Only the fields the download needs are read; the manifest's other fields (model metadata, export options) are
/// kept in the file on disk but not decoded. A manifest is validated when decoded, because its paths come from the
/// network and become file paths: each must be relative, stay inside the variant folder, and be listed once.
package struct ModelManifest: Sendable, Equatable {
    /// One file of the variant.
    package struct File: Sendable, Equatable {
        /// Relative to the variant folder, components separated by `/` (for example
        /// `"AudioEncoder.mlmodelc/weights/weight.bin"`).
        package let path: String
        /// Bytes.
        package let size: Int64
        /// Lowercase hexadecimal SHA-256 of the contents.
        package let sha256: String
    }

    /// The only format this runtime reads.
    package static let formatVersion = 1
    /// The manifest's own file name in a variant folder (it does not list itself).
    package static let fileName = "manifest.json"
    /// A manifest is a few kilobytes; anything far larger is not one, and is not read into memory.
    package static let maximumSize = 1 << 20

    /// The variant's name, which is also its folder name in the repository (for example `"nano-fp16"`).
    package let variant: String
    /// The sum of the files' sizes, in bytes.
    package let totalSize: Int64
    package let files: [File]

    /// Decodes and validates `data`.
    /// - Throws: `ModelDownloadError.invalidManifest` saying what is wrong.
    package init(data: Data) throws(ModelDownloadError) {
        guard data.count <= Self.maximumSize else { throw .invalidManifest(.tooLarge) }
        let raw: Raw
        do {
            raw = try JSONDecoder().decode(Raw.self, from: data)
        } catch {
            throw .invalidManifest(.unreadable)
        }
        guard raw.formatVersion == Self.formatVersion else { throw .invalidManifest(.unsupportedFormat(raw.formatVersion)) }
        guard !raw.files.isEmpty else { throw .invalidManifest(.noFiles) }
        var seen = Set<String>()
        var sum: Int64 = 0
        for file in raw.files {
            guard Self.isAcceptable(file.path) else { throw .invalidManifest(.badPath(file.path)) }
            // As the default APFS volumes compare them: ignoring case and Unicode normalization.
            guard seen.insert(Self.fileSystemKey(file.path)).inserted else {
                throw .invalidManifest(.duplicatePath(file.path))
            }
            guard file.size >= 0 else { throw .invalidManifest(.negativeSize(file.path)) }
            guard Self.isSHA256(file.sha256) else { throw .invalidManifest(.badHash(file.path)) }
            let (total, overflow) = sum.addingReportingOverflow(file.size)
            guard !overflow else { throw .invalidManifest(.wrongTotal(declared: raw.totalSize, sum: nil)) }
            sum = total
        }
        // A path that is also a folder of another ("a" and "a/b") cannot be laid out on disk.
        for file in raw.files {
            let key = Self.fileSystemKey(file.path) + "/"
            if seen.contains(where: { $0.hasPrefix(key) }) { throw .invalidManifest(.fileAndFolder(file.path)) }
        }
        guard sum == raw.totalSize else { throw .invalidManifest(.wrongTotal(declared: raw.totalSize, sum: sum)) }
        variant = raw.variant
        totalSize = raw.totalSize
        files = raw.files.map { File(path: $0.path, size: $0.size, sha256: $0.sha256) }
    }

    /// Whether `path` can be a file of a variant folder: relative, made of non-empty components other than `.` and
    /// `..`, without backslashes or NUL, and not one of the files the store itself keeps in the folder (compared as
    /// the file system compares names).
    static func isAcceptable(_ path: String) -> Bool {
        guard !path.isEmpty, !path.contains("\\"), !path.contains("\0") else { return false }
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        guard !components.contains(where: { $0.isEmpty || $0 == "." || $0 == ".." }) else { return false }
        let key = fileSystemKey(path)
        return key != fileSystemKey(fileName) && key != fileSystemKey(DownloadReceipt.fileName)
    }

    /// `path` as a case-insensitive, normalization-insensitive file system compares it.
    static func fileSystemKey(_ path: String) -> String {
        path.precomposedStringWithCanonicalMapping.lowercased()
    }

    static func isSHA256(_ text: String) -> Bool { isLowercaseHex(text, length: 64) }

    /// Whether `text` is `length` lowercase hexadecimal digits.
    static func isLowercaseHex(_ text: String, length: Int) -> Bool {
        text.utf8.count == length && text.utf8.allSatisfy { (48 ... 57).contains($0) || (97 ... 102).contains($0) }
    }

    /// The JSON as written by `ctk.package`.
    private struct Raw: Decodable {
        struct File: Decodable {
            let path: String
            let size: Int64
            let sha256: String
        }

        let formatVersion: Int
        let variant: String
        let totalSize: Int64
        let files: [File]

        enum CodingKeys: String, CodingKey {
            case formatVersion = "format_version", variant, totalSize = "total_size", files
        }
    }
}

extension SHA256.Digest {
    /// Lowercase hexadecimal, as in a manifest.
    var hexadecimal: String { map { String(format: "%02x", $0) }.joined() }
}
