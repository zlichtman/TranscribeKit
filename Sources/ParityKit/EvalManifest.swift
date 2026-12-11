import CryptoKit
import Foundation

/// An evaluation manifest (docs/research/17-evaluation-plan.md, section 6.3), as `python -m ctk.eval.prepare`
/// writes it: JSON Lines in UTF-8, a header line (`"type": "manifest"`) then one `"utterance"` line per utterance.
///
/// Only the fields the runners need are decoded; the Python side (`ctk.eval.formats`) owns the format. `audio` is
/// relative to the header's `audio_root`, which is relative to the manifest's folder unless absolute. Durations
/// are seconds; `numSamples` counts samples at 16 kHz as decoded.
package struct EvalManifest: Sendable {
    package struct Header: Decodable, Sendable {
        package let type: String
        package let formatVersion: Int
        package let name: String
        package let audioRoot: String
        package let numUtterances: Int
    }

    package struct Utterance: Decodable, Sendable, Equatable {
        package let id: String
        package let audio: String
        package let language: String
        package let sha256: String?
        package let numSamples: Int?
        package let durationS: Double?
    }

    package enum ReadError: Error, Equatable, CustomStringConvertible {
        case noHeader
        case unsupportedVersion(Int)
        case notAnUtterance(line: Int)
        case duplicateID(String)
        case countMismatch(header: Int, lines: Int)

        package var description: String {
            switch self {
            case .noHeader: "the first line is not a manifest header"
            case .unsupportedVersion(let version): "format_version \(version), expected \(EvalManifest.formatVersion)"
            case .notAnUtterance(let line): "line \(line) is not an utterance"
            case .duplicateID(let id): "duplicate id \(id)"
            case .countMismatch(let header, let lines): "the header says \(header) utterances, the file has \(lines)"
            }
        }
    }

    package static let formatVersion = 1

    package let url: URL
    package let header: Header
    package let utterances: [Utterance]
    /// SHA-256 of the manifest file's bytes, lowercase hex: result files name their manifest by it.
    package let sha256: String

    package var name: String { header.name }

    package var audioRoot: URL {
        header.audioRoot.hasPrefix("/")
            ? URL(fileURLWithPath: header.audioRoot)
            : url.deletingLastPathComponent().appendingPathComponent(header.audioRoot)
    }

    package func audioURL(_ utterance: Utterance) -> URL {
        audioRoot.appendingPathComponent(utterance.audio)
    }

    package init(contentsOf url: URL) throws {
        let data = try Data(contentsOf: url)
        try self.init(data: data, url: url)
    }

    package init(data: Data, url: URL) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        struct Kind: Decodable { let type: String? }
        let lines = data.split(separator: UInt8(ascii: "\n")).filter { !$0.allSatisfy { $0 == 32 || $0 == 13 } }
        guard let first = lines.first, (try? decoder.decode(Kind.self, from: first))?.type == "manifest" else {
            throw ReadError.noHeader
        }
        let header = try decoder.decode(Header.self, from: first)
        guard header.formatVersion == Self.formatVersion else { throw ReadError.unsupportedVersion(header.formatVersion) }
        var utterances: [Utterance] = []
        var seen = Set<String>()
        for (index, line) in lines.dropFirst().enumerated() {
            guard try decoder.decode(Kind.self, from: line).type == "utterance" else {
                throw ReadError.notAnUtterance(line: index + 2)
            }
            let utterance = try decoder.decode(Utterance.self, from: line)
            guard seen.insert(utterance.id).inserted else { throw ReadError.duplicateID(utterance.id) }
            utterances.append(utterance)
        }
        guard header.numUtterances == utterances.count else {
            throw ReadError.countMismatch(header: header.numUtterances, lines: utterances.count)
        }
        self.url = url
        self.header = header
        self.utterances = utterances
        sha256 = SHA256Digest.hex(of: data)
    }
}

package enum SHA256Digest {
    /// Lowercase hex SHA-256 of `data`.
    package static func hex(of data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    /// Lowercase hex SHA-256 of a file, read in 1 MB blocks.
    package static func hex(ofFile url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while let block = try handle.read(upToCount: 1 << 20), !block.isEmpty {
            hasher.update(data: block)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
