import TranscribeKit
import Foundation

/// One parity dump folder (docs/model-contract.md section 5): a clip in one mode, or a long-form clip whose
/// `meta.json` lists chunks (only `meta.json` and `audio.npy` are dumped for those).
package struct ParityCase: Sendable {
    package struct Meta: Decodable, Sendable {
        package let language: String?
        package let mode: String
        package let dither: Double
        package let numSamples: Int
        package let numFeatureFrames: Int?
        package let numEncoderFrames: Int?
        package let promptIds: [Int]?
        package let tokenIds: [Int]?
        package let text: String
        package let chunks: [Chunk]?
    }

    package struct Chunk: Decodable, Sendable {
        package let start: Int
        package let end: Int
        package let numFeatureFrames: Int
        package let numEncoderFrames: Int
        package let promptIds: [Int]
        package let tokenIds: [Int]
        package let text: String
    }

    /// The folder name, `<sample_id>__<mode>`, or `longform/<name>`.
    package let name: String
    package let directory: URL
    package let meta: Meta

    package var isLongForm: Bool { meta.chunks != nil }
    package var language: Language? { meta.language.map(Language.init(rawValue:)) }
    package var mode: TranscriptMode { TranscriptMode(rawValue: meta.mode) }

    package init(name: String, directory: URL) throws {
        self.name = name
        self.directory = directory
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        meta = try decoder.decode(Meta.self, from: Data(contentsOf: directory.appendingPathComponent("meta.json")))
    }

    package func array(_ file: String) throws -> NpyArray {
        try NpyArray(contentsOf: directory.appendingPathComponent(file))
    }

    /// Every case under a parity folder (`<root>/<case>/meta.json`, and `<root>/longform/<name>/meta.json`), sorted
    /// by name.
    package static func all(in root: URL) throws -> [ParityCase] {
        let fileManager = FileManager.default
        func folders(_ url: URL) throws -> [String] {
            try fileManager.contentsOfDirectory(atPath: url.path).filter {
                fileManager.fileExists(atPath: url.appendingPathComponent($0).appendingPathComponent("meta.json").path)
            }.sorted()
        }
        var cases = try folders(root).map { try ParityCase(name: $0, directory: root.appendingPathComponent($0)) }
        let longForm = root.appendingPathComponent("longform")
        if fileManager.fileExists(atPath: longForm.path) {
            cases += try folders(longForm).map {
                try ParityCase(name: "longform/\($0)", directory: longForm.appendingPathComponent($0))
            }
        }
        return cases
    }
}

/// The largest and second-largest values of a logits row: the reference's own margin at a step.
package struct TopTwo: Sendable, Codable, Equatable {
    package let index: Int
    package let value: Float
    package let secondIndex: Int
    package let secondValue: Float

    package var gap: Double { Double(value) - Double(secondValue) }

    package init<C: Collection<Float>>(_ values: C) where C.Index == Int {
        var best = (index: -1, value: -Float.infinity), second = (index: -1, value: -Float.infinity)
        for (i, value) in zip(values.indices, values) {
            if value > best.value {
                second = best
                best = (i - values.startIndex, value)
            } else if value > second.value {
                second = (i - values.startIndex, value)
            }
        }
        index = best.index
        value = best.value
        secondIndex = second.index
        secondValue = second.value
    }
}
