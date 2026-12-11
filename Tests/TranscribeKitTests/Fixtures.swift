import Foundation
import ParityKit
import Testing

/// The fixtures written by `python -m ctk.swift_fixtures` (see conversion/ctk/swift_fixtures.py).
enum Fixtures {
    static func url(_ name: String) -> URL {
        guard let directory = Bundle.module.url(forResource: "Fixtures", withExtension: nil) else {
            preconditionFailure("the Fixtures folder is not in the test bundle")
        }
        return directory.appendingPathComponent(name)
    }

    static func npy(_ name: String) throws -> NpyArray {
        try NpyArray(contentsOf: url(name))
    }

    static func floats(_ name: String) throws -> [Float] {
        try npy(name).floats()
    }

    static func json<T: Decodable>(_ name: String, as type: T.Type = T.self) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(contentsOf: url(name)))
    }
}

/// The local snapshot of the Nano model, named by the environment variable `CTK_SNAPSHOT_DIR`, for the tests that
/// need `tokenizer.json` or the test clips (neither is bundled with the package).
enum Snapshot {
    static let variable = "CTK_SNAPSHOT_DIR"
    static let directory: URL? = ProcessInfo.processInfo.environment[variable].map { URL(fileURLWithPath: $0) }
    static let isAvailable = directory != nil
    static let skipMessage: Comment = "set CTK_SNAPSHOT_DIR to the snapshot folder of CohereLabs/cohere-transcribe-2.0-nano (with tokenizer.json and tests/audio) to run this test"
}
