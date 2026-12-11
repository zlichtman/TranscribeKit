@testable import TranscribeKit
import Foundation
import Synchronization
import Testing

@Suite("Model discovery and loading progress")
struct ModelDiscoveryTests {
    /// A temporary root holding the given variant folders (made by `ModelFolderTests.makeFolder`) under the given
    /// names.
    static func makeRoot(_ folders: [String: URL]) throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-root-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        for (name, folder) in folders {
            try FileManager.default.moveItem(at: folder, to: root.appendingPathComponent(name))
        }
        return root
    }

    @Test func describesAFolderWithoutLoadingIt() throws {
        let directory = try ModelFolderTests.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let description = try ModelDescription(directory: directory)
        #expect(description.name == directory.lastPathComponent)
        #expect(description.variant == "nano-fp16")
        #expect(description.precision == "fp16")
        #expect(description.sourceRepository == "CohereLabs/cohere-transcribe-2.0-nano")
        #expect(description.supportedLanguages.count == 14)
        #expect(description.supportedLanguages.first == .arabic)
        #expect(!description.isCompiled)

        let compiled = try ModelFolderTests.makeFolder(compiled: true)
        defer { try? FileManager.default.removeItem(at: compiled) }
        #expect(try ModelDescription(directory: compiled).isCompiled)
    }

    @Test func listsTheUsableVariantFoldersSortedByName() throws {
        let broken = try ModelFolderTests.makeFolder()
        try FileManager.default.removeItem(at: broken.appendingPathComponent("CrossKV.mlpackage"))
        let stateful = try ModelFolderTests.makeFolder(
            config: ModelFolderTests.config.replacingOccurrences(of: "\"explicit\"", with: "\"stateful\""))
        let root = try Self.makeRoot([
            "nano-fp32": try ModelFolderTests.makeFolder(), "nano-fp16": try ModelFolderTests.makeFolder(compiled: true),
            "2b-fp16": try ModelFolderTests.makeFolder(), "half-built": broken, "stateful": stateful,
        ])
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root.appendingPathComponent("logs"), withIntermediateDirectories: true)
        try Data("x".utf8).write(to: root.appendingPathComponent("notes.txt"))

        let models = try LocalModelStore(root: root).availableModels()
        #expect(models.map(\.name) == ["2b-fp16", "nano-fp16", "nano-fp32"])
        #expect(models.map(\.isCompiled) == [false, true, false])
        #expect(models.allSatisfy { $0.directory.deletingLastPathComponent().standardizedFileURL.path == root.standardizedFileURL.path })
    }

    @Test func anEmptyRootHasNoModelsAndAMissingRootThrows() throws {
        let root = try Self.makeRoot([:])
        defer { try? FileManager.default.removeItem(at: root) }
        #expect(try LocalModelStore(root: root).availableModels().isEmpty)
        let missing = root.appendingPathComponent("no-such-folder")
        #expect(throws: TranscriptionError.modelNotFound(missing)) { try LocalModelStore(root: missing).availableModels() }
    }

    @Test func countsCompileStepsOnlyForPackagesNotYetCompiled() throws {
        let directory = try ModelFolderTests.makeFolder()
        defer { try? FileManager.default.removeItem(at: directory) }
        let cache = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-cache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: cache) }
        let folder = try ModelFolder(directory: directory)

        let events = Mutex<[ModelLoadingProgress]>([])
        let reporter = LoadingProgressReporter(folder: folder, compiledModelCache: cache) { event in
            events.withLock { $0.append(event) }
        }
        for model in ModelFolder.Model.allCases {
            reporter.report(.compiling, model: model.rawValue)
            reporter.report(.loading, model: model.rawValue)
        }
        reporter.report(.warmingUp, model: nil)
        let all = events.withLock { $0 }
        #expect(all.count == 7)
        #expect(all.map(\.fractionCompleted) == (0 ..< 7).map { Double($0) / 7 })
        #expect(all.last == ModelLoadingProgress(step: .warmingUp, model: nil, fractionCompleted: 6.0 / 7))

        // Once a package has a compiled copy in the cache, its compile step is no longer counted.
        let crossKV = try #require(folder.modelURLs[.crossKV])
        #expect(!CompiledModelCache.isCached(crossKV, in: cache))
        try FileManager.default.createDirectory(
            at: cache.appendingPathComponent("CrossKV-\(try CompiledModelCache.key(for: crossKV)).mlmodelc"),
            withIntermediateDirectories: true)
        #expect(CompiledModelCache.isCached(crossKV, in: cache))
        let fractions = Mutex<[Double]>([])
        let second = LoadingProgressReporter(folder: folder, compiledModelCache: cache) { event in
            fractions.withLock { $0.append(event.fractionCompleted) }
        }
        second.report(.loading, model: "AudioEncoder")
        second.report(.loading, model: "CrossKV")
        #expect(fractions.withLock { $0 } == [0, 1.0 / 6])
    }

    @Test func stepsAreOpenForNewValues() {
        #expect(ModelLoadingProgress.Step.compiling.rawValue == "compiling")
        #expect(ModelLoadingProgress.Step(rawValue: "downloading").description == "downloading")
    }
}
