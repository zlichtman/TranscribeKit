import Foundation
import Observation
import TranscribeKit

enum Variant: String, CaseIterable {
    case compact = "nano-8bit"
    case standard = "nano-fp16"

    var title: String { self == .compact ? "Nano 8-bit" : "Nano FP16" }
    var size: String { self == .compact ? "473 MB" : "0.9 GB" }
    var other: Self { self == .compact ? .standard : .compact }
}

@MainActor @Observable
final class ModelLibrary {
    private let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml")
    private let lastUsedKey = "lastLoadedModel"
    private var loadTask: Task<Void, Never>?
    private var request = UUID()
    private var folders: [String: URL] = [:]
    private var partial: Set<String> = []

    var selection = Variant.compact
    var choosing = true
    var error: String?
    private(set) var active: Variant?
    private(set) var transcriber: Transcriber?
    private(set) var downloading: Variant?
    private(set) var progress: ModelDownloadProgress?
    var loading: Bool { loadTask != nil }

    func installed(_ variant: Variant) -> Bool { folders[variant.rawValue] != nil }
    func bundled(_ variant: Variant) -> Bool { variant == Studio.bundledSpeech }
    func unfinished(_ variant: Variant) -> Bool { partial.contains(variant.rawValue) }

    func restore() {
        refresh()
        // Never initiate a network transfer at launch.
        let previous = UserDefaults.standard.string(forKey: lastUsedKey).flatMap(Variant.init(rawValue:))
        let variant = previous.flatMap { installed($0) ? $0 : nil } ?? Studio.bundledSpeech ?? .compact
        guard installed(variant), previous != nil || bundled(variant) else { return }
        selection = variant
        load()
    }

    private func refresh() {
        defer { if let bundled = Studio.bundledSpeech { folders[bundled.rawValue] = Studio.speechDirectory } }
        do {
            let current = try store.downloadedModels().filter(\.isCurrent)
            folders = Dictionary(uniqueKeysWithValues: current.map { ($0.name, $0.directory) })
            partial = Set(try store.unfinishedDownloads().map(\.name))
        } catch {
            self.error = error.localizedDescription
        }
    }

    func load(both: Bool = false) {
        guard !loading else { return }
        let variant = selection
        if active == variant && !both {
            choosing = false
            return
        }
        choosing = true
        error = nil
        loadTask = Task {
            defer {
                loadTask = nil
                downloading = nil
                progress = nil
                refresh()
            }
            do {
                // Download the selected model first so it remains usable if the second fails.
                let directory = try await prepare(variant)
                if both { _ = try await prepare(variant.other) }
                try Task.checkCancellation()
                // Release the previous model before loading its replacement. Clear the
                // preference first to avoid retrying a failed load on every launch.
                transcriber = nil
                active = nil
                UserDefaults.standard.removeObject(forKey: lastUsedKey)
                let model = try await Transcriber(modelDirectory: directory)
                try Task.checkCancellation()
                transcriber = model
                active = variant
                UserDefaults.standard.set(variant.rawValue, forKey: lastUsedKey)
                choosing = false
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
    }

    private func prepare(_ variant: Variant) async throws -> URL {
        try Task.checkCancellation()
        if let directory = folders[variant.rawValue] { return directory }
        let id = UUID()
        request = id
        downloading = variant
        defer {
            downloading = nil
            progress = nil
        }
        return try await store.directory(for: variant.rawValue) { update in
            Task { @MainActor in
                guard self.request == id, self.downloading == variant else { return }
                self.progress = update
            }
        }
    }

    func cancel() { loadTask?.cancel() }

    func removeSelection() {
        guard !loading, !bundled(selection) else { return }
        do {
            try store.remove(selection.rawValue)
            if active == selection {
                transcriber = nil
                active = nil
                UserDefaults.standard.removeObject(forKey: lastUsedKey)
            }
            refresh()
        } catch {
            self.error = error.localizedDescription
        }
    }
}
