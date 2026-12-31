#if os(macOS)
import AppKit
#endif
import AVFoundation
import Observation
import PhotosUI
import SwiftUI
import TranscribeKit
import UniformTypeIdentifiers

/// Retain sandbox access through playback, and through an asynchronous discard prompt.
private final class MediaAccess: Sendable {
    let url: URL
    private let movie: PickedMovie?
    private let scoped: Bool
    init(_ url: URL) {
        self.url = url
        movie = nil
        scoped = url.startAccessingSecurityScopedResource()
    }
    init(_ movie: PickedMovie) {
        self.movie = movie
        url = movie.url
        scoped = false
    }
    deinit { if scoped { url.stopAccessingSecurityScopedResource() } }
}

@MainActor @Observable
final class Studio {
    static let languages = ["ar", "zh", "nl", "en", "fr", "de", "el", "it", "ja", "ko", "pl", "pt", "es", "vi"]

    var language = "auto"
    var mode = TranscriptMode.verbatim
    private(set) var source: URL?
    private(set) var status: String?
    private(set) var progress: Double?
    private(set) var hasVideo = false
    private(set) var duration = 0.0
    private(set) var code: String?
    private(set) var draft = CaptionDraft()
    var original: [SubtitleCue] { draft.original }
    private(set) var words: [WordTimestamp] = []
    private(set) var waveform: [Float] = []
    private(set) var position = 0.0
    private(set) var playing = false
    private(set) var selected = 0
    var cues: [SubtitleCue] { draft.cues }
    var search = ""
    var problem: String?
    var saved: URL?
    var dirty: Bool { draft.dirty }
    var showingRecorder = false
    let dictation = Dictation()
    #if os(iOS)
    var importing = false
    var exporting = false
    var exportDocument: CaptionDocument?
    var discardPrompt = false
    @ObservationIgnored private var onDiscard: (() -> Void)?
    #endif

    private(set) var player: AVPlayer?
    @ObservationIgnored private var access: MediaAccess?
    @ObservationIgnored private var phase: UUID?
    @ObservationIgnored private var clock: Task<Void, Never>?
    @ObservationIgnored private var work: Task<Void, Never>?
    @ObservationIgnored private var transcriber: Transcriber?
    @ObservationIgnored private var aligner: WordAligner?

    var title: String {
        guard let source else { return "Caption Studio" }
        return source == sample ? "The classroom blog" : source.deletingPathExtension().lastPathComponent
    }

    static var resources: URL {
        Bundle.main.resourceURL!.appendingPathComponent("StudioResources/Local.nosync")
    }
    static var speechDirectory: URL { resources.appendingPathComponent("Nano") }
    static var alignerDirectory: URL { resources.appendingPathComponent("Aligner") }
    static let bundledSpeech: Variant? = {
        struct Config: Decodable { let variant: String }
        guard let data = try? Data(contentsOf: speechDirectory.appendingPathComponent("config.json")),
              let config = try? JSONDecoder().decode(Config.self, from: data),
              ["AudioEncoder.mlmodelc", "TextDecoder.mlmodelc", "tokenizer.json"].allSatisfy({
                  FileManager.default.fileExists(atPath: speechDirectory.appendingPathComponent($0).path)
              }) else { return nil }
        return Variant(rawValue: config.variant)
    }()
    static let includesModels = bundledSpeech != nil &&
        ["WordAligner.mlmodelc", "tokenizer.json", "alignment_tokenizer.json"].allSatisfy {
            FileManager.default.fileExists(atPath: alignerDirectory.appendingPathComponent($0).path)
        }

    var sample: URL? {
        let url = Self.resources.appendingPathComponent("Example.wav")
        return FileManager.default.fileExists(atPath: url.path) ? url : nil
    }

    func showRecorder() {
        guard work == nil, source == nil else { return }
        transcriber = nil
        aligner = nil
        showingRecorder = true
    }

    func choose() {
        guard work == nil, !showingRecorder, Self.includesModels else { return }
        #if os(macOS)
        let panel = NSOpenPanel()
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        panel.allowedContentTypes = [.audio, .movie, .mpeg4Movie, .quickTimeMovie]
        panel.prompt = "Open"
        if panel.runModal() == .OK, let url = panel.url { open(url) }
        #else
        importing = true
        #endif
    }

    #if os(macOS)
    func mayDiscard() -> Bool {
        guard dirty else { return true }
        let alert = NSAlert()
        alert.messageText = "Discard your caption edits?"
        alert.informativeText = "Export your captions to keep your changes."
        alert.addButton(withTitle: "Keep Editing")
        alert.addButton(withTitle: "Discard Changes")
        return alert.runModal() == .alertSecondButtonReturn
    }
    #else
    func resolveDiscard(_ accepted: Bool) {
        let action = onDiscard
        onDiscard = nil
        if accepted { action?() }
    }
    #endif

    private func replacingDraft(_ action: @escaping () -> Void) {
        #if os(macOS)
        if mayDiscard() { action() }
        #else
        if dirty {
            onDiscard = action
            discardPrompt = true
        } else {
            action()
        }
        #endif
    }

    func open(_ url: URL) {
        guard url.isFileURL, work == nil, !showingRecorder else { return }
        guard Self.includesModels else {
            problem = "This build includes live dictation only. Prepare the caption models before building in Xcode."
            return
        }
        let access = MediaAccess(url)
        replacingDraft { [weak self] in self?.beginOpen { access } }
    }

    func open(_ item: PhotosPickerItem) {
        guard work == nil, !showingRecorder, Self.includesModels else { return }
        replacingDraft { [weak self] in
            self?.beginOpen {
                guard let movie = try await item.loadTransferable(type: PickedMovie.self) else {
                    throw TranscriptionError.invalidAudio(reason: "Photos could not provide the selected video")
                }
                return MediaAccess(movie)
            }
        }
    }

    private func beginOpen(_ media: @escaping @MainActor () async throws -> MediaAccess) {
        pause()
        problem = nil
        let language = language == "auto" ? nil : Language(rawValue: language)
        let loading = UUID(), decoding = UUID(), timing = UUID()
        let options = TranscriptionOptions(language: language, mode: mode, progress: { [weak self] update in
            guard update.chunkCount > 1 else { return }
            let fraction = update.fractionCompleted
            Task { @MainActor in
                guard let self, self.phase == decoding else { return }
                self.progress = max(self.progress ?? 0, fraction)
            }
        })
        status = "Preparing media…"
        work = Task { [self] in
            defer { phase = nil; status = nil; progress = nil; work = nil }
            do {
                let access = try await media()
                try Task.checkCancellation()
                let url = access.url
                status = "Reading \(url.lastPathComponent)…"
                let audio = try await CaptionAudio(contentsOf: url)
                #if os(iOS)
                aligner = nil
                #endif
                if transcriber == nil {
                    status = "Loading speech model…"
                    phase = loading
                    var config = Transcriber.Configuration.default
                    #if os(iOS)
                    config.decodesInLanes = false
                    #endif
                    transcriber = try await Transcriber(modelDirectory: Self.speechDirectory, configuration: config) { [weak self] update in
                        Task { @MainActor in
                            guard let self, self.phase == loading else { return }
                            self.progress = max(self.progress ?? 0, update.fractionCompleted)
                        }
                    }
                }
                try Task.checkCancellation()
                status = "Transcribing \(url.lastPathComponent)…"
                phase = decoding
                progress = nil
                guard let result = try await transcriber?.transcribe(samples: audio.samples, options: options) else { return }
                #if os(iOS)
                // Limit simultaneous model residency on phones and small iPads.
                transcriber = nil
                #endif
                try Task.checkCancellation()
                phase = timing
                progress = nil
                guard !result.unprocessedText.isEmpty else {
                    problem = "No speech was found in this recording."
                    return
                }
                status = "Timing the words…"
                if aligner == nil {
                    aligner = try await WordAligner(modelDirectory: Self.alignerDirectory)
                }
                guard let aligner else { return }
                let alignment = try await aligner.align(result, samples: audio.samples) { [weak self] done, count in
                    guard count > 1 else { return }
                    Task { @MainActor in
                        guard let self, self.phase == timing else { return }
                        self.progress = Double(done) / Double(count)
                    }
                }
                let captions = alignment.subtitles
                guard !captions.isEmpty else {
                    problem = "The transcript contained no words that could be timed."
                    return
                }
                let peaks = await Self.peaks(in: audio.samples)
                try Task.checkCancellation()
                self.source = url
                self.hasVideo = audio.hasVideo
                self.code = result.language?.rawValue ?? result.inferredLanguage?.rawValue
                self.duration = result.timings.audioDuration
                self.words = alignment.words
                self.draft = CaptionDraft(captions, duration: self.duration)
                self.waveform = peaks
                self.selected = 0
                self.position = 0
                self.search = ""
                self.saved = nil
                self.player = AVPlayer(url: url)
                self.access = access
                #if os(iOS)
                self.aligner = nil
                #endif
            } catch {
                if !Task.isCancelled { problem = error.localizedDescription }
            }
        }
    }

    func cancel() {
        guard let work else { return }
        phase = nil
        status = "Cancelling…"
        work.cancel()
    }

    func close() {
        guard work == nil else { return }
        replacingDraft { [weak self] in self?.reset() }
    }

    private func reset() {
        pause()
        player = nil
        access = nil
        source = nil
        hasVideo = false
        draft = CaptionDraft()
        words = []
        waveform = []
        duration = 0
        position = 0
        selected = 0
        code = nil
        search = ""
        saved = nil
    }

    func playPause() {
        guard let player, work == nil else { return }
        if playing { pause(); return }
        #if os(iOS)
        do {
            try AVAudioSession.sharedInstance().setCategory(.playback, mode: .moviePlayback)
        } catch {
            problem = error.localizedDescription
            return
        }
        #endif
        if position >= duration - 0.04 { seek(0) }
        player.play()
        playing = true
        clock = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .milliseconds(40))
                guard !Task.isCancelled, let self, let player = self.player else { return }
                if let failure = player.currentItem?.error {
                    self.pause()
                    self.problem = failure.localizedDescription
                    return
                }
                let time = player.currentTime().seconds
                if time.isFinite {
                    self.update(time)
                    if time >= self.duration - 0.02 ||
                        (player.timeControlStatus == .paused && time >= self.duration - 0.3) {
                        self.pause()
                        self.update(self.duration)
                        return
                    }
                }
            }
        }
    }

    func pause() {
        clock?.cancel()
        clock = nil
        playing = false
        player?.pause()
    }

    func select(_ index: Int) {
        guard cues.indices.contains(index) else { return }
        seek(cues[index].start)
    }

    func seek(_ seconds: Double) {
        let time = max(0, min(seconds, duration))
        update(time)
        player?.seek(to: CMTime(seconds: time, preferredTimescale: 16_000), toleranceBefore: .zero, toleranceAfter: .zero)
    }

    private func update(_ time: Double) {
        position = time
        var low = 0, high = cues.count
        while low < high {
            let middle = (low + high) / 2
            if cues[middle].start <= time { low = middle + 1 } else { high = middle }
        }
        let index = max(0, low - 1)
        if index != selected { selected = index }
    }

    func edit(_ index: Int, _ text: String) {
        guard cues.indices.contains(index) else { return }
        if playing { pause() }
        draft.edit(index, text: text)
        saved = nil
    }

    func move(_ edge: CaptionDraft.Edge, by delta: Double, at index: Int) {
        guard draft.move(edge, by: delta, at: index) else { return }
        pause()
        saved = nil
        let cue = cues[index]
        seek(edge == .start ? cue.start : max(cue.start, cue.end - 0.45))
    }

    func restore(_ index: Int) {
        guard draft.restore(index) else {
            problem = "The original timing overlaps a neighboring caption. Adjust its timing first."
            return
        }
        pause()
        saved = nil
        select(index)
    }

    func export(_ format: SubtitleFormat) {
        guard work == nil, source != nil, !cues.isEmpty else { return }
        guard !cues.contains(where: { $0.text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty }) else {
            problem = "One caption is empty. Enter text or restore the original before exporting."
            return
        }
        pause()
        let document = CaptionDocument(format: format, cues: cues)
        #if os(macOS)
        let panel = NSSavePanel()
        panel.nameFieldStringValue = document.filename(for: title)
        panel.allowedContentTypes = [document.type]
        panel.prompt = "Export"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        do {
            try document.bytes.write(to: url, options: .atomic)
            saved = url
            draft.markSaved()
        } catch {
            problem = error.localizedDescription
        }
        #else
        exportDocument = document
        exporting = true
        #endif
    }

    #if os(iOS)
    func exported(_ result: Result<URL, any Error>) {
        defer { exportDocument = nil }
        switch result {
        case .success(let url):
            guard exportDocument?.cues == cues else { return }
            saved = url
            draft.markSaved()
        case .failure(let error):
            if (error as? CocoaError)?.code != .userCancelled { problem = error.localizedDescription }
        }
    }

    func releaseIdleModels() {
        guard work == nil else { return }
        aligner = nil
        transcriber = nil
    }
    #endif

    /// Use exactly the samples that went to both models, including any video edit gaps.
    private nonisolated static func peaks(in samples: [Float]) async -> [Float] {
        let count = min(2048, samples.count)
        var peaks = [Float](repeating: 0, count: count)
        for bucket in 0 ..< count {
            if Task.isCancelled { return [] }
            let range = (bucket * samples.count / count) ..< ((bucket + 1) * samples.count / count)
            peaks[bucket] = samples[range].reduce(0) { max($0, abs($1)) }
        }
        let maximum = max(0.0001, peaks.max() ?? 0)
        return peaks.map { sqrt($0 / maximum) }
    }
}
