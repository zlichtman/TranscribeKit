import Foundation
import Observation
import TranscribeKit
#if os(iOS)
import UIKit
#endif

struct Take: Identifiable {
    let id = UUID()
    let text: String
    let seconds: TimeInterval
    let model: String
}

@MainActor @Observable
final class Dictation {
    enum Phase { case idle, requesting, recording, finishing, polishing, file }
    enum Style: String { case clean = "Clean", verbatim = "Verbatim", polished = "Polished" }

    var language: Language?
    var style: Style = .clean
    var error: String?
    var takes: [Take] = []
    private(set) var phase: Phase = .idle
    private(set) var confirmed = ""
    private(set) var tentative = ""
    private(set) var elapsed: TimeInterval = 0
    private(set) var levels = [Float](repeating: 0, count: 25)

    private let microphone = AudioRecorder()
    private var stream: LiveTranscription?
    private var pump: Task<Void, Never>?
    private var fileTask: Task<Void, Never>?

    private var options: TranscriptionOptions {
        TranscriptionOptions(language: language, mode: style == .verbatim ? .verbatim : .clean)
    }

    func record(with model: Transcriber) async {
        guard phase == .idle else { return }
        phase = .requesting
        do {
            guard try await microphone.start() else { return }
        } catch is CancellationError {
            phase = .idle
            return
        } catch {
            phase = .idle
            self.error = error.localizedDescription
            return
        }

        let live = LiveTranscription(transcriber: model, sampleRate: microphone.sampleRate, options: options)
        stream = live
        phase = .recording
        elapsed = 0
        levels = Array(repeating: 0, count: levels.count)
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = true
        #endif
        pump = Task {
            while !Task.isCancelled {
                forwardAudio(to: live)
                try? await Task.sleep(for: .milliseconds(80))
            }
        }

        // The last update is produced by finish() after we flush the microphone.
        await live.start()
        do {
            for try await update in live.updates {
                confirmed = update.confirmedText
                tentative = update.tentativeText
                if update.isFinal {
                    await save(update.text, seconds: update.audioDuration, model: model)
                }
            }
        } catch {
            self.error = error.localizedDescription
        }
        // Cancelling the consumer can terminate the sequence without throwing.
        if phase == .recording {
            endCapture()
            await live.cancel()
        }
        stream = nil
        confirmed = ""
        tentative = ""
        phase = .idle
    }

    private func forwardAudio(to live: LiveTranscription) {
        let batch = microphone.drain()
        guard !batch.samples.isEmpty else { return }
        live.append(batch.samples)
        elapsed += Double(batch.samples.count) / live.sampleRate
        levels.removeFirst()
        levels.append(batch.level)
    }

    private func endCapture() {
        pump?.cancel()
        pump = nil
        microphone.stop()
        #if os(iOS)
        UIApplication.shared.isIdleTimerDisabled = false
        #endif
    }

    func stop() {
        if phase == .requesting {
            microphone.stop()
            phase = .idle
            return
        }
        guard phase == .recording, let live = stream else { return }
        phase = .finishing
        endCapture()
        forwardAudio(to: live)
        // finish() sends both the final result and any error through live.updates.
        Task { _ = try? await live.finish() }
    }

    func open(_ url: URL, with model: Transcriber) {
        guard phase == .idle else { return }
        phase = .file
        fileTask = Task {
            let scoped = url.startAccessingSecurityScopedResource()
            defer {
                if scoped { url.stopAccessingSecurityScopedResource() }
                phase = .idle
                fileTask = nil
            }
            do {
                let result = try await model.transcribe(contentsOf: url, options: options)
                try Task.checkCancellation()
                await save(result.text, seconds: result.timings.audioDuration, model: model)
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
    }

    func cancelFile() { fileTask?.cancel() }

    private func save(_ text: String, seconds: TimeInterval, model: Transcriber) async {
        guard !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            error = "No speech detected. Try speaking for a few seconds closer to the microphone."
            return
        }
        var final = text
        if style == .polished {
            phase = .polishing
            final = await TranscriptPolisher().polish(text, language: language).text
        }
        takes.append(Take(text: final, seconds: seconds, model: model.model.variant))
    }
}
