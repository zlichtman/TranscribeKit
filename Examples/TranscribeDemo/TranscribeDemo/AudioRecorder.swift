@preconcurrency import AVFoundation
import Synchronization

/// Capture at the input's sample rate. TranscribeKit resamples the mono audio.
@MainActor
final class AudioRecorder {
    private var engine: AVAudioEngine?
    private var sink = RecordingSink()
    private var requestID = UUID()
    private(set) var sampleRate: Double = 0

    func start() async throws -> Bool {
        guard engine == nil else { return false }

        // The view may have stopped this request while the permission prompt was open.
        let request = UUID()
        requestID = request
        let granted = await AVAudioApplication.requestRecordPermission()
        guard requestID == request else { return false }
        try Task.checkCancellation()
        guard granted else { throw RecordingError.permissionDenied }

        #if os(iOS)
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.record, mode: .default)
        try session.setActive(true)
        defer {
            if engine == nil {
                try? session.setActive(false, options: .notifyOthersOnDeactivation)
            }
        }
        #endif

        let capture = AVAudioEngine()
        let input = capture.inputNode
        let format = input.outputFormat(forBus: 0)
        guard format.sampleRate > 0, format.channelCount > 0 else { throw RecordingError.noInput }

        // Each take gets its own sink, even if an earlier tap is still finishing.
        let next = RecordingSink()
        input.installTap(onBus: 0, bufferSize: 4096, format: format, block: next.tap)
        do {
            try capture.start()
        } catch {
            input.removeTap(onBus: 0)
            throw error
        }
        sampleRate = format.sampleRate
        sink = next
        engine = capture
        return true
    }

    func stop() {
        requestID = UUID()
        guard let engine else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        self.engine = nil
        #if os(iOS)
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
        #endif
    }

    /// Pass each batch to the live session once. Drain again after stop() for the tail.
    func drain() -> (samples: [Float], level: Float) {
        let samples = sink.drain()
        return (samples, MonoSamples.meterLevel(samples))
    }
}

/// Keep the tap off the main actor. Only pending audio crosses the thread boundary.
private final class RecordingSink: Sendable {
    private let pending = Mutex<[Float]>([])

    nonisolated var tap: AVAudioNodeTapBlock {
        { [self] buffer, _ in
            guard let mono = MonoSamples.mix(buffer) else { return }
            pending.withLock { $0.append(contentsOf: mono) }
        }
    }

    func drain() -> [Float] {
        pending.withLock { samples in
            let batch = samples
            samples = []
            return batch
        }
    }
}

private enum RecordingError: LocalizedError {
    case permissionDenied, noInput

    var errorDescription: String? {
        switch self {
        case .permissionDenied:
            #if os(macOS)
            "Allow microphone access in System Settings › Privacy & Security › Microphone."
            #else
            "Allow microphone access in Settings › Privacy & Security › Microphone."
            #endif
        case .noInput:
            "No microphone is available. Check your audio input and try again."
        }
    }
}
