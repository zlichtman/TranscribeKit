@preconcurrency import AVFoundation
import UniformTypeIdentifiers

/// Decode a local file once for transcription, word timing and waveform display. Movies
/// use their first audio track, including gaps and any delay before the first sample.
public struct CaptionAudio: Sendable {
    /// Mono PCM at 16 kHz. Sample zero is the beginning of the file's presentation timeline.
    public let samples: [Float]
    public let hasVideo: Bool

    public init(contentsOf url: URL) async throws {
        try Task.checkCancellation()
        guard url.isFileURL, FileManager.default.fileExists(atPath: url.path) else {
            throw TranscriptionError.audioFileNotFound(url)
        }
        do {
            // Launch Services can return only dynamic types in a headless or sandboxed process.
            let ext = url.pathExtension.lowercased()
            if ["mp4", "mov", "m4v", "qt"].contains(ext) || UTType(filenameExtension: ext)?.conforms(to: .movie) == true {
                let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
                guard let track = try await asset.loadTracks(withMediaType: .audio).first else {
                    throw TranscriptionError.audioUnreadable(url, reason: "the movie has no audio track")
                }
                hasVideo = try await !asset.loadTracks(withMediaType: .video).isEmpty
                samples = try await Self.decode(track, in: asset)
            } else {
                hasVideo = false
                samples = try AudioLoader.load(contentsOf: url)
            }
        } catch is CancellationError {
            throw CancellationError()
        } catch let error as TranscriptionError {
            throw error
        } catch let error as AudioLoadingError {
            throw TranscriptionError(error, url: url)
        } catch {
            throw TranscriptionError.audioUnreadable(url, reason: error.localizedDescription)
        }
        try Task.checkCancellation()
        guard !samples.isEmpty else { throw TranscriptionError.emptyAudio(url) }
    }

    private static func decode(_ track: AVAssetTrack, in asset: AVURLAsset) async throws -> [Float] {
        let duration = try await asset.load(.duration)
        let seconds = duration.seconds
        guard seconds.isFinite, seconds > 0, seconds * 16_000 <= Double(UInt32.max) else {
            throw TranscriptionError.invalidAudio(reason: "unsupported movie duration")
        }
        let length = Int((seconds * 16_000).rounded(.up))
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16_000, AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32, AVLinearPCMIsFloatKey: true, AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ])
        var samples: [Float] = []
        defer { if reader.status == .reading { reader.cancelReading() } }
        if #available(macOS 26, iOS 26, *) {
            let provider = reader.outputProvider(for: output)
            try reader.start()
            while let block = try await provider.next() {
                try Task.checkCancellation()
                try block.withUnsafeSampleBuffer { try append($0, to: &samples, length: length) }
            }
        } else {
            guard reader.canAdd(output) else {
                throw TranscriptionError.invalidAudio(reason: "cannot decode the movie's audio track")
            }
            reader.add(output)
            guard reader.startReading() else {
                throw reader.error ?? TranscriptionError.invalidAudio(reason: "cannot start reading the movie")
            }
            while let block = output.copyNextSampleBuffer() {
                try Task.checkCancellation()
                try append(block, to: &samples, length: length)
            }
        }
        guard reader.status == .completed else {
            throw reader.error ?? TranscriptionError.invalidAudio(reason: "could not finish reading the movie")
        }
        if !samples.isEmpty, samples.count < length {
            samples.append(contentsOf: repeatElement(0, count: length - samples.count))
        }
        return samples
    }

    private static func append(_ block: CMSampleBuffer, to samples: inout [Float], length: Int) throws {
        guard block.numSamples > 0 else { return }
        let seconds = block.outputPresentationTimeStamp.seconds
        guard let data = block.dataBuffer, data.dataLength == block.numSamples * MemoryLayout<Float>.stride,
              seconds.isFinite, abs(seconds) * 16_000 <= Double(UInt32.max) else {
            throw TranscriptionError.invalidAudio(reason: "invalid audio block in movie")
        }
        let position = Int((seconds * 16_000).rounded())
        guard position < length else { return }
        // AAC priming, edits and sample-rate conversion can leave gaps or overlaps between
        // adjacent buffers. Use the absolute timestamp of every block to prevent drift.
        let skip = max(0, samples.count - position)
        let count = min(block.numSamples - skip, length - position - skip)
        guard count > 0 else { return }
        var pcm = [Float](repeating: 0, count: count)
        let status = pcm.withUnsafeMutableBytes { bytes in
            CMBlockBufferCopyDataBytes(data, atOffset: skip * MemoryLayout<Float>.stride,
                                       dataLength: bytes.count, destination: bytes.baseAddress!)
        }
        guard status == noErr else { throw TranscriptionError.invalidAudio(reason: "unreadable movie samples") }
        if position > samples.count {
            samples.append(contentsOf: repeatElement(0, count: position - samples.count))
        }
        samples.append(contentsOf: pcm)
    }
}
