@preconcurrency import AVFoundation

/// Turns microphone buffers, in whatever format the hardware delivers, into what `Transcriber` takes: mono
/// `Float` samples at the buffer's own sample rate (the library resamples to 16 kHz).
///
/// Channels are averaged, as the library does for files. Integer samples are scaled to [-1, 1).
enum MonoSamples {
    /// The buffer's frames as mono samples, or `nil` for a sample format this does not read.
    nonisolated static func mix(_ buffer: AVAudioPCMBuffer) -> [Float]? {
        switch buffer.format.commonFormat {
        case .pcmFormatFloat32: mix(buffer, as: Float.self) { $0 }
        case .pcmFormatFloat64: mix(buffer, as: Double.self) { Float($0) }
        case .pcmFormatInt16: mix(buffer, as: Int16.self) { Float($0) / 32_768 }
        case .pcmFormatInt32: mix(buffer, as: Int32.self) { Float(Double($0) / 2_147_483_648) }
        default: nil
        }
    }

    /// Averages the channels of a buffer whose samples are of type `T`. The buffer list has one buffer per channel
    /// (non-interleaved) or one buffer with the channels' samples side by side (interleaved).
    private nonisolated static func mix<T>(_ buffer: AVAudioPCMBuffer, as type: T.Type,
                                           _ convert: (T) -> Float) -> [Float]? {
        let frames = Int(buffer.frameLength)
        let channels = Int(buffer.format.channelCount)
        let interleaved = buffer.format.isInterleaved
        guard channels > 0 else { return nil }
        let list = UnsafeMutableAudioBufferListPointer(buffer.mutableAudioBufferList)
        var output = [Float](repeating: 0, count: frames)
        for channel in 0 ..< channels {
            let index = interleaved ? 0 : channel
            guard index < list.count, let raw = list[index].mData else { return frames == 0 ? [] : nil }
            let first = raw.assumingMemoryBound(to: T.self) + (interleaved ? channel : 0)
            let stride = interleaved ? channels : 1
            for frame in 0 ..< frames {
                output[frame] += convert(first[frame * stride])
            }
        }
        if channels > 1 {
            let scale = 1 / Float(channels)
            for frame in 0 ..< frames { output[frame] *= scale }
        }
        return output
    }

    /// The level of `samples` for a meter: their RMS in dBFS mapped from [-60, 0] to [0, 1].
    nonisolated static func meterLevel(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sum: Float = 0
        for sample in samples { sum += sample * sample }
        let rms = (sum / Float(samples.count)).squareRoot()
        guard rms > 0 else { return 0 }
        return min(1, max(0, (20 * log10(rms) + 60) / 60))
    }
}
