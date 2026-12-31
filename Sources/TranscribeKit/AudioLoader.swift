@preconcurrency import AVFoundation

/// Turns audio into what the models take: mono float32 samples at 16 kHz.
///
/// Channels are averaged, then the mono signal is resampled with `AVAudioConverter` at its best quality (the
/// mastering algorithm, maximum quality). Audio already at 16 kHz is not resampled, so a 16 kHz WAV decodes to
/// exactly the samples the reference reads (soundfile's float32, `int16 / 32768`). Audio at other rates goes
/// through a different resampler than the reference's (soxr `HQ`): same length, but the samples differ, slightly
/// in the passband and more near the edges of the clip and near the Nyquist frequency (docs/swift-frontend.md).
package enum AudioLoader {
    private static let sampleRate = Double(AudioFormat.sampleRate)

    /// Decodes any audio file that AVFoundation can read.
    ///
    /// - Throws: `AudioLoadingError.fileNotFound` when nothing exists at `url`, `.cannotOpen` when something
    ///   exists but is not audio AVFoundation reads (a folder, an unreadable file, another kind of file), and
    ///   the other cases for failures while reading and converting. A file with no audio frames gives `[]`.
    package static func load(contentsOf url: URL) throws -> [Float] {
        let (samples, rate) = try loadNative(contentsOf: url)
        return try load(samples: samples, sampleRate: rate)
    }

    /// Reads the whole file as mono at its original rate, mixing each block before reading the next.
    package static func loadNative(contentsOf url: URL) throws -> ([Float], Double) {
        var isDirectory: ObjCBool = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory) else {
            throw AudioLoadingError.fileNotFound(url)
        }
        guard !isDirectory.boolValue else {
            throw AudioLoadingError.cannotOpen(url: url, reason: "it is a folder")
        }
        guard FileManager.default.isReadableFile(atPath: url.path) else {
            throw AudioLoadingError.cannotOpen(url: url, reason: "no permission to read it")
        }
        let file: AVAudioFile
        do {
            file = try AVAudioFile(forReading: url)
        } catch {
            throw AudioLoadingError.cannotOpen(url: url, reason: Self.reason(error))
        }
        // processingFormat is always deinterleaved float32 at the file's rate.
        let format = file.processingFormat
        guard let piece = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 1 << 16) else {
            throw AudioLoadingError.unsupportedFormat(String(describing: format))
        }
        var mono: [Float] = []
        // One read may return fewer frames than asked for even before the end (measured: float32 WAVs stop at a
        // multiple of 1024 frames), so read until the file is exhausted.
        while file.framePosition < file.length {
            do {
                try file.read(into: piece)
            } catch {
                throw AudioLoadingError.readFailed(reason: error.localizedDescription)
            }
            if piece.frameLength == 0 { break }
            try appendMono(piece, to: &mono)
        }
        return (mono, format.sampleRate)
    }

    /// Plain words for the Core Audio errors `AVAudioFile` reports as bare codes ("com.apple.coreaudio.avfaudio
    /// error 2003334207"); other errors keep their own description.
    package static func reason(_ error: any Error) -> String {
        let error = error as NSError
        let known: [Int: String] = [
            0x7768_743F: "not an audio file type this system reads",  // 'wht?' kAudioFileUnsupportedFileTypeError
            0x7479_703F: "not audio, or an audio format this system does not read",  // 'typ?' kAudioFileUnsupportedDataFormatError
            0x666D_743F: "not audio, or an audio format this system does not read",  // 'fmt?' kAudioFormatUnsupportedDataFormatError
            0x6474_613F: "the file is damaged or not audio",  // 'dta?' kAudioFileInvalidFileError
            0x7065_726D: "no permission to read it",  // 'perm' kAudioFilePermissionsError
            -43: "the file does not exist",  // fnfErr
            -54: "no permission to read it",  // permErr
        ]
        if let reason = known[error.code] { return reason }
        return error.localizedDescription
    }

    /// Converts a buffer of any PCM format the converter accepts: channels averaged, resampled to 16 kHz.
    package static func load(_ buffer: AVAudioPCMBuffer) throws -> [Float] {
        let format = buffer.format
        let floatBuffer: AVAudioPCMBuffer
        if format.commonFormat == .pcmFormatFloat32, !format.isInterleaved {
            floatBuffer = buffer
        } else {
            floatBuffer = try convert(buffer, to: AVAudioFormat(
                commonFormat: .pcmFormatFloat32, sampleRate: format.sampleRate,
                channels: format.channelCount, interleaved: false)!)
        }
        var mono: [Float] = []
        try appendMono(floatBuffer, to: &mono)
        return try load(samples: mono, sampleRate: format.sampleRate)
    }

    /// The mean of the channels, sample by sample, in float32: the sum in channel order, divided by the count.
    /// The buffer must be deinterleaved. A single channel is appended unchanged.
    private static func appendMono(_ buffer: AVAudioPCMBuffer, to mono: inout [Float]) throws {
        let channels = Int(buffer.format.channelCount)
        guard channels > 0, let data = buffer.floatChannelData else {
            throw AudioLoadingError.unsupportedFormat(String(describing: buffer.format))
        }
        let start = mono.count
        let frames = Int(buffer.frameLength)
        mono.append(contentsOf: UnsafeBufferPointer(start: data[0], count: frames))
        guard channels > 1 else { return }
        for channel in 1 ..< channels {
            let samples = data[channel]
            for i in 0 ..< frames { mono[start + i] += samples[i] }
        }
        for i in start ..< mono.count { mono[i] /= Float(channels) }
    }

    /// Mono samples at any rate, resampled to 16 kHz; samples already at 16 kHz are returned unchanged.
    ///
    /// Resampled audio has `ceil(samples.count * 16000 / sampleRate)` samples, the length the reference's loader
    /// (`transformers.audio_utils.load_audio`, like `librosa.load`) pads or trims to. The length matters beyond
    /// one sample: the dither noise is seeded with the sample count.
    package static func load(samples: [Float], sampleRate: Double) throws -> [Float] {
        guard sampleRate.isFinite, sampleRate > 0 else { throw AudioLoadingError.invalidSampleRate(sampleRate) }
        if sampleRate == Self.sampleRate || samples.isEmpty { return samples }
        let inputFormat = monoFormat(sampleRate: sampleRate)
        guard let input = AVAudioPCMBuffer(pcmFormat: inputFormat, frameCapacity: AVAudioFrameCount(samples.count)) else {
            throw AudioLoadingError.tooLong(frameCount: AVAudioFramePosition(samples.count))
        }
        input.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { source in
            input.floatChannelData![0].update(from: source.baseAddress!, count: samples.count)
        }
        let output = try convert(input, to: monoFormat(sampleRate: Self.sampleRate))
        var resampled = Array(UnsafeBufferPointer(start: output.floatChannelData![0], count: Int(output.frameLength)))
        // The converter's own count can be one short (measured: 48,000 for 132,301 samples at 44.1 kHz, where the
        // reference has 48,001). Same arithmetic as the reference's `math.ceil(n * sr / src_sr)`: n * 16000 is
        // exact in a Double, and the quotient is rounded once.
        let count = Int((Double(samples.count) * Self.sampleRate / sampleRate).rounded(.up))
        if resampled.count > count {
            resampled.removeLast(resampled.count - count)
        } else {
            resampled += [Float](repeating: 0, count: count - resampled.count)
        }
        return resampled
    }

    /// The length `load(samples:sampleRate:)` gives `inputCount` samples at `sampleRate`: the reference's
    /// `ceil(n * 16000 / sampleRate)`.
    package static func resampledCount(_ inputCount: Int, sampleRate: Double) -> Int {
        sampleRate == Self.sampleRate ? inputCount : Int((Double(inputCount) * Self.sampleRate / sampleRate).rounded(.up))
    }

    /// The converter `load(samples:sampleRate:)` uses, from mono float32 at `sampleRate` to mono float32 at 16 kHz.
    static func makeConverter(from sampleRate: Double) throws -> AVAudioConverter {
        let input = monoFormat(sampleRate: sampleRate), output = monoFormat(sampleRate: Self.sampleRate)
        guard let converter = AVAudioConverter(from: input, to: output) else {
            throw AudioLoadingError.unsupportedFormat("no converter from \(input) to \(output)")
        }
        converter.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering
        converter.sampleRateConverterQuality = AVAudioQuality.max.rawValue
        return converter
    }

    static func monoFormat(sampleRate: Double) -> AVAudioFormat {
        AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: sampleRate, channels: 1, interleaved: false)!
    }

    /// Runs one buffer through an `AVAudioConverter` to the end of the stream and returns all of its output.
    private static func convert(_ input: AVAudioPCMBuffer, to outputFormat: AVAudioFormat) throws -> AVAudioPCMBuffer {
        let converter: AVAudioConverter
        if input.format.channelCount == 1, input.format.commonFormat == .pcmFormatFloat32, !input.format.isInterleaved,
           outputFormat == monoFormat(sampleRate: Self.sampleRate) {
            converter = try makeConverter(from: input.format.sampleRate)
        } else {
            guard let other = AVAudioConverter(from: input.format, to: outputFormat) else {
                throw AudioLoadingError.unsupportedFormat("no converter from \(input.format) to \(outputFormat)")
            }
            other.sampleRateConverterAlgorithm = AVSampleRateConverterAlgorithm_Mastering
            other.sampleRateConverterQuality = AVAudioQuality.max.rawValue
            converter = other
        }

        let ratio = outputFormat.sampleRate / input.format.sampleRate
        // Room for every output frame plus the converter's rounding; the loop below gathers until end of stream.
        let capacity = AVAudioFrameCount((Double(input.frameLength) * ratio).rounded(.up)) + 1024
        guard let output = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: capacity),
              let piece = AVAudioPCMBuffer(pcmFormat: outputFormat, frameCapacity: 4096)
        else { throw AudioLoadingError.tooLong(frameCount: AVAudioFramePosition(capacity)) }

        let feed = InputFeed(input)
        while true {
            var conversionError: NSError?
            let status = converter.convert(to: piece, error: &conversionError) { _, inputStatus in
                feed.next(inputStatus)
            }
            if status == .error {
                throw AudioLoadingError.conversionFailed(reason: conversionError?.localizedDescription ?? "unknown error")
            }
            try append(piece, to: output)
            if status == .endOfStream || (status == .inputRanDry && piece.frameLength == 0) { break }
        }
        return output
    }

    private static func append(_ piece: AVAudioPCMBuffer, to output: AVAudioPCMBuffer) throws {
        let count = Int(piece.frameLength)
        guard count > 0 else { return }
        guard Int(output.frameLength) + count <= Int(output.frameCapacity) else {
            throw AudioLoadingError.conversionFailed(reason: "the converter produced more frames than expected")
        }
        let channelCount = Int(output.format.channelCount)
        for channel in 0 ..< channelCount {
            (output.floatChannelData![channel] + Int(output.frameLength))
                .update(from: piece.floatChannelData![channel], count: count)
        }
        output.frameLength += AVAudioFrameCount(count)
    }
}

/// Resamples a recording to 16 kHz piece by piece as it arrives, so that work already done is not redone.
///
/// It runs the same converter as `AudioLoader.load(samples:sampleRate:)` and keeps it across pieces: fed every
/// piece of a recording in order and then finished, it returns exactly the samples `load(samples:sampleRate:)`
/// returns for the whole recording, bit for bit, however the recording is cut into pieces (tested at 8, 22.05,
/// 44.1 and 48 kHz). The samples `process(_:)` returns are final; the converter holds back a few milliseconds of
/// output (about 40 ms at 48 kHz) until more input or the end arrives, and `finish()` returns it. At 16 kHz it
/// passes samples through.
///
/// Not thread-safe: one owner feeds it.
package final class StreamingResampler {
    package let sampleRate: Double
    /// Samples fed so far, and samples returned so far (at 16 kHz).
    package private(set) var inputCount = 0
    package private(set) var outputCount = 0
    private let converter: AVAudioConverter?
    private let feed = StreamFeed()
    private let piece: AVAudioPCMBuffer?
    /// Output kept back so that `finish()` can trim the converter's own length to the reference's length even
    /// when the converter produced a few samples too many (it is never more than one, measured).
    private var heldBack: [Float] = []
    private static let holdBack = 64
    private var isFinished = false

    package init(sampleRate: Double) throws {
        guard sampleRate.isFinite, sampleRate > 0 else { throw AudioLoadingError.invalidSampleRate(sampleRate) }
        self.sampleRate = sampleRate
        if sampleRate == Double(AudioFormat.sampleRate) {
            converter = nil
            piece = nil
        } else {
            converter = try AudioLoader.makeConverter(from: sampleRate)
            piece = AVAudioPCMBuffer(pcmFormat: AudioLoader.monoFormat(sampleRate: Double(AudioFormat.sampleRate)),
                                     frameCapacity: 4096)
        }
    }

    /// Feeds the next samples of the recording and returns the 16 kHz samples that are now final.
    package func process(_ samples: [Float]) throws -> [Float] {
        precondition(!isFinished, "process after finish")
        inputCount += samples.count
        guard let converter else {
            outputCount += samples.count
            return samples
        }
        if !samples.isEmpty {
            guard let buffer = AVAudioPCMBuffer(pcmFormat: AudioLoader.monoFormat(sampleRate: sampleRate),
                                                frameCapacity: AVAudioFrameCount(samples.count)) else {
                throw AudioLoadingError.tooLong(frameCount: AVAudioFramePosition(samples.count))
            }
            buffer.frameLength = AVAudioFrameCount(samples.count)
            samples.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: $0.count) }
            feed.pending.append(buffer)
        }
        heldBack += try drain(converter)
        let ready = max(0, heldBack.count - Self.holdBack)
        let output = Array(heldBack.prefix(ready))
        heldBack.removeFirst(ready)
        outputCount += output.count
        return output
    }

    /// Ends the recording: returns the last samples, with the total length made the reference's
    /// (`ceil(n * 16000 / sampleRate)`, as `load(samples:sampleRate:)` makes it).
    package func finish() throws -> [Float] {
        precondition(!isFinished, "finish twice")
        isFinished = true
        guard let converter else { return [] }
        feed.ended = true
        var tail = heldBack + (inputCount > 0 ? try drain(converter) : [])
        heldBack = []
        let expected = AudioLoader.resampledCount(inputCount, sampleRate: sampleRate)
        let total = outputCount + tail.count
        if total > expected {
            guard total - expected <= tail.count else {
                throw AudioLoadingError.conversionFailed(reason: "the converter produced \(total - expected) samples too many")
            }
            tail.removeLast(total - expected)
        } else {
            tail += [Float](repeating: 0, count: expected - total)
        }
        outputCount += tail.count
        return tail
    }

    /// Everything the converter can produce from the input fed so far (to the end, once the feed has ended).
    private func drain(_ converter: AVAudioConverter) throws -> [Float] {
        guard let piece else { return [] }
        var output: [Float] = []
        while true {
            var conversionError: NSError?
            let feed = feed
            let status = converter.convert(to: piece, error: &conversionError) { _, inputStatus in
                feed.next(inputStatus)
            }
            if status == .error {
                throw AudioLoadingError.conversionFailed(reason: conversionError?.localizedDescription ?? "unknown error")
            }
            output += UnsafeBufferPointer(start: piece.floatChannelData![0], count: Int(piece.frameLength))
            if status == .endOfStream || (status == .inputRanDry && piece.frameLength == 0) { break }
        }
        return output
    }
}

/// The input of a `StreamingResampler`'s converter: the buffers not yet handed over, then "no data now" until the
/// recording ends.
private final class StreamFeed: @unchecked Sendable {
    var pending: [AVAudioPCMBuffer] = []
    var ended = false

    func next(_ status: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
        if !pending.isEmpty {
            status.pointee = .haveData
            return pending.removeFirst()
        }
        status.pointee = ended ? .endOfStream : .noDataNow
        return nil
    }
}

/// Hands the converter its single input buffer once, then reports the end of the stream. The converter calls
/// it synchronously from `convert(to:error:withInputFrom:)` on the calling thread.
private final class InputFeed: @unchecked Sendable {
    private var buffer: AVAudioPCMBuffer?

    init(_ buffer: AVAudioPCMBuffer) { self.buffer = buffer }

    func next(_ status: UnsafeMutablePointer<AVAudioConverterInputStatus>) -> AVAudioBuffer? {
        guard let buffer else {
            status.pointee = .endOfStream
            return nil
        }
        self.buffer = nil
        status.pointee = .haveData
        return buffer
    }
}

/// Why `AudioLoader` could not produce samples.
package enum AudioLoadingError: Error, Equatable, Sendable {
    /// Nothing exists at the URL.
    case fileNotFound(URL)
    /// Something exists at the URL but AVFoundation cannot open it as audio (a folder, no permission, not audio).
    case cannotOpen(url: URL, reason: String)
    /// The audio's format (described in the associated text) cannot be read or converted to float32.
    case unsupportedFormat(String)
    /// Reading the file failed partway.
    case readFailed(reason: String)
    /// `AVAudioConverter` failed while converting or resampling.
    case conversionFailed(reason: String)
    /// A sample rate that is not a positive finite number of hertz.
    case invalidSampleRate(Double)
    /// More frames than one buffer can hold (2^32 - 1).
    case tooLong(frameCount: Int64)
}
