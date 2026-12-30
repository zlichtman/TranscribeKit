@preconcurrency import AVFoundation
import TranscribeKit
import CryptoKit
import Foundation
import ParityKit
import Testing

@Suite("AudioLoader")
struct AudioLoaderTests {
    struct Clip: Decodable {
        let audio: String
        let num_samples: Int
        let sha256_float32: String
    }

    static func sha256(_ samples: [Float]) -> String {
        samples.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()
    }

    /// Writes a WAV file in a fresh temporary folder; `channels[c][i]` is sample `i` of channel `c`.
    static func writeWAV(_ channels: [[Float]], sampleRate: Double, bitDepth: Int) throws -> URL {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let url = folder.appendingPathComponent("test.wav")
        let settings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: sampleRate, AVNumberOfChannelsKey: channels.count,
            AVLinearPCMBitDepthKey: bitDepth, AVLinearPCMIsFloatKey: bitDepth == 32, AVLinearPCMIsBigEndianKey: false,
        ]
        let file = try AVAudioFile(forWriting: url, settings: settings, commonFormat: .pcmFormatFloat32, interleaved: false)
        let buffer = try #require(AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(channels[0].count)))
        buffer.frameLength = AVAudioFrameCount(channels[0].count)
        for (c, samples) in channels.enumerated() {
            for (i, sample) in samples.enumerated() { buffer.floatChannelData![c][i] = sample }
        }
        try file.write(from: buffer)
        // Writes the last frames and the header; reading before this sees a partial file.
        file.close()
        return url
    }

    static func sine(frequency: Double, amplitude: Double, sampleRate: Double, count: Int) -> [Float] {
        (0 ..< count).map { Float(amplitude * sin(2 * .pi * frequency * Double($0) / sampleRate)) }
    }

    @Test(.enabled(if: Snapshot.isAvailable, Snapshot.skipMessage))
    func decodesTestClipsExactlyLikeTheReference() throws {
        let directory = try #require(Snapshot.directory)
        let clips: [Clip] = try Fixtures.json("test_audio.json")
        var identical = 0
        for clip in clips {
            let samples = try AudioLoader.load(contentsOf: directory.appendingPathComponent("tests").appendingPathComponent(clip.audio))
            if samples.count == clip.num_samples, Self.sha256(samples) == clip.sha256_float32 {
                identical += 1
            } else {
                Issue.record("\(clip.audio): \(samples.count) samples, expected \(clip.num_samples); samples differ from the reference's")
            }
        }
        print("test clips decoded bit-identically to the reference: \(identical) of \(clips.count)")
    }

    /// 16,003 frames: not a multiple of 1024, where a single AVAudioFile read stops short.
    @Test func passesThrough16kHzMono() throws {
        let samples = Self.sine(frequency: 440, amplitude: 0.5, sampleRate: 16000, count: 16000) + [0.25, -1, 1]
        #expect(try AudioLoader.load(samples: samples, sampleRate: 16000) == samples)
        let url = try Self.writeWAV([samples], sampleRate: 16000, bitDepth: 32)
        #expect(try AudioLoader.load(contentsOf: url) == samples)
    }

    /// Two full reads and a three-frame tail. A single read can silently drop the last samples.
    @Test func nativeRateKeepsTheStereoTail() throws {
        let left = Self.sine(frequency: 440, amplitude: 0.5, sampleRate: 48000, count: 131_072) + [0.25, -1, 1]
        let right = Self.sine(frequency: 800, amplitude: 0.3, sampleRate: 48000, count: 131_072) + [0.5, 0, -0.5]
        let url = try Self.writeWAV([left, right], sampleRate: 48000, bitDepth: 32)
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }

        let (samples, rate) = try AudioLoader.loadNative(contentsOf: url)
        #expect(rate == 48000)
        let expected = left.indices.map { (left[$0] + right[$0]) / 2 }
        #expect(samples == expected)
    }

    @Test func reads16BitPCMAsIntDividedBy32768() throws {
        let values: [Float] = [0, 1, -1, 0.5, -32768.0 / 32768, 32767.0 / 32768, 12345.0 / 32768]
        let url = try Self.writeWAV([values], sampleRate: 16000, bitDepth: 16)
        #expect(try AudioLoader.load(contentsOf: url) == values.map { $0 == 1 ? 32767.0 / 32768 : $0 })
    }

    @Test(arguments: [8000.0, 22050, 44100, 48000])
    func averagesChannelsAndResamples(sampleRate: Double) throws {
        let seconds = 2.0
        let count = Int(sampleRate * seconds)
        // Left and right differ; their average is a 440 Hz sine of amplitude 0.3 plus a 1 kHz sine of 0.1.
        let left = zip(Self.sine(frequency: 440, amplitude: 0.4, sampleRate: sampleRate, count: count),
                       Self.sine(frequency: 1000, amplitude: 0.2, sampleRate: sampleRate, count: count)).map(+)
        let right = Self.sine(frequency: 440, amplitude: 0.2, sampleRate: sampleRate, count: count)
        let url = try Self.writeWAV([left, right], sampleRate: sampleRate, bitDepth: 32)
        let samples = try AudioLoader.load(contentsOf: url)
        let expectedCount = Int(seconds * 16000)
        let expected = zip(Self.sine(frequency: 440, amplitude: 0.3, sampleRate: 16000, count: expectedCount),
                           Self.sine(frequency: 1000, amplitude: 0.1, sampleRate: 16000, count: expectedCount)).map(+)
        print("resampled \(Int(sampleRate)) Hz stereo, \(count) frames: \(samples.count) samples (expected \(expectedCount))")
        #expect(samples.count == expectedCount)
        guard samples.count == expectedCount else { return }
        // Away from the edges (where the filter sees the signal start and stop) the result is the ideal signal.
        let interior = 800 ..< expectedCount - 800
        let comparison = Comparison(actual: samples[interior], reference: expected[interior])
        print("resampled \(Int(sampleRate)) Hz vs the ideal 16 kHz signal, interior: \(comparison)")
        #expect(comparison.maxAbsDifference < 1e-3)
    }

    /// The reference's loader pads or trims resampled audio to `ceil(n * 16000 / rate)` samples. AVAudioConverter
    /// alone gives 48,000 for the first case, where the reference has 48,001.
    @Test(arguments: [(132_301, 44100.0), (24001, 8000), (22051, 22050), (1, 48000), (3, 44100), (88200, 44100)])
    func resampledLengthIsTheReferences(count: Int, sampleRate: Double) throws {
        let samples = Self.sine(frequency: 440, amplitude: 0.5, sampleRate: sampleRate, count: count)
        let expected = Int((Double(count) * 16000 / sampleRate).rounded(.up))
        #expect(try AudioLoader.load(samples: samples, sampleRate: sampleRate).count == expected)
    }

    @Test func errors() {
        let missing = URL(fileURLWithPath: "/nonexistent/file.wav")
        #expect { try AudioLoader.load(contentsOf: missing) } throws: { error in
            if case AudioLoadingError.fileNotFound(let url) = error { return url == missing }
            return false
        }
        #expect(throws: AudioLoadingError.invalidSampleRate(0)) { try AudioLoader.load(samples: [0], sampleRate: 0) }
    }

    /// The three situations a caller must tell apart: nothing there, something there that is not audio, and audio
    /// with no samples.
    @Test func tellsMissingUnreadableAndEmptyApart() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("ctk-errors-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }

        let missing = folder.appendingPathComponent("missing.wav")
        #expect(throws: AudioLoadingError.fileNotFound(missing)) { try AudioLoader.load(contentsOf: missing) }
        #expect(TranscriptionError(.fileNotFound(missing), url: missing) == .audioFileNotFound(missing))

        let text = folder.appendingPathComponent("notes.wav")
        try Data("not audio at all".utf8).write(to: text)
        let textReason = try #require(Self.cannotOpenReason { try AudioLoader.load(contentsOf: text) })
        #expect(!textReason.contains("com.apple.coreaudio"), "plain words, not a Core Audio code: \(textReason)")
        print("text file: \(textReason)")
        #expect(TranscriptionError(.cannotOpen(url: text, reason: textReason), url: text)
            == .audioUnreadable(text, reason: textReason))

        #expect(Self.cannotOpenReason { try AudioLoader.load(contentsOf: folder) } == "it is a folder")

        let empty = folder.appendingPathComponent("empty.wav")
        let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 16000.0,
                                       AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16]
        try AVAudioFile(forWriting: empty, settings: settings).close()
        #expect(try AudioLoader.load(contentsOf: empty) == [], "an audio file with no frames reads as no samples")

        // The messages the command-line tool prints, one plain line each.
        #expect(TranscriptionError.audioFileNotFound(missing).localizedDescription == "No such file: \(missing.path)")
        #expect(TranscriptionError.audioUnreadable(text, reason: textReason).localizedDescription
            == "Not readable as audio: \(text.path) (\(textReason))")
        #expect(TranscriptionError.emptyAudio(empty).localizedDescription == "The audio file holds no samples: \(empty.path)")
        #expect(TranscriptionError.emptyAudio(nil).localizedDescription == "The audio holds no samples")
    }

    static func cannotOpenReason(_ body: () throws -> [Float]) -> String? {
        do {
            _ = try body()
        } catch AudioLoadingError.cannotOpen(_, let reason) {
            return reason
        } catch {
            Issue.record("unexpected \(error)")
        }
        return nil
    }
}
