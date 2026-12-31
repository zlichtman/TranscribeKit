@preconcurrency import AVFoundation
import Foundation
import Testing
@testable import TranscribeKit

@Suite("Presentation time in caption files")
struct CaptionAudioTests {
    @Test func audioOnlyKeepsTheOriginalSamples() async throws {
        let samples = (0 ..< 1600).map { Float($0 % 80) / 160 - 0.25 }
        let url = try ModelTests.writeWAV(samples)
        defer { try? FileManager.default.removeItem(at: url.deletingLastPathComponent()) }
        let track = try await CaptionAudio(contentsOf: url)
        #expect(track.samples == samples)
        #expect(!track.hasVideo)
    }

    @Test func delayedAudioInQuickTimeStaysOnTheMovieClock() async throws {
        // Keep this independent of the model, the network and third-party video tools.
        let samples = (0 ..< 16_000).map { Float(sin(Double($0) * 0.1)) * 0.5 }
        let source = try ModelTests.writeWAV(samples)
        defer { try? FileManager.default.removeItem(at: source.deletingLastPathComponent()) }
        let movie = source.deletingLastPathComponent().appendingPathComponent("delayed.mov")
        let audio = AVURLAsset(url: source)
        let streams = try await audio.loadTracks(withMediaType: .audio)
        let track = try #require(streams.first)
        let composition = AVMutableComposition()
        let destination = try #require(composition.addMutableTrack(withMediaType: .audio,
                                                                    preferredTrackID: kCMPersistentTrackID_Invalid))
        try destination.insertTimeRange(CMTimeRange(start: .zero, duration: CMTime(value: 1, timescale: 1)),
                                        of: track, at: CMTime(value: 3, timescale: 4))
        let export = try #require(AVAssetExportSession(asset: composition, presetName: AVAssetExportPresetPassthrough))
        try await export.export(to: movie, as: .mov)
        let decoded = try await CaptionAudio(contentsOf: movie)
        #expect(!decoded.hasVideo)
        try #require(decoded.samples.count == 28_000)
        #expect(decoded.samples.prefix(11_990).allSatisfy { abs($0) < 0.0001 })
        #expect(decoded.samples[12_000 ..< 12_120].contains { abs($0) > 0.4 })
        #expect(decoded.samples.suffix(120).contains { abs($0) > 0.4 })
    }

    @Test func neverFetchesARemoteSource() async throws {
        let url = try #require(URL(string: "https://example.invalid/media.mov"))
        await #expect(throws: TranscriptionError.audioFileNotFound(url)) {
            _ = try await CaptionAudio(contentsOf: url)
        }
    }
}
