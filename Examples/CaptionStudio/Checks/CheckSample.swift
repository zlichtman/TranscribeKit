import AppKit
import SwiftUI
import TranscribeKit

/// Run the shared editor with the real sample and models in an offscreen Mac
/// host. Only the application's entry point is replaced. No media picker,
/// microphone, user documents or on-screen windows are involved.
@main @MainActor
struct CheckSample {
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    static func check(_ condition: Bool, _ message: String) throws {
        guard condition else { throw Failure(message: message) }
    }

    static func render(_ studio: Studio, width: CGFloat, height: CGFloat,
                       dark: Bool, name: String) async throws {
        let rect = CGRect(x: 0, y: 0, width: width, height: height)
        let window = NSWindow(contentRect: rect, styleMask: .borderless, backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        defer { window.contentView = nil; window.close() }
        let content = StudioView(studio: studio)
            .environment(\.colorScheme, dark ? .dark : .light)
            .frame(width: width, height: height)
        let view = NSHostingView(rootView: content)
        view.frame = rect
        window.contentView = view
        view.layoutSubtreeIfNeeded()
        // Allow the scroll view to position the selected row before capture.
        try await Task.sleep(for: .milliseconds(200))
        view.layoutSubtreeIfNeeded()
        guard let bitmap = NSBitmapImageRep(bitmapDataPlanes: nil, pixelsWide: Int(2 * width),
            pixelsHigh: Int(2 * height), bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
            isPlanar: false, colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0)
        else { throw Failure(message: "Cannot allocate a bitmap for \(name).") }
        bitmap.size = rect.size
        view.cacheDisplay(in: rect, to: bitmap)
        guard let png = bitmap.representation(using: .png, properties: [:]) else {
            throw Failure(message: "Cannot render \(name).")
        }
        try png.write(to: URL(fileURLWithPath: "\(name)-\(dark ? "dark" : "light").png"))
    }

    static func snapshots(_ studio: Studio, stage: String) async throws {
        // These are the two Mac window sizes less the system title bar.
        for dark in [false, true] {
            try await render(studio, width: 1020, height: 632, dark: dark, name: "desktop-\(stage)")
            try await render(studio, width: 393, height: 796, dark: dark, name: "compact-\(stage)")
        }
    }

    static func waitForWork(_ studio: Studio) async throws {
        let deadline = ContinuousClock.now.advanced(by: .seconds(180))
        while let status = studio.status {
            try check(ContinuousClock.now < deadline, "Timed out during \(status)")
            try await Task.sleep(for: .milliseconds(100))
        }
    }

    static func run() async throws {
        let studio = Studio()
        guard Studio.includesModels, let sample = studio.sample else {
            throw Failure(message: "Build with the Nano model, the word aligner and Example.wav first.")
        }
        try await snapshots(studio, stage: "welcome")
        studio.open(sample)
        try await waitForWork(studio)
        try check(studio.problem == nil, studio.problem ?? "Failed to caption the sample.")
        try check(studio.source == sample && !studio.hasVideo && abs(studio.duration - 14.1) < 0.01,
                  "The demo recording was not loaded in full.")
        try check(studio.cues.count == 4 && studio.words.count == 29 && studio.waveform.count == 2048,
                  "Unexpected result with \(studio.cues.count) captions and \(studio.words.count) words.")
        for format in SubtitleFormat.allCases {
            let file = CaptionDocument(format: format, cues: studio.cues)
            try file.bytes.write(to: URL(fileURLWithPath: file.filename(for: "Example")))
        }
        studio.seek(4.46)
        try check(studio.selected == 1 && studio.position == 4.46, "Timeline selection failed.")
        try await snapshots(studio, stage: "editor")
        try check(studio.draft.matches("more analytical") == [1], "Search across lines failed.")
        let end = studio.cues[1].end
        studio.move(.end, by: 0.05, at: 1)
        try check(abs(studio.cues[1].end - end - 0.05) < 0.0001 && studio.dirty, "Retime failed.")
        studio.edit(1, "A replacement line.")
        try check(studio.cues[1].text == "A replacement line.", "Edit failed.")
        studio.restore(1)
        try check(!studio.dirty && studio.original == studio.cues, "Restore failed.")
        // A failed or cancelled import must not evict the current project.
        let prior = studio.cues
        studio.open(URL(fileURLWithPath: "missing.wav"))
        try await waitForWork(studio)
        try check(studio.problem != nil && studio.cues == prior, "A failed import replaced the captions.")
        studio.open(sample)
        studio.cancel()
        try await waitForWork(studio)
        try check(studio.problem == nil && studio.selected == 1 && studio.cues == prior,
                  "Cancellation lost the selection or captions.")
        studio.close()
        try check(studio.cues.isEmpty && studio.source == nil && studio.player == nil, "Reset failed.")
        print("Verified the bundled sample, both layouts, editing, both exports and import recovery.")
    }

    static func main() async {
        NSApplication.shared.setActivationPolicy(.prohibited)
        do {
            try await run()
        } catch {
            print(error.localizedDescription)
            exit(1)
        }
    }
}
