import SwiftUI
import TranscribeKit
import UniformTypeIdentifiers

#if os(macOS)
import AppKit

@main @MainActor
final class CaptionStudio: NSObject, NSApplicationDelegate, NSWindowDelegate {
    private let studio = Studio()
    private var window: NSWindow!
    private var windowClosed = false

    static func main() {
        let app = NSApplication.shared
        let delegate = CaptionStudio()
        app.delegate = delegate
        app.setActivationPolicy(.regular)
        withExtendedLifetime(delegate) { app.run() }
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let menu = NSMenu()
        func submenu(_ name: String) -> NSMenu {
            let item = NSMenuItem()
            let child = NSMenu(title: name)
            item.submenu = child
            menu.addItem(item)
            return child
        }
        let app = submenu("Caption Studio")
        app.addItem(withTitle: "About Caption Studio", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        app.addItem(.separator())
        app.addItem(withTitle: "Hide Caption Studio", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        app.addItem(withTitle: "Quit Caption Studio", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        let file = submenu("File")
        file.addItem(withTitle: "Open File…", action: #selector(openAudio), keyEquivalent: "o").target = self
        file.addItem(withTitle: "Export SRT…", action: #selector(export), keyEquivalent: "s").target = self
        file.addItem(.separator())
        file.addItem(withTitle: "Close Window", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        let edit = submenu("Edit")
        for (title, action, key) in [("Undo", "undo:", "z"), ("Redo", "redo:", "Z"), ("Cut", "cut:", "x"),
                                      ("Copy", "copy:", "c"), ("Paste", "paste:", "v"), ("Select All", "selectAll:", "a")] {
            edit.addItem(withTitle: title, action: Selector(action), keyEquivalent: key)
        }
        let view = submenu("View")
        view.addItem(withTitle: "Desktop Layout", action: #selector(desktopLayout), keyEquivalent: "1").target = self
        view.addItem(withTitle: "Phone Layout", action: #selector(phoneLayout), keyEquivalent: "2").target = self
        view.addItem(.separator())
        view.addItem(withTitle: "Enter Full Screen", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
            .keyEquivalentModifierMask = [.command, .control]
        NSApp.mainMenu = menu

        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1020, height: 660),
                          styleMask: [.titled, .closable, .resizable, .miniaturizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.title = "Caption Studio"
        window.titleVisibility = .hidden
        window.titlebarAppearsTransparent = true
        window.minSize = NSSize(width: 350, height: 490)
        window.delegate = self
        window.contentView = NSHostingView(rootView: StudioView(studio: studio))
        window.center()
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc private func openAudio() { studio.choose() }
    @objc private func export() { studio.export(.srt) }
    @objc private func desktopLayout() { resize(to: NSSize(width: 1020, height: 660)) }
    @objc private func phoneLayout() { resize(to: NSSize(width: 393, height: 824)) }

    /// Switch widths in place so that playback, search and edits survive a layout check.
    private func resize(to requested: NSSize) {
        guard let screen = window.screen, !window.styleMask.contains(.fullScreen) else { return }
        let available = screen.visibleFrame.insetBy(dx: 12, dy: 12)
        let width = min(requested.width, available.width)
        let height = min(requested.height, available.height)
        let x = min(max(available.minX, window.frame.midX - width / 2), available.maxX - width)
        let y = min(max(available.minY, window.frame.midY - height / 2), available.maxY - height)
        window.setFrame(NSRect(x: x, y: y, width: width, height: height), display: true, animate: true)
    }

    func application(_ sender: NSApplication, open urls: [URL]) {
        if let first = urls.first { studio.open(first) }
    }

    func windowShouldClose(_ sender: NSWindow) -> Bool {
        studio.mayDiscard()
    }

    func windowWillClose(_ notification: Notification) { windowClosed = true }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        windowClosed || studio.mayDiscard() ? .terminateNow : .terminateCancel
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { true }
}
#else
import AVFoundation
import UIKit

@main struct CaptionStudio: App {
    var body: some Scene {
        WindowGroup { MobileStudio() }
    }
}

struct MobileStudio: View {
    @State private var studio = Studio()
    @Environment(\.scenePhase) private var phase

    var body: some View {
        StudioView(studio: studio)
            .fileImporter(isPresented: $studio.importing, allowedContentTypes: [.audio, .movie]) { result in
                switch result {
                case .success(let url): studio.open(url)
                case .failure(let error):
                    if (error as? CocoaError)?.code != .userCancelled { studio.problem = error.localizedDescription }
                }
            }
            .fileExporter(isPresented: $studio.exporting, document: studio.exportDocument,
                          contentTypes: studio.exportDocument.map { [$0.type] } ?? [],
                          defaultFilename: studio.exportDocument?.filename(for: studio.title),
                          onCompletion: studio.exported,
                          onCancellation: { studio.exportDocument = nil })
            .alert("Discard your caption edits?", isPresented: $studio.discardPrompt) {
                Button("Keep Editing", role: .cancel) { studio.resolveDiscard(false) }
                Button("Discard Changes", role: .destructive) { studio.resolveDiscard(true) }
            } message: {
                Text("Export your captions to keep your changes.")
            }
            .onOpenURL { studio.open($0) }
            .onChange(of: phase) { _, value in
                if value != .active { studio.pause() }
            }
            .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)) { _ in
                studio.pause()
            }
            .onReceive(NotificationCenter.default.publisher(for: UIApplication.didReceiveMemoryWarningNotification)) { _ in
                studio.releaseIdleModels()
            }
    }
}
#endif
