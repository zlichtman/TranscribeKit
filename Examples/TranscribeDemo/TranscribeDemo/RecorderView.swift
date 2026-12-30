import SwiftUI
import TranscribeKit
import UniformTypeIdentifiers
#if os(macOS)
import AppKit
#else
import UIKit
#endif

struct RecorderView: View {
    @Bindable var dictation: Dictation
    @Environment(\.colorScheme) private var scheme
    private var accent: Color { .studioAccent(scheme) }
    let model: Transcriber
    let variant: Variant
    let library: ModelLibrary

    @State private var importing = false
    @State private var clearAll = false
    @State private var copied: UUID?
    private var idle: Bool { dictation.phase == .idle }
    private var recording: Bool { dictation.phase == .recording }

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 12) {
                modelControl
                Spacer(minLength: 0)
                Button("Open audio", systemImage: "folder") { importing = true }
                    .labelStyle(.iconOnly)
                    .frame(minWidth: 36, minHeight: 44)
                options
            }
            .font(.body.weight(.medium))
            .padding(.horizontal, 18)
            .padding(.vertical, 6)
            .disabled(!idle)
            .fileImporter(isPresented: $importing, allowedContentTypes: [.audio]) { result in
                do {
                    dictation.open(try result.get(), with: model)
                } catch {
                    dictation.error = error.localizedDescription
                }
            }
            Divider()
            ZStack {
                if dictation.takes.isEmpty && idle {
                    ContentUnavailableView("Ready to listen", systemImage: "mic",
                                           description: Text("Tap Record or open an audio file. Transcripts stay here until you quit."))
                } else {
                    transcripts
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            Divider()
            controls
        }
        .confirmationDialog("Clear all transcripts?", isPresented: $clearAll, titleVisibility: .visible) {
            Button("Clear all", role: .destructive) { dictation.takes.removeAll() }
        }
        .task(id: copied) {
            guard copied != nil else { return }
            try? await Task.sleep(for: .seconds(2))
            if !Task.isCancelled { copied = nil }
        }
    }

    @ViewBuilder private var modelControl: some View {
        if library.installed(variant.other) {
            Picker("Model", selection: Binding(
                get: { variant },
                set: { next in
                    guard next != variant, idle else { return }
                    library.selection = next
                    library.load()
                }
            )) {
                ForEach(Variant.allCases, id: \.self) { item in Text(item.title).tag(item) }
            }
            .labelsHidden()
            .pickerStyle(.segmented)
        } else {
            Button {
                library.selection = variant.other
                library.choosing = true
            } label: {
                HStack {
                    Text(variant.title).fontWeight(.semibold)
                    Image(systemName: "chevron.up.chevron.down").font(.caption)
                }
                .frame(minHeight: 44)
            }
            .buttonStyle(.plain)
            .accessibilityHint("Choose a speech model")
        }
    }

    private var options: some View {
        Menu {
            Picker("Language", selection: $dictation.language) {
                Text("Detect automatically").tag(TranscribeKit.Language?.none)
                ForEach(model.supportedLanguages, id: \.self) { language in
                    Text(Locale.current.localizedString(forLanguageCode: language.rawValue) ?? language.rawValue)
                        .tag(Optional(language))
                }
            }
            .pickerStyle(.menu)
            Picker("Style", selection: $dictation.style) {
                Text("Verbatim").tag(Dictation.Style.verbatim)
                Text("Clean").tag(Dictation.Style.clean)
                if TranscriptPolisher.availability == .available {
                    Text("Polished").tag(Dictation.Style.polished)
                }
            }
            .pickerStyle(.inline)
            Divider()
            Button("Manage models", systemImage: "internaldrive") {
                library.selection = variant
                library.choosing = true
            }
            if !dictation.takes.isEmpty {
                Button("Clear transcripts", systemImage: "trash", role: .destructive) { clearAll = true }
            }
        } label: {
            Label("Options", systemImage: "ellipsis.circle")
                .labelStyle(.iconOnly)
                .frame(minWidth: 36, minHeight: 44)
        }
        .menuIndicator(.hidden)
        .fixedSize()
    }

    private var transcripts: some View {
        ScrollViewReader { proxy in
            List {
                ForEach(dictation.takes) { take in
                    VStack(alignment: .leading, spacing: 6) {
                        Text(take.text).font(.title3).textSelection(.enabled)
                        HStack {
                            Text("\(take.model) · \(clock(take.seconds))")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(.secondary)
                            Spacer()
                            Button {
                                copy(take)
                            } label: {
                                Label(copied == take.id ? "Copied" : "Copy",
                                      systemImage: copied == take.id ? "checkmark" : "doc.on.doc")
                                    .frame(minWidth: 40, minHeight: 40)
                            }
                            ShareLink(item: take.text) {
                                Label("Share", systemImage: "square.and.arrow.up")
                                    .frame(minWidth: 40, minHeight: 40)
                            }
                        }
                        .labelStyle(.iconOnly)
                        .buttonStyle(.borderless)
                    }
                    .padding(.top, 12)
                    .contextMenu {
                        Button("Copy", systemImage: "doc.on.doc") { copy(take) }
                        Button("Delete", systemImage: "trash", role: .destructive) { delete(take) }
                    }
                    .swipeActions {
                        Button("Delete", systemImage: "trash", role: .destructive) { delete(take) }
                    }
                }
                if recording || dictation.phase == .finishing || dictation.phase == .polishing {
                    VStack(alignment: .leading, spacing: 10) {
                        if dictation.confirmed.isEmpty && dictation.tentative.isEmpty {
                            if recording { Text("Listening…").foregroundStyle(.secondary) }
                        } else {
                            Text("\(dictation.confirmed)\(Text(dictation.tentative).foregroundStyle(.secondary))")
                                .font(.title3)
                        }
                    }
                    .padding(.vertical, 16)
                    .listRowSeparator(.hidden)
                    .id("live")
                }
            }
            .listStyle(.plain)
            .onChange(of: dictation.takes.last?.id, initial: true) { _, id in
                if let id { proxy.scrollTo(id, anchor: .bottom) }
            }
            .onChange(of: dictation.confirmed + dictation.tentative) { _, _ in
                if recording { proxy.scrollTo("live", anchor: .bottom) }
            }
            .onChange(of: recording) { _, active in
                if active { proxy.scrollTo("live", anchor: .bottom) }
            }
        }
    }

    @ViewBuilder private var controls: some View {
        if idle || recording {
            VStack(spacing: 10) {
                if recording {
                    HStack(spacing: 3) {
                        ForEach(dictation.levels.indices, id: \.self) { i in
                            Capsule().fill(accent)
                                .frame(width: 3, height: 3 + 27 * CGFloat(dictation.levels[i]))
                        }
                    }
                    .frame(height: 30)
                    .accessibilityHidden(true)
                }
                Button {
                    if recording {
                        dictation.stop()
                    } else {
                        Task { await dictation.record(with: model) }
                    }
                } label: {
                    ZStack {
                        Circle().stroke(accent, lineWidth: 2).frame(width: 72, height: 72)
                        RoundedRectangle(cornerRadius: recording ? 8 : 30)
                            .fill(accent)
                            .frame(width: recording ? 30 : 60, height: recording ? 30 : 60)
                    }
                    .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .keyboardShortcut(.space, modifiers: [])
                .accessibilityLabel(recording ? "Stop" : "Record")
                Text(recording ? "Stop · \(clock(dictation.elapsed))" : "Record")
                    .font(.subheadline.weight(.medium).monospacedDigit())
            }
            .padding(.vertical, 18)
        } else {
            VStack(spacing: 12) {
                ProgressView()
                switch dictation.phase {
                case .file:
                    Text("Transcribing file…")
                    Button("Cancel", role: .cancel) { dictation.cancelFile() }
                case .requesting: Text("Starting microphone…")
                case .polishing: Text("Polishing transcript…")
                default: Text("Finishing…")
                }
            }
            .padding(24)
        }
    }

    private func clock(_ duration: TimeInterval) -> String {
        String(format: "%d:%02d", Int(duration) / 60, Int(duration) % 60)
    }

    private func delete(_ take: Take) {
        dictation.takes.removeAll { $0.id == take.id }
    }

    private func copy(_ take: Take) {
        #if os(macOS)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(take.text, forType: .string)
        #else
        UIPasteboard.general.string = take.text
        #endif
        copied = take.id
    }
}
