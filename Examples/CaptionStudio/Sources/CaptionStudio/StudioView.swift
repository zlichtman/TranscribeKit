import PhotosUI
import SwiftUI
import TranscribeKit

extension Color {
    static let evergreen = Color(red: 0.035, green: 0.39, blue: 0.31)
    static let seafoam = Color(red: 0.47, green: 0.95, blue: 0.77)
    static let deepInk = Color(red: 0.045, green: 0.12, blue: 0.13)
    static func studioAccent(_ scheme: ColorScheme) -> Color { scheme == .light ? .evergreen : .seafoam }
    #if os(macOS)
    static let studioWindow = Color(nsColor: .windowBackgroundColor)
    static let studioPanel = Color(nsColor: .controlBackgroundColor)
    static let studioInput = Color(nsColor: .textBackgroundColor)
    #else
    static let studioWindow = Color(uiColor: .systemGroupedBackground)
    static let studioPanel = Color(uiColor: .secondarySystemGroupedBackground)
    static let studioInput = Color(uiColor: .secondarySystemGroupedBackground)
    #endif
}

/// Keep the label and its background together. macOS removes the tint from
/// inactive system buttons, which can leave a white label on a light surface.
struct StudioActionStyle: ButtonStyle {
    @Environment(\.isEnabled) private var enabled
    var toolbar = false

    func makeBody(configuration: Configuration) -> some View {
        #if os(macOS)
        let height: CGFloat = toolbar ? 30 : 36
        #else
        let height: CGFloat = 44
        #endif
        return configuration.label
            .fontWeight(.semibold)
            .foregroundStyle(.white)
            .padding(.horizontal, toolbar ? 14 : 16)
            .frame(minHeight: height)
            .background(Color.evergreen, in: Capsule())
            .overlay {
                if configuration.isPressed { Capsule().fill(.black.opacity(0.18)) }
            }
            .contentShape(Capsule())
            .opacity(enabled ? 1 : 0.55)
    }
}

struct StudioMark: View {
    let size: CGFloat
    // This PNG ships alongside the .icon file. SwiftUI's named image lookup
    // can skip a loose resource if it isn't in the asset catalog.
    private static let mark: Image = {
        if let url = Bundle.main.url(forResource: "StudioMark", withExtension: "png") {
            #if os(macOS)
            if let image = NSImage(contentsOf: url) { return Image(nsImage: image) }
            #else
            if let image = UIImage(contentsOfFile: url.path) { return Image(uiImage: image) }
            #endif
        }
        return Image(systemName: "mic.fill")
    }()
    var body: some View {
        Self.mark
            .resizable().interpolation(.high).scaledToFit()
            .frame(width: size, height: size)
            .clipShape(RoundedRectangle(cornerRadius: size * 0.23, style: .continuous))
            .accessibilityHidden(true)
    }
}

struct StudioView: View {
    @Bindable var studio: Studio
    @Environment(\.colorScheme) private var scheme
    @State private var hovering = false
    @State private var selectedMovie: PhotosPickerItem?
    private var accent: Color { .studioAccent(scheme) }
    private var busy: Bool { studio.status != nil }

    var body: some View {
        GeometryReader { geometry in
            let narrow = geometry.size.width < 740 || geometry.size.height < 500
            VStack(spacing: 0) {
                header(narrow: narrow)
                Divider()
                content
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                if !narrow || (studio.source != nil && geometry.size.height > 600) {
                    Divider()
                    footer(narrow: narrow)
                }
            }
        }
        .background(Color.studioWindow.ignoresSafeArea())
        .tint(accent)
        #if os(macOS)
        .frame(minWidth: 350, minHeight: 460)
        #endif
        .overlay {
            if hovering && !busy {
                RoundedRectangle(cornerRadius: 16)
                    .strokeBorder(accent, lineWidth: 4)
                    .background(accent.opacity(0.1)).allowsHitTesting(false)
            }
        }
        .dropDestination(for: URL.self) { urls, _ in
            guard urls.count == 1, let url = urls.first, url.isFileURL, !busy, !studio.showingRecorder else { return false }
            studio.open(url)
            return true
        } isTargeted: { hovering = $0 }
        .onChange(of: selectedMovie) { _, selection in
            guard let selection else { return }
            selectedMovie = nil
            studio.open(selection)
        }
        .alert("Caption Studio", isPresented: Binding(get: { studio.problem != nil },
                                                        set: { if !$0 { studio.problem = nil } })) {
            Button("OK") { studio.problem = nil }
        } message: {
            Text(studio.problem ?? "")
        }
    }

    @ViewBuilder private var content: some View {
        if let status = studio.status {
            VStack(spacing: 18) {
                StudioMark(size: 64)
                if let fraction = studio.progress {
                    ProgressView(value: fraction).frame(maxWidth: 260)
                } else {
                    ProgressView()
                }
                Text(status).font(.headline).lineLimit(2).truncationMode(.middle)
                Button("Cancel") { studio.cancel() }.keyboardShortcut(.cancelAction)
                    .buttonStyle(.bordered)
            }
            .padding(32)
        } else if studio.showingRecorder {
            LiveDictationView(dictation: studio.dictation)
        } else if studio.source != nil {
            Editor(studio: studio)
        } else {
            GeometryReader { bounds in
                ScrollView {
                    welcome(narrow: bounds.size.width < 550)
                        .padding(.horizontal, 20)
                        .padding(.vertical, 16)
                        .frame(maxWidth: .infinity, minHeight: bounds.size.height)
                }
                .scrollBounceBehavior(.basedOnSize)
            }
        }
    }

    private func header(narrow: Bool) -> some View {
        HStack(spacing: narrow ? 8 : 11) {
            StudioMark(size: narrow ? 32 : 34)
            if !narrow || studio.source == nil {
                Text("Caption Studio")
                    .font(.system(size: narrow ? 18 : 16, weight: .semibold, design: .rounded))
                    .lineLimit(1).minimumScaleFactor(0.8)
            }
            if studio.source != nil {
                if !narrow {
                    Image(systemName: "chevron.right").font(.caption2.weight(.bold)).foregroundStyle(.tertiary)
                }
                Text(studio.title).lineLimit(1).truncationMode(.middle)
                    .font(narrow ? .subheadline.weight(.semibold) : .body)
                    .foregroundStyle(narrow ? .primary : .secondary)
            }
            Spacer(minLength: 2)
            if studio.showingRecorder {
                Button { studio.showingRecorder = false } label: {
                    Label("Captions", systemImage: "captions.bubble")
                }
                .disabled(studio.dictation.phase != .idle)
            } else if studio.source != nil {
                if narrow {
                    Menu {
                        Button("New project", systemImage: "plus") { studio.close() }
                        Button("Open file…", systemImage: "folder") { studio.choose() }
                    } label: {
                        Image(systemName: "ellipsis.circle").font(.title3).frame(width: 44, height: 44)
                    }
                    .accessibilityLabel("File options")
                    .menuIndicator(.hidden).fixedSize()
                    #if os(macOS)
                    .menuStyle(.borderlessButton)
                    #endif
                } else {
                    Button { studio.close() } label: { Label("New", systemImage: "plus") }
                        .help("Start a new transcription")
                    Button { studio.choose() } label: { Label("Open", systemImage: "folder") }
                }
                Menu {
                    Button("SubRip (.srt)") { studio.export(.srt) }
                    Button("WebVTT (.vtt)") { studio.export(.vtt) }
                } label: {
                    HStack(spacing: 6) {
                        Label("Export", systemImage: "square.and.arrow.up")
                            .font(.subheadline.weight(.semibold))
                        Image(systemName: "chevron.down").font(.caption2.bold()).accessibilityHidden(true)
                    }
                }
                .menuIndicator(.hidden).menuStyle(.button)
                .buttonStyle(StudioActionStyle(toolbar: true)).fixedSize()
            } else if !narrow {
                Label("On-device transcription", systemImage: "lock.fill")
                    .font(.callout).foregroundStyle(.secondary)
            } else {
                Image(systemName: "lock.fill").foregroundStyle(.secondary)
                    .accessibilityLabel("On-device transcription")
            }
        }
        .disabled(busy)
        .controlSize(narrow ? .regular : .large)
        .padding(.horizontal, narrow ? 16 : 24)
        .frame(height: narrow ? 58 : 62)
    }

    private func welcome(narrow: Bool) -> some View {
        VStack(spacing: narrow ? 24 : 21) {
            VStack(spacing: 9) {
                Text("Turn speech into captions")
                    .font(.system(size: narrow ? 29 : 34, weight: .bold, design: .rounded))
                Text("Review the timing, edit each line, then export SRT or WebVTT.")
                    .font(.system(size: 15)).foregroundStyle(.secondary)
            }
            .multilineTextAlignment(.center).fixedSize(horizontal: false, vertical: true)
            if Studio.includesModels {
                VStack(spacing: 13) {
                    Image(systemName: "waveform.badge.plus")
                        .font(.system(size: 42, weight: .medium)).foregroundStyle(accent)
                        .padding(.bottom, 3)
                    #if os(macOS)
                    Text(narrow ? "Choose audio or video" : "Drop audio or video here").font(.title3.weight(.semibold))
                    #else
                    Text("Choose audio or video").font(.headline)
                    #endif
                    Text("WAV, MP3, M4A, MP4, MOV and more").font(.subheadline).foregroundStyle(.secondary)
                    VStack(spacing: 14) {
                        ViewThatFits(in: .horizontal) {
                            HStack(spacing: 12) { importButtons }.fixedSize()
                            VStack(spacing: 10) { importButtons }
                        }
                        if let sample = studio.sample {
                            Button { studio.open(sample) } label: {
                                Label("Try sample", systemImage: "play.circle")
                                    .font(.subheadline.weight(.medium))
                                    .frame(minHeight: narrow ? 44 : 30)
                                    .contentShape(Rectangle())
                            }.buttonStyle(.borderless)
                        }
                    }
                    .controlSize(.large).padding(.top, 7)
                }
                .multilineTextAlignment(.center)
                .padding(.vertical, narrow ? 28 : 25).padding(.horizontal, 12)
                .frame(maxWidth: .infinity)
                .background(accent.opacity(0.055), in: RoundedRectangle(cornerRadius: 20))
                .overlay {
                    RoundedRectangle(cornerRadius: 20).strokeBorder(accent.opacity(0.45),
                        style: StrokeStyle(lineWidth: 1.5, dash: [6, 5]))
                }
                if narrow {
                    VStack(spacing: 14) {
                        HStack { Text("Language"); Spacer(); languagePicker.labelsHidden() }
                        HStack { Text("Style"); Spacer(); modePicker.labelsHidden().frame(maxWidth: 224) }
                    }
                    .font(.subheadline.weight(.medium))
                    .padding(.horizontal, 2)
                } else {
                    HStack(spacing: 22) {
                        languagePicker.frame(width: 218)
                        modePicker.frame(width: 232)
                    }
                    .controlSize(.large)
                }
            } else {
                Text("This build is ready for live dictation. To enable file captions, include the Nano and alignment models in Xcode.")
                    .font(.callout).foregroundStyle(.secondary)
                    .multilineTextAlignment(.center).padding()
            }
            Button { studio.showRecorder() } label: {
                Label("Live dictation", systemImage: "mic.fill").font(.headline)
                    .frame(minHeight: 28).padding(.horizontal, 10)
            }
            .buttonStyle(.bordered).controlSize(.large)
            if narrow && Studio.includesModels {
                Label("On this device with Cohere Nano", systemImage: "lock.fill")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .frame(maxWidth: 550)
    }

    @ViewBuilder private var importButtons: some View {
        Button { studio.choose() } label: {
            Label("Open file…", systemImage: "folder")
                .frame(minWidth: 112, minHeight: 24)
        }
        .buttonStyle(StudioActionStyle()).keyboardShortcut(.defaultAction)
        PhotosPicker(selection: $selectedMovie, matching: .videos, preferredItemEncoding: .current) {
            Label("Photos", systemImage: "photo.on.rectangle").frame(minWidth: 80, minHeight: 24)
        }
        .buttonStyle(.bordered).accessibilityHint("Choose a video from Photos")
    }

    private var languagePicker: some View {
        Picker("Language", selection: $studio.language) {
            Text("Auto-detect").tag("auto")
            Divider()
            ForEach(Studio.languages, id: \.self) { code in
                Text(Locale.current.localizedString(forLanguageCode: code) ?? code).tag(code)
            }
        }
    }

    private var modePicker: some View {
        Picker("Style", selection: $studio.mode) {
            Text("Verbatim").tag(TranscriptMode.verbatim)
            Text("Clean").tag(TranscriptMode.clean)
        }
        .pickerStyle(.segmented)
        .help("Clean removes many fillers. Verbatim keeps speech as spoken.")
    }

    private func footer(narrow: Bool) -> some View {
        HStack(spacing: narrow ? 7 : 10) {
            Image(systemName: "waveform").foregroundStyle(accent)
            if !narrow { Text(studio.showingRecorder ? "Live dictation" : "Cohere Transcribe 2 Nano") }
            if studio.source != nil {
                if !narrow { Divider().frame(height: 12) }
                if let code = studio.code { Text(Locale.current.localizedString(forLanguageCode: code) ?? code) }
                Text("\(studio.words.count) words")
                if !narrow { Text("\(studio.cues.count) captions") }
            }
            Spacer(minLength: 0)
            if let url = studio.saved {
                #if os(macOS)
                Button { NSWorkspace.shared.activateFileViewerSelecting([url]) } label: {
                    Label("Show \(url.lastPathComponent) in Finder", systemImage: "checkmark.circle.fill")
                        .lineLimit(1).truncationMode(.middle)
                }.buttonStyle(.plain).foregroundStyle(accent)
                #else
                Label("Saved \(url.pathExtension.uppercased())", systemImage: "checkmark.circle.fill").foregroundStyle(accent)
                #endif
            } else if studio.dirty {
                Label("Unsaved edits", systemImage: "pencil")
            } else if studio.source != nil {
                if !narrow { Text("Select a caption to seek") }
            } else {
                Text("Your audio stays on this device")
            }
        }
        .font(.system(size: 12)).foregroundStyle(.secondary).lineLimit(1)
        .padding(.horizontal, narrow ? 16 : 22).frame(height: 36)
    }
}

func clockLabel(_ seconds: Double, precise: Bool = false) -> String {
    let ticks = Int((seconds * 100).rounded())
    let main = String(format: "%02d:%02d", ticks / 6000, ticks / 100 % 60)
    return precise ? main + String(format: ".%02d", ticks % 100) : main
}
