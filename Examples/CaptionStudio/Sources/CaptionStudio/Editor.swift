import AVFoundation
import SwiftUI
import TranscribeKit

struct Editor: View {
    @Bindable var studio: Studio
    @Environment(\.colorScheme) private var scheme
    @FocusState private var editing: Bool
    @FocusState private var searching: Bool
    @State private var editingPage = false
    private var selected: Int { studio.selected }
    private var accent: Color { .studioAccent(scheme) }

    var body: some View {
        GeometryReader { frame in
            let layout = EditorLayout(size: frame.size, typing: editing || searching)
            switch layout.arrangement {
            case .desktop:
                wide
            case .landscape, .stacked:
                // Retain the text field's identity when the software keyboard
                // displaces the preview, including on a phone held sideways.
                let horizontal = layout.arrangement == .landscape
                let stack = horizontal ? AnyLayout(HStackLayout(spacing: 12)) : AnyLayout(VStackLayout(spacing: 0))
                stack {
                    if layout.playback {
                        VStack(spacing: horizontal ? 6 : 9) {
                            if layout.preview {
                                preview.frame(height: horizontal ? nil : min(208, max(120, frame.size.height * 0.255)))
                            }
                            if layout.waveform { Waveform(studio: studio, height: horizontal ? 32 : 36) }
                            transport
                        }
                        .frame(width: horizontal ? frame.size.width * 0.43 : nil)
                        .padding(.horizontal, horizontal ? 0 : 16).padding(.vertical, horizontal ? 8 : 10)
                    }
                    compactPanel
                }
                .padding(.horizontal, horizontal ? 10 : 0)
            }
        }
        .onChange(of: selected) { editing = false }
    }

    private var compactPanel: some View {
        VStack(spacing: 8) {
            HStack {
                Picker("View", selection: $editingPage) {
                    Text("Captions").tag(false)
                    Text("Edit line").tag(true)
                }
                .pickerStyle(.segmented).labelsHidden().layoutPriority(1)
                if editing || searching {
                    Button("Done") { editing = false; searching = false }
                        .font(.subheadline.bold()).padding(.leading, 4)
                }
            }
            .padding(.horizontal, 15).padding(.top, 4)
            .onChange(of: editingPage) { editing = false; searching = false }
            if editingPage {
                ScrollView {
                    editPane(compact: true)
                    HStack {
                        Button("Previous", systemImage: "chevron.left") { studio.select(selected - 1) }
                            .disabled(selected == 0)
                        Spacer()
                        Button("Next", systemImage: "chevron.right") { studio.select(selected + 1) }
                            .disabled(selected + 1 >= studio.cues.count)
                    }
                    .buttonStyle(.bordered).padding(.top, 8)
                }
                .padding(.horizontal, 16)
                .scrollDismissesKeyboard(.interactively)
            } else {
                timeline.background(Color.studioPanel)
            }
        }
        .frame(maxHeight: .infinity, alignment: .top)
    }

    private var wide: some View {
        HStack(spacing: 0) {
            timeline
                .frame(minWidth: 318, idealWidth: 362, maxWidth: 430)
                .background(Color.studioPanel)
            Divider()
            VStack(spacing: 16) {
                if studio.cues.indices.contains(selected) {
                    preview
                    Waveform(studio: studio)
                    transport
                    Divider()
                    editPane(compact: false)
                }
            }
            .frame(minWidth: 385, maxWidth: .infinity, maxHeight: .infinity)
            .padding(.horizontal, 20).padding(.vertical, 16)
        }
    }

    private var timeline: some View {
        let visible = studio.draft.matches(studio.search)
        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Captions").font(.title3.weight(.semibold))
                Text("\(visible.count)").foregroundStyle(.secondary).monospacedDigit()
                Spacer()
                HStack(spacing: 6) {
                    Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                    TextField("Find text", text: $studio.search)
                        .textFieldStyle(.plain).frame(width: 105)
                        .focused($searching)
                        .onSubmit { searching = false }
                    if !studio.search.isEmpty {
                        Button { studio.search = "" } label: { Image(systemName: "xmark.circle.fill") }
                            .foregroundStyle(.secondary).buttonStyle(.plain)
                            .accessibilityLabel("Clear search")
                    }
                }
                .padding(.horizontal, 10).padding(.vertical, 7)
                .background(.quaternary.opacity(0.5), in: RoundedRectangle(cornerRadius: 9))
            }
            .padding(.top, 15).padding(.horizontal, 18)
            if visible.isEmpty {
                ContentUnavailableView.search(text: studio.search)
            } else {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(spacing: 5) {
                            ForEach(visible, id: \.self) { index in
                                if studio.cues.indices.contains(index) { cueRow(index).id(index) }
                            }
                        }
                        .padding(.horizontal, 10).padding(.bottom, 12)
                    }
                    .onAppear { proxy.scrollTo(selected) }
                    .onChange(of: selected) { _, index in
                        if studio.playing { withAnimation(.easeInOut(duration: 0.2)) { proxy.scrollTo(index, anchor: .center) } }
                        else { proxy.scrollTo(index) }
                    }
                }
            }
        }
    }

    private func cueRow(_ index: Int) -> some View {
        let cue = studio.cues[index]
        let current = selected == index
        return Button {
            editing = false
            searching = false
            studio.select(index)
        } label: {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 8) {
                    Text(String(format: "%02d", index + 1)).fontWeight(.semibold)
                    Image(systemName: "play.fill").font(.system(size: 8))
                    Text(clockLabel(cue.start, precise: true) + " – " + clockLabel(cue.end, precise: true))
                    Spacer()
                    if cue != studio.original[index] { Image(systemName: "pencil") }
                }
                .font(.system(size: 11.5, design: .monospaced))
                .foregroundStyle(current ? accent : .secondary)
                Text(cue.text.isEmpty ? "Empty caption" : cue.text)
                    .font(.system(size: 14)).lineSpacing(3).multilineTextAlignment(.leading)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .padding(13)
            .background(current ? accent.opacity(0.11) : Color.clear, in: RoundedRectangle(cornerRadius: 11))
            .overlay(alignment: .leading) {
                if current { Capsule().fill(accent).frame(width: 3).padding(.vertical, 12) }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(current ? [.isSelected] : [])
    }

    private var preview: some View {
        let cue = studio.cues[selected]
        return VStack(spacing: 0) {
            HStack {
                Label("Preview", systemImage: "captions.bubble").fontWeight(.medium)
                Spacer()
                Text(clockLabel(cue.start, precise: true) + " – " + clockLabel(cue.end, precise: true)).monospacedDigit()
            }
            .font(.system(size: 12)).foregroundStyle(.white.opacity(0.85))
            .shadow(color: .black.opacity(0.55), radius: 2)
            Spacer(minLength: 8)
            if studio.playing && (studio.position < cue.start || studio.position >= cue.end) {
                Image(systemName: "ellipsis").foregroundStyle(Color.seafoam)
            } else {
                Text(highlighted(cue))
                    .font(.system(size: studio.hasVideo ? 18 : 23, weight: .semibold, design: .rounded))
                    .multilineTextAlignment(.center).lineSpacing(5)
                    .lineLimit(5).minimumScaleFactor(0.48)
                    .foregroundStyle(.white)
                    .padding(.horizontal, studio.hasVideo ? 8 : 0)
                    .padding(.vertical, studio.hasVideo ? 4 : 0)
                    .background(.black.opacity(studio.hasVideo ? 0.72 : 0), in: RoundedRectangle(cornerRadius: 6))
            }
            if !studio.hasVideo { Spacer(minLength: 8) }
        }
        .padding(15)
        .frame(maxWidth: .infinity, minHeight: 110, maxHeight: .infinity)
        .background {
            if studio.hasVideo, let player = studio.player {
                VideoPreview(player: player)
                    .overlay(LinearGradient(colors: [.black.opacity(0.55), .clear, .clear],
                                            startPoint: .top, endPoint: .bottom))
            } else {
                LinearGradient(colors: [Color(red: 0.09, green: 0.23, blue: 0.24), .deepInk],
                               startPoint: .topLeading, endPoint: .bottomTrailing)
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: 16))
    }

    private func highlighted(_ cue: SubtitleCue) -> AttributedString {
        var text = AttributedString(cue.text)
        if let range = studio.draft.highlight(in: selected, words: studio.words, at: studio.position),
           let indices = Range(range, in: text) {
            text[indices].foregroundColor = .seafoam
        }
        return text
    }

    private var transport: some View {
        HStack(spacing: 5) {
            Text(clockLabel(studio.position, precise: true))
                .font(.system(size: 13)).minimumScaleFactor(0.75).lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button { studio.select(selected - 1) } label: {
                Image(systemName: "backward.end.fill").frame(width: 44, height: 44).contentShape(Rectangle())
            }
                .disabled(selected == 0).help("Previous caption").accessibilityLabel("Previous caption")
            Button { editing = false; studio.playPause() } label: {
                Image(systemName: studio.playing ? "pause.fill" : "play.fill")
                    .font(.system(size: 16)).frame(width: 44, height: 44)
                    .foregroundStyle(.white).background(Color.evergreen, in: Circle())
            }
            .keyboardShortcut(.space, modifiers: [])
            .accessibilityLabel(studio.playing ? "Pause" : "Play")
            Button { studio.select(selected + 1) } label: {
                Image(systemName: "forward.end.fill").frame(width: 44, height: 44).contentShape(Rectangle())
            }
                .disabled(selected + 1 >= studio.cues.count).help("Next caption").accessibilityLabel("Next caption")
            Text(clockLabel(studio.duration, precise: true))
                .font(.system(size: 13)).minimumScaleFactor(0.75).lineLimit(1)
                .frame(maxWidth: .infinity, alignment: .trailing)
        }
        .buttonStyle(.plain).monospacedDigit()
    }

    private func editPane(compact: Bool) -> some View {
        let index = selected
        let cue = studio.cues[index]
        return VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text("Caption \(index + 1)").font(.headline)
                Text(String(format: "%.2f s", cue.end - cue.start)).foregroundStyle(.secondary)
                Spacer()
                Button("Restore original") { studio.restore(index) }
                    .font(.subheadline).foregroundStyle(accent).buttonStyle(.plain)
                    .disabled(cue == studio.original[index])
            }
            TextEditor(text: Binding(get: { studio.cues.indices.contains(index) ? studio.cues[index].text : "" },
                                     set: { studio.edit(index, $0) }))
                .focused($editing)
                .font(.system(size: 15)).lineSpacing(3)
                .scrollContentBackground(.hidden).frame(height: 64)
                .padding(10)
                .background(Color.studioInput, in: RoundedRectangle(cornerRadius: 10))
                .overlay {
                    RoundedRectangle(cornerRadius: 10)
                        .strokeBorder(editing ? accent : Color.secondary.opacity(0.2), lineWidth: editing ? 1.5 : 1)
                }
                .onChange(of: editing) { if editing { studio.pause() } }
            if compact {
                VStack(spacing: 8) {
                    timing("Start", edge: .start, time: cue.start, index: index)
                    timing("End", edge: .end, time: cue.end, index: index)
                }
                .font(.subheadline)
            } else {
                HStack(spacing: 12) {
                    timing("Start", edge: .start, time: cue.start, index: index)
                    timing("End", edge: .end, time: cue.end, index: index)
                    #if os(macOS)
                    Spacer()
                    Text("\(cue.text.count) chars")
                    #endif
                }
                .foregroundStyle(.secondary).font(.caption)
            }
        }
    }

    private func timing(_ label: String, edge: CaptionDraft.Edge, time: Double, index: Int) -> some View {
        let value = clockLabel(time, precise: true)
        return HStack(spacing: 8) {
            Text(label + "  " + value).monospacedDigit().accessibilityHidden(true)
            Stepper(label) {
                studio.move(edge, by: 0.05, at: index)
            } onDecrement: {
                studio.move(edge, by: -0.05, at: index)
            }
            .labelsHidden().accessibilityValue(value)
            .help("Adjust the caption by 50 milliseconds")
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// The waveform and the movie share one player and one set of transport controls.
#if os(macOS)
private struct VideoPreview: NSViewRepresentable {
    let player: AVPlayer

    func makeNSView(context: Context) -> NSView {
        let view = NSView()
        let video = AVPlayerLayer(player: player)
        video.videoGravity = .resizeAspect
        video.backgroundColor = NSColor.black.cgColor
        view.layer = video
        view.wantsLayer = true
        return view
    }

    func updateNSView(_ view: NSView, context: Context) {
        if let video = view.layer as? AVPlayerLayer, video.player !== player { video.player = player }
    }
}
#else
private final class MovieView: UIView {
    override class var layerClass: AnyClass { AVPlayerLayer.self }
    var playback: AVPlayerLayer { layer as! AVPlayerLayer }
}

private struct VideoPreview: UIViewRepresentable {
    let player: AVPlayer

    func makeUIView(context: Context) -> MovieView {
        let view = MovieView()
        view.backgroundColor = .black
        view.playback.videoGravity = .resizeAspect
        view.playback.player = player
        return view
    }

    func updateUIView(_ view: MovieView, context: Context) {
        if view.playback.player !== player { view.playback.player = player }
    }
}
#endif

private struct Waveform: View {
    let studio: Studio
    var height: CGFloat = 49
    @Environment(\.colorScheme) private var scheme

    var body: some View {
        GeometryReader { geometry in
            let fraction = studio.position / max(0.001, studio.duration)
            let peaks = studio.waveform
            Canvas { context, size in
                let bars = max(1, Int(size.width / 4))
                let accent = Color.studioAccent(scheme)
                for i in 0 ..< bars {
                    let x = CGFloat(i) * size.width / CGFloat(bars)
                    let start = i * peaks.count / bars
                    let end = (i + 1) * peaks.count / bars
                    let value = peaks[start ..< end].max() ?? 0
                    let height = max(3, CGFloat(value) * size.height)
                    let bar = CGRect(x: x, y: (size.height - height) / 2, width: 2.5, height: height)
                    let tint = x <= fraction * size.width ? accent : Color.secondary.opacity(0.4)
                    context.fill(Path(roundedRect: bar, cornerRadius: 1.25), with: .color(tint))
                }
                let cursor = CGRect(x: fraction * size.width, y: 0, width: 1.5, height: size.height)
                context.fill(Path(cursor), with: .color(accent))
            }
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { gesture in
                studio.seek(studio.duration * gesture.location.x / max(geometry.size.width, 1))
            })
            .accessibilityElement()
            .accessibilityLabel("Playback position")
            .accessibilityValue(clockLabel(studio.position))
            .accessibilityAdjustableAction { direction in
                studio.seek(studio.position + (direction == .increment ? 1 : -1))
            }
        }
        .frame(height: height)
    }
}
