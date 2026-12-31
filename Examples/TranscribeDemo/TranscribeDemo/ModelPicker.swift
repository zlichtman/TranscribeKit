import SwiftUI
import TranscribeKit

struct ModelPicker: View {
    @Bindable var library: ModelLibrary
    @Environment(\.colorScheme) private var scheme
    private var accent: Color { .studioAccent(scheme) }
    @State private var confirmingRemoval = false

    private var variant: Variant { library.selection }
    private var installed: Bool { library.installed(variant) }
    private var partial: Bool { library.unfinished(variant) }

    private var help: String {
        if library.loading { return "Keep the app open. First use takes a little longer." }
        if let model = Studio.bundledSpeech {
            return "\(model.title) is included. You can also use \(model.other.title) to compare transcripts."
        }
        return "Download a speech model once, then dictate offline. Audio stays on this device."
    }

    var body: some View {
        GeometryReader { geometry in
            ScrollView {
                VStack(spacing: 26) {
                    StudioMark(size: 72)
                    VStack(spacing: 10) {
                        Text(library.loading ? (library.downloading ?? variant).title : "Transcribe on device")
                            .font(.title.bold())
                        Text(help).foregroundStyle(.secondary)
                    }
                    .multilineTextAlignment(.center)
                    if library.loading {
                        progress
                    } else {
                        choices
                    }
                }
                .frame(maxWidth: 380)
                .padding(24)
                .frame(maxWidth: .infinity, minHeight: geometry.size.height)
            }
        }
    }

    private var choices: some View {
        VStack(spacing: 16) {
            VStack(spacing: 8) {
                ForEach(Variant.allCases, id: \.self) { choice in
                    let selected = choice == variant
                    Button {
                        library.selection = choice
                    } label: {
                        HStack(spacing: 12) {
                            Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                .foregroundStyle(selected ? accent : Color.secondary)
                                .accessibilityHidden(true)
                            VStack(alignment: .leading, spacing: 4) {
                                Text(choice.title).font(.headline)
                                Text(library.bundled(choice) ? "Included" : library.installed(choice) ? "On device" : choice.size)
                                    .font(.subheadline)
                                    .foregroundStyle(.secondary)
                            }
                            Spacer()
                        }
                        .padding(16)
                        .background(selected ? accent.opacity(0.12) : Color.secondary.opacity(0.07),
                                    in: RoundedRectangle(cornerRadius: 16))
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(selected ? .isSelected : [])
                }
            }
            Button {
                library.load()
            } label: {
                Text(installed ? "Use \(variant.title)" : partial ? "Resume download" : "Download \(variant.size)")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(StudioActionStyle())
            .controlSize(.large)
            if !installed && !library.installed(variant.other) {
                Button("Download both · 1.4 GB") { library.load(both: true) }
                    .controlSize(.large)
            }
            if library.active != nil {
                Button("Back to transcripts") { library.choosing = false }
            }
            if (installed || partial) && !library.bundled(variant) {
                Button("Remove download", role: .destructive) { confirmingRemoval = true }
                    .confirmationDialog("Remove \(variant.title) from this device?", isPresented: $confirmingRemoval,
                                        titleVisibility: .visible) {
                        Button("Remove download", role: .destructive) { library.removeSelection() }
                    } message: {
                        Text("You’ll need to download the model again to use it.")
                    }
            }
        }
    }

    private var progress: some View {
        VStack(spacing: 16) {
            if let download = library.progress {
                ProgressView(value: download.fractionCompleted)
                Text("Downloading and verifying · \(download.fractionCompleted.formatted(.percent))")
                    .monospacedDigit()
                Button("Cancel download", role: .cancel) { library.cancel() }
            } else {
                ProgressView()
                Text(library.downloading == nil ? "Preparing model…" : "Connecting…")
                if library.downloading != nil {
                    Button("Cancel download", role: .cancel) { library.cancel() }
                }
            }
        }
        .font(.callout)
    }
}
