import AVFoundation
import Combine
import SwiftUI
import TranscribeKit

/// The original live recorder is a mode of the same Caption Studio window on both platforms.
struct LiveDictationView: View {
    @Environment(\.scenePhase) private var scenePhase
    @State private var library = ModelLibrary()
    let dictation: Dictation
    @State private var didRestore = false

    var body: some View {
        ZStack {
            if library.choosing {
                ModelPicker(library: library)
            } else if let model = library.transcriber, let variant = library.active {
                RecorderView(dictation: dictation, model: model, variant: variant, library: library)
            }
        }
        .frame(maxWidth: 640, maxHeight: .infinity)
        .frame(maxWidth: .infinity)
        .onAppear {
            guard !didRestore else { return }
            didRestore = true
            library.restore()
        }
        .onDisappear {
            dictation.stop()
            library.cancel()
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { dictation.stop() }
        }
        #if os(iOS)
        .onReceive(NotificationCenter.default.publisher(for: AVAudioSession.interruptionNotification)
            .receive(on: RunLoop.main)) { note in
            if let type = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
               type == AVAudioSession.InterruptionType.began.rawValue {
                dictation.stop()
            }
        }
        #endif
        .onReceive(NotificationCenter.default.publisher(for: .AVAudioEngineConfigurationChange)
            .receive(on: RunLoop.main)) { _ in
            dictation.stop()
        }
        .alert("Caption Studio", isPresented: Binding(
            get: { library.error != nil || dictation.error != nil },
            set: { if !$0 { library.error = nil; dictation.error = nil } }
        )) {
            Button("OK", role: .cancel) {}
        } message: {
            Text(library.error ?? dictation.error ?? "")
        }
    }
}
