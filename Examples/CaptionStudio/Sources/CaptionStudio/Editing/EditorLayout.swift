import Foundation

/// The available area below the header, after safe areas and the keyboard.
/// The same rules apply to a resized Mac window and an iPad split view.
struct EditorLayout {
    enum Arrangement { case desktop, landscape, stacked }
    let arrangement: Arrangement
    let preview: Bool
    let waveform: Bool
    let playback: Bool

    init(size: CGSize, typing: Bool) {
        let height = size.height
        if size.width >= 800 && height >= 456 {
            arrangement = .desktop
            preview = true
            waveform = true
            playback = true
        } else if size.width > 620 && height < 456 && height >= 185 {
            arrangement = .landscape
            preview = true
            waveform = height >= 248
            playback = true
        } else {
            arrangement = .stacked
            preview = height >= 485 || (height >= 405 && !typing)
            waveform = height >= 485
            playback = preview || (height >= 270 && !typing)
        }
    }
}
