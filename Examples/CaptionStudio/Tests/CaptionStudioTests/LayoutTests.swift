import Foundation
import Testing
@testable import CaptionEditing

@Suite("Shared editor layout")
struct LayoutTests {
    @Test func desktopAndLargeTabletShowBothPanes() {
        for size in [CGSize(width: 1020, height: 530), CGSize(width: 820, height: 1040)] {
            let layout = EditorLayout(size: size, typing: false)
            #expect(layout.arrangement == .desktop)
            #expect(layout.preview && layout.waveform && layout.playback)
        }
    }

    @Test func portraitAndMacPhoneWidthKeepTheSameControls() {
        for width in [320, 375, 393, 430, 540, 744] {
            let layout = EditorLayout(size: CGSize(width: width, height: 520), typing: false)
            #expect(layout.arrangement == .stacked)
            #expect(layout.preview && layout.waveform && layout.playback)
        }
    }

    @Test func landscapeProtectsTheEditorWhenKeyboardAppears() {
        let normal = EditorLayout(size: CGSize(width: 756, height: 300), typing: false)
        #expect(normal.arrangement == .landscape)
        #expect(normal.preview && normal.waveform && normal.playback)
        for size in [CGSize(width: 393, height: 348), CGSize(width: 756, height: 124)] {
            let typing = EditorLayout(size: size, typing: true)
            #expect(typing.arrangement == .stacked)
            #expect(!typing.preview && !typing.waveform && !typing.playback)
        }
    }
}
