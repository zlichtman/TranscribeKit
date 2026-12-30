# Caption Studio

Caption Studio runs on iPhone, iPad and Mac. One Xcode target builds the same editor,
live recorder and [app icon](Artwork/StudioIcon.icon/Assets/CaptionStudio.png) for all
three destinations. Speech recognition and word timing run on the device.

## Test the same app

Open [TranscribeDemo.xcodeproj](../TranscribeDemo/TranscribeDemo.xcodeproj) in Xcode 26
or later. Keep the repository together. The existing **TranscribeDemo** scheme builds
**Caption Studio**. If `StudioResources/Local.nosync` already contains `Nano` and
`Aligner`, skip model preparation. A fresh source checkout supports live dictation
after a model download. For file captions, [prepare both models](#build-from-source).

| Destination | How to run |
| --- | --- |
| Apple silicon Mac running macOS 15 or later | Select **My Mac** and press **⌘R**, or launch the locally packaged app. |
| iPhone or iPad running iOS or iPadOS 18 or later | Select the **TranscribeDemo** target, choose your team under **Signing & Capabilities**, then select the device and press **⌘R**. |
| iPhone Simulator | Select an installed iOS simulator and press **⌘R**. Check speed and memory on a real device. |

In a window on Mac, use **View → Phone Layout** (**⌘2**) to try the compact editor,
and **Desktop Layout** (**⌘1**) to go back. Both preserve open media, edits and the
current playhead. These commands resize the Mac window. Native touch controls,
the software keyboard and iOS file dialogs need an iOS run.

## Make a caption file

1. Open **Caption Studio**. Choose a spoken language if you know it, or leave
   **Auto-detect** selected. Use **Verbatim** for the closest rendering of what was said
   or **Clean** to omit many fillers.
2. Select **Open file** for a recording or movie, **Photos** for a video, or **Try sample**
   if the example is installed. On Mac you can also drop a file into the window.
   Core ML takes longer to prepare the models on first use.
3. Select a caption to seek to it. Tap or drag the waveform, or press Space outside
   a text field to play or pause. Search finds phrases across line breaks.
4. On a narrow screen use **Captions** and **Edit line** to switch panes. Edit the
   text or use **Start** and **End** to move an edge in 50 ms steps. A cue
   stops at its neighbor. **Restore original** resets that caption's text and times.
   The preview highlights spoken words until you rewrite the line.
5. Use **Export** to save SubRip or WebVTT. On Mac, **⌘S** saves an SRT copy and the
   footer can reveal the saved file in Finder. Export before closing to keep edits.

The original recording stays unchanged. The app writes a separate subtitle file.
For movies it reads the first audio track and uses the movie clock, including initial
silence. Playback support depends on the codecs available to AVFoundation. Captions
are held in memory and the app does not reopen exported subtitle files. Videos picked
from Photos use a temporary copy for playback. To record speech, start a new project
and choose [Live dictation](../TranscribeDemo/#live-dictation).

## Build from source

Use Xcode 26 or later on an Apple silicon Mac. From the repository root, run

```sh
build="$TMPDIR/TranscribeKit-spm"
swift build -c release --scratch-path "$build" --product transcribekit-cli
cli="$(swift build -c release --scratch-path "$build" --show-bin-path)/transcribekit-cli"
nano="$("$cli" download --model nano-8bit --repo Pentode/cohere-transcribe-2.0-coreml)"
aligner="$("$cli" download --model word-aligner --repo Pentode/cohere-transcribe-2.0-coreml)"
Examples/CaptionStudio/prepare-models.sh "$nano" "$aligner"
Examples/CaptionStudio/build.sh "Build.nosync/Caption Studio.app"
```

Run `prepare-models.sh` once. It verifies the speech files against the local manifest,
compiles the aligner if needed and bundles both models and notices in the Git-ignored
`StudioResources/Local.nosync` folder. It accepts published format-2 `nano-8bit` and
`nano-fp16` folders. The smaller 8-bit model is used in the example above.
Xcode uses it for every destination. If `CTK_SNAPSHOT_DIR` points to the
[test snapshot](../../docs/word-timestamps.md#repeat-the-comparison), the script verifies
and bundles a 14.1-second excerpt from one public FLEURS recording with attribution.
Omit that variable for a build without sample audio.

The optional `build.sh` packages and checks a locally signed Mac app, about 1.1 GB,
at a **new** output path. Use `Examples/CaptionStudio/build.sh "Build.nosync/Caption Studio.zip"`
for an archive that omits Finder metadata and is verified again after extraction.
For faster rebuilds, set `CAPTION_BUILD_DIR` to a stable scratch directory outside
the checkout. Use the Xcode project for device testing.
The Swift package here runs the editor tests without models or microphone access.

```sh
swift test --package-path Examples/CaptionStudio --scratch-path "$TMPDIR/CaptionStudio-spm"
```

## Compare layouts offline

With the sample and Nano 8-bit model prepared, run these commands from the repository
root. Each destination must be new. If you already have an Xcode Release build, use
its Derived Data path as the first argument to `check-sample.sh` and skip the build.

```sh
export CAPTION_BUILD_DIR="$(mktemp -d -t CaptionStudio)"
Examples/CaptionStudio/build.sh "Build.nosync/Preview build.app"
Examples/CaptionStudio/check-sample.sh "$CAPTION_BUILD_DIR" "Build.nosync/Preview"
```

Open `Build.nosync/Preview/index.html` to compare the welcome screen and editor in
both appearances. The check uses the shared SwiftUI views with an offscreen Mac host.
It transcribes the example, exports both subtitle formats and checks seeking, search,
edits, restore and recovery from cancelled or failed imports. The compact images
show phone width on Mac. Use iOS to check touch input, the keyboard and native dialogs.
