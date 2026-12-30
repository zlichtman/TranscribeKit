# Caption Studio

The **TranscribeDemo** Xcode project now builds **Caption Studio** for macOS, iOS and
iPadOS. It uses the [TranscribeKit library](../../Sources/TranscribeKit/) in this
checkout. The same start screen offers caption editing and live dictation.

## Run the app

Use Xcode 26 or later. For a build with the file editor, follow
[the model setup](../CaptionStudio/#build-from-source) once unless
`../CaptionStudio/StudioResources/Local.nosync` already contains both models.
You can try live dictation independently on a checkout without weights.

1. Open `Examples/TranscribeDemo/TranscribeDemo.xcodeproj`. Keep the surrounding checkout
   together so Xcode can find the local library, shared editor, artwork and models.
2. Select the **TranscribeDemo** scheme. Choose **My Mac** for macOS 15 or later on
   Apple silicon, or select your iPhone or iPad running iOS or iPadOS 18 or later.
3. For a physical device, select the project and the **TranscribeDemo** app target.
   Choose your own team in **Signing & Capabilities** and leave automatic signing enabled.
4. Press **⌘R**. On Mac try **⌘2** for phone width and **⌘1** to restore desktop width.
   To test the iOS keyboard, Files and Photos, run on an iOS destination.

See [Apple’s Xcode guide](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices)
for device pairing. See [the editor guide](../CaptionStudio/#make-a-caption-file)
for importing a recording, timing captions, and exporting SRT or WebVTT.

## Live dictation

Choose **Live dictation** from the start screen. With the editor resources installed,
Nano 8-bit is included and works offline. You may download the larger version for
comparison. If neither model is installed, you can select one or choose **Download both**.
Keep the app open while it downloads and verifies your selection.

| Model | Download | Identifier |
| --- | ---: | --- |
| Nano 8-bit | 473 MB | `nano-8bit` |
| Nano FP16 | 888 MB | `nano-fp16` |

1. Tap **Record**, allow microphone access and speak for a few seconds. Dimmed words
   may change as you talk. Tap **Stop** for the final transcript.
2. With both models installed, tap either name above the transcripts between takes.
   Switching loads the selected model from disk and keeps previous transcripts visible.
   To compare identical audio, open the same file with the folder button for each model.
3. Try a second recording in Airplane Mode. You can also restart the app offline.
   The last successfully loaded model opens automatically.

The **•••** menu offers language detection, a fixed language, and **Clean** or **Verbatim**
output. **Polished** appears when the system’s on-device language model is available.
Use **Manage models** to download another variant or remove a download.

Use **Captions** to return to the start screen. The recorder keeps transcripts
in memory for this session. Copy or share anything you want
to keep before quitting. Swipe a transcript on iPhone or use its context menu to delete it.
The app does not save microphone recordings.

## Find the code

- [CaptionStudio](../CaptionStudio/Sources/CaptionStudio/) contains the shared editor,
  Mac menus, iOS file handling and media import.
- [ModelLibrary.swift](TranscribeDemo/ModelLibrary.swift) manages the
  [model downloads](https://huggingface.co/Pentode/cohere-transcribe-2.0-coreml) and loads one model at a time.
- [AudioRecorder.swift](TranscribeDemo/AudioRecorder.swift) captures the microphone at its native sample rate.
- [Dictation.swift](TranscribeDemo/Dictation.swift) sends samples to `LiveTranscription`, finishes each take
  and handles file transcription.
- [RecorderView.swift](TranscribeDemo/RecorderView.swift) displays live and final text.
