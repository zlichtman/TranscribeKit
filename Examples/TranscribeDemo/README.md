# Transcribe Demo

Record speech and watch the words appear, or open an audio file to transcribe it.
The demo uses the [TranscribeKit library](../../Sources/TranscribeKit/) in this checkout.
Audio stays on your device.

## Run on your iPhone or iPad

You need a Mac with Xcode 26 or later and a device running iOS or iPadOS 18 or later.
The ZIP contains source code. Xcode installs the app on your device.

1. [Download the repository ZIP](https://github.com/zlichtman/TranscribeKit/archive/refs/heads/main.zip)
   on your Mac and unzip it. Keep the folder together so Xcode can find the local package.
2. Open `Examples/TranscribeDemo/TranscribeDemo.xcodeproj`. Choose the **TranscribeDemo**
   scheme, connect and unlock your device, then select it as the run destination.
3. In the project navigator, select the blue project icon and the **TranscribeDemo**
   app target. In **Signing & Capabilities**, select your own iOS team and leave automatic
   signing enabled. If the team is missing, add your Apple Account in Xcode Settings.
4. Press **⌘R**. Follow any prompts to trust the Mac or
   [enable Developer Mode](https://developer.apple.com/documentation/xcode/enabling-developer-mode-on-a-device).
   If Xcode reports a bundle ID conflict, give the target a unique identifier and try again.

For help pairing a device, see [Apple’s Xcode guide](https://developer.apple.com/documentation/xcode/running-your-app-on-simulated-or-physical-devices).
To try the same project on an Apple silicon Mac running macOS 15 or later, choose **My Mac**
and press **⌘R**. The Mac target signs locally.

## Try both models

Choose **Download both** on Wi-Fi to get both Nano variants (about 1.4 GB total).
The app downloads your selection first, verifies the files, then downloads the other
model. Keep the app open while it prepares them. You can also start with just one.

| Model | Download | Identifier |
| --- | ---: | --- |
| Nano 8-bit | 465 MB | `nano-8bit` |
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

The demo keeps transcripts in memory for this session. Copy or share anything you want
to keep before quitting. Swipe a transcript on iPhone or use its context menu to delete it.
The app does not save microphone recordings.

## Find the code

- [ModelLibrary.swift](TranscribeDemo/ModelLibrary.swift) manages the
  [model downloads](https://huggingface.co/Pentode/cohere-transcribe-2.0-coreml) and loads one model at a time.
- [AudioRecorder.swift](TranscribeDemo/AudioRecorder.swift) captures the microphone at its native sample rate.
- [Dictation.swift](TranscribeDemo/Dictation.swift) sends samples to `LiveTranscription`, finishes each take
  and handles file transcription.
- [RecorderView.swift](TranscribeDemo/RecorderView.swift) displays live and final text.
