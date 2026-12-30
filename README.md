# TranscribeKit

**Speech-to-text that runs entirely on an iPhone or a Mac.** A Swift package that runs
Cohere Transcribe 2 through Core ML. There is no server and no account: your audio never
leaves the device.

- **Fast.** A minute of speech takes 0.3 seconds on a Mac (M5 Pro) and about 1 second on an
  iPhone 16 Pro Max.
- **Accurate.** About 1 word in 100 is wrong on clear read speech (LibriSpeech), the same as
  the original model.
- **Small.** A 0.5 GB download, once. It works offline after that.
- **14 languages.** Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese,
  Korean, Polish, Portuguese, Spanish and Vietnamese.

This is an unofficial port. It is not made, endorsed or supported by Cohere.

## Try Caption Studio on Mac, iPhone or iPad

Open `Examples/TranscribeDemo/TranscribeDemo.xcodeproj` in Xcode. Select the
**TranscribeDemo** scheme and your destination, then press **⌘R**. The same app supports
[live dictation](Examples/TranscribeDemo/) and [caption editing](Examples/CaptionStudio/).
For the compact layout on Mac press **⌘2**, then **⌘1** to return to desktop width.

Live dictation can download a model on first use. To caption a recording or movie,
[download and bundle both models](Examples/CaptionStudio/#build-from-source) first (1.1 GB, a few
commands). Scrub the waveform, watch the current word light up, adjust the timing and export
SubRip (`.srt`) or WebVTT (`.vtt`). Both models run locally.

## Add it to your app

Your app needs iOS 18 or macOS 15 or later (on a Mac, Apple silicon), and Xcode 26 or later to
build it. It can stay in Swift 5. In Xcode choose File, Add Package Dependencies, and paste:

```
https://github.com/zlichtman/TranscribeKit
```

### Transcribe a file

```swift
import TranscribeKit

let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml")
let transcriber = try await Transcriber(model: "nano-8bit", store: store)  // downloads 0.5 GB the first time

let result = try await transcriber.transcribe(
    contentsOf: audioURL,
    options: TranscriptionOptions(language: .english, mode: .clean))
print(result.text)
```

Create the transcriber once and keep it: loading takes a second or more, on an iPhone about
25 seconds the first time. Leave out `language` and the model detects it. `.clean` drops
most "um"s; `.verbatim`, the default, keeps every word.

### Live dictation

```swift
let live = LiveTranscription(transcriber: transcriber, sampleRate: 48_000,
                             options: TranscriptionOptions(language: .english))
await live.start()

// From the microphone callback, with mono samples:
live.append(samples)

// In a task of its own, to show the text as it comes:
for try await update in live.updates {
    show(update.confirmedText, dimmed: update.tentativeText)  // the dimmed part may still change
}

// When the speaker is done:
let text = try await live.finish().text
```

Does your app start a new turn at every pause? Pass the last one to the next:
`LiveTranscription(..., after: live)`. The model then hears the sentence from its beginning and makes fewer
mistakes. [How](docs/guide.md#features)

## Which model

| | `nano-8bit` | `2b-8bit-ne` |
| --- | --- | --- |
| **Take it for** | Almost everything | The best accuracy |
| Download | 0.5 GB | 2.2 GB |
| A minute of speech, on a Mac (M5 Pro) | 0.3 s | 0.7 s |
| A minute of speech, on an iPhone 16 Pro Max | 0.9 s | 2.2 s |
| App memory on that iPhone | 0.9 GB | 2.6 GB (needs a phone with 8 GB) |
| Words wrong, clear read speech | 1.1% | 1.0% |
| Words wrong, meetings, calls and speeches | 4.6% | 3.6% |

Five more variants, for Macs and for comparison with the original, are in
[docs/models.md](docs/models.md).

## What else it can do

- **Word times and subtitles.** `WordAligner(store: store)` fetches a second model (0.6 GB);
  `aligner.align(result, contentsOf: audioURL)` then says when each word was spoken, and
  `SubtitleFormat.srt.render(alignment.subtitles)` writes a subtitle file.
  [How](docs/word-timestamps.md)
- **Names and terms.** `TranscriptionOptions(vocabulary: ["Faifman", "EBITDA"])` listens for
  words the model may not know.
- **Clean up dictation.** `TranscriptPolisher` uses Apple Intelligence to take out fillers,
  repeats and corrections ("on Monday, no, sorry, Tuesday"). It never adds a word.
- **Many files at once.** `transcribe(contentsOf: [url1, url2])` is more than twice as fast as
  one file at a time on a Mac.
- **Any length, any format** that Apple's audio frameworks can read.
- **Command line.**
  `swift run -c release transcribekit-cli speech.wav --model nano-8bit --repo Pentode/cohere-transcribe-2.0-coreml`

How to use each one, and how downloads work: [docs/guide.md](docs/guide.md).

## Tested on

- **Mac** (M5 Pro): every variant, on 1,817 recordings. All are within 0.05 points of the
  original model's error rate, or better.
- **iPhone** (16 Pro Max): speed, memory, and the original's exact output in 56 of 57 test
  cases with `nano-8bit` (version 0.2) and 54 of 57 with `2b-8bit-ne` (version 0.1).
- **Not measured on an iPhone yet:** word times, Caption Studio, the names list, dictation in turns and `TranscriptPolisher`.

Every number and how it was measured: [docs/models.md](docs/models.md),
[docs/benchmarks.md](docs/benchmarks.md), [docs/evaluation.md](docs/evaluation.md).

## Good to know

- Downloads only run while your app is open, and they use cellular data if that is what the
  phone has. Ask your users first.
- For an app you ship, pin the model files: pass a full commit hash as the store's
  `revision`. [How](docs/guide.md#downloading-models)
- `result.language` is the language you requested. `result.inferredLanguage` estimates the
  language of the original text on device and can be `nil` for short or ambiguous speech.
  The speech decoder itself emits no language code.

## More

- [All documentation](docs/)
- [The models on Hugging Face](https://huggingface.co/Pentode/cohere-transcribe-2.0-coreml)
- [Convert the models yourself](conversion/README.md)
- The originals: [Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
  and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

## License

The code is under the MIT + NO CLAUDE License (MITNC-1.0, see [LICENSE](LICENSE)). The models
are under the Apache License 2.0, like Cohere's originals. Some test fixtures are CC BY-SA 4.0:
see [NOTICE](NOTICE). "Cohere" is a trademark of Cohere Inc., used here only to name the models.
