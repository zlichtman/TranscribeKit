# TranscribeKit

**Speech-to-text that runs entirely on an iPhone or a Mac.** Cohere Transcribe 2, converted to
Core ML and wrapped in a Swift package. No server and no account: your audio never leaves the
device. An unofficial port.

| | |
| --- | --- |
| **200 times real time** on a Mac (M5 Pro) | A minute of speech in 0.3 s; about 470 times real time for a batch of files, which decodes up to 16 chunks at once. On an iPhone 16 Pro Max: 70. |
| **0.5 GB** to download | The smallest model. 14 languages. |
| **1.1% word error rate** on LibriSpeech test-clean | The same as the original model on the same audio. |

## Try it

**[Run the demo on your iPhone or Mac](Examples/TranscribeDemo/)** to try live dictation
or transcribe an audio file. [Download the repository](https://github.com/zlichtman/TranscribeKit/archive/refs/heads/main.zip),
unzip it on your Mac and open `Examples/TranscribeDemo/TranscribeDemo.xcodeproj` in Xcode.
Start with Nano 8-bit (473 MB) or download both Nano models to switch between them offline.

### Add TranscribeKit to your app

Add the package `https://github.com/zlichtman/TranscribeKit` (in Xcode: File, Add Package
Dependencies), then:

```swift
import TranscribeKit

let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml")
let transcriber = try await Transcriber(model: "nano-8bit", store: store)  // 0.5 GB, downloaded on first use
let result = try await transcriber.transcribe(contentsOf: audioURL)
print(result.text)
```

iOS 18 or later, macOS 15 or later on Apple silicon, Swift 6. More under [Use](#use).

## Which model

| You are building for | Take | Download | Speed |
| --- | --- | --- | --- |
| iPhone | `nano-8bit` | 0.5 GB | 70 times real time (iPhone 16 Pro Max) |
| iPhone, best accuracy (phones with 8 GB of memory) | `2b-8bit-ne` | 2.2 GB | 27 times real time |
| Mac | `nano-8bit` | 0.5 GB | 200 times real time, about 470 in a batch (M5 Pro) |
| Mac, best accuracy | `2b-8bit-ne` | 2.2 GB | 91 to 95 times real time, about 120 in a batch |
| Output identical to the original model | `nano-fp32` or `2b-fp32` | 1.8 or 8.5 GB | 44 to 54, or 22 to 23 times real time |

iPhone figures: `nano-8bit` measured with 0.2.0 (69 for 0.1.0), `2b-8bit-ne` with 0.1.0. Mac figures per file are
from 0.2.0, batch figures from 0.3.0 at background priority.

All seven models, with accuracy and memory, are under [Models](#models).

## What it does

- **14 languages**: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese,
  Korean, Polish, Portuguese, Spanish, Vietnamese. The language can be given or detected.
- **Verbatim or clean transcripts**, with punctuation and capitalization.
- **Audio of any length**, in any format AVFoundation reads.
- **Live dictation**: text that updates while audio is still arriving.
- **Optional clean-up of dictation** with the system's on-device language model (Apple
  Intelligence): fillers, repeats and taken-back words go, and a check makes sure nothing else
  does.
- **No third-party dependencies** in the library.

## Checked, not only converted

Every stage of the port is compared with the original PyTorch model on 57 test cases: the audio
features, the encoder's output, the decoder's scores, and the final tokens. The full-precision
models give the original's tokens in all 57. The smaller ones differ only at steps where the
original itself is undecided between two tokens. On 1,817 test utterances every model is within
0.05 points of the original's word error rate; the one exception is in the port's favour. The
method and every number:
[docs/benchmarks.md](docs/benchmarks.md) and [docs/evaluation.md](docs/evaluation.md).

> **Unofficial.** This project is not made, endorsed, reviewed or supported by Cohere or
> Cohere Labs. "Cohere" is a trademark of Cohere Inc. and is used here only to identify the
> models this software runs.

Original models:
[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
both Apache 2.0.

## Models

Each variant is one model at one precision; an `-8bit` variant is the float16 model with its
weights stored in 8 bits, at half the size. `2b-8bit-ne` is the 8-bit 2B model built so that
the Neural Engine computes it correctly, which is what an iPhone needs. The converted models
are on Hugging Face, at
[Pentode/cohere-transcribe-2.0-coreml](https://huggingface.co/Pentode/cohere-transcribe-2.0-coreml),
and the library downloads the variant you name from there the first time it is needed.

| Variant | Size | Same tokens as the PyTorch original | Speed, a call per file | Speed, 0.1.0 | App memory |
| --- | --- | --- | --- | --- | --- |
| `nano-fp16` | 0.9 GB | 56 of 57 test cases | not measured yet | 108 to 115 | 0.3 to 0.4 GB (0.1.0) |
| `nano-8bit` | 0.5 GB | 55 of 57 | 200 times real time | 130 | 0.4 GB |
| `nano-fp32` | 1.8 GB | 57 of 57 | unchanged | 44 to 54 | 0.5 to 0.6 GB |
| `2b-fp16` | 4.3 GB | 56 of 57 | not measured yet | 56 to 57 | 2.2 to 2.3 GB (0.1.0) |
| `2b-8bit` | 2.2 GB | 54 of 57 | 83 times real time | 52 | 2.2 to 2.4 GB |
| `2b-8bit-ne` | 2.2 GB | 54 of 57 | 91 to 95 times real time | 48 to 70 | 2.2 to 2.4 GB |
| `2b-fp32` | 8.5 GB | 57 of 57 | unchanged | 22 to 23 | 0.6 to 0.7 GB |

- The 57 test cases are the 28 clips that ship with the original models, in verbatim and
  clean mode, and one 84 s recording. "Same tokens" means the decoded token sequence is
  identical to the original's, not merely a similar text.
- The one difference of `nano-fp16` is at a step where the original's two most likely
  tokens are almost equally likely (a full stop against a comma), so float16 rounding picks
  the other one. The differences of the other variants are at near-ties as well (the
  original's two best tokens within 0.06 logits).
- Speed in version 0.2.0 was measured on one Mac (Apple M5 Pro, macOS 27.2) on fixed
  subsets of four English sets of the Open ASR Leaderboard (AMI, Earnings-22, Monsoon, VoxPopuli), in
  three rounds in which 0.1.0 and 0.2.0 ran the same files one right after the other. For
  `nano-8bit` and `2b-8bit` the 0.1.0 column comes from those rounds; for `2b-8bit-ne` it
  gives the two sets measured (Monsoon and Earnings-22). The other 0.1.0 figures were taken
  on the 28 clips that ship with the original models. One batch call
  (`transcribe(contentsOf: [URL])`) is faster still, and from version 0.3 decodes up to 16 chunks in one
  call ("lanes"): for `nano-8bit`, 469 times real time over the same four sets (134 one chunk at a time) and 555 over all
  eight test sets (142), all measured at background priority ([docs/windows.md](docs/windows.md), "Lanes").
  In 0.2 the batch call reached about 250 times real time for
  `nano-8bit`, 126 for `2b-8bit`, 131 to 139 for `2b-8bit-ne`
  ([docs/windows.md](docs/windows.md), "Results").
- The speed-up comes from shorter encoder windows for short audio, a decoder that reads a
  chunk's prompt in one call, and encoding the next chunk while the current one is decoded.
  Word error rates are unchanged: 3.70% against 3.71% for `nano-8bit`, 2.78% for the 2B
  8-bit variants, on 1,817 utterances ([docs/windows.md](docs/windows.md)).
- `nano-fp16` and `2b-fp16` have the same changes and pass the same 57-case check, but their
  speed has not been measured since 0.1.0. `nano-fp32` and `2b-fp32` are unchanged from 0.1.0.
- A variant is slower while another program is using the Neural Engine: up to two thirds
  longer for the parts that run there. The first figures published here, 84 times real time
  for `nano-fp16` and 42 to 44 for `2b-fp16`, were taken at such a moment
  ([docs/benchmarks.md](docs/benchmarks.md), "What changes the speed").
- Which one to start with is at the top of this page. `nano-fp16` remains the Nano model
  closest to the original among those that run on the Neural Engine (56 of the 57 test cases
  against 55), at twice the download of `nano-8bit`.
- On a Mac `2b-8bit-ne` equals `2b-8bit` in size and word error rates and is a little
  faster; it is the one of the two that is also right on the Neural Engine
  ([docs/compression.md](docs/compression.md), "2B on the Neural Engine").
- App memory is the peak of what the system charges to the process (its physical
  footprint). It is not the RAM a variant needs: it leaves out the model's weights, which
  the GPU reads from memory-mapped files that the system keeps in memory while they are in
  use, so plan for about the variant's size on top. `2b-fp16` and `2b-8bit` stand out
  because Core ML also holds 1.9 GB of GPU memory of its own for the 2B encoder computed in
  float16, against 0.1 to 0.2 GB for the others. The figure is steady and repeatable, and
  it does not come from this project's conversion settings: a plain float16 conversion of
  the 2B encoder shows the same ([docs/benchmarks.md](docs/benchmarks.md)).
- On an iPhone 16 Pro Max, with everything on the Neural Engine, version 0.1.0 ran
  `nano-8bit` at 69 times real time, `nano-fp16` at 41 and `2b-8bit-ne` at 27 (see Limits).
  Version 0.2.0 ran `nano-8bit` there at 70. Not measured: the other variants since 0.1.0,
  lanes on a phone, other Macs, other iPhones, any iPad.

Every number, with the method and the faster settings that trade a little exactness for
speed, is in [docs/benchmarks.md](docs/benchmarks.md).

## Accuracy

Word error rate in percent (character error rate for Chinese, Japanese and Korean) on fixed
subsets of public test sets: 1,817 utterances, 5.3 hours of audio.

| Variant | LibriSpeech clean | LibriSpeech other | AMI, Earnings-22, Monsoon, VoxPopuli (mean) | FLEURS, 14 languages | No-voice clips with words (HushBench) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nano-fp32` | 1.09 | 2.55 | 4.62 | 4.25 | 1 of 100 |
| `nano-fp16` | 1.09 | 2.55 | 4.61 | 4.23 | 1 of 100 |
| `nano-8bit` | 1.09 | 2.55 | 4.60 | 4.23 | 1 of 100 |
| `2b-fp32` | 0.99 | 2.13 | 3.63 | 2.96 | 0 of 100 |
| `2b-fp16` | 0.99 | 2.13 | 3.62 | 2.96 | 0 of 100 |
| `2b-8bit` | 1.03 | 2.13 | 3.62 | 2.95 | 0 of 100 |
| `2b-8bit-ne` | 1.03 | 2.13 | 3.62 | 2.95 | 0 of 100 |

- Every variant is within 0.05 points of the original PyTorch model on the same audio. The
  one exception is in the port's favour: the original Nano model falls into a repetition
  loop on one AMI utterance (16.87% on that set), and the runtime's repetition guard stops
  it (8.34%). With the guard off, the port reproduces the loop.
- Same tokens as the original, utterance by utterance: `2b-fp32` 1,817 of 1,817,
  `nano-fp32` 1,815 (the other two are where a guard acts), `2b-fp16` 1,813, `2b-8bit` 1,801,
  `nano-fp16` 1,800, `2b-8bit-ne` 1,798, `nano-8bit` 1,785. Apart from the guards, every
  difference is at a step where the original's two best tokens are nearly tied (within 0.14
  logits). The largest rise in error rate over the original is 0.04 points, for the 8-bit 2B
  variants on LibriSpeech clean.
- Which build was scored: `nano-8bit` with version 0.3 in lanes (one chunk at a time gives
  1,786 and the same rates but for 0.06 points on AMI); `nano-fp16`, `2b-8bit` and
  `2b-8bit-ne` with version 0.2; the `-fp32` variants and `2b-fp16` with version 0.1, since
  when `2b-fp16` has been rebuilt and passed the 57-case check only.
- Conditions: verbatim mode, language given, each variant's recommended compute units,
  scored as the Open ASR Leaderboard scores (its normalizers and alignment), on an M5 Pro
  Mac in December 2026.
- The subsets are small: 100 to 250 utterances per English set, two Earnings-22 sessions,
  50 utterances per FLEURS language. They show that the conversions match the original, and
  their intervals are wide (Nano on LibriSpeech clean: 0.74 to 1.52). Cohere's published
  figures for the full sets lie inside those intervals wherever both exist.

Intervals, tables per set and per language, and the method:
[docs/evaluation.md](docs/evaluation.md).

## Use

Requirements: macOS 15 or later on Apple silicon, Swift 6. iOS 18 is a build target of the
package. On an iPhone use `nano-8bit`: on the Neural Engine of an iPhone 16 Pro Max it runs
at 69 times real time, against 41 for `nano-fp16`, in less memory and at half the download.
For the 2B model on an iPhone with 8 GB of memory use `2b-8bit-ne`. See Limits for what was
found on a device.

1. Add the package. In Xcode: File, Add Package Dependencies, and paste
   `https://github.com/zlichtman/TranscribeKit`; the app's deployment target must be
   iOS 18, macOS 15 or later. In a `Package.swift`:

   ```swift
   platforms: [.macOS(.v15), .iOS(.v18)],   // or later; the build fails without this line
   dependencies: [
       .package(url: "https://github.com/zlichtman/TranscribeKit", from: "0.4.0"),
   ],
   targets: [
       .target(name: "YourApp", dependencies: [
           .product(name: "TranscribeKit", package: "TranscribeKit"),
       ]),
   ]
   ```

   SwiftPM also fetches swift-argument-parser. Only the package's command-line tools use it;
   it is neither built nor linked for an app that uses only the library.

2. Transcribe. The model is downloaded from Hugging Face the first time it is needed and
   kept on disk:

   ```swift
   import TranscribeKit

   let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml")

   // Load once and reuse. Loading takes a second or more; transcribing is fast.
   let transcriber = try await Transcriber(model: "nano-8bit", store: store)
   let result = try await transcriber.transcribe(
       contentsOf: URL(filePath: "speech.wav"),
       options: TranscriptionOptions(language: .english, mode: .clean))
   print(result.text)

   // Or one call.
   let text = try await transcribe(URL(filePath: "speech.wav"), model: "nano-8bit", store: store)
   ```

   `language: nil` (the default) lets the model detect the language; giving it is more
   accurate. `mode` is `.verbatim` (the default) or `.clean`.

From the command line:

```sh
swift run -c release transcribekit-cli speech.wav --model nano-8bit --repo Pentode/cohere-transcribe-2.0-coreml --language en
```

Add `--mode clean --polish` for cleaned-up dictation, or clean up text you already have with
`transcribekit-cli polish "So, um, we ship on on Friday, no, sorry, on Monday."`.

### Downloading models

- The first use of a variant downloads it (0.5 GB for `nano-8bit`). Every file is checked
  against the size and SHA-256 in the variant's manifest, and an interrupted download resumes
  where it stopped. Later launches use the copy in `Application Support/TranscribeKit/Models`
  and make no network request.
- To show progress, pass a `progress` closure to `Transcriber(model:store:progress:)`, or
  download ahead of time with `try await store.directory(for: "nano-8bit") { progress in ... }`.
- For an app you ship, pin the files you tested: pass a full commit hash as `revision`.
  The store then gives exactly that commit's files and needs no network once they are on
  disk. A branch such as `"main"`, or a tag, keeps the version it resolved to at first use
  until the app calls `store.update(_:)`, which downloads only the files that changed.
- Each downloaded version is a folder of its own whose files never change, so a model being
  loaded is never modified underneath. A version that only a branch used is deleted after
  the branch has moved on, once no running program uses it. A version a pinned app was
  given stays until the app calls `store.removeOtherVersions(of:)`; do that after a
  successful load, to reclaim what earlier releases of the app pinned.
- `store.downloadedModels()` lists what is on disk, `store.remove(_:)` deletes a variant,
  and `store.removeUnusedFiles()` reclaims what interrupted downloads left.
- The files are as trustworthy as the repository and the TLS connection to it. To fix the
  exact files at build time, also pin each variant's manifest SHA-256
  (`manifestSHA256: ["nano-8bit": "..."]`).
- Failures throw `ModelDownloadError` (no network, model not found, not enough space, and
  so on), each with a message that says what to do.
- You can also fetch a variant folder yourself and load it from there:

  ```sh
  hf download Pentode/cohere-transcribe-2.0-coreml --include "nano-8bit/*" --local-dir ./models
  ```

  ```swift
  let transcriber = try await Transcriber(modelDirectory: URL(filePath: "models/nano-8bit"))
  ```

The design, what is verified and what is not: [docs/model-download.md](docs/model-download.md).

### What else the library does

- **Audio.** Any format AVFoundation reads, of any length. It is resampled to 16 kHz mono
  and cut into windows of at most 35 s, as the original model's processor does.
- **Live dictation.** `LiveTranscription` takes audio as it arrives and returns the text so
  far, with the part that will no longer change marked as confirmed. Its final text equals
  transcribing the whole recording.
- **Several files at once.** `transcriber.transcribe(contentsOf: [url1, url2, ...])` returns
  one result per file and is faster than a call per file: while one file is decoded, the
  next is read and run through the audio encoder on another thread. A file that fails (a
  missing file, unreadable audio) does not stop the others. From version 0.3 such a batch,
  and one recording longer than 35 s, is decoded in lanes: one decoder call advances up to
  16 chunks at once, in two to three times the time of a call for one chunk (over all test
  sets, 555 against 142 times real time for `nano-8bit`; 3 of 1,817 texts differ). The lane functions load in
  the background after everything else; `Configuration.decodesInLanes = false` turns them off.
- **Ready at once.** A model is usable as soon as the part of it that runs any audio is
  loaded; the parts that make short audio faster are loaded in the background and used as
  they arrive. `await transcriber.waitUntilFullyLoaded()` waits for them, and
  `Transcriber.Configuration(loading: .complete)` makes `init` wait, for measurements and
  for tests that compare outputs.
- **Compute units and memory.** Each variant's `config.json` names where each of its models
  runs best (GPU, Neural Engine or CPU), and the library follows it. Pass a
  `Transcriber.Configuration` to choose yourself. `Transcriber.Configuration.lowMemory`
  runs everything on the Neural Engine, which keeps the app's memory lowest: for an app
  that sits in the menu bar and hears short dictation, that costs no speed.
- **Guards.** Three protections against known failures of the model are on by default and
  can each be switched off in `TranscriptionOptions`: audio under 1 s is padded (the model
  invents sentences on very short audio), a repetition loop is stopped, and the number of
  tokens is limited by the length of the audio. They change none of the 57 test cases.
- **Names and terms** (from version 0.4). `TranscriptionOptions(vocabulary: ["Faifman", "EBITDA"])`
  listens for words the model may not know, in live dictation too. On six English test sets
  (1,017 recordings, the lists made from their own names plus 200 others each), 87% of the
  names and terms came out right with `nano-8bit` instead of 79%, and 89% instead of 83%
  with `2b-8bit-ne`; the word error rate went from 3.24 to 3.07% and from 2.62 to 2.52%. It
  also helps in the other languages tried (Arabic and Chinese were not). A listed word is now
  and then written where another was said (15 and 9 times in two and a half hours), so list
  the words you use, not everyday ones, and the forms you use: "Warszawa" does not cover
  "Warszawie". Files are then transcribed one chunk at a time, `nano-8bit` at about 50 times
  real time and `2b-8bit-ne` at about 28 on the M5 Pro. The part of the model that uses the
  list is loaded last: `await transcriber.waitUntilFullyLoaded()` before the first audio that
  needs it. Without a list nothing changes. Not measured on an iPhone.
- **Clean-up of dictation.** `TranscriptPolisher` takes out what dictation leaves in:
  filler words, repeated words, false starts, and what the speaker took back ("on Monday,
  no, sorry, Tuesday" becomes "on Tuesday"). It uses the language model that ships with the
  system (Apple Intelligence, iOS 26 and macOS 26 or later), so nothing leaves the device.

  ```swift
  let options = TranscriptionOptions(mode: .clean, postProcessor: TranscriptPolisher())
  let result = try await transcriber.transcribe(contentsOf: url, options: options)
  result.text             // polished
  result.unprocessedText  // as the speech model wrote it
  ```

  A language model can change more than it should, so every rewrite is checked and used
  only if it adds no word and leaves out only fillers, repeats and taken-back words.
  Otherwise the text stays as dictated. On 47 test texts with the model of macOS 27.2, 39
  came out as they should, none lost or changed anything the speaker said, and the rest
  stayed as dictated in whole or in part; one or two sentences take 0.2 to 0.6 s. Where the
  system has no language model, the pass changes nothing (`TranscriptPolisher.availability`
  says why). The method and its limits: [docs/polish.md](docs/polish.md).
- **Your own pass.** `TranscriptionOptions.postProcessor` takes any
  `TranscriptPostProcessor`, a pass over the finished text.

## How the port is checked

The PyTorch model in `transformers` is the reference. `ctk-parity check` compares four
stages with dumps from it, each stage fed the reference's own input so that an error cannot
hide behind an earlier one: the audio features, the encoder output, the decoder's logits,
and the final tokens and text. A float32 build must match within tight tolerances and
produce identical tokens in every case. A float16 build is judged on tokens: a difference
is accepted only where the reference itself is at a near-tie, by a rule that compares the
reference's margin with the logit error measured in the same run.

The interface between the conversion and the runtime, and the tolerances, are fixed in
[docs/model-contract.md](docs/model-contract.md).

## Converting the models yourself

```sh
conversion/build_all.sh      # all four variants, each followed by the parity check
```

Setup, the reference runner, the parity dumps and the release packaging are described in
[conversion/README.md](conversion/README.md). The reasons behind the float16 export
settings are in [docs/encoder-export.md](docs/encoder-export.md).

## Layout

- [`Examples/TranscribeDemo`](Examples/TranscribeDemo/): the SwiftUI app for iPhone, iPad and Mac.
- `Sources/TranscribeKit`: the library.
- `Sources/transcribekit-cli`: the command-line tool.
- `Sources/ParityKit`, `Sources/ctk-parity`: the parity harness and benchmark tool.
- `conversion/`: Python (`ctk`, the conversion toolkit): reference runner, Core ML export,
  parity dumps, release packaging.
- `docs/`: the model contract, the benchmarks, and the reports behind them.

## Limits

- **Transcription only.** The original models can also give word-level timestamps; that is
  not converted yet. The detected language is not returned.
- **The clean-up pass is new and conservative.** It needs Apple Intelligence, was measured
  on a small test set written for it and on one Mac, and has not been tried on an iPhone.
  What the system's model writes can change with system updates; the check on it does not.
- **Downloads run only while the app is in the foreground.** There are no background
  downloads and no option to avoid cellular data yet. Downloading from the published
  repository has been tried on a Mac only (all four variants, an interrupted download, a
  pinned commit), and not with a private repository and a token.
- **On an iPhone the newer versions add little speed yet.** Version 0.2.0 ran `nano-8bit` at 70 times real
  time on an iPhone 16 Pro Max (0.1.0: 69), with the original's tokens in 56 of 57 cases and 0.9 GB of app
  memory: a phone loads only the full-length encoder window and the largest decoder size. Loading the shorter
  windows too gave 82 times real time but 1.6 to 2.3 GB of memory, so it is not the default. Lanes (0.3) have not
  been measured on a phone. The figures below are from 0.1.0. The package's test suite does not
  build for iOS (some download tests start other programs).
- **On an iPhone, only the Neural Engine is usable.**
  Measured with 0.1.0 on one device, an iPhone 16 Pro Max with iOS 27.3:
  - `nano-8bit` runs at 69 times real time in 0.8 GB of app memory and `nano-fp16` at 41 in
    1.2 GB, each with the original's tokens in 56 of the 57 test cases. The first load of a
    variant takes about 25 s on the phone.
  - 2B: the 3.7 GB encoder of `2b-fp16` does not run on the Neural Engine. The 2.0 GB encoder
    of `2b-8bit` loads there, but the Neural Engine computes it wrongly (the original's tokens
    in 33 of 57 cases, on the phone as on a Mac), so that variant names the CPU for its
    encoder on iOS, and that runs at 1.6 times real time. `2b-8bit-ne` is the variant for 2B
    on a phone: its encoder is right on the Neural Engine, and on this phone it gave the
    original's tokens in 54 of 57 cases at 27 times real time. It takes 2.6 GB of the about
    3.5 GB of app memory this 8 GB phone allows; a phone with less memory was not tried
    ([docs/compression.md](docs/compression.md), "2B on the Neural Engine").
  - Core ML's GPU path maps scratch files into the app, several times the size of the
    model (8.6 GB for `nano-fp16` with all three models on the GPU, measured on a Mac; 0.25 GB
    on the Neural Engine). An iPhone app has about 10 GB of address space. When it runs
    out, Core ML stops the app; no error reaches the library. `nano-fp32` with its encoder
    on the GPU stopped the app while loading, and `nano-fp16` on the GPU transcribed 28 of
    28 test clips correctly and then stopped the app.
  - So on iOS the library never chooses the GPU by itself, also not when a variant's
    `config.json` recommends it (the published `nano-fp32`, `2b-fp16` and `2b-fp32` do):
    float16 variants run on the Neural Engine and float32 variants on the CPU. A GPU load
    that is asked for and has no room is refused with an error before Core ML is called.
    The float32 variants are meant for Macs.
  Details: [docs/benchmarks.md](docs/benchmarks.md), "On an iPhone".
- **`-fp16` and `-8bit` variants are not always token-identical** to the original. Use an
  `-fp32` variant when exact agreement matters.
- **The accuracy test uses subsets** of the public test sets (1,817 utterances). It shows
  that the conversions match the original; for accuracy on the full sets, see the figures
  Cohere publishes on the original models' cards.
- On an iPhone, and with the `-fp32` variants, every chunk is encoded in a full 35 s window,
  so the encoder takes as long for a short clip as for a long one.

## License

The code is under the MIT + NO CLAUDE License (MITNC-1.0, see `LICENSE`). The converted models are under the
Apache License 2.0, as are Cohere's originals, and are distributed separately with their
own `LICENSE` and `NOTICE`. Some test fixtures contain transcripts of FLEURS clips under
CC BY-SA 4.0: see `NOTICE`.
