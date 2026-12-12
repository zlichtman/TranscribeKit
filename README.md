# TranscribeKit

On-device speech-to-text for Apple platforms. TranscribeKit is a Swift package that runs
Core ML conversions of **Cohere Transcribe 2** (2B parameters) and **Cohere Transcribe 2
Nano** (456M parameters), together with the Python scripts that convert the original models
and check every stage of the port against them.

> **Unofficial.** This project is not made, endorsed, reviewed or supported by Cohere or
> Cohere Labs. "Cohere" is a trademark of Cohere Inc. and is used here only to identify the
> models this software runs.

- 14 languages: Arabic, Chinese, Dutch, English, French, German, Greek, Italian, Japanese,
  Korean, Polish, Portuguese, Spanish, Vietnamese. The language can be given or detected.
- Verbatim or clean transcripts, with punctuation and capitalization.
- Audio of any length and any format AVFoundation reads. It is resampled to 16 kHz mono and
  cut into windows of at most 35 s, as the original model's processor does.
- Live dictation: text that updates while audio is still arriving.
- Optional clean-up of dictation with the system's on-device language model (Apple
  Intelligence): fillers, repeats and taken-back words go, and a check makes sure nothing
  else does.
- The library has no third-party dependencies. (The package's command-line tools use
  swift-argument-parser. SwiftPM fetches it, but it is neither built nor linked for an app
  that uses only the library.)

Original models:
[CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
[CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano),
both Apache 2.0.

## Models

Each variant is one model at one precision; an `-8bit` variant is the float16 model with its
weights stored in 8 bits, at half the size. The converted models are on Hugging Face, at
[Pentode/cohere-transcribe-2.0-coreml](https://huggingface.co/Pentode/cohere-transcribe-2.0-coreml),
and the library downloads the variant you name from there the first time it is needed.

| Variant | Size | Same tokens as the PyTorch original | Speed | App memory |
| --- | --- | --- | --- | --- |
| `nano-fp16` | 0.9 GB | 56 of 57 test cases | 84 times real time | 0.3 GB |
| `nano-8bit` | 0.5 GB | 55 of 57 | 112 to 146 times real time | 0.3 GB |
| `nano-fp32` | 1.8 GB | 57 of 57 | 54 times real time | 0.5 to 0.6 GB |
| `2b-fp16` | 4.3 GB | 57 of 57 | 42 to 44 times real time | 2.2 GB |
| `2b-8bit` | 2.2 GB | 54 of 57 | 64 to 66 times real time | 2.2 GB |
| `2b-fp32` | 8.5 GB | 57 of 57 | 23 times real time | 0.6 to 0.7 GB |

- The 57 test cases are the 28 clips that ship with the original models, in verbatim and
  clean mode, and one 84 s recording. "Same tokens" means the decoded token sequence is
  identical to the original's, not merely a similar text.
- The one difference of `nano-fp16` is at a step where the original's two most likely
  tokens are almost equally likely (a full stop against a comma), so float16 rounding picks
  the other one. The differences of the `-8bit` variants are at near-ties as well (the
  original's two best tokens within 0.06 logits).
- The `-8bit` rows were measured a day later, when the same Mac gave 108 to 110 times real
  time for `nano-fp16` and 56 to 57 for `2b-fp16`. So the 8-bit variants are about 25%
  (Nano) and 15% (2B) faster than the float16 variants they are made from, and the float16
  rows of this table are due to be measured again
  ([docs/compression.md](docs/compression.md)).
- Speed and memory were measured on one Mac (Apple M5 Pro, macOS 27.2) on 28 clips, 488 s
  of audio. Start with `nano-fp16`, or with `nano-8bit` where the size of the download
  matters.
- App memory is the peak of what the system charges to the process (its physical
  footprint). It is not the RAM a variant needs: it leaves out the model's weights, which
  the GPU reads from memory-mapped files that the system keeps in memory while they are in
  use, so plan for about the variant's size on top. `2b-fp16` and `2b-8bit` stand out
  because Core ML also holds 1.9 GB of GPU memory of its own for the 2B encoder computed in
  float16, against 0.1 to 0.2 GB for the others. The figure is steady and repeatable, and
  it does not come from this project's conversion settings: a plain float16 conversion of
  the 2B encoder shows the same ([docs/benchmarks.md](docs/benchmarks.md)).
- Not measured yet: other Macs, and speed on an iPhone or iPad (what is known about
  iPhones is under Limits).

Every number, with the method and the faster settings that trade a little exactness for
speed, is in [docs/benchmarks.md](docs/benchmarks.md).

## Accuracy

Word error rate in percent (character error rate for Chinese, Japanese and Korean) on fixed
subsets of public test sets: 1,817 utterances, 5.3 hours of audio.

| Variant | LibriSpeech clean | LibriSpeech other | AMI, Earnings-22, Monsoon, VoxPopuli (mean) | FLEURS, 14 languages | No-voice clips with words (HushBench) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nano-fp32` | 1.09 | 2.55 | 4.62 | 4.25 | 1 of 100 |
| `nano-fp16` | 1.09 | 2.55 | 4.61 | 4.26 | 1 of 100 |
| `nano-8bit` | 1.09 | 2.55 | 4.60 | 4.23 | 1 of 100 |
| `2b-fp32` | 0.99 | 2.13 | 3.63 | 2.96 | 0 of 100 |
| `2b-fp16` | 0.99 | 2.13 | 3.62 | 2.96 | 0 of 100 |
| `2b-8bit` | 1.03 | 2.13 | 3.62 | 2.96 | 0 of 100 |

- Every variant is within 0.05 points of the original PyTorch model on the same audio. The
  one exception is in the port's favour: the original Nano model falls into a repetition
  loop on one AMI utterance (16.87% on that set), and the runtime's repetition guard stops
  it (8.34%). With the guard off, the port reproduces the loop.
- Same tokens as the original, utterance by utterance: `2b-fp32` 1,817 of 1,817,
  `nano-fp32` 1,815 (the other two are where a guard acts), `2b-fp16` 1,813, `nano-fp16`
  1,806. Every float16 difference is at a step where the original's two best tokens are
  nearly tied, and the port then writes the original's second choice. The 8-bit variants
  change more near-ties (`2b-8bit` 1,799, `nano-8bit` 1,789), and no test set comes out worse
  than with the float16 variant they are made from.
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
package. On an iPhone use `nano-fp16`, which runs on the Neural Engine there (`nano-8bit` is
made for the same setting at half the download, and is not measured on a phone yet); see
Limits for what was found on a device.

1. Add the package. In Xcode: File, Add Package Dependencies, and paste
   `https://github.com/zlichtman/TranscribeKit`; the app's deployment target must be
   iOS 18, macOS 15 or later. In a `Package.swift`:

   ```swift
   platforms: [.macOS(.v15), .iOS(.v18)],   // or later; the build fails without this line
   dependencies: [
       .package(url: "https://github.com/zlichtman/TranscribeKit", branch: "main"),
   ],
   targets: [
       .target(name: "YourApp", dependencies: [
           .product(name: "TranscribeKit", package: "TranscribeKit"),
       ]),
   ]
   ```

2. Transcribe. The model is downloaded from Hugging Face the first time it is needed and
   kept on disk:

   ```swift
   import TranscribeKit

   let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml")

   // Load once and reuse. Loading takes a second or more; transcribing is fast.
   let transcriber = try await Transcriber(model: "nano-fp16", store: store)
   let result = try await transcriber.transcribe(
       contentsOf: URL(filePath: "speech.wav"),
       options: TranscriptionOptions(language: .english, mode: .clean))
   print(result.text)

   // Or one call.
   let text = try await transcribe(URL(filePath: "speech.wav"), model: "nano-fp16", store: store)
   ```

   `language: nil` (the default) lets the model detect the language; giving it is more
   accurate. `mode` is `.verbatim` (the default) or `.clean`.

From the command line:

```sh
swift run -c release transcribekit-cli speech.wav --model nano-fp16 --repo Pentode/cohere-transcribe-2.0-coreml --language en
```

Add `--mode clean --polish` for cleaned-up dictation, or clean up text you already have with
`transcribekit-cli polish "So, um, we ship on on Friday, no, sorry, on Monday."`.

### Downloading models

- The first use of a variant downloads it (0.9 GB for `nano-fp16`). Every file is checked
  against the size and SHA-256 in the variant's manifest, and an interrupted download resumes
  where it stopped. Later launches use the copy in `Application Support/TranscribeKit/Models`
  and make no network request.
- To show progress, pass a `progress` closure to `Transcriber(model:store:progress:)`, or
  download ahead of time with `try await store.directory(for: "nano-fp16") { progress in ... }`.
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
  (`manifestSHA256: ["nano-fp16": "..."]`).
- Failures throw `ModelDownloadError` (no network, model not found, not enough space, and
  so on), each with a message that says what to do.
- You can also fetch a variant folder yourself and load it from there:

  ```sh
  hf download Pentode/cohere-transcribe-2.0-coreml --include "nano-fp16/*" --local-dir ./models
  ```

  ```swift
  let transcriber = try await Transcriber(modelDirectory: URL(filePath: "models/nano-fp16"))
  ```

The design, what is verified and what is not: [docs/model-download.md](docs/model-download.md).

### What else the library does

- **Live dictation.** `LiveTranscription` takes audio as it arrives and returns the text so
  far, with the part that will no longer change marked as confirmed. Its final text equals
  transcribing the whole recording.
- **Compute units.** Each variant's `config.json` names where each of its three models runs
  best (GPU, Neural Engine or CPU), and the library follows it. Pass a
  `Transcriber.Configuration` to choose yourself.
- **Guards.** Three protections against known failures of the model are on by default and
  can each be switched off in `TranscriptionOptions`: audio under 1 s is padded (the model
  invents sentences on very short audio), a repetition loop is stopped, and the number of
  tokens is limited by the length of the audio. They change none of the 57 test cases.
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
settings are in [docs/research/11-precision-float16-ane.md](docs/research/11-precision-float16-ane.md).

## Layout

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
- **On an iPhone, only the Neural Engine is usable, and its speed is not measured yet.**
  Tried on one device, an iPhone 16 Pro Max with iOS 27.3:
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
  - `nano-fp16` on the Neural Engine loaded and transcribed on the phone, but its speed and
    memory there have not been measured. The float32 variants are meant for Macs.
    `2b-fp16` is not suited to phones: its 3.7 GB encoder does not run on the Neural Engine.
    The 2.0 GB encoder of `2b-8bit` does load there, but the Neural Engine computes it
    wrongly, so that variant names the CPU for its encoder on iOS; this was not tried on a
    phone. `nano-8bit` has not been measured on a phone either.
  Details: [docs/benchmarks.md](docs/benchmarks.md), "On an iPhone".
- **`-fp16` and `-8bit` variants are not always token-identical** to the original. Use an
  `-fp32` variant when exact agreement matters.
- **The accuracy test uses subsets** of the public test sets (1,817 utterances). It shows
  that the conversions match the original; for accuracy on the full sets, see the figures
  Cohere publishes on the original models' cards.
- Each 35 s window is processed as a whole, so the time for a short clip is the time for a
  full window.

## License

The code is under the MIT License (see `LICENSE`). The converted models are under the
Apache License 2.0, as are Cohere's originals, and are distributed separately with their
own `LICENSE` and `NOTICE`. Some test fixtures contain transcripts of FLEURS clips under
CC BY-SA 4.0: see `NOTICE`.
