# {{TITLE}}

<!-- The figures on this first screen are fixed text. Update them from release/variants.json and
     docs/windows.md when a variant is measured again or added. -->

**Cohere's Transcribe 2 speech-to-text models, running entirely on an iPhone or a Mac.**
Seven Core ML builds of the 2B model and of the 456M Nano model, for 14 languages, used through
the Swift package [TranscribeKit]({{PACKAGE_URL}}).

| | |
| --- | --- |
| **200 times real time** on a Mac (M5 Pro) | `nano-8bit`, a call per file; about 470 in one batch call, which decodes up to 16 chunks at once |
| **70 times real time** on an iPhone 16 Pro Max | `nano-8bit`, all on the Neural Engine (measured with 0.2.0) |
| **0.5 GB to 8.5 GB** | from 8-bit weights to full float32 |
| **Checked against the original** at every stage | within 0.05 points of its word error rate on 1,817 utterances (see Accuracy) |

## Which folder to take

| You are building for | Folder | Size | Speed |
| --- | --- | --- | --- |
| iPhone | `nano-8bit` | 473 MB | 70 times real time (iPhone 16 Pro Max, 0.2.0) |
| iPhone, best accuracy (phones with 8 GB of memory) | `2b-8bit-ne` | 2.20 GB | 27 times real time (0.1.0) |
| Mac | `nano-8bit` | 473 MB | 200 times real time, about 470 in a batch (M5 Pro) |
| Mac, best accuracy | `2b-8bit-ne` | 2.20 GB | 91 to 95 times real time, about 120 in a batch |
| Output identical to the original model | `nano-fp32` or `2b-fp32` | 1.77 or 8.51 GB | 44 to 54, or 22 to 23 times real time |

## Try it

```swift
import TranscribeKit   // {{PACKAGE_URL}}

let store = HuggingFaceModelStore(repository: "{{REPO_ID}}")
let transcriber = try await Transcriber(model: "{{FIRST_VARIANT}}", store: store)  // downloaded on first use
let result = try await transcriber.transcribe(contentsOf: audioURL)
print(result.text)
```

The library downloads the folder you name, checks every file against its SHA-256, and keeps it on
disk. iOS 18 or later, macOS 15 or later on Apple silicon. Every step is under Usage, below.

> **Unofficial.** This is a community conversion of Cohere's speech recognition models for
> Apple's Core ML. It is not made, endorsed, reviewed or supported by Cohere or Cohere Labs.
> "Cohere" is a trademark of Cohere Inc. and is used here only to identify the original
> models. For the original models, see
> [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
> [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

**Cohere Transcribe 2** (2B parameters) and **Cohere Transcribe 2 Nano** (456M parameters) are
speech-to-text models by Cohere and Cohere Labs for 14 languages (Arabic, Chinese, Dutch,
English, French, German, Greek, Italian, Japanese, Korean, Polish, Portuguese, Spanish,
Vietnamese), with verbatim or clean transcripts and optional language detection. The Swift
package reproduces the original audio front end, prompt and greedy decoding.

The weights are Cohere's, converted without retraining. Each folder is one **variant**: one
source model at one precision (`-fp32`, `-fp16`), or the float16 build with its weights
stored in 8 bits (`-8bit`, half the size; `2b-8bit-ne` is the 8-bit build of the 2B model made
for the Neural Engine), as compiled Core ML models (`.mlmodelc`) with the tokenizer and a
configuration file.

## Variants

{{VARIANT_TABLE}}

What the columns mean:

- **Size**: the variant folder on disk, as uploaded. All variants together: {{TOTAL_SIZE}}.
- **Agreement with the reference**: the Swift package's parity harness compares every
  stage with the original PyTorch model (`transformers` 5.27.0, float32, CPU, greedy
  decoding) on 57 cases: the 28 FLEURS test clips that Cohere ships with the models (two per
  language, 10 to 26 s) in verbatim and clean mode, and one 84 s English recording made from
  two of them, which exercises long-audio chunking. "Same tokens" means the decoded token
  sequence is identical, not merely a similar text. A "near-tie" is a step where the
  reference's two most likely tokens are almost equally likely, so that float16 rounding can
  pick the other one.
- **Speed**: transcription through the public API, measured on {{MEASURED_ON}}. "Times real
  time" is audio duration divided by processing time. Loading is not included.
- **Peak memory**: the process's peak physical footprint while transcribing. It is not the
  RAM a variant needs: the weights are memory-mapped files, which the footprint does not
  count, so plan for about the variant's size on top. `2b-fp16`, `2b-8bit` and `2b-8bit-ne`
  show more than the others because Core ML holds 1.9 GB of GPU memory of its own for the 2B
  encoder computed in float16 on the GPU.

Not measured yet: Macs other than the one above, iPhones other than the one under
Limitations, any iPad, lanes on an iPhone, and single recordings longer than about 5 minutes.

## Accuracy against the original models

| | Nano, original (PyTorch) | `nano-fp32` | `nano-fp16` | `nano-8bit` | 2B, original (PyTorch) | `2b-fp32` | `2b-fp16` | `2b-8bit` | `2b-8bit-ne` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean (250) | 1.09 | 1.09 | 1.09 | 1.09 | 0.99 | 0.99 | 0.99 | 1.03 | 1.03 |
| LibriSpeech test-other (250) | 2.55 | 2.55 | 2.55 | 2.55 | 2.13 | 2.13 | 2.13 | 2.13 | 2.13 |
| AMI, Earnings-22, Monsoon, VoxPopuli (mean) | 6.75* | 4.62 | 4.61 | 4.60 | 3.63 | 3.63 | 3.62 | 3.62 | 3.62 |
| FLEURS, 14 languages (50 each) | 4.25 | 4.25 | 4.23 | 4.23 | 2.96 | 2.96 | 2.96 | 2.95 | 2.95 |
| Same tokens as the original | | 1,815 of 1,817 | 1,800 of 1,817 | 1,785 of 1,817 | | 1,817 of 1,817 | 1,813 of 1,817 | 1,801 of 1,817 | 1,798 of 1,817 |

Word error rate in percent (character error rate for Chinese, Japanese and Korean) on fixed
subsets of public test sets, 1,817 utterances and 5.3 hours in all; verbatim mode, language
given, recommended compute units; scored as the Open ASR Leaderboard scores (its normalizers
and alignment). The subsets are small, so the intervals are wide; for accuracy on the full
sets, see the original models' cards.

Apart from the guard named below, every token difference is at a step where the original
model's two best tokens are nearly tied: within 0.14 logits for `nano-8bit` and 0.1 for the
others. The largest rise in error rate over the original is 0.04 points, for the 8-bit 2B
variants on LibriSpeech test-clean. `2b-8bit-ne` has the same error rates with everything on
the Neural Engine (1,797 of 1,817 utterances with the original's tokens). Scored with version
0.3 in lanes: `nano-8bit`; with version 0.2: `nano-fp16`, `2b-8bit`, `2b-8bit-ne`; with version
0.1: the `-fp32` variants and `2b-fp16`, which has since been rebuilt and passed the 57-case
check only.
\*The original Nano model falls into a repetition loop on one AMI utterance.
The Core ML variants stop it with the runtime's repetition guard, which is the two
differences of `nano-fp32`; with the guard off they reproduce the original exactly.
Intervals, per-set tables and the method are in the Swift package's `docs/evaluation.md`; the
8-bit variants, with what was tried and not kept, are in its `docs/compression.md`.

Files per variant:

{{FILE_TABLE}}

## Usage

Requirements: macOS 15 or later on Apple silicon, or iOS 18 or later (measured on one
iPhone, see Limitations).

1. Add the Swift package to your project. In Xcode: File, Add Package Dependencies, and
   paste `{{PACKAGE_URL}}`. In a `Package.swift`:

   ```swift
   platforms: [.macOS(.v15), .iOS(.v18)],   // or later; the build fails without this line
   dependencies: [
       .package(url: "{{PACKAGE_URL}}", from: "0.6.0"),
   ],
   targets: [
       .target(name: "YourApp", dependencies: [
           .product(name: "TranscribeKit", package: "TranscribeKit"),
       ]),
   ]
   ```

2. Transcribe. The library downloads the variant from this repository the first time it is
   needed, checks every file against the size and SHA-256 in the variant's `manifest.json`,
   and uses the copy on disk from then on:

   ```swift
   import TranscribeKit

   let store = HuggingFaceModelStore(repository: "{{REPO_ID}}")
   let transcriber = try await Transcriber(model: "{{FIRST_VARIANT}}", store: store)
   let result = try await transcriber.transcribe(
       contentsOf: URL(filePath: "speech.wav"),
       options: TranscriptionOptions(language: .english, mode: .verbatim))  // language: nil detects it
   print(result.text)
   ```

   Create one `Transcriber` and reuse it: loading warms the models up. For an app you ship,
   pin the files you tested by passing a commit of this repository as `revision:`. Audio of
   any length and any format AVFoundation reads is accepted; it is resampled to 16 kHz mono
   and cut into windows of at most 35 s as the original model's processor does.

3. Or download a variant yourself (the
   [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli)) and load the
   folder. Nothing is compiled on the device: the models are already compiled.

   ```sh
   hf download {{REPO_ID}} --include "{{FIRST_VARIANT}}/*" --local-dir ./models
   ```

   ```swift
   let transcriber = try await Transcriber(modelDirectory: URL(filePath: "models/{{FIRST_VARIANT}}"))
   ```

4. Compute units. By default each model runs where the variant's `config.json` recommends,
   which is the setting that agreed best with the reference. `nano-fp16` is about 20%
   faster with the decoder on the CPU, at the price of one or two more near-ties coming out
   differently (see the table); the 8-bit variants are fastest as they are. To put the
   decoder on the CPU:

   ```swift
   let configuration = Transcriber.Configuration(
       encoderComputeUnits: .cpuAndGPU,
       crossKVComputeUnits: .cpuAndGPU,
       decoderComputeUnits: .cpuOnly)
   let transcriber = try await Transcriber(modelDirectory: url, configuration: configuration)
   ```

5. Names and terms (version 0.4 of the package, with the `-fp16` and `-8bit` folders).
   `TranscriptionOptions(vocabulary: ["Faifman", "EBITDA"])` listens for words the model may not
   know. On six English test sets (1,017 recordings, the lists made from their own names plus 200
   others each), 87% of the names and terms came out right with `nano-8bit` instead of 79%, and
   89% instead of 83% with `2b-8bit-ne`; the word error rate went from 3.24 to 3.07% and from
   2.62 to 2.52%. A listed word is now and then written where another was said, and decoding takes
   3 to 4 times as long. The model files are the same; without a list nothing changes.

Each variant folder has a `manifest.json` that lists every file with its size and SHA-256,
the source model and revision, and the export options recorded in each model.

## Limitations

- **Word timestamps need a second download.** The folder `word-aligner` (606 MB) holds the original Nano model's
  two word-timing heads as one Core ML model, used as `WordAligner(store: store)` (TranscribeKit 0.6 or later) with any
  variant. On 28 clips in 14 languages, 3,808 of 3,812 word starts and ends equal the original's; the others are 10 ms
  off. Not measured on an iPhone. The models do not return the detected language.
- **`-fp16` and `-8bit` variants are not always token-identical** to the original: at
  near-ties (see above) rounding can choose the other of two almost equally likely tokens,
  and 8-bit weights do so more often. Use an `-fp32` variant when exact agreement matters.
- **Measured on one Mac only** (see Variants). No other Mac has been measured.
- **On an iPhone, use `nano-8bit` on the Neural Engine.** Measured on one device, an
  iPhone 16 Pro Max: `nano-8bit` runs at 70 times real time in 0.9 GB of app memory (version
  0.2) and `nano-fp16` at 41 in 1.2 GB (version 0.1), each with the reference's tokens in 56 of the 57
  cases. Core ML's GPU path needs more address space than an iPhone app has and stops the
  app when it runs out. The `runtime.ios` entries of `nano-fp32`, `2b-fp16` and `2b-fp32` in
  this repository still name the GPU; TranscribeKit does not follow them on iOS.
- **For the 2B model on an iPhone, use `2b-8bit-ne`.** On the same phone it runs at 27 times
  real time with all three models on the Neural Engine, with the reference's tokens in 54 of
  the 57 cases, in 2.6 GB of app memory, so it is for phones with 8 GB of memory; one with
  less was not tried. `2b-8bit` is not for phones: the Neural Engine takes its encoder but
  computes it wrongly (33 of 57), so its `runtime.ios` names the CPU for the encoder, and
  that runs at 1.6 times real time. `2b-fp16` has a 3.7 GB encoder that does not run on the
  Neural Engine.
- **The accuracy test uses subsets** of the public test sets (1,817 utterances, see above).
  It shows that the conversions match the original; for accuracy on the full sets, see the
  figures Cohere publishes on the original models' cards.
- The limitations of the original models apply: see Cohere's model cards (short clips with
  language detection, code-switching on Nano, no diarization, no streaming).
- Windows: audio is processed in windows of at most 35 s, each as a whole. On a Mac the
  `-fp16` and `-8bit` variants run a shorter recording in a window of about its own length
  (from 5 s up). In the `-fp32` variants, and on an iPhone for now, every window is the 35 s
  one, so latency there does not shrink with the speech.
- **Lanes (version 0.3 of the Swift package):** the `-fp16` and `-8bit` folders also hold `lanes16_<S>`, which
  decode up to 16 chunks in one call for batches and long audio. Version 0.2 of the package ignores them.
- **The `-fp16` and `-8bit` folders need version 0.2 or later of the Swift package.** They
  are in a layout that version 0.1 does not read (it says so when it loads one).

## Changes from the original

- Converted from PyTorch (`safetensors`, bfloat16) to Core ML with coremltools 9.0 and
  compiled with Apple's Core ML compiler.
- Split into models. The `-fp32` variants hold three: `AudioEncoder`, `CrossKV` (the decoder's
  cross-attention keys and values, once per window) and `TextDecoder` (one token per call).
  The `-fp16` and `-8bit` variants hold two, each with several functions that share one set
  of weights: `AudioEncoder` with a function per length of its input, and `TextDecoder`
  with, per length of its audio input, a function that starts a window (the cross-attention
  keys and values and the six prompt tokens in one call) and a function for one token per
  call. The functions compute what the three models compute; they are there for speed.
- Fixed input sizes: audio windows of 5.12 to 35 s (512 to 3,500 feature frames; in the
  `-fp32` variants the 35 s window alone) and up to 512 decoder positions.
- float32 (`-fp32`) or float16 (`-fp16`) weights and computation. In the float16 builds,
  parts of the computation are written in a different, mathematically equal form to reduce
  float16 error: query/key weights multiplied by a power of two with the following norms
  adjusted, SiLU and sigmoid computed from `exp`, and in the 2B encoder the feed-forward
  products computed 32 times smaller. The options are listed in each `manifest.json`.
- In the `-8bit` variants, the weights of the float16 build are stored as 8-bit lookup
  tables: k-means, one table of 256 float16 values for every 16 output channels of a weight.
  The first layers of the encoder (the subsampler), the depthwise convolutions and the rotary
  tables stay float16. A stored weight differs from its float16 value by about 0.6%
  (relative RMS, per layer); the computation is float16, as in the `-fp16` variants.
- In `2b-8bit-ne`, the 2B encoder is built differently before its weights are stored in 8
  bits: the feed-forward products are not computed 32 times smaller, and instead 186 layers
  each run at a scale of their own, a power of two (185 of them 2 to 128 times larger, one 4
  times smaller), with the result brought back to its size afterwards. That is
  mathematically equal. The Neural Engine computes a matrix product with a fixed absolute
  error, and the larger values keep that error small against them.
- Not retrained or fine-tuned. `tokenizer.json` is copied unchanged; `config.json` and
  `manifest.json` are new files.

Source revisions:

{{REVISION_TABLE}}

## License and attribution

The original models were developed by Cohere and Cohere Labs and released under the
[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). These converted models
are distributed under the same license: see `LICENSE` and `NOTICE` in this repository, and
keep both with any copy. Cohere also publishes a
[Usage Policy](https://docs.cohere.com/docs/usage-policy) for its models.

The Swift package is a separate project with its own license; see its repository.

There is no warranty: the files are provided "as is", as section 7 of the license says.

If you use the models, please cite Cohere's technical report:

```bibtex
@techreport{mack2026coheretranscribe2,
  author      = {Julian Mack and Ekagra Ranjan and Shaun Cassini and Bharat Venkitesh and Dhruti Joshi and Pierre Richemond and Acyr Locatelli},
  title       = {cohere-transcribe-2.0: robust speech recognition with timestamps},
  institution = {Cohere},
  year        = {2026},
  url         = {https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07}
}
```

The test clips used for the measurements above are from [FLEURS](https://huggingface.co/datasets/google/fleurs)
(Conneau et al., 2022; CC BY 4.0). No audio is included in this repository.
