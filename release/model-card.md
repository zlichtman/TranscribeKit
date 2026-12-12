# {{TITLE}}

> **Unofficial.** This is a community conversion of Cohere's speech recognition models for
> Apple's Core ML. It is not made, endorsed, reviewed or supported by Cohere or Cohere Labs.
> "Cohere" is a trademark of Cohere Inc. and is used here only to identify the original
> models. For the original models, see
> [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and
> [CohereLabs/cohere-transcribe-2.0-nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano).

This repository holds Core ML builds of **Cohere Transcribe 2** (2B parameters) and
**Cohere Transcribe 2 Nano** (456M parameters), speech-to-text models by Cohere and Cohere
Labs for 14 languages (Arabic, Chinese, Dutch, English, French, German, Greek, Italian,
Japanese, Korean, Polish, Portuguese, Spanish, Vietnamese), with verbatim or clean
transcripts and optional language detection. The builds run on-device on Macs with Apple
silicon through the Swift package [TranscribeKit]({{PACKAGE_URL}}), which reproduces
the original audio front end, prompt and greedy decoding.

The weights are Cohere's, converted without retraining. Each folder is one **variant**: one
source model at one precision (`-fp32`, `-fp16`), or the float16 build with its weights
stored in 8 bits (`-8bit`, half the size), as compiled Core ML models (`.mlmodelc`) with the
tokenizer and a configuration file.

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
- **Speed**: transcription through the public API of 28 clips (488 s of audio) after a
  warm-up, fastest of three passes, measured on {{MEASURED_ON}}. "Times real time" is audio
  duration divided by processing time. Loading is not included.
- **Peak memory**: the process's peak physical footprint while transcribing. It is not the
  RAM a variant needs: the weights are memory-mapped files, which the footprint does not
  count, so plan for about the variant's size on top. `2b-fp16` and `2b-8bit` show more than
  the others because Core ML holds 1.9 GB of GPU memory of its own for the 2B encoder.

Not measured yet: Macs other than the one above, speed on an iPhone or iPad, and audio much
longer than 84 s.

## Accuracy against the original models

| | Nano, original (PyTorch) | `nano-fp32` | `nano-fp16` | `nano-8bit` | 2B, original (PyTorch) | `2b-fp32` | `2b-fp16` | `2b-8bit` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean (250) | 1.09 | 1.09 | 1.09 | 1.09 | 0.99 | 0.99 | 0.99 | 1.03 |
| LibriSpeech test-other (250) | 2.55 | 2.55 | 2.55 | 2.55 | 2.13 | 2.13 | 2.13 | 2.13 |
| AMI, Earnings-22, Monsoon, VoxPopuli (mean) | 6.75* | 4.62 | 4.61 | 4.60 | 3.63 | 3.63 | 3.62 | 3.62 |
| FLEURS, 14 languages (50 each) | 4.25 | 4.25 | 4.26 | 4.23 | 2.96 | 2.96 | 2.96 | 2.96 |
| Same tokens as the original | | 1,815 of 1,817 | 1,806 of 1,817 | 1,789 of 1,817 | | 1,817 of 1,817 | 1,813 of 1,817 | 1,799 of 1,817 |

Word error rate in percent (character error rate for Chinese, Japanese and Korean) on fixed
subsets of public test sets, 1,817 utterances and 5.3 hours in all; verbatim mode, language
given, recommended compute units; scored as the Open ASR Leaderboard scores (its normalizers
and alignment). The subsets are small, so the intervals are wide; for accuracy on the full
sets, see the original models' cards.

Every token difference of an `-fp16` variant is at a step where the original model's two best
tokens are within 0.013 logits of each other, and the variant then writes the original's
second choice. The `-8bit` variants differ on more utterances, at steps where the original's
two best tokens are within 0.14 logits (`nano-8bit`) and 0.06 logits (`2b-8bit`) of each
other, and no test set comes out worse than with the `-fp16` variant they are made from.
\*The original Nano model falls into a repetition loop on one AMI utterance.
The Core ML variants stop it with the runtime's repetition guard, which is the two
differences of `nano-fp32`; with the guard off they reproduce the original exactly.
Intervals, per-set tables and the method are in the Swift package's `docs/evaluation.md`; the
8-bit variants, with what was tried and not kept, are in its `docs/compression.md`.

Files per variant:

{{FILE_TABLE}}

## Usage

Requirements: macOS 15 or later on Apple silicon (iOS 18 is a build target of the package,
but no variant has been measured on an iPhone or iPad yet).

1. Add the Swift package to your project. In Xcode: File, Add Package Dependencies, and
   paste `{{PACKAGE_URL}}`. In a `Package.swift`:

   ```swift
   platforms: [.macOS(.v15), .iOS(.v18)],   // or later; the build fails without this line
   dependencies: [
       .package(url: "{{PACKAGE_URL}}", branch: "main"),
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
   which is the setting that agreed best with the reference. The `-fp16` variants are faster
   with the decoder on the CPU, at the price of one or two more near-ties coming out
   differently (see the table). To choose speed:

   ```swift
   let configuration = Transcriber.Configuration(
       encoderComputeUnits: .cpuAndGPU,
       crossKVComputeUnits: .cpuAndGPU,
       decoderComputeUnits: .cpuOnly)
   let transcriber = try await Transcriber(modelDirectory: url, configuration: configuration)
   ```

Each variant folder has a `manifest.json` that lists every file with its size and SHA-256,
the source model and revision, and the export options recorded in each model.

## Limitations

- **Transcription only.** The original models can also give word-level timestamps and
  act as a forced aligner; those heads are not converted. The detected language is not
  returned when `language` is `nil`.
- **`-fp16` and `-8bit` variants are not always token-identical** to the original: at
  near-ties (see above) rounding can choose the other of two almost equally likely tokens,
  and 8-bit weights do so more often. Use an `-fp32` variant when exact agreement matters.
- **Measured on one Mac only** (see Variants). No other Mac has been measured.
- **On an iPhone, use `nano-fp16` on the Neural Engine.** Core ML's GPU path needs more
  address space than an iPhone app has and stops the app when it runs out (seen on an
  iPhone 16 Pro Max with iOS 27.3). The `runtime.ios` entries of `nano-fp32`, `2b-fp16` and
  `2b-fp32` in this repository still name the GPU; TranscribeKit does not follow them on iOS.
  Speed on a phone has not been measured. `nano-8bit` is made for the same setting at half
  the download, and has not been measured on a phone yet. `2b-8bit` is not for phones yet:
  the Neural Engine takes its encoder but computes it wrongly, so its `runtime.ios` names the
  CPU for the encoder, which has not been measured on a phone.
- **The accuracy test uses subsets** of the public test sets (1,817 utterances, see above).
  It shows that the conversions match the original; for accuracy on the full sets, see the
  figures Cohere publishes on the original models' cards.
- The limitations of the original models apply: see Cohere's model cards (short clips with
  language detection, code-switching on Nano, no diarization, no streaming).
- Fixed window: each 35 s window is processed as a whole; latency grows with the length of
  the window, not of the speech in it.

## Changes from the original

- Converted from PyTorch (`safetensors`, bfloat16) to Core ML with coremltools 9.0 and
  compiled with Apple's Core ML compiler.
- Split into three models: `AudioEncoder`, `CrossKV` (the decoder's cross-attention keys and
  values, once per window) and `TextDecoder` (one token per call).
- Fixed input sizes: 35 s of audio (3,500 feature frames) and 512 decoder positions.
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
