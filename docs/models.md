# The models: size, speed, accuracy, limits

Every figure behind the short tables in the [README](../README.md). Most apps want `nano-8bit`;
for the best accuracy take `2b-8bit-ne`.

## Variants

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
  eight test sets (142), all measured at background priority ([windows.md](windows.md), "Lanes").
  In 0.2 the batch call reached about 250 times real time for
  `nano-8bit`, 126 for `2b-8bit`, 131 to 139 for `2b-8bit-ne`
  ([windows.md](windows.md), "Results").
- The speed-up comes from shorter encoder windows for short audio, a decoder that reads a
  chunk's prompt in one call, and encoding the next chunk while the current one is decoded.
  Word error rates are unchanged: 3.70% against 3.71% for `nano-8bit`, 2.78% for the 2B
  8-bit variants, on 1,817 utterances ([windows.md](windows.md)).
- `nano-fp16` and `2b-fp16` have the same changes and pass the same 57-case check, but their
  speed has not been measured since 0.1.0. `nano-fp32` and `2b-fp32` are unchanged from 0.1.0.
- A variant is slower while another program is using the Neural Engine: up to two thirds
  longer for the parts that run there. The first figures published here, 84 times real time
  for `nano-fp16` and 42 to 44 for `2b-fp16`, were taken at such a moment
  ([benchmarks.md](benchmarks.md), "What changes the speed").
- `nano-fp16` remains the Nano model
  closest to the original among those that run on the Neural Engine (56 of the 57 test cases
  against 55), at twice the download of `nano-8bit`.
- On a Mac `2b-8bit-ne` equals `2b-8bit` in size and word error rates and is a little
  faster; it is the one of the two that is also right on the Neural Engine
  ([compression.md](compression.md), "2B on the Neural Engine").
- App memory is the peak of what the system charges to the process (its physical
  footprint). It is not the RAM a variant needs: it leaves out the model's weights, which
  the GPU reads from memory-mapped files that the system keeps in memory while they are in
  use, so plan for about the variant's size on top. `2b-fp16` and `2b-8bit` stand out
  because Core ML also holds 1.9 GB of GPU memory of its own for the 2B encoder computed in
  float16, against 0.1 to 0.2 GB for the others. The figure is steady and repeatable, and
  it does not come from this project's conversion settings: a plain float16 conversion of
  the 2B encoder shows the same ([benchmarks.md](benchmarks.md)).
- On an iPhone 16 Pro Max, with everything on the Neural Engine, version 0.1.0 ran
  `nano-8bit` at 69 times real time, `nano-fp16` at 41 and `2b-8bit-ne` at 27 (see [Limits](#limits)).
  Version 0.2.0 ran `nano-8bit` there at 70. Not measured: the other variants since 0.1.0,
  lanes on a phone, other Macs, other iPhones, any iPad.

Every number, with the method and the faster settings that trade a little exactness for
speed, is in [benchmarks.md](benchmarks.md).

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
[evaluation.md](evaluation.md).

## Limits

- **Word timestamps need a second model.** The [Nano word aligner](word-timestamps.md)
  runs on completed chunks. Its storage and compute costs are additional to the numbers
  above. `inferredLanguage` estimates the language from text. The decoder emits no code.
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
    ([compression.md](compression.md), "2B on the Neural Engine").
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
  Details: [benchmarks.md](benchmarks.md), "On an iPhone".
- **`-fp16` and `-8bit` variants are not always token-identical** to the original. Use an
  `-fp32` variant when exact agreement matters.
- **The accuracy test uses subsets** of the public test sets (1,817 utterances). It shows
  that the conversions match the original; for accuracy on the full sets, see the figures
  Cohere publishes on the original models' cards.
- On an iPhone, and with the `-fp32` variants, every chunk is encoded in a full 35 s window,
  so the encoder takes as long for a short clip as for a long one.

## How the port is checked

The PyTorch model in `transformers` is the reference. `ctk-parity check` compares four
stages with dumps from it, each stage fed the reference's own input so that an error cannot
hide behind an earlier one: the audio features, the encoder output, the decoder's logits,
and the final tokens and text. A float32 build must match within tight tolerances and
produce identical tokens in every case. A float16 build is judged on tokens: a difference
is accepted only where the reference itself is at a near-tie, by a rule that compares the
reference's margin with the logit error measured in the same run.

The interface between the conversion and the runtime, and the tolerances, are fixed in
[model-contract.md](model-contract.md).
