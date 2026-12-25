# Benchmarks of the final builds

The float16 and float32 variants were built on 2026-12-10 from commit `038fab5` with
`conversion/build_all.sh`, which uses the default recipes in `conversion/ctk/recipes.py`, and
their agreement with the reference was measured that day. Speed and memory were measured
again on 2026-12-11 and 12, together with the 8-bit variants, whose own report is
[compression.md](compression.md). The iPhone figures are from 2026-12-12.

**This page describes version 0.1.0.** Version 0.2.0 rebuilt the `-fp16` and `-8bit`
variants in a new layout; their speed and accuracy are in [windows.md](windows.md),
"Results". The float32 variants and the iPhone figures below are unchanged.

- Machine: one Mac, Apple M5 Pro, 48 GB, macOS 27.2.1.
- No other job of this project ran during a measurement, but the Mac was in use: the
  system's 1-minute load average was between 3 and 14 during the speed runs. Read the speeds
  as good to about 10%; the runs are given one by one.
- Reference: the original PyTorch models in `transformers` 5.27.0, float32, CPU, greedy
  decoding.
- Word error rates on public test sets are in [evaluation.md](evaluation.md).

## Agreement with the reference

`ctk-parity check` on 57 cases per model: the 28 FLEURS test clips that ship with the
models (two per language) in verbatim and clean mode, and one 84 s English recording that
exercises long-audio chunking. Each stage is compared while fed the reference's own input
for that stage. The rule for float16 is in `docs/model-contract.md`, section 7.

Compute units are given as encoder, CrossKV, decoder. NE is the Neural Engine. The first
row of each variant is what its `config.json` recommends and what the library uses by
default.

| Variant | Compute units | Tokens equal | Verdict | Largest logit error | Encoder error, median / worst clip |
| --- | --- | --- | --- | --- | --- |
| `nano-fp32` | GPU, GPU, CPU | 57 of 57 | pass | 4.2e-5 | 1.6e-6 / 6.9e-5 |
| `nano-fp16` | GPU, NE, NE | 56 of 57 | pass | 0.065 | 0.0020 / 0.110 |
| `nano-fp16` | GPU, GPU, CPU | 55 of 57 | pass | 0.254 | 0.0020 / 0.110 |
| `nano-fp16` | GPU, GPU, GPU | 56 of 57 | pass | 0.033 | 0.0020 / 0.110 |
| `nano-fp16` | NE, NE, NE | 56 of 57 | pass | 0.065 | 0.0116 / 0.151 |
| `2b-fp32` | GPU, GPU, CPU | 57 of 57 | pass | 3.6e-5 | 6.2e-6 / 4.0e-4 |
| `2b-fp16` | GPU, NE, NE | 57 of 57 | pass | 0.097 | 0.0069 / 0.072 |
| `2b-fp16` | GPU, GPU, CPU | 55 of 57 | pass | 0.271 | 0.0069 / 0.072 |
| `2b-fp16` | GPU, GPU, GPU | 57 of 57 | pass | 0.025 | 0.0069 / 0.072 |

The encoder error is the relative RMS difference of the encoder output over the valid
frames. It is not a pass criterion for float16, because a few clips are sensitive in the
model itself (see `encoder-export.md`). The logit error is the largest
absolute difference of the logits over all steps of all cases, with the decoder fed the
reference's tokens.

Every token difference in these runs is at a step where the reference's own top two tokens
are almost equally likely, and each has a margin below the logit error of its run:

| Variant, units | Case | Step | Reference margin |
| --- | --- | --- | --- |
| `nano-fp16`, every setting | `cmn_hans_cn-1759`, verbatim | 61 | 0.00059 |
| `nano-fp16`, decoder on the CPU | `en_us-1852`, clean | 64 | 0.034 |
| `2b-fp16`, decoder on the CPU | `ja_jp-1744`, verbatim and clean | 10 | 0.0035 and 0.0036 |

The float32 variants have no difference in any case.

## Speed and memory

`ctk-parity bench`: the 28 bundled clips (488 s of audio) through the public API, after a
warm-up transcription. A run is three passes, and the table gives its fastest pass. Loading
is not part of "times real time", which is audio duration divided by processing time.

Up to three runs per setting: two on 2026-12-11, in one session over all six variants with
the settings interleaved, and one on 2026-12-12. A dash is a setting that a run did not
include.

| Variant | Compute units | Times real time: 12-11 run 1 / run 2 / 12-12 | ms per decoder step | Encoder, ms per clip | Peak memory | Load, first / later |
| --- | --- | --- | --- | --- | --- | --- |
| `nano-fp16` | GPU, NE, NE | 108 / 108 / 115 | 1.6 to 1.7 | 22 to 28 | 0.33 to 0.41 GB | 2.9 to 3.9 s / 1.7 s |
| `nano-fp16` | GPU, GPU, CPU | - / - / 138 | 1.3 | 21 | 0.33 GB | 1.1 s |
| `nano-fp16` | NE, NE, NE | 78 / 92 / 93 | 1.6 to 2.0 | 58 to 59 | 0.06 to 0.09 GB | 15 to 19 s / 0.3 s |
| `nano-8bit` | GPU, NE, NE | 112 / 146 / 144 | 1.1 to 1.4 | 25 to 41 | 0.34 to 0.57 GB | 4.5 to 4.9 s / 0.9 s |
| `nano-8bit` | GPU, GPU, CPU | - / - / 130 | 1.3 | 25 | 0.35 GB | 0.7 s |
| `nano-8bit` | NE, NE, NE | 100 / 115 / 115 | 1.1 to 1.4 | 56 to 58 | 0.06 to 0.10 GB | 17 to 21 s / 0.2 s |
| `nano-fp32` | GPU, GPU, CPU | 44 / 53 / 53 | 3.3 to 4.0 | 66 to 74 | 0.51 to 0.52 GB | 4.7 to 5.1 s / 3.3 s |
| `2b-fp16` | GPU, NE, NE | 56 / 57 / 56 | 2.7 | 86 to 88 | 2.2 to 2.3 GB | 11 to 13 s / 7.5 s |
| `2b-fp16` | GPU, GPU, CPU | - / - / 62 | 2.4 | 90 | 2.2 GB | 7.7 s |
| `2b-8bit` | GPU, NE, NE | 66 / 65 / 59 | 1.9 to 2.2 | 107 to 115 | 2.2 to 2.5 GB | 8.4 to 9.1 s / 3.0 s |
| `2b-fp32` | GPU, GPU, CPU | 23 / 22 / - | 5.8 to 6.0 | 297 | 0.62 to 0.68 GB | 38 s / 24 s |

- A clip is 10 to 26 s long and is processed as one 35 s window, so "encoder, ms per clip"
  is the time for one window.
- Peak memory is the process's peak physical footprint. Memory the Neural Engine holds is
  not counted in the process, which is why the all-Neural-Engine rows are so low. Model
  weights are memory-mapped files, which the footprint does not count either, so the
  column is not the RAM a variant needs. See "What the memory figure is made of" below.
- The 8-bit variants are the faster ones wherever the decoder is on the Neural Engine: 1.1
  ms per step against 1.6 for Nano, 1.9 to 2.2 against 2.7 for 2B.
- The first load after Core ML's caches are cleared builds a cache for the device, and later
  loads use it. A first load costs more memory as well (the upper end of each range). The
  rows with a single load figure were loaded after another setting of the same variant had
  built part of that cache.
- The Mac was in use during all three runs. Run 1 of 2026-12-11 is the slower one in
  several rows because it had the first loads and the busiest minutes (load average up to
  14). The run of 2026-12-12 was stopped after its first round, when other work on the Mac
  began to take the GPU; `2b-fp32` and three settings that are not in the table had not been
  reached or were set aside.
- The transcripts of every run were also compared with Cohere's expected texts for the 28
  clips: 28 of 28 for both float32 variants, for `2b-fp16` on the recommended units and for
  `nano-8bit` with its decoder on the Neural Engine, and 26 or 27 of 28 wherever a near-tie
  differs.
- **The first measurement, on 2026-12-10**, gave lower figures for every setting that uses
  the Neural Engine: 84 / 84 times real time for `nano-fp16` on the recommended units (2.2
  to 2.3 ms per decoder step), 62 / 63 with all three models there, and 44 / 42 for
  `2b-fp16` (3.8 to 4.0 ms). The settings without the Neural Engine measured what they
  measure now: with the decoder on the CPU, `nano-fp16` 136 / 133 and `2b-fp16` 55 / 61;
  `nano-fp32` 54 / 54 and `2b-fp32` 23 / 23, with a first load of 69 s for `2b-fp32`. The
  next section is about the reason.

## What changes the speed: a second user of the Neural Engine

The first measurement, on 2026-12-10, gave 84 times real time for `nano-fp16` on its
recommended units; the two days after, the same files and the same code gave 108 to 116.
The whole difference lay in the stages that run on the Neural Engine (2.2
to 2.4 ms per decoder step against 1.5 to 1.7, CrossKV 1.8 against 1.2 ms per clip), while
the encoder on the GPU and a decoder on the CPU took what they had taken before. So on
2026-12-12 `nano-fp16` was timed with other programs running beside it (`ctk-parity bench`,
two passes, the faster one; a system service was using one processor core throughout):

| Beside the benchmark | Decoder on the Neural Engine: ms per step | Times real time | CrossKV on the Neural Engine, ms per clip | Decoder on the CPU: ms per step | Times real time |
| --- | --- | --- | --- | --- | --- |
| Nothing (start of the test) | 1.54 | 116 | 1.1 | 1.73 | 105 |
| 3 programs that only use the CPU | 1.70 | 106 | 1.2 | 1.65 | 109 |
| 9 such programs | 1.59 | 113 | 1.2 | 1.62 | 112 |
| 18 such programs at background priority | 1.57 | 115 | 1.1 | 1.30 | 135 |
| A second program that keeps the Neural Engine busy (`nano-8bit`, all three models there) | 2.52 | 72 | 13.8 | 1.48 | 120 |
| Nothing (end of the test) | 1.53 | 113 | 1.1 | 1.26 | 140 |

- **Work on the CPU does not change what the Neural Engine takes**: 1.53 to 1.70 ms per
  decoder step with up to 18 programs beside the benchmark.
- **A second user of the Neural Engine does.** The decoder step takes 2.5 ms instead of 1.5
  and CrossKV twelve times as long, while the run with the decoder on the CPU is not touched.
  This is the pattern of 2026-12-10. The likeliest reading of that day's figures is that
  something else on the Mac was using the Neural Engine during those runs; what it was is
  not known (the Mac had been restarted that morning, and what is left of the system log for
  those minutes names nothing).
- **The decoder on the CPU varies by itself**: between 1.26 and 1.73 ms per step during this
  test, without following the load beside it.
- The encoder on the GPU took 20 to 28 ms per clip in every row.

For an app this means: when two models share the Neural Engine, or the system is using it,
expect the Neural Engine stages to take up to two thirds longer.

## What the memory figure is made of

`2b-fp16` shows 2.2 GB where the other variants show 0.3 to 0.7 GB, although its size lies
between theirs. Checked on 2026-12-11:

- It is not a spike and not caused by another job. In all four runs of 2026-12-10 the
  footprint at the end of the run was within 2% of the peak (2,167 to 2,180 MB), on both
  compute-unit settings, and three more runs on 2026-12-11 gave 2.2 to 2.3 GB.
- What it consists of, from `footprint` on the running process after one pass over the 28
  clips (recommended units; MiB):

  | Variant | Footprint | GPU memory owned by the process | Other GPU and surface memory | Heap | Mapped files (not counted) |
  | --- | --- | --- | --- | --- | --- |
  | `nano-fp16` | 399 | 130 in 22 blocks | 107 | 154 | 5.4 GiB |
  | `nano-fp32` | 491 | 202 in 25 blocks | 197 | 79 | 11 GiB |
  | `2b-fp32` | 644 | 220 in 30 blocks | 250 | 133 | 13 GiB |
  | `2b-fp16` | 2,082 | 1,832 in 445 blocks | 141 | 87 | 17 GiB |

  So the difference is GPU memory that Core ML's GPU backend allocates for the `2b-fp16`
  encoder: 444 blocks of exactly 4 MiB and one of 56 MiB. In every variant the weights
  themselves are mapped from the GPU backend's cache file
  (`main_mps_graph.mpsgraphpackage/resources.bin`, the size of the encoder's weights).
- It does not come from this project's conversion settings. A 2B encoder converted to
  float16 with no rewrite at all (`--activation native --ffn-scale 1 --qk-scale 1`) holds
  the same 1,832 MiB in 445 blocks, and so does one without the feed-forward scaling only.
  A `nano-fp16` encoder exported with `--ffn-scale 32` is unchanged (130 MiB in 22 blocks).
  The float32 conversion of the same 2B graph holds 220 MiB.
- Two explanations were tested with synthetic models built with coremltools, and ruled out
  (footprint of the process that loads and runs the model, all layers on the GPU; the script
  and raw outputs are kept outside the repository):

  | Synthetic model, float16 | Weight file | Footprint |
  | --- | --- | --- |
  | 164 linear layers, 2B shapes | 1,538 MiB | 377 MiB |
  | 328 linear layers, 2B shapes | 3,075 MiB | 342 MiB |
  | 96 feed-forward modules (two projections of one input, multiplied, projected down), 2B shapes | 2,700 MiB | 335 MiB |
  | 48 feed-forward modules, Nano shapes | 486 MiB | 359 MiB |

  So it is neither the size of the weight file (the `2b-fp16` cache file, 3,764 MiB, is the
  only one between 2 and 4 GiB) nor a merged copy of the feed-forward projections.
- Not known: what in the 2B encoder's graph makes Core ML's GPU backend hold this memory
  in float16 and not in float32. Narrowing it further means exporting the encoder with
  fewer blocks or without single modules, which has not been done.
- In practice: on a Mac this is 2.2 GB of app memory for `2b-fp16` and nothing else
  changes. If app memory matters more than download size and speed, `2b-fp32` shows 0.6 to
  0.7 GB.

## Exactness or speed

The recommended units put agreement with the reference first. Whether a decoder on the CPU
is also the faster choice depends on the variant:

- `nano-fp16`: about 20% faster with the decoder on the CPU (133 to 138 against 108 to 115
  times real time).
- `2b-fp16`: about the same (55 to 62 against 56 to 57).
- The 8-bit variants: slower. Their decoder is fastest on the Neural Engine (`nano-8bit`:
  130 against 144).
- A decoder on the CPU does not slow down when something else is using the Neural Engine
  (previous sections).

The price is a float16 logit error of about 0.25 instead of 0.07 to 0.10, so one or two more
near-ties come out differently in 57 cases. To put the decoder on the CPU:

```swift
let configuration = Transcriber.Configuration(
    encoderComputeUnits: .cpuAndGPU, crossKVComputeUnits: .cpuAndGPU, decoderComputeUnits: .cpuOnly)
```

## On an iPhone

One device, an iPhone 16 Pro Max (iPhone17,2, 8 GB) with iOS 27.3, with the demo app's
benchmark over the same 28 clips: three timed passes in verbatim mode, one pass in clean
mode and the 84 s recording once, with the tokens compared with the original model's.

### On the Neural Engine

Measured on 2026-12-12. Each variant ran on the compute units its `config.json` names for
iOS unless the row says otherwise. Every load was a first load (the app's caches were
empty), low power mode was off and the phone was left alone.

| Variant | Compute units | Times real time, timed passes | ms per decoder step | Encoder, ms per window | Same tokens as the original | App memory | First load |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `nano-8bit` | NE, NE, NE | 68.3 / 68.9 / 68.4 | 2.1 | 81 | 56 of 57 | 0.8 GB | 26 s |
| `nano-fp16` | NE, NE, NE | 40.9 / 41.2 / 41.1 | 4.2 | 84 | 56 of 57 | 1.2 GB | 24 s |
| `2b-8bit-ne` | NE, NE, NE | 27.1 / 27.1 / 27.0 | 4.2 | 302 | 54 of 57 | 2.6 GB | 81 s |
| `2b-8bit` | CPU, NE, NE | 1.61 / 1.60 | 4.5 | 10,500 | 27 of 28 in verbatim mode | 0.3 GB, peak 0.5 GB | 40 s |
| `2b-8bit` | NE, NE, NE, which is not its recommendation | 21.6 (one pass) | 4.7 | 425 | 33 of 57 | 2.6 GB | 81 s |

- **`nano-8bit` is the Nano variant for an iPhone.** It is faster than `nano-fp16` there, 69
  against 41 times real time, because its decoder step takes half the time on the phone's
  Neural Engine. It takes 0.8 against 1.2 GB of app memory and half the download, and it
  agrees with the original as well: each of the two differs in one of the 57 cases, at the
  0.0006 near-tie of `cmn_hans_cn-1759`.
- **2B on a phone needs the Neural Engine for its encoder.** With the encoder on the CPU, as
  `2b-8bit` asks for on iOS, one 35 s window takes 10.5 s, which is 1.6 times real time. That
  run was stopped by its 15-minute limit during the clean pass, after both timed passes, so
  it has no count over the 57 cases.
- **The phone's Neural Engine makes the Mac's error, and the same remedy works.** `2b-8bit`
  with all three models on the Neural Engine gives the original's tokens in 33 of 57 cases,
  the count it has on the Mac's Neural Engine. `2b-8bit-ne`, the same model with its
  encoder's layers scaled for the Neural Engine ([compression.md](compression.md), "2B on
  the Neural Engine"), gives 54 of 57: the three differences are the near-ties it has on the
  Mac (`en_us-1852` in verbatim mode, `ja_jp-1744` in both modes). It was published the
  same evening.
- **App memory counts differently on the phone.** There the footprint includes the models
  that the Neural Engine runs: 2.6 GB for 2B, where a Mac shows 0.1 GB for the same
  setting. This phone lets the app have about 3.5 GB, and 1.0 GB of it was left. So 2B on
  the Neural Engine is for phones with 8 GB of memory; one with less was not tried.
- The phone's thermal state was nominal throughout the first three rows. It became fair
  during the run with the encoder on the CPU, and the last row was measured in that state,
  so its speed cannot be compared with the 27 of `2b-8bit-ne`.
- Not measured: a second load, which uses the cache the first one builds; long sessions and
  heat; battery use; any other iPhone or iPad.

### The GPU cannot be used

Tried on 2026-12-11 on the same phone.

- **Two failures**, both ending the app without an error that code could catch:
  - `nano-fp32` (encoder and CrossKV on the GPU, as its `config.json` named for iOS) stopped
    the app during the first prediction of the encoder, in an assertion inside Core ML's GPU
    code: `createMemrefHeap: newHeapWithDescriptor returned nil (size=143360000,
    manualPlacement=1)`.
  - `nano-fp16` with all three models on the GPU loaded (13.5 s) and made one full pass: 28
    of 28 clips with the reference's tokens, 7.6 times real time (encoder 230 ms per window,
    26 ms per decoder step), footprint 0.25 GB. In the next pass the app ended with
    `std::bad_alloc`, thrown while text was being drawn, not in the model.
- **The cause is address space, not memory.** Both crash reports show an address space of
  395 GB of which 385 GB is one reserved guard region, and 7.5 to 7.7 GB of mapped files:
  about 10 GB is usable and it was used up. The footprint was small throughout (0.25 GB,
  with 3.3 GB still available to the app).
- **Where the mapped files come from**, seen with `vmmap` on the Mac: on the GPU, Core ML
  maps scratch files of 64 MB each (`payload-*.bin`, unlinked temporary files). For
  `nano-fp16` with all three models on the GPU there are 135 of them, 8.6 GB, from loading
  on and constant over passes. With all three models on the Neural Engine the process maps
  0.25 GB in all. A Mac has the address space for either; an iPhone app does not.
- **What the library does about it**: on iOS it never resolves `recommended` to the GPU
  (float16 goes to the Neural Engine, float32 to the CPU), and before loading a model on
  the GPU it measures the free address space and refuses a load that needs more than is
  free, counting 10 bytes of address space per byte of weights on the GPU (the measured
  ratio is 9.7).
- Not measured: any float32 variant on the phone's CPU, and whether an app with more
  address space (the Extended Virtual Addressing capability) can use the GPU.

## Not measured

- Any iPhone or iPad other than the one above, and any other Mac.
- Audio much longer than 84 s.
- A fully idle machine.

## How to repeat

```sh
conversion/build_all.sh        # builds the four variants and runs the parity check on each
SP="$HOME/Library/Caches/TranscribeKit/spm"
SNAP=work.nosync/hf/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/<revision>
"$SP/release/ctk-parity" check --model-dir work.nosync/coreml/nano-fp16 --parity-dir work.nosync/parity/nano \
    --units encoder=gpu,crosskv=gpu,decoder=cpu
"$SP/release/ctk-parity" bench --model-dir work.nosync/coreml/nano-fp16 --snapshot-dir "$SNAP" --repeats 3
```

The raw reports of these runs are kept outside the repository.
