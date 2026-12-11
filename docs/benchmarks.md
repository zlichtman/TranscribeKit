# Benchmarks of the final builds

Measured on 2026-12-10 on the four variants built that day from commit `038fab5` with
`conversion/build_all.sh`, which uses the default recipes in `conversion/ctk/recipes.py`.
These are the numbers the README and the model card quote.

- Machine: one Mac, Apple M5 Pro, 48 GB, macOS 27.2.1.
- No other job of this project was running. The system's 1-minute load average was between
  3 and 5 during the speed runs (other apps, iCloud syncing), so read the speeds as good to
  a few percent.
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
model itself (`docs/research/11-precision-float16-ane.md`). The logit error is the largest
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
warm-up transcription. Three passes per run, two runs per setting with the settings
interleaved. The table gives the fastest pass of each run. Loading is not part of "times
real time", which is audio duration divided by processing time.

| Variant | Compute units | Times real time, run 1 / run 2 | ms per decoder step | Encoder, ms per clip | Peak memory | Load |
| --- | --- | --- | --- | --- | --- | --- |
| `nano-fp16` | GPU, NE, NE | 84.5 / 83.8 | 2.2 to 2.3 | 23 | 0.32 GB | 1.6 s |
| `nano-fp16` | GPU, GPU, CPU | 135.7 / 132.7 | 1.3 | 21 | 0.32 GB | 1.1 to 1.2 s |
| `nano-fp16` | NE, NE, NE | 62.1 / 62.9 | 2.3 to 2.4 | 89 | 0.06 GB | 0.3 s |
| `nano-fp32` | GPU, GPU, CPU | 53.7 / 54.4 | 3.2 | 66 | 0.51 to 0.56 GB | 3.3 to 4.0 s |
| `2b-fp16` | GPU, NE, NE | 43.8 / 41.9 | 3.8 to 4.0 | 91 | 2.2 GB | 10 to 12 s |
| `2b-fp16` | GPU, GPU, CPU | 54.6 / 61.0 | 2.4 to 2.9 | 87 to 88 | 2.2 GB | 10 to 11 s |
| `2b-fp32` | GPU, GPU, CPU | 22.6 / 22.6 | 5.9 | 297 | 0.63 to 0.68 GB | 20 s |

- A clip is 10 to 26 s long and is processed as one 35 s window, so "encoder, ms per clip"
  is the time for one window.
- Peak memory is the process's peak physical footprint. Memory the Neural Engine holds is
  not counted in the process, which is why the all-Neural-Engine row is so low. Model
  weights are memory-mapped files, which the footprint does not count either, so the
  column is not the RAM a variant needs. See "What the memory figure is made of" below.
- Load times are with Core ML's device-specific cache already built. The first load after
  that cache is cleared, or on a new machine, takes longer: 69 s for `2b-fp32` in these
  runs, and earlier measurements gave 20 to 30 s for `2b-fp16` and up to 9 s for
  `nano-fp16` (`docs/release.md`).
- The transcripts of every run were also compared with Cohere's expected texts for the 28
  clips: 28 of 28 for both float32 variants and for `2b-fp16` on the recommended units, 27
  of 28 wherever a near-tie from the table above differs.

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
  and raw outputs are kept outside git, in `work.nosync/experiments/memory-2026-12-11/`):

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

The recommended units put agreement with the reference first. Putting the decoder on the
CPU makes float16 faster, about 134 against 84 times real time for `nano-fp16` and 55 to 61
against 42 to 44 for `2b-fp16`. The price is a float16 logit error of about 0.25 instead of
0.07 to 0.10, so one or two more near-ties come out differently in 57 cases. To choose
speed:

```swift
let configuration = Transcriber.Configuration(
    encoderComputeUnits: .cpuAndGPU, crossKVComputeUnits: .cpuAndGPU, decoderComputeUnits: .cpuOnly)
```

## On an iPhone

Tried on 2026-12-11 on one device, an iPhone 16 Pro Max (iPhone17,2, 8 GB) with iOS 27.3, with
the demo app's benchmark over the same 28 clips. This is a finding about what does not work,
with one measurement; the Neural Engine path, which is the one to use, is not measured yet.

- **The GPU cannot be used.** Two failures, both ending the app without an error that code
  could catch:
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
- Not measured: `nano-fp16` on the Neural Engine on the phone (it loaded and transcribed
  there, no figures), any float32 variant on the phone's CPU, whether an app with more
  address space (the Extended Virtual Addressing capability) can use the GPU, and any other
  iPhone or iPad.

## Not measured

- Speed and memory on an iPhone or iPad (see above), and any other Mac.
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

The raw reports of these runs are kept outside git, in
`work.nosync/logs/build-20261210-121435/` and `work.nosync/experiments/final-2026-12-10/`.
