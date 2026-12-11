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
  weights are memory-mapped files.
- Load times are with Core ML's device-specific cache already built. The first load after
  that cache is cleared, or on a new machine, takes longer: 69 s for `2b-fp32` in these
  runs, and earlier measurements gave 20 to 30 s for `2b-fp16` and up to 9 s for
  `nano-fp16` (`docs/release.md`).
- The transcripts of every run were also compared with Cohere's expected texts for the 28
  clips: 28 of 28 for both float32 variants and for `2b-fp16` on the recommended units, 27
  of 28 wherever a near-tie from the table above differs.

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

## Not measured

- Word error rate on public benchmarks. Only agreement with the reference is measured;
  Cohere publishes the original models' accuracy.
- Any iPhone or iPad, and any other Mac.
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
