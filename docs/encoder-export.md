# Encoder export (assignment C)

The audio encoder of Cohere Transcribe 2 Nano as our own PyTorch forward pass, its tests,
its Core ML export in float32 and float16, the variant folders' `config.json` and
`tokenizer.json`, and a reusable parity/timing/placement check.

## Status

- 2026-12-09 19:3x: first engineer started; left an untested draft of `conversion/ctk/encoder.py`
  and three scratch scripts, then was cut off.
- 2026-12-10 00:30: taken over. Draft reviewed against the reference source and rewritten
  where needed (see "What was built").
- 00:43: `work.nosync/coreml/nano-fp32/` exported. 01:00: tests pass (26 of 26).
- 00:56: the parity dumps appeared under `work.nosync/parity/nano/`; the check uses them.
- 01:00 to 01:20: float16 matrix (norm x activation, plus two taps builds) exported and
  checked on all 28 clips. 01:17: `work.nosync/coreml/nano-fp16/` exported (plain norm,
  precise activations).
- 01:40: done. Both variants checked twice on 28 clips x 3 compute units; float32 and float16
  outliers analysed down to single blocks and to float64 (below). Remaining items are under
  "Open problems"; nothing in the assignment is left undone.

Files owned by this work: `conversion/ctk/encoder.py`, `conversion/ctk/export_encoder.py`,
`conversion/tests/test_encoder.py`, this report. Scratch: `work.nosync/experiments/encoder-export/`
(scripts `0*.py` and `05_builds.sh`; every log quoted here is in `logs/`; float16 experiment
builds in `builds/`).

## Contract changes needed

1. **Section 7, float32 `encoder_output` tolerance (max abs 1e-4) is below the reference's own
   float32 noise on some clips.** The nano-fp32 build exceeds it on one clip of 28
   (`es_419-1729__row_000047`: 1.8e-4 on the CPU, 4.2e-4 on the GPU; every other clip is
   within 7e-5, most near 1e-6). Our forward pass is the same function as the reference: in
   float64 they agree to 2.5e-13. The float32 reference itself is 3.2e-4 away from its own
   float64 value on `ja_jp-1961__row_000592`, and moves by 6.4e-5 when the same input is merely
   padded to 3500 frames (see "Float32 parity" below). Proposed: judge float32 builds by
   relative RMS error (measured worst 6.9e-5) or against a float64 reference, not by max abs
   1e-4 against the float32 reference. Not changed in code: the check reports FAIL as the
   contract stands.
2. **Section 7, float16 tolerance (relative RMS 1e-2, cosine 0.9999 on every clip) is not met
   by any float16 build on any compute unit.** On the GPU the median clip is at 2e-3, but a
   handful of clips are at 1e-2 to 1e-1 on every device. These are the same clips whose output
   moves most when any single float32 tensor is rounded to float16 (see "Float16 parity").
   Whether these errors change transcripts is for the end-to-end text parity to tell; the
   encoder tolerance probably needs to be stated per clip population (median and worst), or
   replaced by the text criterion, once that is measured.
3. **Not a change, a note:** `config.json` holds exactly the section 6 keys. The norm and
   activation variants of a build are recorded in `AudioEncoder.mlpackage`'s user-defined
   metadata (`norm`, `activation`, `precision`, `taps`, `source_revision`), not in
   `config.json`.

## What was built

### `conversion/ctk/encoder.py`

`AudioEncoder(reference_encoder, norm="plain", activation="native", taps=False)`: the encoder
for exactly 3500 feature frames, sharing the reference's parameters, with no `transformers`
code on its forward path. Each step was re-derived from `modeling_cohere_asr_v2.py`:

- Subsampler: features times mask; three stride-2 stages (3x3 conv, then depthwise 3x3
  stride 2 + pointwise 1x1, twice), padded frames zeroed after every convolution with the
  stage's mask (`mask[:, ::2]`, equal to the reference's `(n + 2 - 3) // 2 + 1 = ceil(n / 2)`),
  SiLU after each stage; flatten channel-major; linear to D.
- Blocks: `x + 0.5 * FF1(norm(x))`, `x + Attn(norm(x))`, `x + Conv(norm(x))`,
  `x + 0.5 * FF2(norm(x))`; no block output norm. Attention: per-head RMSNorm on q and k
  (weight per head dimension) before the rotary embedding (default rope, tables computed as
  the reference does, float32); padded keys get an additive -1e4, which is exact because the
  constructor proves the logits are bounded (|logit| <= sqrt(96) * max|q_norm w| * max|k_norm w|
  = 60 for Nano). Convolution module: pointwise to 2D, GLU, padded frames zeroed, depthwise
  conv (kernel 9) with the eval-mode batch norm folded into its weights in float64, SiLU,
  pointwise. Final RMSNorm.
- Swappable RMSNorm (`RMS_NORMS`): `plain` (the reference formula) and `maxabs` (divide by
  max(max|x|, 2^-10) first; every intermediate bounded; the eps term rescaled exactly).
- Swappable activations (`ACTIVATIONS`): `native` (`F.silu`, `torch.sigmoid`: the Core ML
  `silu` and `sigmoid` ops) and `precise` (`x / (1 + exp(min(-x, 11)))` and
  `1 / (1 + exp(min(-x, 11)))`: Core ML `minimum`, `exp`, `add`, `real_div`).
- Squares are `x * x` everywhere (no `pow` op in any graph; checked by a test).
- `taps=True` also returns the residual stream after the subsampler and after each of the 24
  blocks (`tap_names`). `run_reference` runs the reference encoder with the same taps (hooks).

Defects found in the draft and fixed: `rms_norm_maxabs` computed `floor / scale` (a Python
float divided by a tensor). That traces to `aten::reciprocal`, which coremltools 9.0 converts
to the Core ML `inverse` op, and `inverse` computes `1 / (x + 1e-4)` by default
(`coremltools/converters/mil/mil/ops/defs/iOS15/elementwise_unary.py`, `inverse`, epsilon
default 1e-4). Every constant-over-tensor division is now `torch.div(scalar_tensor, x)`, which
converts to `real_div`; a test asserts no `inverse` op in the graph. The draft also had no
activation choice and checked the subsampler activation against module classes that
`transformers` does not use (`SiLUActivation` is not `nn.SiLU`); activations are now checked
from the config.

### `conversion/ctk/export_encoder.py`

- Export: `python -m ctk.export_encoder --model nano --precision fp32|fp16 [--norm plain|maxabs]
  [--activation native|precise] [--taps] [--decoder-kind stateful|explicit] [--out DIR]`.
  Traces `AudioEncoder`, converts to an ML program (coremltools 9.0, `minimum_deployment_target
  = iOS18`, i.e. macOS 15), float32 inputs `input_features [1, 3500, 128]` and
  `feature_mask [1, 3500]`, output `encoder_output [1, 438, 768]` in the build's precision
  (float16 in float16 builds), and saves `AudioEncoder.mlpackage`, `config.json` (all of
  contract section 6, read from the reference config, tokenizer and feature extractor) and an
  unmodified copy of `tokenizer.json` into the variant folder (default
  `work.nosync/coreml/<model>-<precision>/`).
- Check: `python -m ctk.export_encoder --check DIR --model nano [--units cpu,gpu,ne] [--clips N]`.
  Takes features and reference `encoder_output` from `work.nosync/parity/<model>/<clip>__verbatim/`
  when present, otherwise computes both with the reference processor and model (and always
  for a taps build, whose reference taps need the model). Compiles the package once, then per
  compute-unit setting starts a fresh process (so load time and memory belong to that model
  alone), loads `CompiledMLModel`, predicts the 28 clips, and prints Markdown tables: error on
  valid frames (worst and median over clips, verdict against contract section 7), error per
  clip, per-tap error for taps builds, load / first / steady-state time, process memory
  (`proc_pid_rusage` physical footprint and resident size), and the compute plan
  (`coremltools.models.compute_plan.MLComputePlan`: preferred device and estimated cost per op).

### `conversion/tests/test_encoder.py`

26 tests, all passing (`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest conversion/tests/test_encoder.py`,
5 min 16 s on the loaded machine; log `logs/pytest-3.log`):

- float32, both norms, six inputs: four bundled clips of different lengths (996 to 2580
  frames), a 0.75 s clip (75 frames) and exactly 3500 frames (concatenated clips): output max
  abs <= 1e-4 and every one of the 25 taps within 1e-4 of its largest value.
- float64, both norms, on the clip with the largest float32 difference: output and taps within
  1e-10 (the reference's internal float32 casts patched out).
- precise activations, six inputs: output relative RMS <= 1e-2.
- Unit tests: norm variants agree in float64 to 1e-12 over magnitudes 1e-8 to 1e3; `maxabs`
  survives a channel of 800 in float16 where `plain` returns 0; the precise formulas equal SiLU
  and sigmoid for x >= -11 and are bounded below.
- The converted float16 graph (both activations) has no `pow` and no `inverse`; `native` has
  75 `silu` and 24 `sigmoid`, `precise` none.
- `config.json` content equals contract section 6 for Nano.

Measured (same log), output max abs vs the reference:

| input | frames | plain | maxabs | precise (rel RMS) |
| --- | --- | --- | --- | --- |
| fr_fr-1765__row_000184 | 996 | 7.8e-7 | 8.3e-7 | 4.7e-5 |
| ko_kr-1679__row_000071 | 1002 | 6.6e-6 | 1.1e-5 | 3.0e-4 |
| ja_jp-1961__row_000592 | 2472 | 7.5e-5 | 5.7e-5 | 3.5e-3 |
| ko_kr-1670__row_000138 | 2580 | 2.0e-6 | 2.9e-6 | 6.8e-5 |
| first 0.75 s of fr_fr-1765 | 75 | 5.4e-6 | 1.1e-5 | 1.3e-3 |
| 35 s of concatenated clips | 3500 | 7.6e-6 | 1.1e-5 | 2.1e-4 |

## Builds

| folder | precision | norm | activation | package size | convert time |
| --- | --- | --- | --- | --- | --- |
| `work.nosync/coreml/nano-fp32/` | fp32 | plain | native | 1.3 GB | 62 s |
| `work.nosync/coreml/nano-fp16/` | fp16 | plain | precise | 683 MB | 29 s |
| `work.nosync/experiments/encoder-export/builds/fp16-<norm>-<activation>[-taps]/` | fp16 | all four combinations, two taps builds | | 683 to 684 MB | |

Commands (from the repo root, `HF_HUB_OFFLINE=1`):

```
work.nosync/venv/bin/python -m ctk.export_encoder --model nano --precision fp32
work.nosync/venv/bin/python -m ctk.export_encoder --model nano --precision fp16 --norm plain --activation precise
zsh work.nosync/experiments/encoder-export/05_builds.sh maxabs-native plain-native maxabs-precise plain-precise maxabs-native-taps maxabs-precise-taps
```

Both variant folders hold `AudioEncoder.mlpackage`, `config.json` (section 6, `decoder.kind`
"stateful", revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`) and `tokenizer.json`. Graph
contents (`op_counts`, printed by the export): no `pow`, no `inverse`; the fp32 build has 75
`silu` and 24 `sigmoid`, the fp16 build none (99 `exp`, `minimum` and `real_div` instead).

Why `nano-fp16` uses plain norm and precise activations: it was the best of the four float16
combinations on both the GPU (worst clip 0.0275 vs 0.039 to 0.109) and the Neural Engine
(median 0.0233 vs 0.0253 to 0.0632), and no combination produced a non-finite value on any
clip. The choice is provisional; see "Open problems" for why plain is a risk in principle.

## Parity: all 28 clips, valid frames, against the parity dumps

Command: `work.nosync/venv/bin/python -m ctk.export_encoder --check <folder> --model nano`.
All 28 reference outputs came from `work.nosync/parity/nano/<clip>__verbatim/` (taps builds:
from the model). Results are deterministic: the second run of each variant gave identical
error figures. Logs: `logs/check-nano-fp32-run{1,2}.log`, `logs/check-nano-fp16-run{1,2}.log`,
`logs/check-fp16-*.log`.

### float32 (`nano-fp32`)

| compute units | max abs (worst clip) | rel RMS median | rel RMS worst | cosine worst | contract (max abs 1e-4) |
| --- | --- | --- | --- | --- | --- |
| CPU_ONLY | 1.8e-4 (es_419-1729) | 1.9e-6 | 3.1e-5 | 1.000000 | FAIL on 1 clip |
| CPU_AND_GPU | 4.2e-4 (es_419-1729) | 1.6e-6 | 6.9e-5 | 1.000000 | FAIL on 1 clip |
| CPU_AND_NE | 1.8e-4 (es_419-1729) | 1.9e-6 | 3.1e-5 | 1.000000 | FAIL on 1 clip |

CPU_AND_NE gives exactly the CPU numbers: the compute plan puts every op of a float32 model
on the CPU when the Neural Engine is allowed (the Neural Engine computes in float16 only).

### float16, all builds (rel RMS of `encoder_output`; contract: 1e-2 and cosine 0.9999 on every clip)

| build | CPU median / worst | GPU median / worst | NE median / worst | NE cosine worst |
| --- | --- | --- | --- | --- |
| plain + native | 0.0119 / 0.146 | 0.00209 / 0.0389 | 0.0632 / 0.271 | 0.9640 |
| maxabs + native | 0.0134 / 0.141 | 0.00204 / 0.109 | 0.0628 / 0.272 | 0.9631 |
| plain + precise (`nano-fp16`) | 0.0134 / 0.153 | 0.00201 / 0.0275 | 0.0233 / 0.201 | 0.9797 |
| maxabs + precise | 0.0151 / 0.195 | 0.00214 / 0.0752 | 0.0253 / 0.197 | 0.9804 |

No build passes the float16 tolerance on any compute unit; no output was non-finite. Per clip
(`nano-fp16`, rel RMS):

| clip | feature frames | CPU_ONLY | CPU_AND_GPU | CPU_AND_NE |
| --- | --- | --- | --- | --- |
| ar_eg-1672__row_000408 | 1002 | 0.00776 | 0.00141 | 0.00837 |
| ar_eg-1795__row_000336 | 2468 | 0.00804 | 0.00143 | 0.00748 |
| de_de-1756__row_000453 | 1002 | 0.00841 | 0.00149 | 0.0104 |
| de_de-1919__row_000298 | 2514 | 0.139 | 0.0121 | 0.146 |
| el_gr-1752__row_000511 | 1002 | 0.00836 | 0.00155 | 0.00804 |
| el_gr-1716__row_000235 | 2520 | 0.0089 | 0.0016 | 0.0295 |
| en_us-1671__row_000110 | 1002 | 0.00849 | 0.00156 | 0.0148 |
| en_us-1852__row_000300 | 2568 | 0.0105 | 0.00198 | 0.0131 |
| es_419-1664__row_000265 | 1002 | 0.0128 | 0.00191 | 0.00955 |
| es_419-1729__row_000047 | 2496 | 0.0784 | 0.0158 | 0.11 |
| fr_fr-1765__row_000184 | 996 | 0.00841 | 0.00152 | 0.00773 |
| fr_fr-1735__row_000425 | 2370 | 0.096 | 0.00233 | 0.122 |
| it_it-1694__row_000233 | 1002 | 0.0141 | 0.00242 | 0.0277 |
| it_it-1842__row_000443 | 2502 | 0.0264 | 0.00424 | 0.0252 |
| ja_jp-1744__row_000641 | 1002 | 0.0589 | 0.00809 | 0.0621 |
| ja_jp-1961__row_000592 | 2472 | 0.0952 | 0.0216 | 0.0371 |
| ko_kr-1679__row_000071 | 1002 | 0.153 | 0.0275 | 0.201 |
| ko_kr-1670__row_000138 | 2580 | 0.0259 | 0.00345 | 0.0362 |
| nl_nl-1689__row_000342 | 1002 | 0.00842 | 0.00173 | 0.021 |
| nl_nl-1937__row_000351 | 2370 | 0.00874 | 0.0017 | 0.0137 |
| pl_pl-1769__row_000040 | 1002 | 0.00898 | 0.00171 | 0.00959 |
| pl_pl-1735__row_000378 | 2448 | 0.00882 | 0.00152 | 0.0105 |
| pt_br-1797__row_000323 | 1002 | 0.014 | 0.00295 | 0.0348 |
| pt_br-1829__row_000739 | 2502 | 0.0362 | 0.00294 | 0.0214 |
| vi_vn-1675__row_000005 | 1002 | 0.0091 | 0.00179 | 0.0105 |
| vi_vn-1813__row_000347 | 2508 | 0.0157 | 0.00204 | 0.0301 |
| cmn_hans_cn-1972__row_000562 | 1000 | 0.0891 | 0.018 | 0.0862 |
| cmn_hans_cn-1759__row_000709 | 2502 | 0.076 | 0.0149 | 0.0426 |

### Why float32 misses 1e-4 on one clip

`work.nosync/venv/bin/python work.nosync/experiments/encoder-export/04_outliers.py <clip ids>`
(logs `logs/04_outliers.log`, `logs/04_outliers-es-de.log`), PyTorch on the CPU, max abs of
`encoder_output` on valid frames:

| clip | ref padded vs ref, float32 | ours vs ref, float32 | ours vs ref, float64 | ref float32 vs ref float64 |
| --- | --- | --- | --- | --- |
| es_419-1729__row_000047 | 8.8e-4 | 5.9e-4 | 6.6e-13 | 3.2e-4 |
| ja_jp-1961__row_000592 | 6.4e-5 | 7.5e-5 | 2.5e-13 | 3.2e-4 |
| de_de-1919__row_000298 | 3.2e-5 | 2.7e-5 | 1.2e-14 | 8.9e-5 |
| ko_kr-1679__row_000071 | 9.6e-6 | 6.6e-6 | 7.2e-14 | 5.7e-5 |

The forward pass is the reference function; the float32 differences are rounding, amplified
on some clips. On es_419-1729 the reference disagrees with itself by 8.8e-4 when the same clip
is only padded, and the error grows in the last four blocks (tap error relative to the tap's
largest value: about 1e-5 up to block 19, then 2.5e-4 to 6e-4).

### Float16: where the error comes from

Two observations, measured, not resolved:

1. **Some clips are ill-conditioned in any precision.** Rounding one kind of tensor to float16
   in an otherwise float32 PyTorch run already moves their output far more than the others'
   (`06_sensitivity.py`, log `logs/06_sensitivity.log`; rel RMS of `encoder_output`):

   | clip | round features only | round residual after each block | round weights | round subsampler conv outputs |
   | --- | --- | --- | --- | --- |
   | es_419-1729 | 0.0547 | 0.0038 | 0.0027 | 0.0075 |
   | ja_jp-1961 | 0.0058 | 0.0135 | 0.0025 | 0.0018 |
   | cmn_hans_cn-1759 | 0.0033 | 0.0074 | 0.0020 | 0.0011 |
   | ko_kr-1679 | 0.0021 | 0.0057 | 0.0018 | 0.0006 |
   | de_de-1919 | 0.0013 | 0.0021 | 0.0008 | 0.0018 |
   | most other clips | 3e-5 to 3e-4 | 7e-4 to 1.6e-3 | 3e-4 to 4e-4 | 4e-5 to 3e-4 |

   The same clips are the worst on every device in the Core ML float16 builds (per-clip table
   above). Their features are not unusual (max |feature| 5 to 33, as for the others).
2. **Layer by layer, per device** (taps builds, maxabs norm; rel RMS of the residual stream,
   median over 28 clips; logs `logs/check-fp16-maxabs-native-taps.log`,
   `logs/check-fp16-maxabs-precise-taps.log`, which also give max abs per tap):

   | tap | CPU native | GPU native | NE native | CPU precise | GPU precise | NE precise |
   | --- | --- | --- | --- | --- | --- | --- |
   | tap_subsampler | 0.00484 | 0.000333 | 0.0214 | 0.00483 | 0.000349 | 0.00554 |
   | tap_block_00 | 0.00261 | 0.000338 | 0.0109 | 0.00262 | 0.00034 | 0.00292 |
   | tap_block_04 | 0.00275 | 0.000555 | 0.0134 | 0.00261 | 0.000563 | 0.00375 |
   | tap_block_08 | 0.00493 | 0.000756 | 0.0215 | 0.004 | 0.000744 | 0.00486 |
   | tap_block_11 | 0.00591 | 0.000944 | 0.0205 | 0.00584 | 0.000859 | 0.00961 |
   | tap_block_12 | 0.015 | 0.00245 | 0.0784 | 0.0214 | 0.00255 | 0.0394 |
   | tap_block_18 | 0.0226 | 0.0044 | 0.0772 | 0.0273 | 0.00405 | 0.0565 |
   | tap_block_19 | 0.0247 | 0.00332 | 0.191 | 0.0295 | 0.00511 | 0.0476 |
   | tap_block_20 | 0.0142 | 0.00166 | 0.0817 | 0.0159 | 0.00207 | 0.0179 |
   | tap_block_23 | 0.0122 | 0.00149 | 0.0918 | 0.0134 | 0.002 | 0.016 |

   On the Neural Engine with native activations the error is already 0.021 after the
   subsampler; with precise activations it is 0.0055 there, about the CPU's float16 level, and
   stays 2 to 4 times lower through the stack. Every device shows a step at block 12 (x3 to x4);
   the Neural Engine with native activations also at block 19 (x2.5). The drop after block 19 is
   the very large channels (up to 875) starting to dominate the RMS. The CPU in float16 is
   worse than the GPU at every tap.

### "precise" activations are not exact, even in float32

`precise` replaces SiLU and sigmoid below x = -11 by `x / 59875` and `1 / 59875`. In float32
PyTorch this alone gives output rel RMS up to 4.3e-3 (es_419-1729) and max abs 0.025
(ja_jp-1961, es_419-1729): 0.5 % of the subsampler's SiLU inputs are below -11 (down to -300),
and 0.006 to 0.5 % elsewhere (logs `04_outliers*.log`, `pytest-3.log`). That is up to 40 % of
the float16 budget (1e-2) spent before any float16 rounding.

## Time

Per prediction of one 35 s window (3500 frames), 28 clips in one process per row; "steady" is
over predictions 2 to 28. Two runs of each variant, minutes apart (run 1 / run 2). **Indicative
only**: other engineers ran conversions and PyTorch jobs throughout (load average 30 to 41 on
18 cores); CPU numbers suffer most (the probe measured fp32 CPU at 245 ms on a quieter machine).

| variant | compute units | load s | first prediction ms | steady median ms | steady min ms |
| --- | --- | --- | --- | --- | --- |
| nano-fp32 | CPU_ONLY | 1.90 / 3.23 | 829 / 671 | 772.7 / 1014.3 | 631.9 / 637.1 |
| nano-fp32 | CPU_AND_GPU | 2.29 / 2.98 | 4941 / 7232 | 181.6 / 179.7 | 89.1 / 103.8 |
| nano-fp32 | CPU_AND_NE | 2.39 / 2.38 | 1812 / 2250 | 1057.1 / 979.8 | 574.8 / 659.1 |
| nano-fp16 | CPU_ONLY | 1.57 / 1.67 | 402 / 644 | 286.6 / 275.1 | 266.5 / 244.9 |
| nano-fp16 | CPU_AND_GPU | 1.54 / 1.13 | 3419 / 1122 | 52.5 / 43.0 | 45.0 / 36.0 |
| nano-fp16 | CPU_AND_NE | 22.60 / 24.72 | 91 / 108 | 79.4 / 134.6 | 79.1 / 93.5 |

Compile (mlpackage to mlmodelc): 0.3 to 0.9 s. Loading a float16 build for the Neural Engine
took 17 to 34 s in every run, also for builds loaded before. Other float16 builds, steady
median on the Neural Engine (run 1 / run 2): plain+native 55.6 / 94.0 ms, maxabs+native
74.4 / 76.8 ms, maxabs+precise 138.8 / 53.8 ms; on the GPU 22.7 to 66.0 ms. The spread between
runs is larger than the differences between builds, so no speed ranking of the variants is
possible from these runs.

## Where the ops run (compute plan)

From `MLComputePlan` (preferred device per op, constants excluded; table at the end of each
check log), the same in every run:

| build | CPU_ONLY | CPU_AND_GPU | CPU_AND_NE |
| --- | --- | --- | --- |
| nano-fp32 (2294 ops) | CPU: all | GPU: all | CPU: all, none on the NE |
| nano-fp16 (2692 ops) | CPU: all | GPU: all | NE: all |
| other fp16 builds (3311 ops maxabs+native, 3707 maxabs+precise, ...) | CPU: all | GPU: all | NE: all |

Every op type (`linear`, `conv`, `matmul`, `softmax`, `reduce_mean`, `rsqrt`, `exp`, `minimum`,
`real_div`, `reduce_max`, `abs`, `silu`, `sigmoid`, ...) is placed on the Neural Engine in the
float16 builds, so a CPU fallback does not explain the Neural Engine's error. The plan is Core
ML's estimate at load time, not a trace of the run.

## Memory

In a fresh process per compute unit, change from just before loading (`proc_pid_rusage`,
MiB, run 1; run 2 within 15 MiB):

| variant | compute units | footprint peak | footprint after run | resident after run |
| --- | --- | --- | --- | --- |
| nano-fp32 | CPU_ONLY | +240 | -8 | +1635 |
| nano-fp32 | CPU_AND_GPU | +382 | +382 | +11072 |
| nano-fp32 | CPU_AND_NE | +245 | -3 | +1645 |
| nano-fp16 | CPU_ONLY | +122 | -1 | +834 |
| nano-fp16 | CPU_AND_GPU | +258 | +258 | +5353 |
| nano-fp16 | CPU_AND_NE | +44 | +3 | +34 |

The physical footprint (what macOS and iOS charge the app) grows little: Core ML maps the
weights from the compiled model as clean file-backed pages, which the footprint excludes; the
resident size shows them once touched (CPU: +0.8 GB for fp16, +1.6 GB for fp32, against weights
of 0.68 and 1.3 GB). On the GPU the resident size grows by 5.4 GB (fp16) and 11 GB (fp32), far
more than the weights; it evidently counts GPU mappings of unified memory, possibly more than
once, and is not a measure of cost. On the Neural Engine neither figure moves much: the Neural
Engine's memory is not charged to the process in these counters. A device-level measurement
(Instruments, or `vmmap` totals) would be needed for an iPhone memory budget.

## Open problems

1. Float16 fails contract section 7 on every device (contract change 2). The worst clips are
   sensitive in float32 as well; whether the errors change transcripts is not known yet and
   needs end-to-end text parity with the decoder.
2. Neural Engine: median rel RMS 0.023 (precise) to 0.063 (native), worst 0.20 to 0.27. Precise
   activations cut the subsampler's error four-fold; steps at blocks 12 and 19 remain. Not
   investigated further, per the brief (a separate researcher owns it). The power-of-two weight
   rescaling seen in another port was not tried.
3. The plain norm squares residual values up to 875, and per-head q vectors with RMS down to
   1.1e-3 (squares 1.2e-6, below float16's normal range); in strict float16 arithmetic it would
   overflow or lose them. On all three devices it measured as good as or better than maxabs, so
   the devices apparently compute that reduction with more range than float16; this is not
   documented. `nano-fp16` uses plain on this measured basis; maxabs is the by-construction safe
   alternative (`--norm maxabs`).
4. maxabs is worse than plain on the GPU's worst clip (0.109 vs 0.039 with native activations).
   Not investigated.
5. Float32 tolerance (contract change 1).
6. Timings come from a heavily loaded machine; repeat on an idle one before quoting them.

## 2026-12-10: default recipes

`python -m ctk.export_encoder --model M --precision P` and `python -m ctk.export_decoder
--model M --precision P --kind K` now build the recommended recipe with no further options,
from the table in `conversion/ctk/recipes.py`; each flag (`--norm`, `--activation`,
`--ffn-scale`, `--qk-scale`, `--sub-scale`, `--ne-rewrite` / `--no-ne-rewrite`) overrides one
setting. The decoder's default folder is now `work.nosync/coreml/<model>-<precision>/` for
every build (no `-nerewrite` suffix).

| Model, precision | Encoder | Decoder |
| --- | --- | --- |
| nano, fp32 / 2b, fp32 | plain norm, native activations, no scales (the reference function) | plain |
| nano, fp16 | plain norm, `exact` activations, q/k scale 256 | `ne_rewrite` |
| 2b, fp16 | plain norm, `exact` activations, q/k scale 256, ffn scale 32 | `ne_rewrite` |

New exact option `sub_scale` (`--sub-scale`, default 1): the subsampler's linear layer runs
that many times larger and its output is multiplied back; it lowers the Neural Engine error
but is off by default (report 11, "Round 2"). The exporter writes `runtime` into
`config.json` (contract section 6) from the same table, and every package carries license
Apache-2.0, an author line, a one-line description and its export options in the
user-defined metadata. Measurements and the reasons for each choice:
`docs/research/11-precision-float16-ane.md`, "Round 2".
