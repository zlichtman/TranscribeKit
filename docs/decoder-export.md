# Decoder export (assignment B)

Nano only. Machine: M5 Pro, macOS 27.2.1, coremltools 9.0, shared with other engineers'
jobs, so every timing below is indicative (load averages 7 to 15 while measuring).
All commands run from the repo root with `HF_HUB_OFFLINE=1`; `PY=work.nosync/venv/bin/python`.

## Contract changes needed

1. **Stateful TextDecoder: one state, not two.** The contract's two states `self_keys` and
   `self_values` (`[L, 4, 512, 128]` each) cannot be loaded by the Core ML CPU backend on
   macOS 27.2 (error -14, details below). What works on CPU, GPU and Neural Engine is one
   state `self_cache [2L, 4, 512, 128]` float16: row `l` is layer `l`'s keys (after `k_norm`
   and the rotary embedding), row `L + l` its values. It must be rank 4: the same state as
   `[2, L, 4, 512, 128]` loads on CPU and GPU but not on the Neural Engine.
2. **No float32 stateful build.** Core ML states are float16 only (coremltools 9.0:
   "State only support fp16 dtype"). `--precision fp32 --kind stateful` is an error.
3. **File names and default kind.** The brief says `TextDecoder.mlpackage` is the stateful
   one when both exist. The measurements say the explicit kind is as fast or faster on every
   compute unit and is the only one with 28/28 texts on every unit, so I kept
   `TextDecoder.mlpackage` = explicit and saved the stateful one as
   `TextDecoder-stateful.mlpackage`. `config.json` (written by the encoder engineer) should
   say `"decoder": {"kind": "explicit", ...}`; the contract's example says `"stateful"`.
4. **dtype of the explicit cache.** The contract leaves it open. Built as: `self_keys`,
   `self_values`, `new_keys`, `new_values` are float16 in float16 builds and float32 in
   float32 builds, like `cross_keys`. Swift only copies their bytes (new slot into the
   cache), it never interprets them.
5. **fp16 text tolerance.** "Text equal on all 28 clips" fails once for the fp16 stateful
   decoder on CPU: clip `cmn_hans_cn-1759__row_000709` ends a clause with "," instead of
   "。". The reference's own logits at that step are 14.958 for "。" and 14.957 for ","
   (margin 0.001), so any float16 build can flip it. The contract may want to state how
   near-ties are judged.

## Status

Done. Everything in the assignment is built and measured; open problems are listed at the
end. History:

- 2026-12-09: first engineer left an untested draft of `decoder.py` and toy experiments.
- 2026-12-10: draft reviewed (math correct; RMSNorm rewritten), tests written and passing,
  export written, both kinds built in float32/float16 where possible, checked on CPU, GPU
  and Neural Engine, latency measured from Python and from Swift, load failure of stateful
  models on CPU bisected and worked around.

## What was built

Files: `conversion/ctk/decoder.py`, `conversion/ctk/export_decoder.py`,
`conversion/tests/test_decoder.py`, this report. Scratch:
`work.nosync/experiments/decoder-export/` (numbered experiment scripts, `bench_decoder.swift`,
`bench_all.sh`, `summarize.py`, `results/` and `results-trial1/` JSON, `out/` builds,
`archive-two-states/` = the code of the earlier two-state stateful design).

Models (in `work.nosync/coreml/`):

| Variant | Files | Size |
| --- | --- | --- |
| `nano-fp32` | `CrossKV.mlpackage`, `TextDecoder.mlpackage` (explicit) | 35 MB, 289 MB |
| `nano-fp16` | `CrossKV.mlpackage`, `TextDecoder.mlpackage` (explicit), `TextDecoder-stateful.mlpackage` | 18 MB, 144 MB, 144 MB |

Commands:

```
$PY -m ctk.export_decoder --precision fp32 --kind explicit
$PY -m ctk.export_decoder --precision fp16 --kind explicit
$PY -m ctk.export_decoder --precision fp16 --kind stateful
$PY -m ctk.export_decoder --precision fp32 --kind stateful   # error: states are float16 only
# checks (add --units cpu|gpu|ne to restrict):
$PY -m ctk.export_decoder --precision fp32 --kind explicit --check-only
$PY -m ctk.export_decoder --precision fp16 --kind explicit --check-only
$PY -m ctk.export_decoder --precision fp16 --kind stateful --check-only
# one-frame cross-input variants, for the cost of passing cross_keys/values:
$PY -m ctk.export_decoder --precision fp16 --kind explicit --dummy-cross --out work.nosync/experiments/decoder-export/out/dummy-fp16-explicit --check
```

Each conversion takes 1 to 5 s. Deployment target iOS 18 / macOS 15, ML program.

### `ctk/decoder.py`

Built from a loaded reference model, sharing its weight tensors; no `transformers` code on
the forward path.

- `CrossKV`: `encoder_output [1, S, D]` -> `cross_keys`, `cross_values [L, 8, S, 128]`
  (projector, then per layer `k_norm(k_proj)` and `v_proj`).
- `TextDecoderStep` (explicit): one token, its position, the cache, the cross tensors and
  the encoder mask -> `logits [1, 16384]`, `new_keys`, `new_values [L, 4, 1, 128]`. The
  rotary table (512 rows, computed as the reference does) and both masks are built inside
  from `position`. Attention runs over the 512 cache slots plus the token's own key (513
  scores); slots at and after `position` are masked, so what the caller left there does
  not matter.
- `StatefulTextDecoderStep`: the same step over the buffer `self_cache [2L, 4, 512, 128]`.
- `rms_norm`: the reference's RMSNorm, computed on `y = x / max|x|` with the epsilon scaled
  to match. This is the same number (tests: logits within 3e-5 of the reference in
  float32) but safe in float16: the decoder's residual stream reaches |x| = 924 on Nano
  (`02_ranges.py` over all 28 clips, output in `out/02_ranges.txt`), and 924^2 overflows
  float16; the sum of squares reaches 1.8e6. The reference's epsilon, 2.44e-10, is not
  representable in float16, so the epsilon term is written so that each factor is a
  normal float16 number, and `max|x|` is floored at 2^-14 so that an all-zero vector (for
  example a zero-padded encoder frame in CrossKV) gives 0, not NaN. Squares are `y * y`,
  not `pow`.
- `run_reference`, `ReferenceCase`: the reference's run of one clip (encoder, then greedy
  `generate` with logits and cache), used by the tests and the checks.
- `explicit_step_fn`, `stateful_step_fn`, `teacher_forced_logits`, `greedy_decode`: the
  plain greedy loop of contract section 3 over any step function (PyTorch or Core ML).
  `max_length` counts the prompt, as in the reference: with `max_length = 7` one token is
  generated, and a prompt that already fills it is a `ValueError` (the reference raises
  too).

### How the state update is done, and why

Experiments (scripts in `work.nosync/experiments/decoder-export/`):

| Experiment | Result |
| --- | --- |
| `13_toy_minimal.py`, `14_state_load_matrix.py`: coremltools-guide accumulator (`state.add_(x)`, output from the state) | converts; does **not** load (error -14) on any compute unit, any target (iOS 18, iOS 26), any compute precision. Same from Swift (`load_stateful.swift`). A float32 state does not convert. |
| `15_state_mil_builder.py`: MIL builder, no PyTorch | read-only state loads; read + write does not. |
| `18_state_cpu_bisect.py` (CPU only) | loads: one state written once with nothing read after; fails: two states (even if both are written last), any read of a state after a write, the accumulator. |
| Two-state decoder, `slice` form (`cache[l, :, p:p+1] = k`, 8 `slice_update`s at a dynamic index) | loads on GPU and NE, not CPU. On NE the 8 slice updates and state reads/writes fall back to the CPU: compute plan CPU 44 ops with 53% of the estimated cost; step 10.7 ms from Python. 28/28 texts on GPU and NE. |
| Two-state decoder, `blend` form (`cache * (1 - onehot) + k * onehot`, written once at the end) | loads on GPU and NE, not CPU. On NE everything but 12 integer/mask ops runs on the NE (99% of cost); step 5.2 ms from Python. 28/28 texts on GPU and NE. |
| One state `[2, L, 4, 512, 128]`, blend | loads on CPU and GPU, not NE. |
| **One state `[2L, 4, 512, 128]`, blend (final)** | **loads on CPU, GPU and NE.** |

So the final stateful step attends, in each layer, over
`cache[l] * (1 - onehot) + key * onehot` (exact, `onehot` is 0 or 1) and writes the whole
blended cache back once at the end of the call. The slice form is not kept (it cannot run
on CPU and is slower on NE); its code is in `archive-two-states/`, and its results in
`results-trial1/`. Note the error -14 is raised at load time, and coremltools only warns
("You will not be able to run predict()"); a model that converted is not necessarily a
model that loads.

## Parity

### PyTorch (`tests/test_decoder.py`)

`$PY -m pytest conversion/tests/test_decoder.py -s` : **47 passed** (110 s). Six clips (ar,
zh, ja, en, de, ko) in both modes, explicit and stateful step:

- CrossKV vs the reference's cached cross keys/values: max abs 1.9e-6 (keys) and 0
  (values), with zeros or random garbage in the padded frames.
- Teacher-forced logits along the reference's greedy path: max abs **2.96e-5** over all
  12 cases (contract tolerance 1e-3), argmax equal at every step.
- Greedy loop vs `model.generate`: token for token on all 12 cases, both kinds.
- Token limit: `max_length` 7, 8, 12, 20 on the reference and in the loop give the same
  tokens; `max_length = 6` (prompt length) raises in both.
- Padding: logits with 438 frames (zeros or garbage after the valid ones, masked) vs the
  valid frames alone: max abs difference 0.

### Core ML, through coremltools

`results/*.json`, tables by `$PY work.nosync/experiments/decoder-export/summarize.py`.
Teacher-forced on 6 clips (359 steps in verbatim mode), greedy text on all 28 clips in
verbatim mode, reference encoder outputs padded to 438 frames.

| Build | Unit | Logits max abs | Argmax equal | cross K / V max abs | Text equal | Tokens equal |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 explicit | CPU | 2.86e-5 | 359/359 | 1.3e-5 / 4.2e-5 | 28/28 | 28/28 |
| fp32 explicit | GPU | 2.86e-5 | 359/359 | 1.4e-6 / 0 | 28/28 | 28/28 |
| fp32 explicit | NE (runs on CPU) | 2.86e-5 | 359/359 | 1.3e-5 / 4.2e-5 | 28/28 | 28/28 |
| fp16 explicit | CPU | 0.212 | 359/359 | 0.067 / 0.278 | 28/28 | 28/28 |
| fp16 explicit | GPU | 0.0233 | 359/359 | 0.0073 / 0.018 | 28/28 | 28/28 |
| fp16 explicit | NE | 0.263 | 359/359 | 0.354 / 0.018 | 28/28 | 28/28 |
| fp16 stateful | CPU | 0.200 | 359/359 | 0.067 / 0.278 | **27/28** | 27/28 |
| fp16 stateful | GPU | 0.0321 | 359/359 | 0.0073 / 0.018 | 28/28 | 28/28 |
| fp16 stateful | NE | 0.258 | 359/359 | 0.354 / 0.018 | 28/28 | 28/28 |

The float32 builds meet the contract (1e-3); every float16 build meets "argmax equal at
every step". The one text failure is the near-tie described in "Contract changes needed".
float16 error is about 10 times larger on CPU and NE than on GPU; on NE most of the CrossKV
error is in the keys (`k_norm` output, values up to about 11).

## Latency

### Per step, from Swift (the numbers the runtime will see)

`bench_decoder.swift` loads a compiled model, allocates every input once, runs 10 warm-up
steps then 100 steps (positions 0 to 99), and reports the median time of `prediction`; the
explicit kind also copies the new slot into its cache after each step (not timed). Compiled
with `xcrun coremlcompiler compile <pkg> <dir>`, run as
`work.nosync/experiments/decoder-export/bench_all.sh <binary> <dir>`; output in
`out/bench_swift.txt` (3 runs each) and `out/bench_swift_repeat.txt` (5 interleaved runs).

| Build | CPU only | CPU + GPU | CPU + NE |
| --- | --- | --- | --- |
| fp32 explicit | 8.7 to 9.5 ms | 7.1 to 9.3 ms | 8.0 to 8.2 ms (runs on CPU) |
| fp16 explicit | **1.84 to 1.89 ms** (2.0 to 4.5 in the busier repeat) | 8.8 to 9.1 ms | 2.9 ms (4.8 in the busier repeat) |
| fp16 stateful | 2.9 to 4.9 ms (5.0 to 5.9 repeat) | 9.5 to 10.0 ms | 3.0 to 4.9 ms (4.8 to 5.0 repeat) |

In every interleaved pair the explicit kind is as fast or faster than the stateful one:
the blend rewrites the whole 4 MB cache each step, the explicit kind returns 32 KB.
First load on the Neural Engine compiles the model: 3 to 20 s here (82 s once while the
machine was busy); later loads 0.1 s.

### From Python (coremltools `predict`, includes converting numpy inputs every call)

| Build | CPU only | CPU + GPU | CPU + NE |
| --- | --- | --- | --- |
| fp32 explicit, step | 5.3 ms | 7.3 ms | 4.9 ms |
| fp16 explicit, step | 5.5 ms | 17.1 ms | 7.3 ms |
| fp16 stateful, step | 6.8 ms | 12.6 to 21.5 ms | 5.2 to 5.4 ms |
| CrossKV fp32 | 18.9 ms | 6.0 ms | 13.4 ms (CPU) |
| CrossKV fp16 | 9.3 ms | 6.1 ms | 4.6 to 5.8 ms |

CrossKV runs once per 35 s chunk, so it costs well under 1% of a decode.

### Cost of passing cross_keys and cross_values as inputs

Compared with builds whose `cross_keys`/`cross_values` inputs are one frame long
(`--dummy-cross`; the attention over 438 frames is a negligible share of the compute):

| | full (438 frames) | dummy (1 frame) | cost per step |
| --- | --- | --- | --- |
| Swift, fp16 explicit, CPU | 1.84 to 1.89 ms | 1.93 to 2.00 ms | none measurable |
| Swift, fp16 explicit, NE | 2.89 to 2.95 ms | 2.48 to 2.49 ms | about 0.4 ms |
| Swift, fp16 explicit, GPU | 8.85 to 9.07 ms | 8.51 to 10.77 ms | lost in noise |
| Swift, fp32 explicit, CPU | 8.67 to 9.49 ms | 7.99 to 8.14 ms | about 0.6 ms |
| Python, fp16 explicit, CPU / GPU / NE | 5.5 / 17.1 / 7.3 ms | 2.7 / 10.0 / 3.9 ms | 2.8 / 7.1 / 3.4 ms |

From Swift, with the arrays reused across calls, the cost is at most about 0.4 to 0.6 ms
per step (15% on the NE, nothing on CPU fp16). They do not need to move into state for a
CPU decoder; for a NE decoder it would save about 0.4 ms per step, but a second state
cannot be loaded on the CPU backend (see above), so it would have to share `self_cache`.
From Python the conversion of 7 MB of numpy per call dominates; do not use Python timings
to choose.

## Where the ops run (MLComputePlan)

From `coremltools.models.compute_plan.MLComputePlan` on the compiled model, preferred
device per op (const ops excluded), with the share of estimated cost:

| Build | CPU only | CPU + GPU | CPU + NE |
| --- | --- | --- | --- |
| CrossKV fp16 | CPU 84 | GPU 84 | NE 84 |
| fp32 explicit | CPU 570 | GPU 570 | CPU 570 (NE takes no float32) |
| fp16 explicit | CPU 574 | GPU 574 | NE 563 (99%), CPU 11 (1%) |
| fp16 stateful | CPU 595 | GPU 595 | NE 583 (99%), CPU 12 (1%) |

The ops left on the CPU in the NE builds are the integer ones: the token embedding
`gather` with its negative-index handling (`greater_equal`, `add`, `select`), the mask
comparisons (`less`/`less_equal`/`equal`), five `cast`s and one `slice_by_index`.

## Recommendation

- **Kind: explicit.** It is as fast or faster than the stateful kind on every compute unit,
  gets 28/28 texts on every unit, works in float32, and needs no state support (which on
  macOS 27.2 is fragile: see the experiments). Keep the stateful build for measurements
  on iOS and later OS releases.
- **Compute units on a Mac: CPU only for the TextDecoder, float16 build** (1.8 to 1.9 ms
  per step from Swift when the machine is quiet, about 0.2 s for a 100-token transcript,
  0.1 to 0.3 s to load, no Neural Engine compile, leaves GPU and NE to the encoder). The
  NE (2.9 ms) is the alternative if the CPU is busy; the GPU (9 ms) is the slowest because
  each step is about 570 small ops. If exactness matters more than speed, the float32
  explicit build on CPU (8.7 ms per step) matches the reference to 3e-5.
- **CrossKV:** GPU or NE (5 to 6 ms), once per chunk; it matters little.
- **A Neural Engine decoder would need:** (1) the cross-key precision looked at (CrossKV
  keys err by up to 0.35 on NE against 0.007 on GPU; the logits still pick the same
  token); (2) the integer ops moved out of the graph (pass the token embedding row or a
  one-hot, and the masks/rotary rows as float inputs) so the whole step stays on the NE
  with no CPU round trip; (3) the first-load compile (3 to 80 s) done once and cached;
  (4) if stateful, the single-state blend form used here.

## Open problems

1. Core ML states on macOS 27.2: a program that writes two states, or reads a state after
   writing it, fails to load on the CPU backend with error -14 (the coremltools guide's own
   accumulator fails). Worked around; worth a Feedback report to Apple and a re-test on
   each OS release and on iOS.
2. fp16 near-ties (the one Chinese clip, margin 0.001): the contract's fp16 text criterion
   cannot be guaranteed by any float16 build.
3. fp16 error on CPU and NE is about 10 times that on GPU (logits max abs 0.2 to 0.26 vs
   0.023). Not narrowed down further here; the RMSNorm rewrite removed the overflow, the
   rest is float16 arithmetic on a residual stream of magnitude up to 924 (float16 spacing
   0.5 there).
4. All timings were taken on a shared machine (load averages 7 to 15); the same build
   varied by up to a factor of 2 between runs. Repeat on a quiet machine and on an iPhone
   before fixing defaults.
5. The 2B model was not converted (Nano only this round); `export_decoder.py` takes
   `--model 2b` but has not been run on it.
6. One command early on (`python -` ad hoc inspection) ran without `HF_HUB_OFFLINE=1` and
   let `huggingface_hub` re-check the Nano snapshot files online; nothing was uploaded.

## Review

Independent review, 2026-12-10. Status: done. Scratch scripts and outputs: `work.nosync/experiments/decoder-review/`.

### Reproduced

- `HF_HUB_OFFLINE=1 $PY -m pytest conversion/tests/test_decoder.py -s -q`: 47 passed (112 s);
  logits max abs 2.96e-5, cross keys 1.91e-6 / values 0, padded vs unpadded 0. Same as
  reported. Output: `out/pytest_before.txt`.
- Model I/O (`ct.utils.load_spec`): float32 builds have float32 `self_keys`, `self_values`,
  `new_keys`, `new_values`, `cross_*`, `encoder_output`; float16 builds have float16 ones;
  `logits` and `encoder_mask` are float32 and `input_ids`/`position` int32 in both; the
  stateful build has one state `self_cache [8, 4, 512, 128]` float16. Matches contract 2.3.

### PyTorch module, clips the engineer did not use

`$PY work.nosync/experiments/decoder-review/r1_torch_attacks.py all` (output `out/r1.txt`).
Six clips (`en_us-1852` and `el_gr-1716`, the two longest the engineer did not use,
`cmn_hans_cn-1759`, `ja_jp-1744`, `ar_eg-1795`, `vi_vn-1813`), each in verbatim, clean and
verbatim with `<|unklang|>` (18 cases), both step kinds:

- cross keys max abs 1.9e-6, values 0; teacher-forced logits max abs 3.6e-5; argmax equal at
  every step; greedy loop equal to `generate` token for token in all 18 cases.
- 1 valid encoder frame (960 samples of `en_us-1852`, 12 tokens): logits 2.1e-5, tokens equal.
- 438 valid frames (`en_us-1852` + `en_us-1671` cut to 560,000 samples, 101 tokens): 2.1e-5,
  tokens equal. No bundled clip reaches 438 frames (the longest has 323), so this was untested.
- Position 511: a 512-token sequence (the 438-frame clip's tokens, then random ids) through
  the reference's teacher-forced forward and through the step: max abs 5.5e-5 over all 512
  positions, 2.2e-5 at position 511, argmax equal.
- Stateful module reused without `reset`: clip `el_gr-1716` decoded on the buffer left by
  `en_us-1852` (71 stale slots) gives the same logits as on a fresh buffer (max abs 0).

### Near-ties in the reference (question 3b)

`$PY work.nosync/experiments/decoder-review/near_ties.py work.nosync/parity/nano`
(output `out/near_ties.txt`), over the 56 parity dumps (4,100 steps). The dumps' tokens and
logits equal the engineer's own reference cache for the near-tie clip (max abs 0).

| Case | Step (position) | Top two reference logits | Margin |
| --- | --- | --- | --- |
| `cmn_hans_cn-1759__row_000709__verbatim` | 61 (66) | "。" 14.9581, "," 14.9575 | 0.0006 |
| `cmn_hans_cn-1759__row_000709__clean` | 61 (66) | "," 14.9595, "。" 14.9586 | 0.0009 |
| `el_gr-1716__row_000235__verbatim` | 93 (98) | "▁το" 19.3236, "▁τον" 19.2935 | 0.030 |
| `el_gr-1716__row_000235__clean` | 93 (98) | "▁το" 19.3364, "▁τον" 19.3072 | 0.029 |
| `fr_fr-1735__row_000425__clean` | 105 (110) | "▁avec" 13.2103, "▁à" 13.1795 | 0.031 |
| `en_us-1852__row_000300__clean` | 64 (69) | "2" 18.5303, "2." 18.4963 | 0.034 |

Six steps of 4,100 have a margin of 0.05 or less; two of them (the Chinese clip, one per
mode) are below 0.01. The report's "14.958 / 14.957" is confirmed for verbatim mode (exact:
14.958084 and 14.957492); in clean mode the order is the other way round. The contract
counts one such step; there are two below 0.01 and four more below 0.05, and (below) a
float16 build does flip one of the 0.034 ones, so "within about 0.01" is too tight a
description of what float16 can flip.

### Core ML builds, clips the engineer did not use, clean mode, edges

`work.nosync/experiments/decoder-review/run_r3.sh` (runs `r3_coreml_attacks.py` on each
saved build and unit; output `out/r3_all.txt`, `out/r3-fp16-stateful-cpu.txt`, tokens in
`out/r3-*.json`). The 20 review cases are the 18 above plus the 1-frame and 438-frame
cases (1,859 teacher-forced steps). "Clean 28" is greedy decoding of all 28 clips in clean
mode against the parity dumps' clean tokens.

| Build | Unit | Logits max abs (20 cases) | Argmax equal | Greedy tokens equal | Clean 28 | Position 511 max abs |
| --- | --- | --- | --- | --- | --- | --- |
| fp32 explicit | CPU | 3.3e-5 | 1859/1859 | 20/20 | 28/28 | 1.8e-5 |
| fp32 explicit | GPU | 3.6e-5 | 1859/1859 | 20/20 | 28/28 | 2.1e-5 |
| fp32 explicit | NE | 3.3e-5 | 1859/1859 | 20/20 | 28/28 | 1.8e-5 |
| fp16 explicit | CPU | 0.253 | 1859/1859 | 20/20 | 28/28 | 0.154 |
| fp16 explicit | GPU | 0.032 | 1859/1859 | 20/20 | 28/28 | 0.013 |
| fp16 explicit | NE | **0.438** | 1858/1859 | 19/20 | **27/28** | 0.159 |
| fp16 stateful | CPU | 0.265 | 1857/1859 | 18/20 | **27/28** | 0.144 |
| fp16 stateful | GPU | 0.034 | 1859/1859 | 20/20 | 28/28 | 0.016 |
| fp16 stateful | NE | 0.422 | 1858/1859 | 19/20 | **27/28** | 0.160 |

- Every logit and every CrossKV output is finite on every unit, including the longest
  bundled clips and the 35 s, 438-frame case (largest |logit| 42.4); no float16 overflow.
- Text failures, all at reference near-ties: the NE builds (both kinds) flip
  `cmn_hans_cn-1759` clean at step 61 (margin 0.0009); the stateful CPU build flips
  `cmn_hans_cn-1759` verbatim at step 61 (margin 0.0006, as the engineer reported) and
  **`en_us-1852` clean at step 64 ("2." instead of "2", margin 0.034)**. So a float16 build
  can flip a step whose reference margin is 0.034, not only "about 0.01".
- Both kinds, clean mode, all 28 clips: identical tokens on GPU (28/28) and NE (28/28), not
  on CPU (27/28: `en_us-1852` clean differs). The two kinds are different float16 graphs
  with different rounding; they are not interchangeable bit for bit.
- The engineer's claim "fp16 explicit NE 28/28 texts" holds for verbatim mode only.
- Position 511 (the 512-token sequence of r1) runs on every build; argmax at all 512
  positions equal in float32, 509 to 512 of 512 in float16 (the random tail makes ties).
- Stateful state reuse (`r3`, NE, GPU and CPU builds): clip B (`ja_jp-1744`, 31 tokens)
  decoded on the state left by clip A (`el_gr-1716`, 176 slots written) gives logits
  **bit-equal** to B on a fresh state, and decoding B a second time on the same state is
  bit-equal again. Stale slots after `position` are invisible, as the masking intends. What
  happens: `make_state()` returns zeros; each call blends slot `position` and writes the
  whole state back; slots after `position` keep clip A's values but get `-1e4` in the
  scores and an exact 0 after the softmax.

### Where the float16 error enters (question 3a)

Method: float16 Core ML models with extra outputs at every intermediate ("taps"), compared
with PyTorch float32 run on the same float16-rounded inputs, so each number is what the
float16 graph adds by itself. The step is fed the float32 cache and cross tensors (rounded
to float16) at every position of three clips (`ko_kr-1670`, `ja_jp-1961`, `cmn_hans_cn-1759`,
verbatim), so no error is carried from step to step. Script
`work.nosync/experiments/decoder-review/r2_fp16_taps.py <silu> <qk scale> <o/down scale>`,
results `out/taps-*.json` (`show_taps.py` prints one); single ops in isolation:
`r4_norm_variants.py` (`out/r4.txt`); weight statistics `out/weight_stats.txt`; the CrossKV
scaling test `r5_scaled_kproj.py` (`out/r5.txt`, all 28 clips). Relative RMS error (max over
steps), baseline build:

| Tap | CPU | GPU | NE |
| --- | --- | --- | --- |
| CrossKV projector output | 4.1e-3 | 2.1e-4 | 3.3e-4 |
| CrossKV k_proj output, layer 0 | 3.4e-3 | 2.4e-4 | **3.0e-3** |
| CrossKV k_norm output (cross keys), max abs | 0.059 | 0.006 | **0.35** |
| CrossKV v_proj output (cross values) | 4.4e-3 | 1.7e-4 | 3.4e-4 |
| Step, layer 0 query after q_norm and rotary | 5.3e-3 | 5.6e-4 | **0.051** (layer 1: 0.075) |
| Step, layer 0 MLP gate / after SiLU | 7.1e-3 / 1.0e-2 | 8.4e-4 / 1.3e-3 | 1.1e-2 / **1.8e-2** |
| Step, logits (max abs) | 1.3e-2 (0.20) | 1.5e-3 (0.026) | 9.5e-3 (0.13) |

- **CPU: in every matrix multiplication, from the first one.** The projector alone (one
  768-to-1024 linear, nothing before it) has relative error 4.0e-3 on the CPU against
  4e-7 on the GPU when run in isolation (`r4`), and k_proj and v_proj the same; the norms,
  softmax and SiLU add little on top. The CPU's float16 matmul is ten times less exact than
  the GPU's (consistent with float16 accumulation). No rewrite of the graph changes that;
  only float32 compute does (the float32 build: 3e-5, but 4.5 times slower per step).
- **Neural Engine: in the projections with small weights, and in SiLU.** The matmuls whose
  weights are large (projector, v_proj, gate/up: median 0.07 to 0.14) are as exact on the NE
  as on the GPU. The ones with small weights (q_proj, k_proj, o_proj, down_proj and the
  embedding: median 1.5e-3, 2% of them below float16's smallest normal number) lose about
  ten times more: CrossKV k_proj 3.0e-3 against v_proj 3.4e-4 on the same input. The NE
  apparently loses products that fall in float16's subnormal range. The per-head RMSNorm
  that follows (`k_norm`, `q_norm`) is not the cause: it passes the relative error through,
  and in isolation it is as exact on the NE as elsewhere. SiLU on the NE turns gate error
  1.1e-2 into 1.8e-2.
- **Test of the cause:** multiplying the k_proj weights by 2^s (exact, and cancelled by
  `k_norm`) cuts the NE cross-key error on all 28 clips from max abs 0.425 / relative
  7.1e-3 to 0.023 / 7.2e-4 (s = 4) and 0.017 / 6.6e-4 (s = 8 or 10), below the CPU's 0.076
  and close to the GPU's 0.009. CPU and GPU results do not change at all.
- **The rewrite, measured in the step** (logits max abs / relative RMS on the NE, same
  three clips; CPU and GPU change within noise in every variant):

  | Variant | NE logits |
  | --- | --- |
  | baseline | 0.134 / 9.5e-3 |
  | SiLU from `exp` only | 0.103 / 5.2e-3 |
  | q/k weights x256 only | 0.102 / 8.8e-3 |
  | q/k weights x256 + SiLU from `exp` | 0.064 / 3.1e-3 |
  | + o_proj/down_proj weights x16, output x1/16 | 0.049 / 2.0e-3 |
  | + o_proj/down_proj weights x64 | overflow (logits off by 16) |

  The o_proj/down_proj scaling gains little and has to multiply the output back: the MLP
  output reaches 839 on Nano, so x16 leaves only a factor 5 of headroom below float16's
  65504 and x64 overflows. It is not worth the risk (the 2B model's residual stream is
  larger). The SiLU form of the encoder, `x / (1 + exp(clip(-x, max 11)))`, moves the
  float32 logits by 1.3e-3 in the decoder (the gate reaches -35; above the contract's 1e-3),
  so the option uses `x * exp(min(x, 0)) / (1 + exp(-|x|))` instead: exact in float32, no
  overflow possible, and as good on the NE (0.067 / 3.2e-3 against 0.064 / 3.1e-3).

### The rewrite as an export option: `--ne-rewrite`

`ctk.decoder` modules take `ne_rewrite=True`: q_proj/k_proj weights (self-attention
query and key, cross-attention query, CrossKV key) times 256, with the per-head RMSNorm's
epsilon times 256^2 so that the function is exactly the same (without that, the float32
cross keys moved by 3e-5: the epsilon matters for small per-head vectors), and SiLU as
`x * exp(min(x, 0)) / (1 + exp(-|x|))`. Built with
`$PY -m ctk.export_decoder --precision fp16 --kind explicit|stateful --ne-rewrite`
(default folder `work.nosync/coreml/nano-fp16-nerewrite/`, so it never replaces the default
build). Checked with `--check-only --out work.nosync/coreml/nano-fp16-nerewrite` and r3
(`work.nosync/experiments/decoder-review/run_rewrite.sh`, output `out/rewrite_checks.txt`).
In float32 PyTorch it matches the reference to 2.9e-5 (new test `test_ne_rewrite_matches_reference`).

| Build (fp16) | Unit | Logits max abs, 6 clips / 20 review cases | Cross keys max abs | Text: verbatim 28 + clean 28 |
| --- | --- | --- | --- | --- |
| explicit | NE | 0.263 / 0.438 | 0.354 | 28 + 27 |
| explicit, `--ne-rewrite` | NE | **0.065 / 0.069** | **0.017** | 27 + 28 |
| stateful | NE | 0.258 / 0.422 | 0.354 | 28 + 27 |
| stateful, `--ne-rewrite` | NE | **0.070 / 0.073** | **0.017** | 27 + 28 |
| explicit | CPU | 0.212 / 0.253 | 0.067 | 28 + 28 |
| explicit, `--ne-rewrite` | CPU | 0.212 / 0.236 | 0.067 | 27 + 27 |
| explicit | GPU | 0.023 / 0.032 | 0.007 | 28 + 28 |
| explicit, `--ne-rewrite` | GPU | 0.030 / 0.031 | 0.007 | 27 + 27 |

On the Neural Engine the rewrite divides the logits error by about 4 and the cross-key
error by 20, which brings the NE to within a factor 2 to 3 of the GPU and 3 times better
than the CPU. The text counts do not separate the builds: every miss, with or without the
rewrite, on every unit, is at one of three reference near-ties (`cmn_hans_cn-1759` step 61
in either mode, margins 0.0006 and 0.0009, and `en_us-1852` clean step 64, margin 0.034);
which of them flips changes with any change of float16 rounding. It does not help the
CPU or the GPU (their error is in the matmul accumulation), so it stays an option, not the
default; the default build and its Swift CPU recommendation are unchanged. Op counts: 602
instead of 574 (explicit), 623 instead of 595 (stateful); on the NE still all but 11/12
integer ops on the NE. Speed: see the latency section below.

### Re-running the report's commands

- `--check-only` for fp32 explicit, fp16 explicit and fp16 stateful on CPU, GPU and NE
  (`work.nosync/experiments/decoder-review/run_checks.sh`, output `out/checks_rerun.txt`;
  the engineer's JSON kept in `out/results-engineer/`): every parity number of the table
  "Core ML, through coremltools" reproduced exactly (logits 2.86e-5 / 0.212 / 0.0233 /
  0.263 / 0.200 / 0.0321 / 0.258, cross K/V, 359/359, texts 28/28 except fp16 stateful CPU
  27/28 on `cmn_hans_cn-1759`). The compute plans reproduced exactly (CPU 570/574/595 ops;
  NE 563 + 11 CPU explicit, 583 + 12 CPU stateful; fp32 on "NE" runs entirely on the CPU).
- Python-side timings did **not** reproduce (they never will to better than a factor 2 on
  a shared machine): fp32 explicit step 4.4 ms on every unit (report 4.9 to 7.3), fp16
  explicit CPU 3.4 (5.5), GPU 11.9 (17.1), NE 3.5 (7.3), stateful NE 3.1 (5.2). As the
  report says, do not choose from them.
- The saved default fp16 models are what the committed code builds: rebuilt from the
  current `ctk.decoder` (after this review's edits, which leave the default path
  unchanged) into `out/rebuild-fp16/`, CrossKV and both decoders give bit-identical
  outputs to `work.nosync/coreml/nano-fp16/` along `ja_jp-1961` on the CPU.

### Latency from Swift, re-measured

The engineer's bench binary and compiled models were not on disk any more, so I rebuilt them
from `bench_decoder.swift` (`swiftc -O`) and `xcrun coremlcompiler compile`, into
`work.nosync/experiments/decoder-review/out/`. `bench_interleaved.sh 5`: five rounds, each
running every build on every unit (100 steps after 10 warm-up), so load hits all builds
alike; load averages 4.6 to 6.0 (quieter than the engineer's 7 to 15). Output
`out/bench_swift.txt`. Median of the five per-run medians (range):

| Build | CPU only | CPU + GPU | CPU + NE |
| --- | --- | --- | --- |
| fp32 explicit | 4.03 (3.69 to 6.32) | 5.39 (4.64 to 6.60) | 4.15 (runs on CPU) |
| fp16 explicit | **1.58** (1.50 to 1.67) | 8.78 (8.70 to 9.80) | **1.78** (1.76 to 1.80) |
| fp16 explicit, `--ne-rewrite` | 1.58 (1.49 to 2.85) | 8.81 (7.97 to 10.03) | 1.81 (1.78 to 2.55) |
| fp16 stateful | 2.15 (1.99 to 4.07) | 10.34 (9.18 to 10.77) | 1.82 (1.78 to 2.34) |
| fp16 stateful, `--ne-rewrite` | 2.16 (2.04 to 4.10) | 9.77 (9.28 to 10.40) | 1.82 (1.77 to 2.39) |
| fp16 explicit, 1-frame cross inputs | 1.71 (1.38 to 2.73) | 8.55 | 1.51 (1.43 to 1.97) |

- The ranking holds (CPU fp16 explicit fastest, GPU slowest), but the gaps are smaller
  than reported: on this quieter run the NE is 1.8 ms, not 2.9, i.e. only 0.2 ms behind
  the CPU, and the float32 build is 4.0 ms, not 8.7 (2.5 times the fp16 CPU, not 4.5).
  The report's absolute numbers were load-inflated; the recommendation (CPU by default)
  still follows, but by a narrow margin that may reverse on a busy CPU or on an iPhone.
- `--ne-rewrite` costs nothing measurable on any unit.
- Stateful vs explicit on the NE: equal (1.82 vs 1.78). On the CPU the stateful kind is
  0.6 ms slower.
- Cross inputs: passing the full 438-frame tensors costs about 0.27 ms per step on the NE
  (1.78 vs 1.51) and nothing measurable on the CPU, consistent with the report.
- First load on the NE was 1.5 to 1.7 s here (the models had been loaded from Python before,
  so the NE compile cache may have been warm).

### Code review

Correctness: the math matches the reference (verified above on 20 new cases, positions up
to 511, 1 and 438 frames, both kinds, state reuse). Dtypes of every model input and output
match contract 2.2/2.3. Findings, fixed:

1. `rms_norm` docstring claimed each factor of the epsilon term is a normal float16 number;
   for `m >= 4` the denominator `m * 2^14` overflows to infinity and the term becomes 0. That
   is harmless (eps/m^2 < 1.6e-11) but was undocumented; the docstring now says so.
2. `greedy_decode` with an empty prompt failed with `UnboundLocalError`; it now raises a
   `ValueError` with a reason.
3. `StatefulTextDecoderStep` docstring: an over-long line, and it did not say why the
   state must be rank 4; fixed.
4. `export_decoder.check_unit` hard-coded 438 four times; now `ENCODER_FRAMES` from
   `common.encoder_frames(MAX_FEATURE_FRAMES)`.
5. `check()` named its result files by model and precision only, so checking a build in
   another folder (for example the rewrite) silently overwrote the default build's
   results; the tag is now `<variant folder>-<kind>` (unchanged for the default folders).
6. Tests did not cover: language detection, 1 and 438 valid encoder frames, position 511,
   reuse of the stateful buffer without `reset`, and the new option. Added
   `test_unklang_prompt_reproduces_generate`, `test_encoder_length_limits` (2 cases),
   `test_last_position_matches_reference`, `test_stateful_stale_slots_are_invisible`,
   `test_ne_rewrite_matches_reference` (3 clips). `HF_HUB_OFFLINE=1 $PY -m pytest
   conversion/tests/test_decoder.py -s -q`: **55 passed** (66 s), output `out/pytest_after.txt`.
7. New option `--ne-rewrite` (above), off by default.

Not changed, for the maintainer to know:

- The "Contract changes needed" section at the top is history now: the contract has adopted
  items 1, 3 and 4 (one `self_cache` state, explicit as `TextDecoder`, cache dtype follows
  the build). Item 5 (near-ties) is adopted only in part; see below.
- `reference_cases` caches the reference run in
  `work.nosync/experiments/decoder-export/reference-cache/nano-verbatim.pt` with no key
  but the model name; delete it if the reference or the processor changes.
- `check` covers verbatim mode only; clean mode is covered by
  `work.nosync/experiments/decoder-review/r3_coreml_attacks.py`, which found the
  differences the check could not.
- `position` is not range-checked in the Core ML graph: a value of 512 or more indexes
  past the rotary table (PyTorch raises, Core ML's behaviour is undefined). The contract's
  loop never feeds more than 511; the Swift runtime should enforce it.

### What remains open

1. **Near-ties make float16 text equality a matter of luck at three steps** of the 56 cases
   (`cmn_hans_cn-1759` step 61 in both modes, margins 0.0006 and 0.0009; `en_us-1852` clean
   step 64, margin 0.034). Every float16 build tried flips one or two of them, and which one
   changes with any change in rounding (unit, kind, rewrite). The contract's sentence
   ("within about 0.01", "one such step") should be widened: the observed float16 logit
   error is up to 0.26 (CPU) and 0.44 (NE, default build), so any reference margin below
   about 0.1 can flip; there are 6 steps below 0.05 (list above). A criterion that holds:
   "argmax equal at every teacher-forced step whose reference margin exceeds the build's
   measured max abs logit error, and texts equal except where greedy decoding passes such
   a step".
2. **CPU float16 error** (logits ~0.2) is in the CPU's float16 matmul itself; no graph
   rewrite helps. If it matters, the only fix found is float32 (4.0 ms per step here).
3. **NE**: with `--ne-rewrite` the NE is the most precise float16 unit after the GPU and,
   on a quiet machine, 0.2 ms per step behind the CPU. Whether it should become the default
   unit (and the rewrite the default build) needs: the same comparison on an iPhone, on a
   busy Mac, and on the 2B model (where the residual stream is larger, so re-check the
   x256 headroom: on Nano, over the 28 clips, the scaled pre-norm values peak at 534
   (cross query), 478 (self query), 316 (self key) and 405 (cross key), 120 times below
   float16's maximum; the max-abs RMSNorm never squares them unscaled).
4. The o_proj/down_proj part of the NE loss is not fixed (scaling them needs headroom the
   2B model may not have).
5. Swift timings remain single-machine and load-dependent; repeat on an iPhone.
