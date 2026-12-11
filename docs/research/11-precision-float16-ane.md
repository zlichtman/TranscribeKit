# 11. Float16 and Neural Engine precision of the encoder

Researcher report. Scratch folder: `work.nosync/experiments/precision/` (called SCRATCH
below). All experiments: Nano model, our own forward pass over the reference weights,
fixed 3500 feature frames plus a mask, Apple M5 Pro, macOS 27.2.1, coremltools 9.0.
Timings are indicative: other jobs share the machine and the Neural Engine compiler.

## Status

Done (2026-12-10). The recipe is applied in `conversion/` (round 2, below): the exporters
build the recommended float16 recipe by default, `config.json` carries the measured compute
units (`runtime`), and `nano-fp16` was rebuilt from the default path and checked with the
Swift `ctk-parity` harness. History: first pass 2026-12-09 (interrupted); second pass
2026-12-10 (Findings A to F, scratch `work.nosync/experiments/precision/`, called SCRATCH);
paused for the usage window; round 2 (scratch `SCRATCH/round2/`: `build.sh`, `parity.sh`,
`summarize.py`, `results/*.json|md|summary.txt` from `ctk-parity`, `logs/`, `variants/<tag>/`
whose decoder packages are symlinks into `decoders/{plain,nerewrite}`).

## Summary

- **Cause of the clip-dependent float16 error**: the model's own ill-conditioning. A few
  SwiGLU units in blocks 19 and 20 read the handful of "massive" residual channels and write
  back into them (gain about 10 per sub-module); a frame at the threshold where those
  channels switch on is flipped by a perturbation as small as float16 rounding of the input.
  No single op is at fault (Finding A). It does not change tokens on the 57 parity cases.
- **Neural Engine specifics**: its `silu` / `sigmoid` ops are inexact, and its matrix
  products have an absolute error floor near 2e-4, so projections with small outputs (the
  attention q/k projections, max 0.57) lose precision (Finding D). CPU and Neural Engine
  accumulate matmul partial sums in float16 range and overflow above 65,504 (Finding E).
- **Chosen recipes** (all exact rewrites; float32 stays plain):
  float16 encoder `--activation exact --qk-scale 256` (2B also `--ffn-scale 32`), float16
  decoder `--ne-rewrite`. Defaults in `conversion/ctk/recipes.py`.
- **nano-fp16 results** (Swift harness, 56 cases + 84 s long clip): 56/57 token-equal with
  encoder GPU + CrossKV/decoder Neural Engine (written to `config.json`, macOS) and 56/57
  with everything on the Neural Engine (the battery setting); the one miss is the
  reference's own 0.0006 near-tie. Encoder error vs reference, median / worst: GPU 0.0020 /
  0.11, Neural Engine 0.0116 / 0.15 (was 0.063 / 0.27 with the old native build), CPU 0.012
  / 0.14.

## Finding A: the clip-dependent error is the model's own ill-conditioning (not an op)

Evidence so far (clip `ja_jp-1961__row_000592`, 309 valid encoder frames):

1. Teacher-forced sub-modules on Core ML (`11_tf.py`, log `logs/11_tf_precise_maxabs_ja.log`;
   each of the 96 sub-modules gets the float32 reference stream as input, float16 model,
   precise activations, max-abs norms). No sub-module injects a large error: the error a
   sub-module adds, relative to the stream it writes to, is at most 1e-2 on any frame on any
   unit (worst per frame: CPU 1.0e-2 at b19.ff1, GPU 1.3e-3, Neural Engine 5.9e-3 at b20.att).
   Typical relative error of a sub-module's own output: CPU 5e-3 to 8e-3, GPU 4e-4 to 1e-3,
   Neural Engine 1e-3 to 2e-3 for feed-forward and convolution, but 5e-3 to 3.8e-2 for
   attention (largest in blocks 20 to 23: 1.9e-2, 2.0e-2, 3.8e-2, 2.3e-2). So the end-to-end
   errors of 0.04 to 0.09 are not made by one op; they are small errors amplified.
2. float16 emulation in PyTorch (`10_emulate.py`, `logs/10_emulate.log`: round to float16
   after the ops of one category only, everything else float32). On `en_us-1671` every single
   category gives at most 1.6e-3 at the output. On `ja_jp-1961` rounding only the residual
   stream (after each add) already gives 3.5e-2 with one frame at cosine 0.71; only the
   convolutions 8.4e-3; only the linear layers 7.5e-3; rounding the weights alone (no
   activation rounding) 2.5e-3 with a frame at 0.998. Errors are not additive: with max-abs
   norms, rounding everything gives 8.6e-3, but everything except convolutions gives 3.4e-2.
   That is the signature of a chaotic, ill-conditioned trajectory, not of a faulty op.
3. Tracing the residual-rounding perturbation (`12_trace.py`, `logs/12_trace_ja_res.log`;
   `13_frame.py`, `logs/13_frame_ja_198.log`): the error grows smoothly (x10 per ~8 blocks)
   on a few frames with large stream norm (frames 20, 22: 3e-4 at block 0 to 4e-2 at block
   17), and jumps on frame 198: relative error 1e-3 at b18, 4.3e-2 after b19.ff1, 0.30 after
   b19.ff2, 4.1 after b20.ff1 (the perturbed run's stream norm on that frame becomes 94
   instead of 19), 10.9 after b23.ff1 (270 instead of 23). Mechanism, read off the values:
   frame 198 is on the edge of becoming a "massive" frame. The massive channels (371, 602,
   636, 170) are written by a few SwiGLU units that read the same direction through the
   RMSNorm: b19.ff1 unit 1298 (gate 1.94 vs 2.10, product 24 vs 27), b19.ff2 units 723, 2100,
   1486, then b20.ff1 unit 1994, whose gate goes from 4.9 to 18.1 and up from 5.3 to 16.0
   (product 26 vs 291) once channels 602/371/636 are 50% larger. Gate x up is quadratic in the
   input, and the input of the next writer contains the previous writer's output: a positive
   feedback loop with a gain of about 10 per sub-module near the threshold. A perturbation of
   1e-3 flips the frame into the massive state.

4. Sensitivity of all 28 clips (`14_sensitivity.py`, `logs/14_sensitivity.log`; float32
   forward pass, no Core ML). Output change when only the input features are rounded to
   float16 ("in16") or only the residual stream after each add ("res16"); "f64" = float64 vs
   float32 forward:
   - Two clips flip one frame into the massive state, both at block 19:
     `es_419-1729` (frame 226; in16 5.5e-2, res16 5.6e-2, f64 4.0e-5) and `ja_jp-1961`
     (frame 198; in16 5.8e-3, res16 3.5e-2, f64 5.5e-5).
   - Moderately sensitive, no flip: `cmn_hans_cn-1972` (res16 7.9e-3), `ko_kr-1679` (6.4e-3),
     `de_de-1919` (5.5e-3), `fr_fr-1735` (5.4e-3), `cmn_hans_cn-1759` (4.9e-3), `ja_jp-1744`
     (4.1e-3). All other clips: res16 1.4e-3 to 3.1e-3, in16 below 1e-3.
   - The float64-vs-float32 gap ranks the clips the same way (1e-6 on easy clips, 1.5e-5 to
     5.5e-5 on the sensitive ones): the condition number is a property of the model and the
     clip. This matches the encoder engineer's independent finding (es_419-1729 moves 0.055
     when only its input is rounded to float16).
   Consequence: a float16 encoder cannot reach cosine 0.9999 on es_419-1729 and ja_jp-1961 by
   any exact rewrite; recipes must be judged by the median over the 28 clips and by text.

## Finding B: text level is limited by one near-tie in the reference decode

`21_margin.py` (`logs/21_margin.log`): smallest top-1 minus top-2 logit gap of the float32
reference greedy decode per clip. `cmn_hans_cn-1759` has a gap of 0.001 at token 61 of 106
(both modes); every other clip has at least 0.029. Rounding the float32 encoder output to
float16, or the input features to float16, changes no tokens on any clip. Every float16 Core
ML build so far (native or precise activations; CPU, GPU, Neural Engine) gives identical tokens
on 55 of 56 cases; the 56th is always `cmn_hans_cn-1759` (verbatim on some builds, clean on
others): a coin flip on the 0.001 tie, which no encoder short of float32 can guarantee.

## Finding C: the plain RMSNorm does not overflow on any Core ML backend

`15_norm_micro.py` (`logs/15_norm_micro.log`, `logs/15_norm_micro_big.log`): rows of width 768
with one channel pair at +-v, 4096 rows so that the plan really places the model on the GPU /
Neural Engine (a small model runs on the CPU whatever the compute units: always check the
plan). The plain formula `w * x * rsqrt(mean(x*x) + eps)` (MIL: mul, reduce_mean, add, rsqrt,
mul, mul) is accurate to 2e-4 for v up to 20,000 (square 4e8) on CPU, GPU and Neural Engine:
the backends do not materialize the squares in float16 (mechanism UNVERIFIED; a standalone
`x * x` output does overflow at |x| > 256, `logs/05_ops_micro_norm.log`). This is why the
max-abs rewrite never helped the stream norms. What the plain formula does lose is small
rows: mean square below 2^-14 (row rms 1e-3: 3% error; 3e-4: 20%; 1e-4: 60%) on every unit,
because the mean square is held as a float16 subnormal. Max-abs and `reduce_l2_norm`
(x * sqrt(D) / max(||x||, 2^-14)) are accurate for both tiny and huge rows on all three units.
Our float16 emulator (`10_emulate.py`) overflowed the squares and therefore overstated the
plain norm's error; conclusions above do not rely on that part.

## Finding D: the Neural Engine's matmul loses small products (absolute error floor)

`18_small_values.py` (`logs/18_small_values.log`): a 768x768 float16 linear layer, inputs
scaled by 2^-k. Relative error of the output on the GPU: 4e-4 for k = 0 to 12. On the Neural
Engine: 4e-4 (k=0), 6e-4 (2), 2e-3 (4), 1e-2 (6), 5e-2 (8), 0.2 (10), 0.8 (12), 1.0 (14). An
element-wise multiply does not show this (3e-4 to k=12 on all units). So the Neural Engine's
matmul / convolution has an absolute error floor of roughly 2e-4 on its output (consistent with
products or partial sums below 2^-14 being flushed; mechanism UNVERIFIED). `18b_wscale.py`
(`logs/18b_wscale.log`): multiplying the weights by 2^8 and the output by 2^-8 shifts the curve
by exactly 8 binary orders (k=8: 4e-4 again); the trailing `mul` survives conversion (MIL:
linear, mul; conv, mul), it is not folded back into the weights. At 2^16 large outputs overflow
(inf), so the scale must respect the output range.

In the model the small-output matmuls are the q and k projections (output max 0.10 to 0.57,
rms 0.007 to 0.045 in every block, `logs/17_qk_ranges.log`; 74% of block 0's query head
vectors have a mean square below 2^-14), o_proj (rms 0.03 to 0.08), pointwise_conv2 (rms 0.02
to 0.14), some down projections (block 0 ff2: rms 0.04) and the subsampler's linear layer (rms
0.075); see `logs/19_lin_ranges.log`.

Teacher-forced attention of block 22 on `ja_jp-1961` (`16_att.py`, `logs/16_att_b22.log`):
the normalized queries have relative error 2.0e-2 on the Neural Engine (CPU 3.9e-3, GPU 3.9e-4)
whatever the q/k norm formula (plain, max-abs, l2 all give 2.00e-2); attention weights 5.1e-2.
With the q/k projection weights times 2^5 (absorbed exactly by the q/k RMSNorm), the Neural
Engine's normalized queries drop to 6.8e-4 and the attention weights to 3.5e-3 (better than the
CPU's 1.0e-2).

Caveat for tapped models: on the Neural Engine, returning an intermediate (the attention
context, before its transpose) as an extra output corrupted another output of the same model
(o_proj output: relative error 1.16 with the extra output, 2.9e-3 without;
`TAPS=ctx,d` vs `TAPS=d` in `16_att.py`). Per-op taps on the Neural Engine are therefore not
trustworthy; the teacher-forced models (one output per sub-module) and final outputs are.

## Finding E: CPU and Neural Engine accumulate matmul partial sums in float16 range

`18c_accum.py` (`logs/18c_accum.log`): a linear layer with weights 1 over rows of +-A
(true result 1024, partial sums up to run x A). With partial sums of 8e4 and more, CPU and
Neural Engine return inf (or nan), the GPU returns a finite value: the GPU accumulates wider,
CPU and Neural Engine do not. So on CPU and Neural Engine a matmul can overflow even when its
final output fits in float16. This is what the other port's 2B rewrite (SwiGLU product times
1/32 before down_proj, output times 32) guards against, and it limits how far weights can be
scaled up for Finding D.

## Finding F: activation formulations in float32 (`logs/22_act_fp32.log`)

Float32 graph vs reference over 28 clips, relative RMS median / max: native 1.3e-6 / 9.7e-5;
"precise" `x / (1 + exp(min(-x, 11)))` 1.2e-4 / 4.2e-3; "clampx" `silu(max(x, -11))` 7.5e-5 /
3.3e-3; "raw" `x / (1 + exp(-x))` (exp overflows to inf below x = -11.09, x / inf = 0)
1.3e-6 / 1.1e-4; "tanh" `x * (0.5 tanh(x/2) + 0.5)` 1.5e-6 / 2.0e-4. Max values are on the
ill-conditioned clips (Finding A), so any change looks large there. raw and tanh are exact in
float32; their Neural Engine behaviour is not yet measured (see Next steps).

## Recipes tried on all 28 clips (float16, Core ML, `20_eval.py`)

Relative RMS of the encoder output vs float32 PyTorch on valid frames (median / max over 28
clips), number of clips with cosine >= 0.9999, text = cases with greedy tokens identical to
the float32 reference (reference PyTorch decoder; verbatim + clean = 56). Times: median per
35 s window on `en_us-1852`, indicative (shared machine). Raw rows: `out/20_eval.jsonl`,
logs `logs/20_eval_a.log`, `logs/20_eval_b.log`.

| Recipe | CPU med / max, #cos, text, ms | GPU med / max, #cos, text, ms | Neural Engine med / max, #cos, text, ms |
| --- | --- | --- | --- |
| native act, plain norms (baseline) | 1.2e-2 / 0.15, 16, 55/56, 198 | 2.1e-3 / 3.9e-2, 24, 55/56, 21 | 6.3e-2 / 0.27, 1, 55/56, 40 |
| precise act, plain | 1.3e-2 / 0.15, 16, 55/56, 173 | 2.0e-3 / 2.8e-2, 23, 55/56, 21 | 2.3e-2 / 0.20, 11, 55/56, 52 |
| clampx act, plain | 1.2e-2 / 0.17, 16, 55/56, 141 | 2.2e-3 / 2.1e-2, 26, 55/56, 23 | 2.3e-2 / 0.20, 11, 55/56, 52 |
| precise, plain, q/k projection weights x 2^8 (absorbed by the q/k norm) | 1.3e-2 / 0.15, 15, 55/56, 164 | 1.8e-3 / 0.11, 25, 55/56, 22 | **1.2e-2 / 0.15, 16, 55/56, 52** |
| precise, plain, weight scales on every matmul (target max 2^11, cap 2^8) | nan (overflow) | 2.0e-3 / 9.6e-2, 25, 55/56, 20 | 0.99 (broken), 0/56, 52 |

The only text mismatch in every working build is `cmn_hans_cn-1759` (Finding B, a 0.001
logit tie). The "every matmul" weight scaling breaks CPU and Neural Engine: outputs were kept
below 2^11 but partial sums overflow (Finding E); the GPU, which accumulates wider, is fine,
which shows the rewrite itself is exact (float32 graph: bit-identical to the unscaled one).
The q/k-only weight scale halves the Neural Engine median (2.3e-2 to 1.2e-2, now equal to
the CPU's) and raises the clips with cosine >= 0.9999 from 11 to 16, with no cost in speed;
it is the current best Neural Engine recipe (precise activations + plain norms + q/k weights
x 2^8). The last run before the pause (clampx + every-matmul scales) broke the same way: CPU nan,
Neural Engine 0.99 (0/56 text), GPU 1.9e-3 / 0.11, 24 clips, 55/56 text
(`logs/20_eval_b.log`).

## Round 2: the recipe measured with the Swift harness and applied

All numbers below come from `ctk-parity check` (Swift, release build) on the Nano parity dumps:
56 cases (28 clips x 2 modes) plus the 84 s long clip (57 end-to-end cases). "Tokens" =
cases whose tokens equal the reference's; the only miss in most rows is
`cmn_hans_cn-1759` at step 61, where the reference's own top-two margin is 0.0006 / 0.0009.
Encoder error = relative RMS of `encoder_output` fed the reference features, median / worst
over 56 cases. Results: `SCRATCH/round2/results/<name>.json|md|summary.txt`.

### Encoder variants (CrossKV and decoder on the GPU, `--ne-rewrite` decoder)

Each encoder built with `python -m ctk.export_encoder --model nano --precision fp16
--activation A --qk-scale Q` (`round2/build.sh`), run with
`--units encoder=U,crosskv=gpu,decoder=gpu` (results `enc-<A>-qk<Q>`).

| Activation, q/k scale | CPU: error, tokens | GPU: error, tokens | Neural Engine: error, tokens |
| --- | --- | --- | --- |
| native, 1 (old default) | 0.0119 / 0.146, 56/57 | 0.0021 / 0.039, 56/57 | 0.063 / 0.271, 56/57 |
| native, 256 | 0.0126 / 0.174, 56/57 | 0.0018 / 0.110, 56/57 | 0.048 / 0.273, **55/57** (long clip, chunk 2, step 8) |
| precise, 1 (old nano-fp16) | 0.0134 / 0.153, 57/57 | 0.0020 / 0.028, 56/57 | 0.023 / 0.201, 56/57 |
| precise, 256 | 0.0126 / 0.149, 56/57 | 0.0018 / 0.110, 56/57 | 0.0124 / 0.152, 56/57 |
| exact, 1 | 0.0123 / 0.138, 56/57 | 0.0022 / 0.093, 56/57 | 0.023 / 0.202, **55/57** (fr_fr-1735 clean, margin 0.031) |
| **exact, 256 (chosen)** | 0.0122 / 0.141, 56/57 | 0.0020 / 0.110, 56/57 | **0.0116 / 0.151, 56/57** |
| exact, 256, `--sub-scale 128` | 0.0112 / 0.142 | 0.0020 / 0.110, 56/57 | 0.0079 / 0.119; all-Neural Engine run 55/57 (fr_fr-1735 clean, 0.031) |

Reading: on the GPU every variant is the same within noise (the GPU's error is set by the
model's sensitivity, Finding A). On the Neural Engine the q/k scale halves the error once the
activations are built from `exp` (0.023 to 0.012), and the native ops stay bad (0.048 even
with the scale, and a real token difference on the long clip). "exact" equals "precise" in
float16 but is the reference function in float32 (precise costs up to 4e-3 on Nano and 8.8%
on 2B in float32, docs/2b-rollout.md). The CPU is near 0.012 whatever the recipe.

The subsampler scale (`sub_scale`, new exact option in `ctk/encoder.py`: the subsampler's
linear layer runs 128 times larger and its output is multiplied back; its outputs have rms
0.075) lowers the Neural Engine median further (0.0116 to 0.0079), but in the all-Neural
Engine run one more near-tie flipped (fr_fr-1735, clean, step 105, reference margin 0.031,
within the Neural Engine decoder's logit error of 0.065). With tokens first, it is not in the
default; it stays available as `--sub-scale`.

Further per-layer power-of-two weight scales, tried in SCRATCH (Python Core ML, 28 clips,
`20_eval.py --wscale/--uniform`, output target 2^8 so that partial sums keep 256x headroom;
`logs/20_eval_ws8.log`, `logs/20_eval_uniform.log`). Neural Engine / CPU error, median / worst:

| Scaled layers (on top of exact activations) | Neural Engine | CPU |
| --- | --- | --- |
| q, k (= `--qk-scale 256`) | 0.0116 / 0.151 | 0.0122 / 0.141 |
| q, k, o_proj | 0.0125 / 0.151 | 0.0106 / 0.140 |
| q, k, pointwise_conv2 | identical to q, k: coremltools folds a multiply that directly follows a convolution back into its weights, so scaling a convolution has no effect unless the multiply is separated from it | |
| q, k, subsampler (linear and convolutions) | 0.0079 / 0.119 | 0.0112 / 0.142 |
| q, k, v | 0.0129 / 0.151 | 0.0114 / 0.144 |
| q, k, down_proj | 0.0118 / 0.152 | 0.0142 / 0.177 |
| q, k, o, pw2, subsampler, v, down (per layer) | 0.0055 / 0.098 | 0.0147 / 0.139 |
| uniform: q, k x256, subsampler linear x128, o x64 | 0.0089 / 0.075 | 0.0122 / 0.142 |
| uniform: q, k x256, subsampler linear x128, v x8 | 0.0080 / 0.098 | 0.0116 / 0.141 |

Only the subsampler's linear layer gives a clear gain by itself; all layers together halve
the Neural Engine error again (0.0055) but make the CPU slightly worse, and the token check
cannot tell them apart (encoder error is not what limits tokens). Not adopted; recorded for
a future Neural Engine-only build.

### Decoder: `--ne-rewrite` on every unit

Encoder `exact, 256` on the GPU; CrossKV and TextDecoder on the unit named (results
`dec-plaindec`, `dec-nerewrite`). Logits = teacher-forced logit max abs error, median / worst;
argmax agreement over 4,100 steps; median ms per decoder step in the harness process.

| Decoder | CPU | GPU | Neural Engine |
| --- | --- | --- | --- |
| plain | 0.193 / 0.275, 4100, tokens 55/57 (en_us-1852 clean, margin 0.034), 2.12 ms | 0.020 / 0.032, 4100, 56/57, 7.8 ms | 0.23 / 0.40, 4099, 56/57, 1.61 ms |
| **`--ne-rewrite`** | 0.201 / 0.238, 4098, **56/57**, 1.54 ms | 0.020 / 0.033, 4098, 56/57, 4.8 ms | **0.052 / 0.065**, 4099, 56/57, 1.57 ms |

The rewrite cuts the Neural Engine logit error 4 to 6 times and does not hurt the CPU or the
GPU (same error, same or better tokens; the step times are within this busy machine's noise).
It is now the float16 default for both models.

### The rebuilt `nano-fp16` (default path)

`python -m ctk.export_encoder --model nano --precision fp16`, then `python -m
ctk.export_decoder --model nano --precision fp16 --kind explicit` (and `--kind stateful`),
no other flags (recipe printed: plain, exact, ffn 1, qk 256, sub 1; ne_rewrite true).
Parity (`results/nano-fp16-final.*`) and speed (`ctk-parity bench --repeats 2`, verbatim,
28 clips, 488 s of audio; `logs/bench_nano_fp16.log`; busy machine, indicative):

| Units (encoder, CrossKV, decoder) | Encoder error | Logits | Tokens | Harness | Real-time factor | Encoder / clip | ms / step | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **gpu, ne, ne** (macOS `runtime`) | 0.0020 / 0.11 | 0.052 / 0.065 | **56/57** | PASS 57/57 | 87x | 23 ms | 2.1 | 415 MB |
| **ne, ne, ne** (battery; iOS `runtime`, provisional) | 0.0116 / 0.15 | 0.052 / 0.065 | **56/57** | PASS 57/57 | 68x | 81 ms | 2.2 | **86 MB** |
| gpu, gpu, gpu | 0.0020 / 0.11 | 0.020 / 0.033 | 56/57 | PASS 57/57 | 49x | 20 ms | 4.2 | 388 MB |
| gpu, gpu, cpu (old platform default) | 0.0020 / 0.11 | 0.185 / 0.254 | 55/57 (+ en_us-1852 clean, 0.034) | PASS 57/57 | **135x** | 21 ms | 1.3 | 332 MB |
| cpu, cpu, cpu | 0.0122 / 0.14 | 0.201 / 0.238 | 53/57 (+ en_us-1852 0.034, fr_fr-1735 clean 0.091, both cmn) | PASS 57/57 | - | - | 1.5 | - |

All rows pass the harness under contract section 7 (every difference sits at a step whose
reference margin is below that unit's measured logit error). Token parity first puts
`gpu, ne, ne` first on macOS. The price is speed: with the decoder on the CPU the bundled
clips run 135 times real time instead of 87, because the CPU takes 1.3 ms per step against
the Neural Engine's 2.1 ms here, and the CPU decoder flips the 0.034 near-tie. If the owner
prefers speed over one near-tie, `encoder gpu, crosskv gpu, decoder cpu` is the setting.

**Neural Engine path for Nano**: everything on the Neural Engine reaches the same parity as
the recommended Mac setting (56/57, the 0.0006 tie only), at 68 times real time on this Mac,
with a peak footprint of 86 MB (the GPU settings hold about 400 MB). It is written as the
iOS `runtime` and is the setting for battery-powered devices.

float32 `nano-fp32`, re-exported through the default path (plain recipe, `ne_rewrite`
false): 57/57 tokens with the default units and on the GPU, encoder error 1.6e-6 / 6.9e-5,
logits 2.3e-5 / 4.2e-5 (`results/nano-fp32-rebuilt.*`): the plain reference function.

### ko_kr-1679 on the GPU: 0.110 instead of 0.028 (checked at the coordinator's request)

The Swift agent saw encoder error 0.110 on `ko_kr-1679` (GPU) with the rebuilt `nano-fp16`,
against 0.0275 with the build it replaces. Measured (`round2/30_ko_frames.py`,
`round2/logs/30_ko_frames.log`; Core ML GPU, three predictions per build):

- **Not run-to-run variation**: every build gives bit-identical output in three runs, and
  the clean and verbatim cases of a clip give the same encoder error in every harness run
  (both 0.1104 in all three `nano-fp16-final` GPU settings).
- **It is this clip's sensitivity, triggered by the recipe change**. Per-frame error on
  ko_kr-1679: frame 121 is already damaged in every build (old precise/qk1 0.29, native/qk1
  0.41, exact/qk1 0.98) and with q/k x256 a second frame, 58, flips too (0.98; error over
  the other 122 frames 0.006 for the old build, 0.034 for the new, the rest of the
  difference being the flipped frames' neighbours). These are the threshold flips of
  Finding A. The same mechanism goes the other way on `ja_jp-1961` (frame 198: old 0.54,
  exact/qk1 0.08, new 0.73).
- **Over all 28 clips** (GPU, harness runs `enc-precise-qk1` vs `nano-fp16-final`): median
  0.00201 old vs 0.00201 new; the new build is more than 1.25 times worse on 5 clips
  (ko_kr-1679 0.028 to 0.110, ja_jp-1961 0.022 to 0.028, it_it-1694 0.0024 to 0.0052,
  it_it-1842 0.0042 to 0.0066, en_us-1671 0.0016 to 0.0022) and more than 1.25 times better
  on 4 (cmn_hans_cn-1759 0.015 to 0.010, de_de-1919 0.012 to 0.0076, ja_jp-1744 0.0081 to
  0.0047, pt_br-1829 0.0029 to 0.0021); mean 0.0058 vs 0.0085, all from ko_kr-1679. No token
  changed.

Stated reason for keeping the recipe although one clip is worse on the GPU: the GPU
error of the sensitive clips is decided by which threshold frames happen to flip, which any
change of rounding reshuffles (no recipe is best on every clip: exact/qk1 is best on
ja_jp-1961 and third worst on ko_kr-1679); the medians are equal; the old build's "precise"
activations are not the reference function (4e-3 in float32); and the q/k scale is what
makes the same package good on the Neural Engine (median 0.023 to 0.012, and the token
difference of exact/qk1 there disappears), which is the iOS and battery setting. A
GPU-only Nano build without the q/k scale would be the alternative if the owner wants the
lowest GPU worst case; it is one flag (`--qk-scale 1`).

### `config.json` `runtime` written by the exporter

The Swift harness now reads this field (`ComputeUnits.recommended`, by the Swift agent), and
its near-tie rule compares the reference's margin with the largest logit error measured in
the same run.

| Variant | macOS (measured) | iOS (PROVISIONAL, nothing measured on a device) |
| --- | --- | --- |
| nano-fp32 | encoder gpu, crosskv gpu, decoder cpu (57/57) | same as macOS |
| nano-fp16 | encoder gpu, crosskv ne, decoder ne (56/57) | encoder ne, crosskv ne, decoder ne (56/57 on the Mac) |
| 2b-fp32 | encoder gpu, crosskv gpu, decoder cpu (57/57, docs/2b-rollout.md) | same as macOS |
| 2b-fp16 | encoder gpu, crosskv ne, decoder ne (57/57, docs/2b-rollout.md) | same as macOS (the Neural Engine cannot hold the 3.7 GB encoder) |

### Commands for the four variants (no options: the recipe is the default)

```
PY=work.nosync/venv/bin/python
for m in nano 2b; do for p in fp32 fp16; do
  $PY -m ctk.export_encoder --model $m --precision $p
  $PY -m ctk.export_decoder --model $m --precision $p --kind explicit
done; done
$PY -m ctk.export_decoder --model nano --precision fp16 --kind stateful   # optional second decoder kind
```

They give: fp32 encoders plain (native activations, no scales), fp32 decoders plain; nano-fp16
encoder `exact, qk 256`; 2b-fp16 encoder `exact, qk 256, ffn 32` (the recipe of the
current, verified 2b-fp16 build, which the package metadata records); fp16 decoders
`ne_rewrite`. Every package now carries license "Apache-2.0", an author line and a one-line
description, and its export options in the user-defined metadata (decoder: precision,
ne_rewrite, kind, dummy_cross). 2B was not rebuilt here (the coordinator rebuilds all four);
the only code change on its path is the subsampler's linear layer now being written as
`F.linear` with the same weights, which at `sub_scale` 1 is the same function (Nano float32
rebuilt: same 57/57 and error as before).

## Rules for the 2B model

From Findings C to E and the 2B rollout (docs/2b-rollout.md), as now encoded in
`ctk/recipes.py`:

1. Stream RMSNorms: keep the plain formula. No backend overflows on it (Finding C, tested
   to 20,000; the 2B stream reaches about 7,000); max-abs was slightly worse on 2B too.
2. q/k projections: weights x256, absorbed by the per-head norms (2B head rms down to
   1.4e-4, below float16's normal range for the mean square; x256 puts the smallest at 0.037
   and the largest pre-norm value at 460). GPU median 0.022 to 0.0062.
3. Activations: "exact" (SiLU and sigmoid from `exp`, no clip). "precise" changes the 2B
   function by up to 8.8% even in float32.
4. Feed-forward: up_proj / 32, down_proj output x32 (`--ffn-scale 32`): the SwiGLU product
   reaches 29,364 and CPU / Neural Engine accumulate partial sums in float16 range
   (Finding E). No overflow was seen without it, so it is a guard; it is exact and free.
5. Residual stream: no scaling needed for range (7,000 to 9,700 fits float16).
6. Decoder: `--ne-rewrite`.
7. Neural Engine: the 3.7 GB float16 encoder does not load there; any per-layer weight scale
   beyond q/k (Finding D) should be chosen from 2B's own ranges (`SCRATCH/19_lin_ranges.py`)
   with an output target of 2^8 or lower, never so high that partial sums can overflow
   (scaling every matmul to an output target of 2^11 gave NaN on the CPU).

## What remains unexplained

- How the backends evaluate the plain RMSNorm (`mul`, `reduce_mean`) without overflowing
  squares of 20,000, while a standalone `x * x` overflows at 256 (Finding C).
- Whether the Neural Engine's matmul floor (Finding D) is a flush of products or partial
  sums below 2^-14, or a fixed-point accumulator.
- On the Neural Engine, returning an intermediate as an extra output corrupted another
  output of the same model (Finding D, caveat); per-op taps there are not trustworthy.
- Why the near-ties at margins 0.03 to 0.09 flip in some settings and not in others is
  chance: they sit within each unit's logit error, so 57 cases cannot rank recipes whose
  encoder errors differ by less than about 2x; a larger evaluation set (report 17) is the
  way to settle sub_scale and the per-layer scales.
- iOS compute units are not measured: the iPhone's Neural Engine and GPU may rank differently.
