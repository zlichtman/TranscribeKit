# Weight compression: 8-bit variants

Measured on 2026-12-11 on one Mac (Apple M5 Pro, 48 GB, macOS 27.2.1) with coremltools 9.0 and
the Swift tools built that day from commit `9214d2f`. One job ran at a time; the 1-minute load
average was between 1 and 4 during the speed runs (other apps, and at times an Xcode build that
is not part of this work). Nothing in this report was run on an iPhone. What an iPhone 16 Pro
Max did with these variants on 2026-12-12 is in [benchmarks.md](benchmarks.md), "On an iPhone",
and is noted below where it changes a statement.

The question: can the weights of the float16 variants be stored in 8 bits, or 6, without a
measurable loss, so that a variant is half the download and, for the 2B model, so that the
encoder fits the Neural Engine?

## Result

- **Nano, 8 bits: yes.** `nano-8bit` (8-bit lookup tables, k-means, one table per 16 output
  channels) is 465 MB against 888 MB. On the quick tier no set is worse than `nano-fp16` on
  either compute-unit setting, nothing new appears on HushBench, and 97.9% of the utterances
  have the original model's tokens with everything on the Neural Engine (float16: 98.7%). It is
  24% faster than float16 wherever the decoder is on the Neural Engine (117 against 94 times
  real time with all three models there).
- **Lookup tables are the better of the two 8-bit methods.** Per-channel linear quantization
  also keeps the word error rate, for both models, but its logit error is 3 to 5 times larger
  and it changes more transcripts, some at margins where the original model was not in doubt
  (gaps up to 0.35 for Nano and 0.27 for 2B, against 0.17 and 0.06).
- **Nano, 6 bits: no.** 340 to 367 MB. The word error rate moves by 0.04 points at most, but 5%
  to 8% of the utterances change, some at gaps above 0.5, and Earnings-22 comes out worse on
  the Neural Engine in all three 6-bit candidates. Leaving the subsampler in float16 halves the
  encoder error and does not change the verdict; the rest of the error is spread over all
  blocks.
- **2B, 8 bits, on a Mac: yes.** `2b-8bit` is 2.18 GB against 4.26 GB, with no set worse than
  `2b-fp16` and 99.0% of the utterances with the original's tokens (float16: 99.8%), every
  difference at a gap below 0.06. It is 15% faster (64 against 56 times real time) and uses
  the same 2.2 GB of app memory. Plain 8-bit rounding does not ruin the 2B encoder in this
  build either: it is only the weaker method.
- **2B on the Neural Engine, and so on an iPhone: not with `2b-8bit`.** The 8-bit encoder is
  the first 2B encoder of this project that the Neural Engine accepts (2.0 GB, 214 ms per
  window, no splitting into stages), but what `2b-8bit`'s encoder computes there is wrong: 33 of
  57 parity cases, encoder error 0.45. The models are fine (the same files are right on the GPU
  and on the CPU). `2b-8bit` therefore names the CPU for its encoder on iOS. Tried on an iPhone
  on 2026-12-12, that gives 1.6 times real time (10.5 s per window), and the phone's Neural
  Engine makes the same error as the Mac's (33 of 57).
- **Why, and a variant that is right there (added 2026-12-12): `2b-8bit-ne`.** The Neural Engine
  computes every matrix product with a fixed absolute error, and the 2B float16 recipe makes the
  feed-forward outputs 32 times smaller than they need to be. With a recipe that keeps the
  layers' outputs large (exact rewrites only, the same function) the 8-bit encoder is right on
  the Neural Engine: encoder error 0.026 instead of 0.45, the reference's tokens in 54 of the 57
  parity cases instead of 33 (the harness passes all 57), and on the quick tier no set worse
  than `2b-fp16` with all three models there. How large the outputs are kept was chosen so
  that audio unlike speech (silence, noise, a click) stays 17 times or more below float16's
  limit. On an iPhone 16 Pro Max (2026-12-12) it gives the original's tokens in the same 54 of
  57 cases with all three models on the Neural Engine, at 27 times real time in 2.6 GB of app
  memory. See "2B on the Neural Engine".
- **On an iPhone, `nano-8bit` is the faster Nano variant (added 2026-12-12)**: 69 against 41
  times real time for `nano-fp16` with all three models on the Neural Engine, in 0.8 against
  1.2 GB of app memory, each with the original's tokens in 56 of 57 cases.
- **Recommendation**: `nano-8bit`. `2b-8bit` as a smaller Mac variant if a smaller Mac variant
  is wanted, with the iPhone caveat stated; on an iPhone it does not do what it was wanted for.
- **Published** on 2026-12-12: both, in the same repository as the other variants
  (`Pentode/cohere-transcribe-2.0-coreml`), with the iPhone caveat in the model card. In the
  evening of the same day, after the iPhone measurement, `2b-8bit-ne` was published beside
  them, and the card now names it for the 2B model on an iPhone.

## What was compared

### Two ways to store a weight in 8 bits

Both come from `coremltools.optimize.coreml` and both keep the computation in float16: Core ML
rebuilds a float16 weight from the stored form, and every operation of the graph is unchanged.

- **Linear, per channel** (`linear_quantize_weights`, `linear_symmetric`, `int8`, `per_channel`):
  each output channel of a weight is stored as signed 8-bit integers times one float16 scale,
  the scale being the channel's largest absolute weight divided by 127.
- **Lookup tables per group of channels** (`palettize_weights`, `kmeans`, `per_grouped_channel`,
  group size 16): the output channels are taken 16 at a time, and each group gets its own table
  of 256 float16 values found by k-means; the weight is stored as 8-bit indices. With 6 bits the
  table has 64 values. coremltools clusters a group of 10,000 or more float16 values with the
  `kmeans1d` it bundles, which finds the best one-dimensional clustering of the distinct values
  and involves no random numbers, and a smaller group with scikit-learn's `KMeans`. In the
  recipes below every compressed group is of the first kind, so a rebuild gives the same bytes
  (checked for both kept variants: the build from the recipe has the same weight files as the
  experiment that was measured).

What the two do to the weights themselves, as relative RMS error of the stored weight against
its float16 original (`compression.json` of each build holds every layer):

| Model | Method | Median over the layers | Worst layer | Worst single output channel |
| --- | --- | --- | --- | --- |
| Nano | linear, 8 bits | 0.81% | 2.4% (feed-forward down projection, block 20) | 10.3% |
| Nano | lookup tables, 8 bits | 0.57% | 0.70% (subsampler's linear layer) | 2.1% |
| Nano | lookup tables, 6 bits | 2.5% | 3.1% | 8.9% |
| 2B | linear, 8 bits | 0.85% | 3.3% (feed-forward down projection, block 45) | 13.3% |
| 2B | lookup tables, 8 bits | 0.59% | 0.72% (subsampler's linear layer) | 2.2% |

The lookup tables are even across the layers. Linear quantization is worst in the feed-forward
down projections: in Nano those of blocks 19, 20 and 23 (1.8% to 2.4%), which are the layers
the float16 work found fragile (encoder-export.md); in 2B block 45
(3.3%) and blocks 5 to 12 (2.0% to 2.3%). Their rows hold a few very large weights, so one scale
per row leaves few of the 255 levels for the rest.

### What is compressed

The compression starts from the packages of the float16 variant, not from PyTorch, so the
float16 rewrites of that build stay in the graph (query/key weights scaled by 256, SiLU and
sigmoid from `exp`, the 2B feed-forward scale). `python -m ctk.compress` decides per constant,
by the operations that read it, and tells coremltools by name:

| Category | What it is | Nano: constants, elements | Compressed |
| --- | --- | --- | --- |
| linear | weight of `linear` operations | 286, 382 M | yes |
| pointwise | weight of a convolution with kernel size 1 | 50, 42.6 M | yes |
| embedding | the token table, which is also the output head | 1, 16.8 M | yes |
| depthwise | weight of a convolution with one input channel per group | 27, 0.17 M | lookup tables: no (16 x 9 weights with a table of 256 values would be larger); linear: yes |
| table | rotary cos and sin tables (read by `mul` in the encoder, by `gather` in the decoder) | 4, 0.21 M | never: they are not weights, and 8-bit rotary tables are an avoidable error that other ports have |
| (not listed) | rank-1 constants: biases, norm weights | | never (coremltools leaves them) |

### How a candidate was judged

In this order, stopping at the first failure:

1. It loads and runs with all three models on the Neural Engine (the iPhone setting) and with
   the float16 variant's recommended Mac units (encoder on the GPU, CrossKV and decoder on the
   Neural Engine). Placement was read from `MLComputePlan`.
2. `ctk-parity check` against the 57 reference cases. More token differences than float16 are
   expected: the harness accepts a difference whose reference margin is below the logit error
   it measured for the build, and that error is larger with 8 bits, so the verdict "pass" means
   less here than for float16. Every difference is listed with its margin.
3. The quick tier of the evaluation (1,817 utterances, docs/evaluation.md), verbatim, language
   given: word error rate per set with the harness's intervals, next to the float16 variant on
   the same compute units and to the original PyTorch model. **A candidate is good if no set is
   worse than float16 and nothing new appears on HushBench.** "Worse" is the harness's paired
   verdict (`ctk.eval.compare`): the 95% bootstrap interval of the difference lies above 0, or
   the difference survives Holm correction over the sets.
4. Size, loading, speed and memory with `ctk-parity bench`, as in docs/benchmarks.md.

Which numbers chose the settings. Lookup tables over linear quantization: the logit error of
the parity cases, and the number and size of the flips on the quick tier (the word error rates
do not separate the two). The float16 subsampler: the encoder error of the parity clips,
before that recipe's quick-tier run. Nothing else was tuned, and each candidate ran on the
quick tier once per setting. The quick tier detects differences of about 0.15 to 0.35 points
(evaluation.md), not subtle ones: "no set worse" means no difference
of that size, not none at all.

## Nano

Candidates (the names are those of the experiment folders; `nano-8bit` is the one kept):

| Candidate | Encoder | CrossKV and decoder |
| --- | --- | --- |
| `nano-lin8` | linear, 8 bits, every weight | linear, 8 bits |
| `nano-pal8` | lookup tables, 8 bits, every weight | lookup tables, 8 bits |
| **`nano-8bit`** | lookup tables, 8 bits, subsampler left in float16 | lookup tables, 8 bits |
| `nano-pal6` | lookup tables, 6 bits, every weight | lookup tables, 6 bits |
| `nano-e6d8` | lookup tables, 6 bits, every weight | lookup tables, 8 bits |
| `nano-6s8` | lookup tables, 6 bits, subsampler left in float16 | lookup tables, 8 bits |

### Size

Compiled models as they would be published (`.mlmodelc`, with `config.json` and `tokenizer.json`):

| Variant | AudioEncoder | CrossKV | TextDecoder | Whole folder | Of float16 |
|---|---|---|---|---|---|
| `nano-fp16` | 716.7 MB | 18.4 MB | 151.5 MB | 888.4 MB | 100% |
| **`nano-8bit`** | 375.3 MB | 9.5 MB | 78.1 MB | 464.7 MB | 52% |
| `nano-pal8` | 372.0 MB | 9.5 MB | 78.1 MB | 461.5 MB | 52% |
| `nano-lin8` | 360.3 MB | 9.2 MB | 76.2 MB | 447.5 MB | 50% |
| `nano-6s8` | 277.5 MB | 9.5 MB | 78.1 MB | 367.0 MB | 41% |
| `nano-e6d8` | 273.4 MB | 9.5 MB | 78.1 MB | 362.9 MB | 41% |
| `nano-pal6` | 273.4 MB | 7.0 MB | 57.7 MB | 339.9 MB | 38% |

### Step 1: where the models run

Every candidate loaded and ran with all three models on the Neural Engine and with the encoder on
the GPU. The compute plan is the float16 one in every case: with the Neural Engine allowed, all
2,965 operations of the encoder and all 84 of CrossKV are placed on it, and 591 of the decoder's
602 (the other 11 are integer operations around the token and position lookups, on the CPU, as in
`nano-fp16`).

### Step 2: the 57 parity cases

Compute units are encoder, CrossKV, decoder. The encoder error is the relative RMS difference of
the encoder output over the valid frames, fed the reference features; the logit error is the
largest absolute difference with the decoder fed the reference's encoder output and tokens.

| Variant | Compute units | Tokens equal | Harness verdict | Largest logit error | Encoder error, median / worst clip |
|---|---|---|---|---|---|
| `nano-fp16` | NE, NE, NE | 56 of 57 | pass | 0.065 | 0.0116 / 0.151 |
| **`nano-8bit`** | NE, NE, NE | 56 of 57 | pass | 0.263 | 0.0178 / 0.152 |
| `nano-pal8` | NE, NE, NE | 56 of 57 | pass | 0.263 | 0.0208 / 0.151 |
| `nano-lin8` | NE, NE, NE | 56 of 57 | pass | 0.795 | 0.0234 / 0.151 |
| `nano-6s8` | NE, NE, NE | 53 of 57 | pass | 0.263 | 0.0520 / 0.160 |
| `nano-e6d8` | NE, NE, NE | 52 of 57 | pass | 0.263 | 0.1096 / 0.259 |
| `nano-pal6` | NE, NE, NE | 51 of 57 | pass | 1.322 | 0.1096 / 0.259 |
| `nano-fp16` | GPU, NE, NE | 56 of 57 | pass | 0.065 | 0.0020 / 0.110 |
| **`nano-8bit`** | GPU, NE, NE | 55 of 57 | pass | 0.263 | 0.0112 / 0.064 |
| `nano-pal8` | GPU, NE, NE | 56 of 57 | pass | 0.263 | 0.0122 / 0.117 |
| `nano-lin8` | GPU, NE, NE | 56 of 57 | pass | 0.795 | 0.0229 / 0.153 |
| `nano-6s8` | GPU, NE, NE | 53 of 57 | pass | 0.263 | 0.0489 / 0.188 |
| `nano-e6d8` | GPU, NE, NE | 51 of 57 | pass | 0.263 | 0.1085 / 0.247 |
| `nano-pal6` | GPU, NE, NE | 51 of 57 | pass | 1.322 | 0.1085 / 0.247 |

The float16 rows reproduce docs/benchmarks.md. With 8 bits the tokens are those of float16
except at the known near-ties; the logit error is 4 times float16's with lookup tables and 12
times with linear quantization. Every token difference of the 8-bit candidates, with the
reference's margin at that step:

| Variant, units | Case | Step | Reference margin | Logit error of the run |
| --- | --- | --- | --- | --- |
| `nano-fp16`, both settings | `cmn_hans_cn-1759`, verbatim | 61 | 0.0006 | 0.065 |
| `nano-8bit`, both settings; `nano-pal8`, both settings | `cmn_hans_cn-1759`, clean | 61 | 0.0009 | 0.263 |
| `nano-8bit`, GPU, NE, NE | `fr_fr-1735`, clean | 105 | 0.031 | 0.263 |
| `nano-lin8`, both settings | `cmn_hans_cn-1759`, verbatim | 61 | 0.0006 | 0.795 |

All three are among the six near-ties of the reference itself (docs/model-contract.md, section 7).
The 6-bit candidates differ at real margins: `cmn_hans_cn-1759` at step 13 (0.104 verbatim, 0.116
clean) and `en_us-1852` at step 64 (0.050, 0.034) in all three, `pt_br-1797` at step 20 (0.100,
0.108) in `nano-pal6`, `fr_fr-1735` at step 105 (0.031 clean, 0.055 verbatim) in `nano-e6d8`.

### Step 3: word error rates on the quick tier

WER in percent (CER for zh, ja, ko) with the harness's 95% intervals. "OASR 4 sets" is the
unweighted mean of AMI, Earnings-22, Monsoon and VoxPopuli. The original model's AMI figure
holds the repetition loop that the runtime's guard stops (docs/evaluation.md).

All three models on the Neural Engine, the iPhone setting. `nano-fp16` had not been evaluated
on this setting before; its row is new:

| System | LibriSpeech clean | LibriSpeech other | AMI | Earnings-22 | Monsoon | VoxPopuli | OASR 4 sets, macro | FLEURS 14, macro | HushBench, clips with words |
|---|---|---|---|---|---|---|---|---|---|
| Nano, original (PyTorch, float32, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 16.87 (6.37-37.71) | 5.07 (3.95-5.79) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 6.75 (3.99-11.88) | 4.25 (3.73-4.77) | 1 of 100 |
| `nano-fp16` | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.33-10.35) | 5.02 (3.90-5.73) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.61 (3.95-5.20) | 4.25 (3.75-4.78) | 1 of 100 |
| **`nano-8bit`** | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.34-10.49) | 4.95 (3.81-5.67) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.59 (3.92-5.21) | 4.25 (3.74-4.77) | 1 of 100 |
| `nano-pal8` | 1.09 (0.74-1.52) | 2.53 (1.90-3.33) | 8.40 (6.37-10.46) | 4.96 (3.81-5.70) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.61 (3.94-5.21) | 4.24 (3.73-4.76) | 1 of 100 |
| `nano-lin8` | 1.09 (0.72-1.54) | 2.57 (1.94-3.39) | 8.28 (6.33-10.36) | 5.05 (4.04-5.70) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.60 (3.97-5.20) | 4.27 (3.76-4.80) | 1 of 100 |
| `nano-6s8` | 1.07 (0.72-1.50) | 2.60 (1.92-3.49) | 8.40 (6.37-10.46) | 5.09 (3.95-5.82) | 3.24 (2.62-3.88) | 1.85 (1.36-2.39) | 4.65 (3.98-5.25) | 4.23 (3.73-4.76) | 1 of 100 |
| `nano-e6d8` | 1.07 (0.72-1.50) | 2.57 (1.91-3.46) | 8.40 (6.33-10.54) | 5.07 (3.95-5.79) | 3.24 (2.62-3.88) | 1.85 (1.36-2.39) | 4.64 (3.97-5.26) | 4.26 (3.75-4.78) | 1 of 100 |
| `nano-pal6` | 1.07 (0.72-1.50) | 2.62 (1.95-3.50) | 8.40 (6.33-10.54) | 5.09 (3.95-5.82) | 3.24 (2.62-3.88) | 1.85 (1.36-2.39) | 4.65 (3.97-5.26) | 4.26 (3.75-4.79) | 1 of 100 |

Encoder on the GPU, CrossKV and decoder on the Neural Engine. The `nano-fp16` row is the
published evaluation's own result files; re-running it with today's tools gave the same tokens on
all 1,817 utterances:

| System | LibriSpeech clean | LibriSpeech other | AMI | Earnings-22 | Monsoon | VoxPopuli | OASR 4 sets, macro | FLEURS 14, macro | HushBench, clips with words |
|---|---|---|---|---|---|---|---|---|---|
| `nano-fp16` | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.33-10.35) | 5.05 (3.95-5.76) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.61 (3.96-5.21) | 4.26 (3.74-4.78) | 1 of 100 |
| **`nano-8bit`** | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.33-10.35) | 5.00 (3.85-5.73) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.60 (3.94-5.20) | 4.23 (3.73-4.76) | 1 of 100 |
| `nano-pal8` | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.40 (6.37-10.46) | 5.02 (3.85-5.76) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.62 (3.95-5.23) | 4.23 (3.73-4.75) | 1 of 100 |
| `nano-lin8` | 1.09 (0.72-1.54) | 2.60 (1.94-3.41) | 8.28 (6.33-10.36) | 5.00 (3.90-5.70) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 4.59 (3.94-5.19) | 4.28 (3.76-4.81) | 1 of 100 |
| `nano-6s8` | 1.11 (0.74-1.55) | 2.62 (1.94-3.52) | 8.40 (6.37-10.46) | 5.04 (3.95-5.73) | 3.24 (2.62-3.88) | 1.85 (1.36-2.39) | 4.63 (3.98-5.23) | 4.25 (3.73-4.78) | 1 of 100 |
| `nano-e6d8` | 1.07 (0.72-1.50) | 2.60 (1.93-3.49) | 8.34 (6.31-10.42) | 5.09 (3.99-5.79) | 3.24 (2.62-3.88) | 1.85 (1.36-2.39) | 4.63 (3.97-5.23) | 4.27 (3.76-4.80) | 1 of 100 |
| `nano-pal6` | 1.07 (0.72-1.50) | 2.60 (1.93-3.49) | 8.34 (6.31-10.42) | 5.02 (3.95-5.70) | 3.24 (2.62-3.88) | 1.85 (1.36-2.39) | 4.61 (3.96-5.21) | 4.26 (3.74-4.78) | 1 of 100 |

The one HushBench clip with words is `mus-g016` in every row, the clip the original model also
writes words for.

Each candidate against `nano-fp16` on the same compute units, on the same utterances and
ground truth (paired bootstrap; difference in percentage points, 95% interval):

| Candidate | Units | English 6 sets, pooled | FLEURS 14, macro | Sets worse than float16 |
|---|---|---|---|---|
| **`nano-8bit`** | NE, NE, NE | -0.02 (-0.04 to +0.01) | -0.00 (-0.07 to +0.05) | none |
| `nano-pal8` | NE, NE, NE | -0.01 (-0.03 to +0.00) | -0.01 (-0.07 to +0.04) | none |
| `nano-lin8` | NE, NE, NE | +0.01 (-0.03 to +0.05) | +0.02 (-0.04 to +0.07) | none |
| `nano-6s8` | NE, NE, NE | +0.03 (+0.00 to +0.06) | -0.02 (-0.09 to +0.04) | Earnings-22 +0.07 (+0.05 to +0.09) |
| `nano-e6d8` | NE, NE, NE | +0.02 (-0.01 to +0.06) | +0.00 (-0.05 to +0.06) | Earnings-22 +0.05 (+0.05 to +0.06) |
| `nano-pal6` | NE, NE, NE | +0.04 (-0.00 to +0.08) | +0.01 (-0.06 to +0.07) | Earnings-22 +0.07 (+0.05 to +0.09); FLEURS French +0.36 (+0.07 to +0.76) |
| **`nano-8bit`** | GPU, NE, NE | -0.01 (-0.02 to -0.01) | -0.02 (-0.06 to +0.01) | none |
| `nano-pal8` | GPU, NE, NE | -0.00 (-0.02 to +0.01) | -0.02 (-0.06 to +0.01) | none |
| `nano-lin8` | GPU, NE, NE | -0.01 (-0.04 to +0.03) | +0.02 (-0.02 to +0.08) | none |
| `nano-6s8` | GPU, NE, NE | +0.02 (-0.01 to +0.06) | -0.01 (-0.08 to +0.06) | none |
| `nano-e6d8` | GPU, NE, NE | +0.02 (-0.02 to +0.06) | +0.01 (-0.06 to +0.09) | Earnings-22 +0.04 (+0.03 to +0.05) |
| `nano-pal6` | GPU, NE, NE | +0.00 (-0.04 to +0.04) | +0.00 (-0.08 to +0.08) | none |

Earnings-22 is two sessions in the quick tier, so its interval is the spread of two numbers
(permutation p 0.5 in every row): the 6-bit encoder was worse on both sessions in four of the
six runs, which is a weak signal by itself. No difference survives Holm correction. Every
candidate is also non-inferior to the original PyTorch model at the evaluation's margins (0.10
points on the English sets, 0.15 on FLEURS).

Tokens against the original model's, per utterance (the reference's own top-two logit gap at the
first differing step; 2 further differences in every row are the repetition guard, as for
`nano-fp16`):

| System | Units | Utterances with the original's tokens | Flips by gap: <0.01 / 0.01-0.1 / 0.1-0.3 / 0.3-0.5 / >=0.5 | Largest gap at a flip |
|---|---|---|---|---|
| `nano-fp16` | NE, NE, NE | 1793 of 1817 (98.7%) | 9 / 12 / 1 / 0 / 0 | 0.138 |
| **`nano-8bit`** | NE, NE, NE | 1779 (97.9%) | 12 / 21 / 3 / 0 / 0 | 0.174 |
| `nano-pal8` | NE, NE, NE | 1778 (97.9%) | 12 / 22 / 3 / 0 / 0 | 0.158 |
| `nano-lin8` | NE, NE, NE | 1760 (96.9%) | 12 / 35 / 7 / 1 / 0 | 0.348 |
| `nano-6s8` | NE, NE, NE | 1722 (94.8%) | 8 / 54 / 22 / 5 / 4 | 1.072 |
| `nano-e6d8` | NE, NE, NE | 1708 (94.0%) | 9 / 58 / 29 / 3 / 8 | 1.072 |
| `nano-pal6` | NE, NE, NE | 1671 (92.0%) | 11 / 70 / 47 / 7 / 9 | 1.072 |
| `nano-fp16` | GPU, NE, NE | 1806 (99.4%) | 8 / 1 / 0 / 0 / 0 | 0.011 |
| **`nano-8bit`** | GPU, NE, NE | 1789 (98.5%) | 10 / 15 / 1 / 0 / 0 | 0.138 |
| `nano-pal8` | GPU, NE, NE | 1783 (98.1%) | 12 / 18 / 2 / 0 / 0 | 0.158 |
| `nano-lin8` | GPU, NE, NE | 1758 (96.8%) | 11 / 37 / 8 / 1 / 0 | 0.348 |
| `nano-6s8` | GPU, NE, NE | 1721 (94.7%) | 9 / 57 / 22 / 3 / 3 | 1.072 |
| `nano-e6d8` | GPU, NE, NE | 1711 (94.2%) | 10 / 57 / 28 / 3 / 6 | 1.072 |
| `nano-pal6` | GPU, NE, NE | 1676 (92.2%) | 11 / 68 / 45 / 7 / 8 | 1.072 |

Reading:

- **8 bits holds.** With either method no set is worse than float16 on either setting, the
  aggregates are within 0.02 points, and nothing new appears on HushBench. Lookup tables change
  fewer transcripts than linear quantization (36 and 26 flips for `nano-8bit` against 55 and 57)
  and none at a gap above 0.18; linear quantization has flips at gaps up to 0.35.
- **A fact about float16 that was not known**: with the encoder on the Neural Engine,
  `nano-fp16` itself differs from the original on 22 utterances, against 9 with the encoder on
  the GPU, one of them at a gap of 0.138. Its word error rates are the same. So on a phone
  `nano-8bit` is being compared with a float16 baseline of 98.7%, not 99.4%.
- **6 bits does not hold.** The aggregates stay within 0.04 points, but 5% to 8% of the
  utterances change, 3 to 9 of them at gaps of 0.5 and more (places where the original model
  was not in doubt), the parity cases show differences at margins of 0.03 to 0.12, and on the
  Neural Engine setting Earnings-22 comes out worse in all three 6-bit candidates.

### Step 4: size, loading, speed and memory

`ctk-parity bench`: the 28 bundled clips (488 s of audio), three passes, fastest pass; two runs
per setting, the settings interleaved. Run 1 followed `python -m ctk.clean`, so its load is a
first load (Core ML's device cache empty); run 2 is a cached load.

| Variant | Compute units | Times real time, run 1 / run 2 | ms per decoder step | Encoder, ms per clip | Peak memory, run 1 / run 2 | Load, first / cached | Texts equal to Cohere's 28 |
|---|---|---|---|---|---|---|---|
| `nano-fp16` | NE, NE, NE | 93.5 / 94.3 | 1.57 / 1.56 | 57 / 57 | 0.16 GB / 0.06 GB | 16.4 / 0.2 s | 27 / 27 |
| **`nano-8bit`** | NE, NE, NE | 116.3 / 117.6 | 1.13 / 1.11 | 56 / 56 | 0.31 GB / 0.06 GB | 19.1 / 0.2 s | 28 / 28 |
| `nano-lin8` | NE, NE, NE | 95.2 / 95.2 | 1.55 / 1.54 | 56 / 57 | 0.26 GB / 0.06 GB | 18.2 / 0.2 s | 27 / 27 |
| `nano-pal6` | NE, NE, NE | 114.9 / 116.3 | 1.13 / 1.12 | 56 / 57 | 0.31 GB / 0.06 GB | 22.3 / 0.2 s | 25 / 25 |
| `nano-6s8` | NE, NE, NE | 116.3 / 116.3 | 1.13 / 1.12 | 56 / 57 | 0.31 GB / 0.06 GB | 21.0 / 0.2 s | 26 / 26 |
| `nano-fp16` | GPU, NE, NE | 108.7 / 109.9 | 1.59 / 1.56 | 29 / 29 | 0.34 GB / 0.33 GB | 1.4 / 0.8 s | 27 / 27 |
| **`nano-8bit`** | GPU, NE, NE | 137.0 / 137.0 | 1.14 / 1.12 | 32 / 32 | 0.35 GB / 0.33 GB | 0.9 / 0.4 s | 28 / 28 |
| `nano-lin8` | GPU, NE, NE | 109.9 / 112.4 | 1.57 / 1.54 | 29 / 28 | 0.40 GB / 0.39 GB | 2.2 / 1.7 s | 27 / 27 |
| `nano-pal6` | GPU, NE, NE | 140.8 / 142.9 | 1.13 / 1.11 | 28 / 28 | 0.39 GB / 0.38 GB | 2.5 / 2.0 s | 25 / 25 |
| `nano-6s8` | GPU, NE, NE | 142.9 / 142.9 | 1.11 / 1.12 | 28 / 28 | 0.36 GB / 0.35 GB | 2.4 / 1.9 s | 26 / 26 |
| `nano-fp16` | GPU, GPU, CPU | 131.6 / 131.6 | 1.24 / 1.25 | 28 / 28 | 0.33 GB / 0.32 GB | 1.2 / 1.1 s | 27 / 27 |
| **`nano-8bit`** | GPU, GPU, CPU | 128.2 / 128.2 | 1.24 / 1.25 | 32 / 32 | 0.35 GB / 0.33 GB | 1.2 / 0.4 s | 27 / 27 |

- **Lookup tables make the decoder faster on the Neural Engine**: 1.12 ms per step against 1.57
  for float16 and 1.55 for linear 8-bit weights, so the whole pass is 24% faster than float16 on
  both Neural Engine settings. Why is not known (the plan places the same operations on the same
  device); it was the same in every run here and in the parity runs. On the CPU the decoder step
  is the same as float16's.
- **Memory** is the process's peak physical footprint, which does not count what the Neural
  Engine holds nor mapped weight files (docs/benchmarks.md). On that measure the cached runs are
  equal to float16. The first load after the cache is cleared costs more with compressed weights
  (0.26 to 0.31 GB against 0.16 GB), once.
- **Loading**: the first load on the Neural Engine is its compilation and takes 16 to 22 s for
  every variant; a cached load takes 0.2 s.
- **The float16 figures are higher than those in docs/benchmarks.md** (62 and 84 times real time
  on 2026-12-10 for the two Neural Engine settings, 2.2 to 2.4 ms per decoder step). The same
  `work.nosync/coreml/nano-fp16` folder gave 92.6 times real time and 1.58 ms per step today
  with all three models on the Neural Engine, so it is not the form of the models. The tools were
  rebuilt from a later commit and the machine was quieter; which of the two it is was not
  investigated. Compare the rows of this table with each other, not with the published one.
  (Looked into on 2026-12-12: it was neither. The figures of 2026-12-10 were taken while
  something else was using the Neural Engine; [benchmarks.md](benchmarks.md), "What changes
  the speed", has the test, and its speed table now gives the figures of 2026-12-11 and 12.)

### Which weights make the error

Measured on the parity clips, before any quick-tier run of the resulting recipes.

**Encoder, 6 bits.** Lookup tables of 6 bits for one group of weights only, the rest float16;
encoder on the GPU, where float16 itself is at 0.0020 / 0.110 (median / worst clip):

| 6-bit lookup tables only in | Constants | Encoder error |
| --- | --- | --- |
| the subsampler (linear layer and two pointwise convolutions) | 3 | 0.0787 / 0.222 |
| blocks 0 to 11 | 144 | 0.0194 / 0.182 |
| blocks 12 to 23 | 144 | 0.0400 / 0.116 |
| the feed-forward modules | 144 | 0.0364 / 0.134 |
| the attention modules | 96 | 0.0222 / 0.079 |
| the pointwise convolutions of the blocks | 48 | 0.0247 / 0.115 |
| everything | 291 | 0.1085 / 0.247 |
| everything but the subsampler | 288 | 0.0489 / 0.188 |

The subsampler, 0.9% of the encoder's weights, makes more error alone than any other group:
it is the input of the whole stack. Left in float16 it halves the 6-bit error and costs 4 MB.
At 8 bits the same step is small but free (3 MB): 0.0122 / 0.117 to 0.0112 / 0.064 on the GPU,
0.0208 / 0.151 to 0.0178 / 0.152 on the Neural Engine. It is in the recipe. For linear
quantization it gave 0.0229 to 0.0172 on the GPU and nothing on the Neural Engine (0.0234 to
0.0226).

**Decoder side, 8 bits.** Teacher-forced logit error on the Neural Engine (float16: 0.065):

| CrossKV | TextDecoder | Largest logit error |
| --- | --- | --- |
| 8-bit tables | 8-bit tables | 0.263 |
| 8-bit tables | 8-bit tables, embedding (and output head) float16 | 0.232 |
| float16 | 8-bit tables | 0.256 |
| 8-bit tables | float16 | 0.105 |
| float16 | float16 except the embedding, 8-bit tables | 0.178 |
| 6-bit tables | 6-bit tables | 1.322 |

No single part carries the decoder's error: the embedding alone gives 0.18, everything but the
embedding 0.23, CrossKV alone 0.105 against float16's 0.065. Keeping the embedding in float16
would cost 17 MB for 0.03, so it is compressed.

**6 bits, by model.** The 6-bit decoder is what moves tokens at middling margins (8-bit encoder
with 6-bit CrossKV and decoder: 49 of 57 parity cases, differences at margins up to 0.23, and a
difference in the long recording, which the harness cannot judge and counts as a failure). The
6-bit encoder is what makes the flips at gaps of 0.5 and more (8 of them with an 8-bit decoder,
4 with the subsampler in float16 as well). Since the encoder is four fifths of the bytes, a
6-bit variant saves 100 MB over `nano-8bit` only by taking the encoder to 6 bits, and that is
the part with the large flips. No 6-bit variant is kept.

## 2B

Candidates:

| Candidate | Encoder | CrossKV and decoder |
| --- | --- | --- |
| `2b-lin8` | linear, 8 bits, every weight | linear, 8 bits |
| `2b-pal8` | lookup tables, 8 bits, every weight | lookup tables, 8 bits |
| **`2b-8bit`** | lookup tables, 8 bits, subsampler left in float16 | lookup tables, 8 bits |

### Size

| Variant | AudioEncoder | CrossKV | TextDecoder | Whole folder | Of float16 |
|---|---|---|---|---|---|
| `2b-fp16` | 3949.2 MB | 36.2 MB | 269.1 MB | 4256.4 MB | 100% |
| **`2b-8bit`** | 2024.5 MB | 18.7 MB | 138.6 MB | 2183.7 MB | 51% |
| `2b-pal8` | 2019.2 MB | 18.7 MB | 138.6 MB | 2178.4 MB | 51% |
| `2b-lin8` | 1980.0 MB | 18.2 MB | 135.2 MB | 2135.2 MB | 50% |

### The 57 parity cases

| Variant | Compute units | Tokens equal | Harness verdict | Largest logit error | Encoder error, median / worst clip | Encoder, ms per window |
|---|---|---|---|---|---|---|
| `2b-fp16` | GPU, NE, NE | 57 of 57 | pass | 0.097 | 0.0069 / 0.072 | 95 |
| **`2b-8bit`** | GPU, NE, NE | 54 of 57 | pass | 0.262 | 0.0312 / 0.240 | 106 |
| `2b-pal8` | GPU, NE, NE | 54 of 57 | pass | 0.262 | 0.0739 / 0.410 | 115 |
| `2b-lin8` | GPU, NE, NE | 50 of 57 | pass | 1.197 | 0.0736 / 0.482 | 96 |
| **`2b-8bit`** | CPU, NE, NE | 53 of 57 | pass | 0.262 | 0.0666 / 0.260 | 598 |
| **`2b-8bit`** | NE, NE, NE | 33 of 57 | **fail** | 0.262 | 0.4526 / 0.847 | 214 |

The float16 row reproduces docs/benchmarks.md. Token differences with the encoder on the GPU,
all at steps where the reference's own margin is small:

| Variant | Case | Step | Reference margin |
| --- | --- | --- | --- |
| `2b-8bit`, `2b-pal8` | `ja_jp-1744`, verbatim and clean | 10 | 0.0035 and 0.0036 |
| `2b-8bit` | `en_us-1852`, verbatim | 57 | 0.051 |
| `2b-pal8` | `es_419-1729`, clean | 49 | 0.018 |
| `2b-lin8` | `ar_eg-1795`, verbatim and clean | 7 | 0.025 and 0.041 |
| `2b-lin8` | `en_us-1852`, verbatim and clean | 57 | 0.051 and 0.066 |
| `2b-lin8` | `ja_jp-1744`, clean | 3 | 0.088 |
| `2b-lin8` | `pl_pl-1769`, verbatim and clean | 17 | 0.154 and 0.152 |

With the encoder on the CPU `2b-8bit` differs in `ja_jp-1744` (both modes, 0.0035),
`es_419-1729` clean (0.018) and `pl_pl-1769` clean (step 21, 0.053).

### Word error rates on the quick tier

Encoder on the GPU, CrossKV and decoder on the Neural Engine, except in the last row, where the
encoder of `2b-8bit` is on the CPU (the setting it names for iOS, run here on the Mac). The
`2b-fp16` row is the published evaluation's own result files.

| System | LibriSpeech clean | LibriSpeech other | AMI | Earnings-22 | Monsoon | VoxPopuli | OASR 4 sets, macro | FLEURS 14, macro | HushBench, clips with words |
|---|---|---|---|---|---|---|---|---|---|
| 2B, original (PyTorch, float32, CPU) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.88 (3.10-4.38) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.63 (3.07-4.11) | 2.96 (2.49-3.43) | 0 of 100 |
| `2b-fp16` | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.83 (3.10-4.29) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.09) | 2.96 (2.49-3.43) | 0 of 100 |
| **`2b-8bit`** | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.96 (2.49-3.44) | 0 of 100 |
| `2b-pal8` | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.95 (2.49-3.43) | 0 of 100 |
| `2b-lin8` | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.86 (3.10-4.35) | 2.67 (2.11-3.24) | 1.60 (1.14-2.12) | 3.62 (3.06-4.10) | 2.94 (2.48-3.42) | 0 of 100 |
| **`2b-8bit`**, encoder on the CPU | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.95 (2.48-3.42) | 0 of 100 |

Against `2b-fp16` with its encoder on the GPU, on the same utterances (paired; percentage points,
95% interval), and the tokens against the original model's:

| Candidate | English 6 sets, pooled | FLEURS 14, macro | Sets worse than float16 | Utterances with the original's tokens | Flips by gap: <0.01 / 0.01-0.1 / 0.1-0.3 / 0.3-0.5 / >=0.5 | Largest gap at a flip |
|---|---|---|---|---|---|---|
| `2b-fp16` | | | | 1813 of 1817 (99.8%) | 3 / 1 / 0 / 0 / 0 | 0.013 |
| **`2b-8bit`** | +0.01 (+0.00 to +0.03) | +0.00 (-0.03 to +0.04) | none | 1799 (99.0%) | 3 / 15 / 0 / 0 / 0 | 0.058 |
| `2b-pal8` | +0.01 (+0.00 to +0.03) | -0.00 (-0.02 to +0.02) | none | 1803 (99.2%) | 2 / 12 / 0 / 0 / 0 | 0.097 |
| `2b-lin8` | +0.00 (-0.01 to +0.02) | -0.01 (-0.03 to +0.00) | none | 1792 (98.6%) | 4 / 17 / 4 / 0 / 0 | 0.269 |
| **`2b-8bit`**, encoder on the CPU | +0.01 (+0.00 to +0.03) | -0.01 (-0.03 to +0.01) | none | 1795 (98.8%) | 4 / 18 / 0 / 0 / 0 | 0.097 |

In words: against `2b-fp16`, both lookup-table builds make 2 more errors on LibriSpeech clean (50
to 52 of 5,029 words, one speaker; paired +0.04, 0.00 to +0.12), 1 more on Earnings-22 (209 to
210 of 5,460) and 1 fewer on FLEURS (601 to 600 of 20,245). The other four sets are equal.

Reading:

- **8 bits holds for 2B with either method**, with the encoder on the GPU: no set is worse than
  `2b-fp16`, the aggregates are within 0.01 points, and HushBench stays at 0 of 100.
- **Plain 8-bit rounding does not ruin the 2B encoder here.** Another port reports that it does
  (per-frame cosine down to -0.66, damage starting in layers 3 to 7) and ships float16 only. In
  this build, per-channel linear quantization of every weight moves the encoder output by 7%
  (median over the parity clips; 48% on the worst clip), and the transcripts hold: 98.6% of the
  quick-tier utterances keep the original's tokens and the word error rates are those of
  float16. It is the weaker of the two methods all the same: its logit error is 4.6 times that
  of the lookup tables, its flips reach gaps of 0.27 against 0.06 to 0.10, and it changes 7 of
  the 57 parity cases against 3. Its largest weight errors sit in the feed-forward down
  projections of blocks 5 to 12 and of block 45; the other port places the start of its damage
  in layers 3 to 7. Their result was not reproduced; what differs between the two builds is not
  known (their conversion is not public).
- **The lookup tables match float16**, as the third port reports for its own build.
- **The encoder error does not predict the transcripts for 2B.** Leaving the subsampler in
  float16 brings the encoder error from 0.074 to 0.031, but on the quick tier the two builds
  cannot be told apart (1799 and 1803 utterances with the original's tokens, every flip at a gap
  below 0.1). The recipe keeps the float16 subsampler because it was chosen on the parity
  clips before the quick tier ran, costs 5 MB, and is the same rule as for Nano; the quick tier
  gives no reason for it and none against.

### Which weights make the encoder error

Encoder on the GPU, parity clips, median / worst clip (float16: 0.0069 / 0.072):

| Compressed | Method | Encoder error |
| --- | --- | --- |
| every weight | linear, 8 bits | 0.0736 / 0.482 |
| every weight but the subsampler | linear, 8 bits | 0.0689 / 0.257 |
| every weight | lookup tables, 8 bits | 0.0739 / 0.410 |
| only the subsampler (3 constants) | lookup tables, 8 bits | 0.0821 / 0.389 |
| every weight but the subsampler | lookup tables, 8 bits | 0.0312 / 0.240 |

With lookup tables, the subsampler's three weights alone give the error of the whole build; with
linear quantization the rest of the weights give the same 7% without it. A likely reason, not
measured stage by stage here: this encoder amplifies what enters it (the float16 work measured
that the error of the residual stream grows 4 to 10 times in blocks 45 to 47,
see "2B on the Neural Engine" below), and a weight error of 0.7% in the first linear layer is far above the
0.03% that float16 has in the stream at that point.

### On the Neural Engine

The float16 2B encoder (3.7 GB) does not run on the Neural Engine: with it allowed, Core ML
places all 5,965 operations on the CPU. **The 8-bit encoder (2.0 GB) does**: all 5,965
operations are placed on the Neural Engine, the first load takes 43 s (its compilation), and a
35 s window takes 214 ms on this Mac, against 95 to 106 ms on the GPU and 598 ms on the CPU.
No splitting into stages was needed for that.

**But its output there is wrong.** With all three models on the Neural Engine the encoder
error is 0.45 (median) and 0.85 (worst clip), 33 of the 57 parity cases keep the reference's
tokens, and the differences are at margins up to 3.5: these are wrong transcripts, not
near-ties. CrossKV and the decoder are not the cause (they run on the Neural Engine in the
recommended Mac setting too, and the logit error is the same 0.262). The storage is not the
cause either: the same encoder is right on the GPU and on the CPU, and the linear 8-bit
encoder is wrong on the Neural Engine as well (0.07, 0.33 and 0.46 on three clips where the
lookup-table one has 0.47, 0.66 and 0.75). It is the Neural Engine's float16 arithmetic on
this graph. For Nano the same arithmetic costs 0.012 against 0.002 on the GPU
(encoder-export.md). Which operations go wrong, and why 2B and not
Nano, was found the next day: "2B on the Neural Engine", below. (This paragraph first guessed
at 2B's depth, its larger residual stream and the amplification in its last blocks. None of
the three is the cause.)

For `2b-8bit` as it is, the only setting for an iPhone is the encoder on the CPU, which is what
it names for iOS. On the Mac's CPU that setting is right (53 of 57 parity cases, the
differences at margins below 0.06; on the quick tier no set worse than `2b-fp16` and 98.8% of
the utterances with the original's tokens) and slow. Whether a phone has the memory for it is
not known. The variant made for the Neural Engine is `2b-8bit-ne`.

### Speed and memory

`ctk-parity bench` as for Nano: run 1 after `python -m ctk.clean` (first load), run 2 cached.

| Variant | Compute units | Times real time, run 1 / run 2 | ms per decoder step | Encoder, ms per clip | Peak memory, run 1 / run 2 | Load, first / cached | Texts equal to Cohere's 28 |
|---|---|---|---|---|---|---|---|
| `2b-fp16` | GPU, NE, NE | 55.9 / 55.9 | 2.68 / 2.69 | 95 / 95 | 2.31 GB / 2.19 GB | 10.8 / 7.6 s | 28 / 28 |
| **`2b-8bit`** | GPU, NE, NE | 64.1 / 64.5 | 1.91 / 1.90 | 115 / 115 | 2.44 GB / 2.19 GB | 8.1 / 3.0 s | 26 / 26 |
| `2b-lin8` | GPU, NE, NE | 56.5 / 56.5 | 2.62 / 2.62 | 96 / 96 | 2.52 GB / 2.43 GB | 15.1 / 9.7 s | 25 / 25 |
| **`2b-8bit`** | CPU, NE, NE | 23.1 / 23.0 | 1.94 / 1.94 | 595 / 598 | 0.31 GB / 0.27 GB | 5.5 / 4.5 s | 27 / 27 |
| **`2b-8bit`** | NE, NE, NE (wrong output) | 48.1 / 47.8 | 1.90 / 1.91 | 208 / 208 | 0.17 GB / 0.11 GB | 40.6 / 0.6 s | 16 / 16 |

- **`2b-8bit` is 15% faster than `2b-fp16` on the recommended Mac units** (64 against 56 times
  real time). As for Nano, the decoder step on the Neural Engine is faster with lookup tables
  (1.91 ms against 2.68); the encoder on the GPU is slower (115 ms per window against 95).
- **The GPU memory of the 2B encoder is not changed by 8 bits**: 2.19 GB in the cached runs for
  both, the figure docs/benchmarks.md traces to memory the GPU backend allocates. Lookup tables
  leave it as it is; linear 8-bit weights add 0.24 GB.
- **With the encoder on the CPU** the footprint is 0.3 GB and the speed 23 times real time on
  this Mac. This is the setting `2b-8bit` names for iOS; a phone's CPU is slower, and nothing
  says the footprint is the same there.
- **Loading** on the recommended units is faster than float16's (3.0 s against 7.6 s cached).
  The first load with the encoder on the Neural Engine takes 41 s.
- The texts differ from Cohere's in 2 of 28 clips for `2b-8bit` on the recommended units: the
  two near-ties of the parity table that fall in verbatim mode (`ja_jp-1744`, `en_us-1852`).

## 2B on the Neural Engine

Added on 2026-12-12, on the same Mac (Apple M5 Pro, macOS 27.2.1, coremltools 9.0) with the
`ctk-parity` built on 2026-12-11. The raw result files of that work are not kept in the repository; the
tables below are what they gave, and "How to repeat" gives the method.
The measurements of this section ran on the Mac; the variant was tried on an iPhone the same
evening ("Result", last point but one), and uploaded after that. The recipe changed once during the day
(the size of its scales, "How far to scale"); what is described is the recipe as it is in
`conversion/ctk/recipes.py`, and the build made before the change is called the first build.

### Result

- **The cause is found.** On the Neural Engine the output of a matrix product (a linear layer or
  a convolution) carries an absolute error that does not depend on how large the values are:
  about 7e-6 times the square root of the number of inputs, so 2.6e-4 for 1,280 inputs and
  4.5e-4 for the 3,840 inputs of a feed-forward's down projection. The 2B float16 recipe divides
  every feed-forward's up projection by 32 (`ffn_scale`, a guard against overflow in block 45),
  which makes every down projection's output 32 times smaller, so that this fixed error is 32
  times larger against it: 3% to 26% of what each feed-forward of the first blocks writes into
  the residual stream. The GPU and the CPU round relative to the values and do not show it.
- **No operation is broken, and the weight storage has nothing to do with it.** The same
  feed-forwards are wrong by the same amount with float16 weights. Attention and the convolution
  module are about as exact on the Neural Engine as on the CPU (0.9% and 0.4% of their output,
  against 0.4% and 0.6%).
- **A second, smaller error of the same kind sits in the subsampler**: its linear layer (4,096
  inputs) has an output RMS of 0.071, and 0.6% of it is lost on the Neural Engine before the
  first block. Once the feed-forwards are right, this and the other layers with small outputs
  (the attention's output projection, RMS 0.035; the second pointwise convolution, 0.15) are
  what is left.
- **The fix is a recipe, not a different model**: `2b-fp16-ne` is the 2B float16 encoder without
  the uniform feed-forward scale (the guard is kept for block 45 alone), with the subsampler's
  linear layer running 128 times larger and each layer that writes into the residual stream
  running at its own power of two, chosen from 2B's value ranges. All of it is exact: the
  float32 function is the same, bit for bit. `2b-8bit-ne` is its 8-bit form, the same size as
  `2b-8bit`.
- **How far to scale was measured from both sides.** With each layer's worst partial sum
  brought near 2^10, the Neural Engine's error is as small as with 2^12 or 2^14; at 2^8 it is
  half as much again. And 2^10 leaves room under float16's largest value: on 289 windows of
  other audio (speech, noise, music, recorded silence, made-up signals) no scaled layer comes
  nearer to it than 17 times, where the first build, at 2^12, came within 4.3 on recorded
  silence. For the products inside the feed-forwards and for the attention output projections
  the weights alone show that no input whatever can overflow with the recipe.
- **`2b-8bit-ne` is right on the Neural Engine.** Encoder error over the 28 parity clips: 0.026
  (median; worst clip 0.24), against 0.45 for `2b-8bit` there and 0.033 for the same weights on
  the GPU. `ctk-parity check --units ne` passes: 54 of the 57 cases have the reference's tokens
  and the other three are near-ties at margins of 0.0035 to 0.051, where `2b-8bit` fails with
  33. On the quick tier, with all three models on the Neural Engine, no set is worse than
  `2b-fp16`, nothing appears on HushBench, and 99.0% of the utterances have the original
  model's tokens (19 differ, every one at a gap below 0.06): the word error rates `2b-8bit` has
  with its encoder on the GPU.
- **It is right on an iPhone's Neural Engine too.** Tried on 2026-12-12 on an iPhone 16 Pro Max
  (iOS 27.3), with all three models on the Neural Engine and the demo app's benchmark over the
  57 cases: the original's tokens in 54, with the three near-ties of the Mac's Neural Engine
  (`en_us-1852` in verbatim mode, `ja_jp-1744` in both modes), at 27 times real time (302 ms
  per window, 4.2 ms per decoder step), in 2.6 GB of app memory, with a first load of 81 s.
  `2b-8bit` on the same phone gives 33 of 57 on the Neural Engine, its count on the Mac, and
  1.6 times real time with its encoder on the CPU. The table is in
  [benchmarks.md](benchmarks.md), "On an iPhone".
- **Published** on 2026-12-12, beside `2b-8bit`, which is unchanged. The published models
  are compiled from the packages of "Files on disk"; their weight files and programs are byte
  for byte those of the compiled copy that was measured here and on the phone.

### Where the Neural Engine goes wrong

Three steps, each on the Neural Engine, the CPU and the GPU with the same model, against the
float32 PyTorch reference.

**1. Block by block.** `2b-8bit`'s encoder rebuilt with one extra output per block
(`python -m ctk.export_encoder --model 2b --precision fp16 --taps`, then compressed as
`2b-8bit`). Core ML still places all of it on the Neural Engine, and the extra outputs do not
change what it computes there: the encoder error of each of six clips is the one of the build
without them, to three digits (0.379, 0.439, 0.594, 0.428, 0.468, 0.746). Error of the residual
stream after each stage, as the RMS over the frames of each frame's relative error (every
sub-module reads the stream through a per-frame norm, so this is what the next one sees), median
over the six clips:

| After | Neural Engine | CPU | GPU |
| --- | --- | --- | --- |
| the subsampler | 0.6% | 0.4% | 0.03% |
| block 0 | 5.3% | 0.3% | 0.2% |
| block 1 | 7.9% | 0.3% | 0.1% |
| block 2 | 9.8% | 0.3% | 0.2% |
| block 4 | 11% | 0.4% | 0.2% |
| block 11 | 15% | 0.6% | 0.3% |
| block 23 | 17% | 1.2% | 0.4% |
| block 35 | 20% | 1.6% | 0.6% |
| block 44 | 35% | 2.9% | 1.1% |
| block 47 | above 100% | 6.3% | 2.3% |

The Neural Engine departs in block 0 and never recovers. Nothing special happens in a late
block: blocks 45 to 47 amplify whatever reaches them on every unit, and on
the Neural Engine too much reaches them. (A plain relative RMS over the whole stream hides this
from block 5 on: frame 0 then holds a few very large values, 881 after block 5 and 7,100 from
block 12 on, and carries almost all of the stream's energy, while the elements of an ordinary
frame stay near 0.5.)

**2. Sub-module by sub-module.** A teacher-forced model: each of the 24 sub-modules of blocks 0
to 5 gets the float32 reference stream as its input and returns what it adds, so that no
sub-module sees another's error. Built from `ctk.encoder`'s own modules with the `2b-fp16`
recipe; 744 operations, all on the Neural Engine. Error of each sub-module's output relative to
that output, median over the blocks (and the range over the six blocks), six clips:

| Sub-module | Neural Engine | CPU | GPU |
| --- | --- | --- | --- |
| feed-forward 1 | 8.9% (3.1% to 20%) | 0.5% | 0.03% |
| attention | 0.9% (0.3% to 1.2%) | 0.4% | 0.04% |
| convolution module | 0.4% (0.3% to 0.7%) | 0.6% | 0.04% |
| feed-forward 2 | 15% (0.4% to 26%) | 0.6% | 0.03% |

These are float16 weights. With 8-bit lookup tables the Neural Engine's column is the same
(8.9%, 1.0%, 0.7%, 15%; the GPU then has 0.4% to 0.6% everywhere, the weight error of the
tables): the storage is not the cause. The 493 MB float16 model loads on the Neural Engine,
which the 3.7 GB encoder does not.

**3. Inside the feed-forward.** The feed-forwards alone, teacher-forced, with the feed-forward
scale varied; blocks 0 to 5, where the stream is small, and blocks 42 to 47. Absolute error (RMS)
of what a feed-forward adds to the stream on the Neural Engine:

| Feed-forward scale (`ffn_scale`) | Blocks 0 to 5 | Blocks 42 to 47 | Relative to the output: blocks 0 to 5; blocks 42 to 47 |
| --- | --- | --- | --- |
| 32 (the `2b-fp16` recipe) | 5.3e-3 to 7.1e-3 | 7.2e-3 to 7.3e-3 | 3.1% to 26%; 2.0% to 9.8% |
| 4 | not built | 9.2e-4 to 9.6e-4 | 0.27% to 1.3% |
| 1 (no scale) | 2.1e-4 to 2.6e-4 | 2.1e-4 to 3.7e-4 | 0.13% to 0.87%; 0.11% to 0.28% |
| 1/4 (up projection times 4) | 5.0e-5 to 1.8e-4 | not built | 0.07% to 0.21% |
| 1/32 (up projection times 32) | 2.7e-5 to 1.7e-4, and one overflow | not built | 0.04% to 0.15% |

(The two feed-forwards that write the values near 2,000 and 9,700, block 5's second and block
45's first, are left out of these ranges: their error is relative, 0.05% to 0.4% and 0.08%,
at every scale.)

The error is proportional to the scale and the same in every feed-forward, whatever that
feed-forward's output is: 7.2e-3 where the output has an RMS of 0.07 and where it has 0.36. What
the stream receives is half the down projection's output times the scale, so the down
projection's own output is off by the same 4.5e-4 at a scale of 32, of 4 and of 1 (blocks 42 to
47: 4.5e-4 to 4.6e-4, 4.6e-4 to 4.8e-4, 4.1e-4 to 7.4e-4). Below a scale of 1 the fixed error
keeps shrinking and what remains is the ordinary relative rounding. The scale cannot go on
shrinking, though: with the up projection 32 times larger, block 5's second feed-forward
overflows on every unit (its product passes 65,504). With a scale of 1 nothing overflowed on
the Neural Engine in blocks 42 to 47 on these clips, block 45 included.

### The cause: a fixed absolute error on every matrix product

A float16 product on the GPU is rounded relative to its size (relative error of a
feed-forward's output: 0.03%), and so, less well, on the CPU (0.5%). On the Neural Engine the
output of a `linear` or `conv` operation is off by an amount that does not shrink with the
values. The float16 work on Nano saw this on a test layer (encoder-export.md: "an absolute error floor of
roughly 2e-4" for 768 inputs); the measurements above give the same constant on the real model:

| Layer | Inputs | Measured absolute error | Per square root of the inputs |
| --- | --- | --- | --- |
| the float16 work's test layer | 768 | 2e-4 | 7.2e-6 |
| feed-forward down projection, 2B (blocks 42 to 47, scales 32 and 4) | 3,840 | 4.5e-4 to 4.8e-4 | 7.2e-6 to 7.8e-6 |
| subsampler's linear layer, 2B (0.60% of an RMS of 0.071) | 4,096 | 4.3e-4 | 6.7e-6 |
| attention output projection, 2B (blocks 0 to 5) | 1,280 | 2.3e-4 to 2.6e-4 | 6.4e-6 to 7.3e-6 |
| second pointwise convolution, 2B (blocks 0 to 5) | 1,280 | 2.3e-4 to 2.5e-4 | 6.4e-6 to 7.0e-6 |

The last two rows are the whole error of the attention and of the convolution module in step
2: on the Neural Engine each adds the same 2.4e-4 in every block, where the CPU's error follows
the size of the output (9e-5 to 5e-4) and the GPU's is 1e-5 to 4e-5. So the attention is "0.9%
wrong" there only because its output projection writes little (RMS 0.02 to 0.03 in blocks 1 to
5).

That is what a sum of products each rounded to about 2^-15 would give; how the Neural Engine
computes it is not known, and nothing here depends on it. What follows from it is a rule: **on
the Neural Engine a matrix product is as exact as its output is large.** The weights can be
scaled by a power of two and the output scaled back, which changes nothing in float32 and
shifts the error by the same factor (the float16 work on Nano showed that the multiply survives conversion
and that the error moves with it).

Which layers of 2B this matters for, from the value ranges of the float32 model on the 28
bundled clips (`python -m ctk.layer_scales --model 2b`; RMS of the output on the valid frames,
over the 48 blocks):

| Layer | Inputs | Output RMS: smallest / median / largest | The Neural Engine's error, share of the median |
| --- | --- | --- | --- |
| feed-forward gate projection | 1,280 | 0.64 / 1.27 / 2.4 | 0.02% |
| feed-forward up projection | 1,280 | 0.48 / 1.17 / 2.1 | 0.02% |
| **feed-forward down projection** | 3,840 | 0.05 / 0.38 / 50 | 0.12%; **3.8% with `ffn_scale` 32** |
| attention value projection | 1,280 | 0.40 / 1.14 / 2.2 | 0.02% |
| **attention output projection** | 1,280 | 0.023 / 0.035 / 0.13 | **0.75%** |
| first pointwise convolution | 1,280 | 2.6 / 3.2 / 3.8 | 0.01% |
| **second pointwise convolution** | 1,280 | 0.038 / 0.15 / 0.23 | **0.17%** |
| **subsampler's linear layer** | 4,096 | 0.071 | **0.66%** |
| attention query and key projections | 1,280 | 0.005 / 0.023 / 0.05 | 1.1%, which is why they already run 256 times larger (`qk_scale`) |

The layers in bold are the ones that write into the residual stream, whose elements have an RMS
near 0.5 in an ordinary frame. They are small by nature; the feed-forward scale made the largest
of them the smallest. Nano has the same layers and no feed-forward scale, which is why its
encoder is right on the Neural Engine (0.012).

It also explains why the error of 0.45 was nearly the same on every clip, easy or hard (0.29
to 0.85), where the CPU's and the GPU's errors differ by a factor of 20 between clips: it was
not the model's sensitivity, it was an error put into every frame. One thing of the 8-bit
report stays open: the linear 8-bit encoder was wrong on the Neural Engine too, but less (0.07,
0.33 and 0.46 on three clips where the lookup-table one had 0.47, 0.66 and 0.75). Its weights
reach the Neural Engine as integers times one scale per channel, so its products need not have
the size of the float16 ones; that was not examined.

### Remedies, one at a time

Each remedy is an exact rewrite (`ctk.encoder.AudioEncoder`: `ffn_scale`, `sub_scale`,
`layer_scales`). To rank them without an 8-minute compression per candidate, the float16 encoder
was built as a chain of four packages of 12 blocks each (under 1 GB, so each loads on the Neural
Engine; the stream passes between them as float16 values). With the `2b-fp16` recipe the chain
gives the published float16 figures on the CPU and the GPU (0.0461 / 0.257 and 0.0069 / 0.072)
and the 8-bit encoder's failure on the Neural Engine (0.45 / 0.84). Encoder error over the 28
parity clips, float16 weights; the geometric mean is given beside the median because a few
sensitive frames decide the error of a third of the clips (see "A note on the measure"):

| Encoder (float16 weights, chained) | Neural Engine: median / geometric mean / worst | Clips under 0.02 | GPU: median / worst | CPU: median / worst |
| --- | --- | --- | --- | --- |
| `2b-fp16` recipe (`ffn_scale` 32) | 0.446 / 0.466 / 0.84 | 0 | 0.0069 / 0.072 | 0.046 / 0.26 |
| 1. `ffn_scale` 1 | 0.046 / 0.049 / 0.37 | 9 | 0.0062 / 0.083 | 0.050 / 0.25 |
| 2. and the guard for block 45's first feed-forward only (up projection / 4) | 0.047 / 0.050 / 0.37 | 8 | 0.0062 / 0.084 | 0.050 / 0.25 |
| 3. and every feed-forward's down projection at its own scale | 0.044 / 0.043 / 0.35 | 11 | 0.0059 / 0.071 | 0.046 / 0.21 |
| 4. and every attention output projection | 0.035 / 0.036 / 0.36 | 10 | 0.0069 / 0.080 | 0.052 / 0.22 |
| 5. and every second pointwise convolution | 0.045 / 0.035 / 0.35 | 12 | 0.0067 / 0.073 | 0.045 / 0.22 |
| **6. and the subsampler's linear layer times 512** | **0.0113 / 0.0161 / 0.12** | 16 | 0.0066 / 0.092 | 0.037 / 0.24 |

(In steps 3 to 6 each layer runs so much larger that its worst partial sum comes near 2^12. How
far to go is the subject of "How far to scale" below; the recipe stops at 2^10.)

Reading:

- **Step 1 is the cure**: without the feed-forward scale the Neural Engine is where the CPU is.
- **Step 2 costs nothing** and keeps the one product that nears float16's limit (29,364 of
  65,504, in block 45) four times smaller, as before.
- **Steps 3 to 5 and step 6 need each other.** The per-layer scales alone (step 5) and the
  subsampler scale alone (first row of the next table) each leave the encoder near 0.04: two
  error sources of similar size, the subsampler's 0.6% at the input and the fixed error of the
  192 writers, and removing one leaves the other. Per-frame error of the stream after block 11:
  0.77% with the per-layer scales only, 0.52% with the subsampler scale only, 0.20% with both
  (GPU: 0.10%). Together they bring the Neural Engine to 0.011, between the GPU (0.0066) and
  the CPU (0.037), and to the level Nano has there (0.012).
- **The GPU and the CPU do not care** (their columns move with which sensitive frames are hit,
  not with the remedy): the rewrites are free where they are not needed.

No one kind of layer is the culprit. Each kind alone, on top of step 2 with the subsampler's
scale:

| Scaled, beside the subsampler's linear layer (times 512) | Neural Engine: median / geometric mean / worst | Clips under 0.02 | GPU: median / worst |
| --- | --- | --- | --- |
| no per-layer scale | 0.042 / 0.042 / 0.29 | 10 | 0.0052 / 0.089 |
| the feed-forward down projections | 0.028 / 0.032 / 0.25 | 9 | 0.0050 / 0.091 |
| the attention output projections | 0.039 / 0.037 / 0.31 | 10 | 0.0072 / 0.091 |
| the second pointwise convolutions | 0.037 / 0.039 / 0.27 | 8 | 0.0063 / 0.096 |
| all three (step 6) | 0.0113 / 0.0161 / 0.12 | 16 | 0.0066 / 0.092 |

The down projections matter most, and each kind alone leaves two thirds or more of the error
in place; only together do they reach 0.011.

#### A note on the measure

The median encoder error over 28 clips is a blunt tool once the error is small. In the clips
with a large error, one to five frames carry most of it: with `2b-8bit` on the GPU, one frame of
315 holds 89% of the squared error of `el_gr-1716`, three of 126 hold 84% of `it_it-1694`, while
the median frame is off by 1% in every clip. These are frames that blocks 45 to 47 are
sensitive to (the error of the stream grows 4 to 10 times there), and a
change of rounding anywhere moves which of them are hit; one frame of 126 that is wholly wrong
is an error of 0.09 for the clip, whatever else is right. So the column moves by 0.01 between
builds that differ in nothing that matters (step 4 against step 5), on every unit. The
geometric mean, the number of clips under 0.02 and the per-frame error of the stream before
block 45 are steadier, and the judgement that counts is the tokens: the parity cases and the
quick tier below.

### How far to scale: the target

The rule of the next sub-section scales a layer until its worst partial sum on the 28 bundled
clips is near a target. A larger target makes the Neural Engine's fixed error smaller against
the values, and leaves less room under float16's largest value, 65,504, for audio that is not
like the clips. Both sides were measured; the first build of the recipe used 2^12, the recipe
now uses 2^10.

**What the target buys.** The chained float16 encoder with every scale chosen for a target of
2^8, 2^10, 2^12 and 2^14 (the subsampler's scale by the same rule; guard as in step 2):

| Target for a layer's worst partial sum | Subsampler's scale | Neural Engine: median / geometric mean / worst | Clips under 0.02 | Error relative to 2^12, geometric mean over the clips | GPU: median / worst | 65,504 over the target |
| --- | --- | --- | --- | --- | --- | --- |
| no per-layer scale | 512 | 0.042 / 0.042 / 0.29 | 10 | 2.58 | 0.0052 / 0.089 | - |
| 2^8 | 32 | 0.021 / 0.024 / 0.23 | 14 | 1.50 | 0.0065 / 0.10 | 256 |
| **2^10 (the recipe)** | 128 | 0.0118 / 0.0172 / 0.22 | 18 | 1.07 | 0.0068 / 0.098 | 64 |
| 2^12 (the first build) | 512 | 0.0113 / 0.0161 / 0.12 | 16 | 1.00 | 0.0066 / 0.092 | 16 |
| 2^14 | 2,048 | 0.0116 / 0.0171 / 0.093 | 16 | 1.06 | 0.0063 / 0.091 | 4 |

From 2^10 up the Neural Engine does not notice the target. The three rows differ by 6% to 7% in
the geometric mean, and 2^10 is the better one against 2^12 in 11 of the 28 clips, 2^14 in 14: at
that point the scaled layers' fixed error is below everything else that is left (the rounding
the GPU has too, and the layers that are not scaled). At 2^8 it is not: half as much error
again, and worse than 2^12 in 22 of the 28 clips.

**What the target costs.** The value ranges were measured again, on the float32 model, on audio
the scales were not chosen from: 25 utterances from each of the seven
speech sets of the quick tier, all 100 clips of HushBench (no voice: silence, noise, music as
recorded), and 14 made-up signals that a microphone or a file can deliver (digital silence, a
constant, noise from -80 dBFS to hard clipping, tones, a click and a train of clicks, speech
amplified 30 times into clipping, speech 60 dB down, speech followed by digital silence). The
table gives the smallest ratio of 65,504 to a worst partial sum, with the layer and the sum; a
ratio of 1 is an overflow. "A value really written" is the largest output of any of these
layers, the sum every order of accumulation ends at, so the true margin of a unit lies between
that column and the worst-case columns before it:

| Audio | Windows | Layers the recipe scales | Down projections it leaves as they are | SwiGLU products | A value really written | With a target of 2^12: layers scaled | With 2^12: a value really written |
| --- | --- | --- | --- | --- | --- | --- | --- |
| the 28 bundled clips | 28 | 64.1 (`b12.conv.pw2`, 1,022) | 21.5 (`b6.ff2.down`, 3,040) | 8.9 (`b45.ff1`, 7,341) | not recorded | 16.0 (`b12.conv.pw2`, 4,089) | not recorded |
| LibriSpeech clean | 25 | 52.2 (`b0.ff2.down`, 1,255) | 21.9 (`b6.ff2.down`, 2,992) | 9.9 (`b45.ff1`, 6,626) | 21.9 (`b6.ff2.down`, 2,991) | 13.1 (`b0.ff2.down`, 5,019) | 16.2 (`b6.ff1.down`, 4,044) |
| LibriSpeech other | 25 | 63.4 (`b6.ff1.down`, 1,033) | 21.6 (`b6.ff2.down`, 3,029) | 9.9 (`b45.ff1`, 6,633) | 21.6 (`b6.ff2.down`, 3,028) | 15.9 (`b6.ff1.down`, 4,131) | 15.9 (`b6.ff1.down`, 4,120) |
| AMI | 25 | 49.4 (`b6.ff1.down`, 1,326) | 18.3 (`b6.ff2.down`, 3,580) | 9.6 (`b45.ff1`, 6,843) | 18.3 (`b6.ff2.down`, 3,578) | 12.3 (`b6.ff1.down`, 5,306) | 12.4 (`b6.ff1.down`, 5,281) |
| Earnings-22 | 25 | 52.6 (`b21.att.o`, 1,246) | 14.3 (`b6.ff2.down`, 4,588) | 9.7 (`b25.ff1`, 6,766) | 14.3 (`b6.ff2.down`, 4,586) | 13.1 (`b21.att.o`, 4,984) | 14.3 (`b6.ff2.down`, 4,586) |
| Monsoon | 25 | 38.8 (`b0.ff2.down`, 1,687) | 15.2 (`b6.ff2.down`, 4,304) | 10.3 (`b45.ff1`, 6,335) | 15.2 (`b6.ff2.down`, 4,302) | 9.7 (`b0.ff2.down`, 6,748) | 14.5 (`b6.ff1.down`, 4,526) |
| VoxPopuli | 25 | 61.5 (`b6.ff1.down`, 1,064) | 16.5 (`b6.ff2.down`, 3,982) | 11.7 (`b45.ff1`, 5,590) | 16.5 (`b6.ff2.down`, 3,980) | 15.4 (`b6.ff1.down`, 4,257) | 15.4 (`b6.ff1.down`, 4,246) |
| FLEURS, 14 languages | 25 | 35.5 (`b0.ff2.down`, 1,847) | 21.6 (`b6.ff2.down`, 3,027) | 8.6 (`b45.ff1`, 7,583) | 21.6 (`b6.ff2.down`, 3,026) | 8.9 (`b0.ff2.down`, 7,387) | 16.0 (`b6.ff1.down`, 4,088) |
| HushBench, music | 33 | 58.9 (`b6.ff1.down`, 1,111) | 21.2 (`b6.ff2.down`, 3,089) | 10.4 (`b45.ff1`, 6,271) | 21.2 (`b6.ff2.down`, 3,088) | 14.7 (`b6.ff1.down`, 4,445) | 14.8 (`b6.ff1.down`, 4,431) |
| HushBench, noise | 51 | 24.0 (`b2.ff1.down`, 2,734) | 21.4 (`b6.ff2.down`, 3,055) | 8.8 (`b28.ff2`, 7,479) | 21.5 (`b6.ff2.down`, 3,054) | 6.0 (`b2.ff1.down`, 10,937) | 12.0 (`b6.ff1.down`, 5,475) |
| HushBench, silence | 16 | 17.3 (`b1.att.o`, 3,781) | 23.2 (`b6.ff2.down`, 2,820) | 8.9 (`b28.ff2`, 7,398) | 23.3 (`b6.ff2.down`, 2,817) | 4.3 (`b1.att.o`, 15,122) | 6.3 (`b1.att.o`, 10,448) |
| made-up signals | 14 | 18.6 (`b1.ff1.down`, 3,520) | 20.2 (`b6.ff2.down`, 3,245) | 9.4 (`b28.ff2`, 7,001) | 20.2 (`b6.ff2.down`, 3,244) | 4.7 (`b1.ff1.down`, 14,080) | 7.6 (`b1.ff1.down`, 8,667) |

Reading:

- **The layers the recipe scales have room on every kind of audio**: 35 times or more on
  speech, 59 on music, 24 on noise, 17 on recorded silence, 19 on the made-up signals. What
  enlarges the sums is audio without a voice, and only in the first blocks: near-silent input
  (recorded silence, digital zeros, noise at -80 dBFS) makes block 1's attention output
  projection and its two feed-forwards sum to 3.9, 3.8 and 2.7 times what they do on the
  bundled clips, a single click the subsampler's linear layer to 3.1 times, noise the first
  feed-forward of block 2 to 2.8 times. No other layer passes 2.0 times (at 2.0: block 8's
  attention output projection on noise, and on speech the second feed-forward of block 0, on
  FLEURS).
- **With a target of 2^12 they did not have it**: 9 to 16 on speech, 6.0 on noise, and 4.3 on
  recorded silence, where block 1's attention output projection would really write 10,448, a
  ratio of 6.3 that is no worst case. The first build showed no sign of an overflow (it ran
  the 1,817 utterances of the quick tier, HushBench included, and every difference from the
  original's tokens was a near-tie), but on what an app records while nobody speaks it was a
  factor of six from one.
- **What is nearest the limit under the recipe is the model's own**, there with any table and
  with none. Seven down projections write its very large values (the second feed-forward of
  block 6: 2,800 to 4,600 on every kind of audio, a ratio of 14 to 23, and a value really
  written, not a bound). The SwiGLU product of block 45's first feed-forward reaches 22,400
  to 30,300 in every set, which the guard brings to 5,600 to 7,600 (ratio 8.6 to 11.7), and
  three more feed-forwards have products of up to 6,200 to 7,500 (blocks 25, 28 and 36).

**What does not depend on the audio at all.** Every sub-module reads the stream through an
RMSNorm, so its input has the same length whatever the stream holds, and for two kinds of
values that gives an upper limit from the weights alone, for every input there is
(`ctk.layer_scales.certain`; `python -m ctk.layer_scales --model 2b --check 2b-ne --certain`
prints them and fails if the recipe's table passes one):

- **No SwiGLU product can overflow under the recipe.** In 95 of the 96 feed-forwards a product
  cannot exceed 53,200 (second feed-forward of block 6; the largest measured there is 5,475),
  with no scale at all. The one exception is block 45's first: 108,300 without the guard,
  27,100 with it. So the guard is needed, and it is enough. (Measured products are 1/3 to 1/175
  of their limits.)
- **No attention output projection can overflow under the recipe.** Its worst partial sum
  cannot exceed 67 to 340 before scaling (measured: 1/5 to 1/17 of that) and 27,500 with the
  recipe's scales, a ratio of 2.4 or more in all 48 blocks. With the table for 2^12 three
  blocks pass the limit (ratios 0.60, 0.80, 0.95): there, an overflow was a matter of the
  audio.

Both limits were computed from the float32 weights and again from what the 8-bit package
stores (its lookup tables and the scaled layers as they are stored):
53,147 and 27,465, within 0.1% of the float32 figures in every layer.

For the down projections, the second pointwise convolutions and the subsampler's linear layer
no such limit was derived (the simple ones are hundreds of times above anything measured); for
them the table above is the evidence, on 289 windows.

So the recipe uses 2^10: the smallest target at which the Neural Engine's error has stopped
falling, and one at which no scaled layer comes nearer to float16's limit than the model's own
values do, on any audio measured.

### The recipe

`NAMED_ENCODER_RECIPES[("2b", "fp16", "ne")]` in `conversion/ctk/recipes.py`:

- `ffn_scale` 1, `qk_scale` 256, exact activations, plain norms: the `2b-fp16` recipe without its
  feed-forward scale.
- `sub_scale` 128: the subsampler's linear layer runs 128 times larger (worst partial sum 5.3
  before, 680 after).
- `layer_scales`, the table `2b-ne` (`LAYER_SCALE_EXPONENTS`): one power of two per layer, for
  185 of the 288 layers that can have one. The up projection of block 45's first feed-forward
  runs 4 times smaller (the guard). The down projections run 2 to 64 times larger (all but
  three of them 2 to 16 times), the attention output projections 32 to 128 times (one of them
  8 times), the second pointwise convolutions 8 to 32 times. Eight down projections are left as
  they are: seven that write the model's own large values, with worst partial sums of 860 to
  3,040 (first feed-forward of blocks 7, 8, 10 and 12, second of blocks 5, 6 and 10), and block
  45's first, which the guard brings from 9,714 to 2,430.

The rule that gives the table (`python -m ctk.layer_scales`, `conversion/ctk/layer_scales.py`):
for every layer, the largest sum of |input times weight| that any output reaches on the 28
bundled clips is measured on the float32 model, over all 438 rows; that is the worst partial
sum any order of accumulation can reach. The layer is scaled by the largest power of two that
keeps it at or under 2^10, 64 times below float16's limit of 65,504 (the CPU and the Neural
Engine accumulate in float16 and overflow beyond it). A feed-forward's
up projection is scaled down, never up, and only if its SwiGLU product would otherwise exceed
2^13. `python -m ctk.layer_scales --model 2b --check 2b-ne` measures again and compares: the
table in the recipe is what it prints. With the table the 184 layers that run larger, and the
subsampler's linear layer, write values with an RMS of 0.7 to 12 (median 1.8) instead of 0.02
to 1.1 (median 0.17), so the Neural Engine's fixed error is at most 0.06% of what any of them
writes. The scales are exact, so the clips decide only the
room against overflow, not the function; the table of the last sub-section is that room on
other audio, and for the products and the attention output projections it does not depend on
any audio.

What changes in the graph: 6,055 operations instead of 5,965 (186 multiplies added,
one after each scaled layer, and the 96 of the uniform scale gone), the same 632 weight
constants with the same names, the same size.

### `2b-8bit-ne`, measured

`2b-8bit-ne` was built from the recipes as anyone would build it (`python -m ctk.export_encoder
--model 2b --precision fp16 --recipe ne`, the decoder export into the same folder, `python -m
ctk.compress --variant 2b-8bit-ne`). Its CrossKV and TextDecoder are `2b-8bit`'s: the float16
packages have the same operations and constants as `2b-fp16`'s, and the compressed weight files
are byte for byte those of `2b-8bit`. Only the encoder differs, and it has the same size
(2,024.5 MB as a package, 2.18 GB for the folder).

Two builds are given. "The first build" is the same recipe with the table for a target of 2^12
(the recipe as it stood in commit `2806fc7`; its results are kept under the name `ne-t12`); it
was measured in full before the stress signals showed how little room that target leaves.
`2b-8bit-ne` is the build from the recipe as it is now, target 2^10. The two differ only in
how large the scales are (four times smaller now, and four layers no longer scaled), and the
measurements agree on that: where they differ it is by which near-ties fall.

**Encoder error**, 28 parity clips, the single 8-bit package that an iPhone would load (Python,
all operations on the unit named):

| Encoder (8-bit lookup tables, one package) | Neural Engine: median / geometric mean / worst | Clips under 0.02 | GPU: median / worst | CPU: median / worst |
| --- | --- | --- | --- | --- |
| `2b-8bit` | 0.453 / 0.468 / 0.85 | 0 | 0.031 / 0.24 | 0.067 / 0.26 |
| step 1 only (`ffn_scale` 1) | 0.061 / 0.056 / 0.37 | 8 | 0.033 / 0.25 | 0.060 / 0.25 |
| the recipe's first build, target 2^12 | 0.026 / 0.034 / 0.23 | 12 | 0.033 / 0.23 | 0.074 / 0.28 |
| **the recipe `ne`, target 2^10: `2b-8bit-ne`** | **0.026 / 0.033 / 0.24** | 12 | 0.033 / 0.24 | 0.075 / 0.28 |

With 8-bit weights the Neural Engine and the GPU meet: the weight error of the lookup tables
(0.03) is now the larger part on both, and the Neural Engine is, if anything, the nearer of the
two. The two targets cannot be told apart (the recipe's build is the better one in 16 of the
28 clips on the Neural Engine, by 5% in the geometric mean). The CPU's median moves between
0.06 and 0.075 from build to build, like `2b-8bit`'s 0.067: see the note on the measure.

**Where it runs.** All 6,055 operations of the encoder are placed on the Neural Engine, as
`2b-8bit`'s 5,965 are. The first load there takes 39 s (the Neural Engine's compilation), a 35 s window
208 ms; on the GPU a window takes 106 ms.

**The 57 parity cases** (`ctk-parity check`; compute units are encoder, CrossKV, decoder):

| Variant | Compute units | Tokens equal | Harness verdict | Largest logit error | Encoder error, median / worst clip | Encoder, ms per window | ms per decoder step |
|---|---|---|---|---|---|---|---|
| `2b-8bit` | NE, NE, NE | 33 of 57 | FAIL | 0.262 | 0.4526 / 0.847 | 214 | 1.93 |
| step 1 only (`ffn_scale` 1) | NE, NE, NE | 54 of 57 | pass | 0.262 | 0.0605 / 0.368 | 210 | 1.92 |
| the first build (target 2^12) | NE, NE, NE | 53 of 57 | pass | 0.262 | 0.0260 / 0.235 | 208 | 1.90 |
| the first build (target 2^12) | GPU, NE, NE | 55 of 57 | pass | 0.262 | 0.0331 / 0.235 | 178 | 1.91 |
| the first build (target 2^12) | CPU, NE, NE | 54 of 57 | pass | 0.262 | 0.0742 / 0.281 | 635 | 2.00 |
| `2b-8bit-ne` | NE, NE, NE | 54 of 57 | pass | 0.262 | 0.0261 / 0.237 | 208 | 1.87 |
| `2b-8bit-ne` | GPU, NE, NE | 55 of 57 | pass | 0.262 | 0.0333 / 0.235 | 116 | 1.90 |

(The time per window of a row is not always the encoder's: the Mac's lid was closed during
most of these runs, and it worked between naps. Undisturbed, the encoder of either build takes
208 ms per window on the Neural Engine, 106 to 115 ms on the GPU and about 600 ms on the CPU;
`2b-8bit`'s takes 106 to 115 ms on the GPU.)

Every token difference of these runs, with the reference's margin at that step:

| Variant, units | Case | Step | Original token -> ours | Reference margin | Logit error of the run | Accepted by the float16 rule | Text equal |
|---|---|---|---|---|---|---|---|
| step 1 only (`ffn_scale` 1), NE, NE, NE | `es_419-1729 row 000047, verbatim` | 49 | 13784 -> 5258 | 0.0174 | 0.262 | yes | no |
| step 1 only (`ffn_scale` 1), NE, NE, NE | `ja_jp-1744 row 000641, clean` | 10 | 13895 -> 486 | 0.0036 | 0.262 | yes | no |
| step 1 only (`ffn_scale` 1), NE, NE, NE | `ja_jp-1744 row 000641, verbatim` | 10 | 13895 -> 486 | 0.0035 | 0.262 | yes | no |
| the first build (target 2^12), NE, NE, NE | `en_us-1852 row 000300, verbatim` | 57 | 13764 -> 607 | 0.0508 | 0.262 | yes | no |
| the first build (target 2^12), NE, NE, NE | `ja_jp-1744 row 000641, clean` | 10 | 13895 -> 486 | 0.0036 | 0.262 | yes | no |
| the first build (target 2^12), NE, NE, NE | `ja_jp-1744 row 000641, verbatim` | 10 | 13895 -> 486 | 0.0035 | 0.262 | yes | no |
| the first build (target 2^12), NE, NE, NE | `pl_pl-1769 row 000040, clean` | 21 | 13765 -> 918 | 0.0531 | 0.262 | yes | no |
| the first build (target 2^12), GPU, NE, NE | `ja_jp-1744 row 000641, clean` | 10 | 13895 -> 486 | 0.0036 | 0.262 | yes | no |
| the first build (target 2^12), GPU, NE, NE | `ja_jp-1744 row 000641, verbatim` | 10 | 13895 -> 486 | 0.0035 | 0.262 | yes | no |
| the first build (target 2^12), CPU, NE, NE | `ja_jp-1744 row 000641, clean` | 10 | 13895 -> 486 | 0.0036 | 0.262 | yes | no |
| the first build (target 2^12), CPU, NE, NE | `ja_jp-1744 row 000641, verbatim` | 10 | 13895 -> 486 | 0.0035 | 0.262 | yes | no |
| the first build (target 2^12), CPU, NE, NE | `pl_pl-1769 row 000040, clean` | 21 | 13765 -> 918 | 0.0531 | 0.262 | yes | no |
| `2b-8bit-ne`, NE, NE, NE | `en_us-1852 row 000300, verbatim` | 57 | 13764 -> 607 | 0.0508 | 0.262 | yes | no |
| `2b-8bit-ne`, NE, NE, NE | `ja_jp-1744 row 000641, clean` | 10 | 13895 -> 486 | 0.0036 | 0.262 | yes | no |
| `2b-8bit-ne`, NE, NE, NE | `ja_jp-1744 row 000641, verbatim` | 10 | 13895 -> 486 | 0.0035 | 0.262 | yes | no |
| `2b-8bit-ne`, GPU, NE, NE | `ja_jp-1744 row 000641, clean` | 10 | 13895 -> 486 | 0.0036 | 0.262 | yes | no |
| `2b-8bit-ne`, GPU, NE, NE | `ja_jp-1744 row 000641, verbatim` | 10 | 13895 -> 486 | 0.0035 | 0.262 | yes | no |

These are the near-ties `2b-8bit` has on the GPU and the CPU (`ja_jp-1744` in both modes,
`en_us-1852` verbatim, `pl_pl-1769` clean, `es_419-1729`), and nothing else: the recipe's build
has one of them fewer than the first build on the Neural Engine, and the same two on the GPU.
On the Neural Engine `2b-8bit`'s encoder differed in 24 cases, at margins up to 3.5.

**The quick tier** (1,817 utterances, verbatim, language given, docs/evaluation.md), with all
three models on the Neural Engine and with the encoder on the GPU, next to `2b-fp16` and
`2b-8bit` on their recommended units (encoder on the GPU):

| System | LibriSpeech clean | LibriSpeech other | AMI | Earnings-22 | Monsoon | VoxPopuli | OASR 4 sets, macro | FLEURS 14, macro | HushBench, clips with words |
|---|---|---|---|---|---|---|---|---|---|
| 2B, original (PyTorch, float32, CPU) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.88 (3.10-4.38) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.63 (3.07-4.11) | 2.96 (2.49-3.43) | 0 of 100 |
| `2b-fp16` (GPU, NE, NE) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.83 (3.10-4.29) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.09) | 2.96 (2.49-3.43) | 0 of 100 |
| `2b-8bit` (GPU, NE, NE) | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.96 (2.49-3.44) | 0 of 100 |
| the first build (target 2^12) (NE, NE, NE) | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.95 (2.48-3.43) | 0 of 100 |
| the first build (target 2^12) (GPU, NE, NE) | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.96 (2.49-3.44) | 0 of 100 |
| `2b-8bit-ne` (NE, NE, NE) | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.95 (2.48-3.42) | 0 of 100 |
| `2b-8bit-ne` (GPU, NE, NE) | 1.03 (0.70-1.39) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.85 (3.10-4.32) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 3.62 (3.07-4.10) | 2.95 (2.48-3.42) | 0 of 100 |

Against `2b-fp16`, on the same utterances (paired; percentage points, 95% interval), and the
tokens against the original model's:

| Candidate | English 6 sets, pooled: delta pp (95% interval) | English 6 sets, macro | FLEURS 14, pooled | FLEURS 14, macro | Sets worse than float16 (paired interval above 0) | New HushBench clips with words |
|---|---|---|---|---|---|---|
| `2b-8bit` (GPU, NE, NE) | +0.01 (+0.00 to +0.03) | +0.01 (+0.00 to +0.02) | -0.00 (-0.04 to +0.03) | +0.00 (-0.03 to +0.04) | none | none |
| the first build (target 2^12) (NE, NE, NE) | +0.01 (+0.00 to +0.03) | +0.01 (+0.00 to +0.02) | -0.01 (-0.03 to +0.01) | -0.01 (-0.03 to +0.01) | none | none |
| the first build (target 2^12) (GPU, NE, NE) | +0.01 (+0.00 to +0.03) | +0.01 (+0.00 to +0.02) | -0.00 (-0.04 to +0.03) | +0.00 (-0.03 to +0.04) | none | none |
| `2b-8bit-ne` (NE, NE, NE) | +0.01 (+0.00 to +0.03) | +0.01 (+0.00 to +0.02) | -0.01 (-0.04 to +0.01) | -0.01 (-0.03 to +0.01) | none | none |
| `2b-8bit-ne` (GPU, NE, NE) | +0.01 (+0.00 to +0.03) | +0.01 (+0.00 to +0.02) | -0.01 (-0.04 to +0.01) | -0.01 (-0.03 to +0.01) | none | none |

| System | Utterances | Tokens equal to the original | Flips by the original's top-two gap: <0.01 / 0.01-0.1 / 0.1-0.3 / 0.3-0.5 / >=0.5 | Largest gap at a flip | Guard differences | Flip threshold | Above the threshold |
|---|---|---|---|---|---|---|---|
| `2b-fp16` (GPU, NE, NE) | 1817 | 1813 (99.8%) | 3 / 1 / 0 / 0 / 0 | 0.013 | 0 | 0.19 | 0 |
| `2b-8bit` (GPU, NE, NE) | 1817 | 1799 (99.0%) | 3 / 15 / 0 / 0 / 0 | 0.058 | 0 | 0.52 | 0 |
| the first build (target 2^12) (NE, NE, NE) | 1817 | 1798 (99.0%) | 2 / 16 / 1 / 0 / 0 | 0.152 | 0 | 0.52 | 0 |
| the first build (target 2^12) (GPU, NE, NE) | 1817 | 1798 (99.0%) | 4 / 15 / 0 / 0 / 0 | 0.058 | 0 | 0.52 | 0 |
| `2b-8bit-ne` (NE, NE, NE) | 1817 | 1798 (99.0%) | 3 / 16 / 0 / 0 / 0 | 0.058 | 0 | 0.52 | 0 |
| `2b-8bit-ne` (GPU, NE, NE) | 1817 | 1800 (99.1%) | 3 / 14 / 0 / 0 / 0 | 0.058 | 0 | 0.52 | 0 |

In words, `2b-8bit-ne` on the Neural Engine against `2b-fp16`: 2 more errors on LibriSpeech
clean (52 instead of 50 of 5,029 words) and 1 more on Earnings-22 (210 instead of 209 of
5,460), exactly as `2b-8bit` with its encoder on the GPU; 3 fewer on FLEURS (598 instead of
601 of 20,245); the other four sets equal. No set is worse, by the paired interval or after
Holm correction (LibriSpeech clean +0.04, 0.00 to +0.12; Earnings-22 +0.02, 0.00 to +0.03),
and the build is non-inferior to the original PyTorch model at the evaluation's margins. With
the encoder on the GPU it has the same error counts in every set. No run stopped on a
non-finite value, and all 100 HushBench clips have the original's tokens, which is none, on
both settings.

19 of the 1,817 utterances differ from the original model's tokens on the Neural Engine and 17
with the encoder on the GPU, against 18 for `2b-8bit` on the GPU, every one at a gap below
0.06 (the largest, 0.058, is an AMI utterance that `2b-8bit` flips too); 16 of the 19, and 16
of the 17, are utterances in which `2b-8bit` differs as well. The first build has the same
word error rates on both settings (FLEURS: 599 and 600 errors) and 19 differences on each, 15
and 16 of them in the same utterances as the recipe's. Its one difference at a larger gap
(0.152, a Vietnamese FLEURS utterance, and a correction: "Gibson" where the original writes
"Gison") is not among the recipe's: at this size it is a matter of which near-ties fall, not of
the table.

**Speed and memory** (`ctk-parity bench` as in the 8-bit report: the 28 bundled clips, three
passes, fastest pass; run 1 after `python -m ctk.clean`, so its load is a first load):

| Variant | Compute units | Times real time, run 1 / run 2 | ms per decoder step | Encoder, ms per clip | Peak memory | Load, first / cached | Texts equal to Cohere's |
|---|---|---|---|---|---|---|---|
| `2b-8bit-ne` | NE, NE, NE | 47.8 / 47.8 | 1.90 / 1.91 | 208 / 208 | 0.32 GB / 0.11 GB | 43.9 / 0.5 s | 26 of 28 / 26 of 28 |
| `2b-8bit-ne` | GPU, NE, NE | 64.1 / 64.1 | 1.90 / 1.92 | 115 / 114 | 2.23 GB / 2.19 GB | 2.9 / 1.4 s | 27 of 28 / 27 of 28 |

The figures are `2b-8bit`'s (48 times real time with all three models on the Neural Engine, 64
with the encoder on the GPU, 1.9 ms per decoder step, 208 ms and 115 ms per window for the
encoder): the scales add 90 multiplies to 5,965 operations and nothing measurable to the time.
The first build measured the same (47.8 and 64.1 times real time). What is new is that the
first row is a working setting: 48 times real time in 0.11 GB of the process's own footprint,
against 2.2 GB with the encoder on the GPU. (The footprint does not count what the Neural
Engine holds, nor mapped weight files.) The first load on the Neural Engine takes 44 s, a
cached one 0.5 s. The texts differ from Cohere's in the verbatim near-ties of the parity table
(`ja_jp-1744`, and on the Neural Engine `en_us-1852`).

### Not measured

- **On an iPhone, more than the 57 cases on one device.** That its Neural Engine takes the
  2.0 GB encoder, makes the Mac's error with `2b-8bit` and is right with `2b-8bit-ne` is
  measured ("Result"). Not measured there: the size of the fixed error itself, the quick tier,
  a phone with less than 8 GB of memory, and any other device. A larger
  constant on another device would ask for larger scales; "What the target buys" says what each factor of
  4 is worth on the Mac, and the limit of the attention output projections says how far the
  table can go before an overflow becomes possible there (2.4 times).
- **Limits for the down projections, the second pointwise convolutions and the subsampler's
  linear layer that hold for every input.** Their room is measured on 289 windows, not proven.
- **What an overflow does on the Neural Engine.** On the CPU and the GPU it gives non-finite
  values, and the Swift decoder stops with an error on non-finite logits
  (`GreedyDecoding.swift`); no run here did. On the Neural Engine one case of a finite, wrong frame was seen
  in the earlier float16 work instead.
- **For the recipe's build, parity with the encoder on the CPU** (the first build: 54 of 57,
  above; on the CPU the two differ only in rounding, and their encoder errors on the 28 clips
  are the same). The quick tier with the encoder on the CPU was run for neither.
- Clean mode, language detection and long recordings beyond the 57 parity cases, and more than
  the quick tier, which detects differences of about 0.15 to 0.35 points.
- How the Neural Engine comes by its fixed error, and why the linear 8-bit encoder suffered
  less from it than the lookup-table one.
- Scales for the layers that were left alone: the gate, up and value projections, the first
  pointwise convolution and the depthwise convolution, whose outputs have an RMS of 0.4 to 3.8,
  at least 1,500 times the fixed error; and the two matrix products inside the attention, which
  were not looked at. A scale per output channel, which the feed-forwards that write the very
  large values would need to gain anything.
- Nano with the same rule (`python -m ctk.layer_scales --model nano` prints its table).

## Recommendation

1. **Publish `nano-8bit`.** It is half the download of `nano-fp16`, it passed every step on
   both settings, and it is the faster of the two on the Neural Engine. On a Mac it is as good
   a default as `nano-fp16` on the measures here; `nano-fp16` remains closer to the original in
   tokens (99.4% against 98.5% with the encoder on the GPU). It should be tried on an iPhone
   before it is called the iPhone variant: nothing here ran on one. (Tried on 2026-12-12: on
   an iPhone 16 Pro Max it is the faster of the two, 69 against 41 times real time, in 0.8
   against 1.2 GB of app memory; [benchmarks.md](benchmarks.md), "On an iPhone".)
2. **Do not publish a 6-bit Nano.** It saves 98 to 125 MB over `nano-8bit` and is the first
   step at which transcripts change where the original model was sure.
3. **`2b-8bit`: a judgement call.** For a Mac it is a sound variant (half the size, same word
   error rates, 15% faster, faster to load). For an iPhone it is not ready: the encoder would
   run on the CPU, and neither its speed nor its memory there is measured. Publishing it as
   "the 2B model for iPhone" would claim what was not measured. (Measured on 2026-12-12: 1.6
   times real time with the encoder on the CPU. For a phone, the 2B variant is `2b-8bit-ne`.)
4. **Do not publish a linear 8-bit variant** of either model: the lookup tables are better on
   every measure except 17 to 49 MB of size and the build time.
5. **Next step for 2B on a phone**: make the Neural Engine compute the 8-bit 2B encoder
   correctly (it loads; its numbers are wrong), then measure on a device. That is the work
   the float16 work described for per-layer weight scales, now measurable for the first time.
   **Done on 2026-12-12**: `2b-8bit-ne` ("2B on the Neural Engine"), on the Mac and, the same
   evening, on an iPhone 16 Pro Max with all three models on the Neural Engine (54 of 57
   cases, 27 times real time, 2.6 GB of app memory). It was published beside `2b-8bit` that
   evening. What the choice rested on:
   with the encoder on the GPU it passes the parity cases as `2b-8bit` does, with the same
   encoder error (0.033 against 0.031) and, on the quick tier, `2b-8bit`'s error counts but
   for two errors fewer on FLEURS; and it is the only one of the two that is right on the
   Neural Engine.

## Checked a second time, on the release form

Everything above was measured by one runner, on models compiled from the experiment's
packages. The same evening the two kept variants were built from their recipes and packaged
(`python -m ctk.package nano-8bit 2b-8bit`: compiled models and `manifest.json`, the form an
upload would hold), and a second runner repeated the parity check and the quick tier on those
release folders with the same `ctk-parity` build.

| Variant | Compute units | Tokens equal, 57 parity cases | Largest logit error | Encoder error, median / worst clip | Quick tier: same tokens and text as the first run | Utterances with the original's tokens |
|---|---|---|---|---|---|---|
| `nano-8bit` | NE, NE, NE | 56 | 0.263 | 0.0178 / 0.152 | 1,817 of 1,817 | 1779 (97.9%) |
| `nano-8bit` | GPU, NE, NE | 55 | 0.263 | 0.0112 / 0.064 | 1,817 of 1,817 | 1789 (98.5%) |
| `2b-8bit` | GPU, NE, NE | 54 | 0.262 | 0.0312 / 0.240 | 1,817 of 1,817 | 1799 (99.0%) |
| `2b-8bit` | CPU, NE, NE | 53 | 0.262 | 0.0666 / 0.260 | not repeated | |
| `2b-8bit` | NE, NE, NE | 33 (fails) | 0.262 | 0.4526 / 0.847 | not run | |

Every figure equals the first run's, down to which parity cases differ and the size of the
flips. The error rates of the three quick-tier runs, scored again with
`python -m ctk.eval.score`, are those of the tables above for every set. The weight files of
all six packages are byte for byte those of the experiment's packages.

Speed and memory were repeated later the same evening, on all six release folders in one
session (`ctk-parity bench` as above: two rounds with the settings interleaved, round 1 after
`python -m ctk.clean`). Other programs were using the machine (1-minute load average 3 to 14),
so the two rounds differ more than in the first run:

| Variant | Compute units | Times real time, round 1 / round 2 | ms per decoder step | Encoder, ms per clip | Peak memory, round 1 / round 2 | Load, first / cached | Texts equal to Cohere's 28 |
|---|---|---|---|---|---|---|---|
| `nano-fp32` | GPU, GPU, CPU | 44 / 53 | 3.97 / 3.27 | 74 / 66 | 0.52 GB / 0.51 GB | 5.1 / 3.3 s | 28 / 28 |
| `nano-fp16` | GPU, NE, NE | 108 / 108 | 1.62 / 1.68 | 28 / 23 | 0.41 GB / 0.33 GB | 3.9 / 1.7 s | 27 / 27 |
| `nano-8bit` | GPU, NE, NE | 112 / 146 | 1.37 / 1.13 | 41 / 25 | 0.57 GB / 0.34 GB | 4.9 / 0.9 s | 28 / 28 |
| `nano-fp16` | NE, NE, NE | 78 / 92 | 2.01 / 1.59 | 59 / 58 | 0.09 GB / 0.06 GB | 19.3 / 0.3 s | 27 / 27 |
| `nano-8bit` | NE, NE, NE | 100 / 115 | 1.39 / 1.13 | 58 / 57 | 0.10 GB / 0.06 GB | 20.5 / 0.2 s | 28 / 28 |
| `2b-fp32` | GPU, GPU, CPU | 23 / 22 | 5.79 / 5.98 | 297 / 297 | 0.68 GB / 0.62 GB | 37.8 / 24.4 s | 28 / 28 |
| `2b-fp16` | GPU, NE, NE | 56 / 57 | 2.74 / 2.70 | 88 / 86 | 2.31 GB / 2.19 GB | 10.9 / 7.5 s | 28 / 28 |
| `2b-8bit` | GPU, NE, NE | 66 / 65 | 1.92 / 1.89 | 107 / 112 | 2.45 GB / 2.19 GB | 8.4 / 3.0 s | 26 / 26 |

- The cached round agrees with the first run. The 8-bit variants are the faster ones wherever
  the decoder is on the Neural Engine (1.13 ms per step against 1.59 to 1.68 for `nano-fp16`,
  1.89 against 2.70 for 2B), and their peak memory is that of float16 once the cache is warm.
  The first load after the cache is cleared costs more memory and time with 8-bit weights
  (0.57 GB against 0.41 GB for Nano with the encoder on the GPU).
- The float16 figures are again above those of docs/benchmarks.md, for the variants whose
  decoder is on the Neural Engine (108 against 84 times real time for `nano-fp16`, 56 to 57
  against 42 to 44 for `2b-fp16`) and not for the float32 variants, whose decoder is on the CPU
  (44 to 53 against 54, 22 to 23 against 23). The machine was busier this time than on
  2026-12-10, so a quieter machine is not the reason: the decoder step on the Neural Engine
  has become faster since those figures were taken (1.6 ms against 2.2 to 2.4 for Nano). The
  cause was not looked for, and docs/benchmarks.md has not been measured again. (Both were
  done on 2026-12-12: a second user of the Neural Engine slows its stages by that much, and
  the figures of 2026-12-10 were taken in such a moment. docs/benchmarks.md now gives the
  figures of this table and one more run; see "What changes the speed" there.)

Not repeated: the other candidates and the sensitivity tables. The paired comparisons were not
computed again: they are functions of result files that are now known to be equal.

## The tool

`python -m ctk.compress` (`conversion/ctk/compress.py`; settings of the kept variants in
`ctk/recipes.py`, `COMPRESSED_VARIANTS`; tests in `conversion/tests/test_compress.py`, on a tiny
model, loading nothing).

- It opens the float16 packages without loading them, lists every constant with its category,
  compresses the chosen ones by name with coremltools' own pass, and writes the three packages,
  `config.json` (the float16 variant's, renamed, with the recipe's `runtime` and a `weights`
  entry), `tokenizer.json` and `compression.json` (every constant, what was done, and the error
  of each stored weight).
- It then checks its own result and refuses to write a package otherwise: every operation that
  is not a constant is the same as in the source, in the same order, with the same inputs and
  outputs; every constant it did not plan to compress still has the same value; exactly the
  planned constants were replaced.
- `conversion/build_all.sh nano-fp16 nano-8bit` builds a compressed variant after the float16
  one it is made from.

Four things about coremltools 9.0 that the tool works around, each found by running into it:

1. **Its compression functions change the graph.** After the compression pass,
   `palettize_weights` and `linear_quantize_weights` send the whole program through the
   conversion's 92 optimization passes a second time. On these float16 graphs that is not the
   identity: it rewrote the permutation of 24 transposes of the Nano encoder (to an equal one),
   and it put four integer operations (`cast`, `greater_equal`, `add`, `select`) in front of the
   rotary-table `gather` of the decoder, which runs on every step. The tool runs the same pass
   and then writes the program back with an empty pass pipeline. This uses two internal
   functions of coremltools (`_apply_graph_pass`, `mil_convert`); the check above is what
   guards the result.
2. **Opening a package rewrites its `Manifest.json`.** The Swift runtime's compiled-model cache
   is keyed on the modification times of a package's files, so this makes the next Swift run
   compile the package again. The tool opens a view of the package (small files copied, weight
   files hard-linked) and leaves the source untouched. The three `nano-fp16` packages were
   opened in place before this was noticed (2026-12-11, 17:13 to 17:19): their `Manifest.json`
   carries that time, their model and weight files are untouched (dated 2026-12-10), and the
   Swift tools compiled them once more when they next loaded that folder.
3. **Its k-means process pool breaks after the first package.** The pool is kept in a class
   attribute and closed, but not cleared, whenever any instance of the pass is destroyed, so
   the second package of a variant failed with "Pool not running". The tool ends the pool
   before each use.
4. **Reading a lookup-table weight back takes 256 times its size** (`materialized_val_inference`
   repeats the table for every element: 8.6 GB for the Nano embedding). The tool rebuilds the
   weight directly for its error report.

Building takes 2.5 minutes for Nano and 8 minutes for 2B with lookup tables and 12 worker
processes (linear quantization: 17 s and 70 s), and at most 2.6 GB and 10.7 GB of memory.

## What the Swift side needs

Nothing to load and run the new variants: `ctk-parity` and the library accept the folders as
they are. Checked by loading them: the `weights` entry of `config.json` is ignored,
`"precision": "fp16"` keeps the float16 rules (tensor types, the parity rule, the iOS fallback),
and the variant names pass.

When they were published (2026-12-12), the places that name the variants were brought up to
date: `release/variants.json` (the measured facts the model card shows), the model card and
notice templates (the notice states the change to the weights, as the license asks), the
README's tables, the command-line help, and the demo app's download list. The card's examples
still name `nano-fp16` (`ctk.package.EXAMPLE_VARIANT`): it is the variant measured most widely,
and `nano-8bit` has not run on a phone under measurement yet.

One caution:

- On iOS the runtime follows `runtime.ios` of the config. For `2b-8bit` that is the CPU for the
  encoder, for the reason above. An app that overrides it with the Neural Engine gets wrong
  transcripts from this variant. `2b-8bit-ne` names the Neural Engine for all three models; it
  loads and runs with the tools as they are (`ctk-parity`, checked on the Mac), and nothing in
  `Sources/` was changed for it. If it is published, the same places as for the other two would
  need it: `release/variants.json`, the README's and the model card's tables, the command-line
  help and the demo app's list.

## Not measured

- Anything on an iPhone or iPad: loading, speed, memory, and whether the Neural Engine of a
  phone computes these models as the Mac's does. This includes `nano-8bit`.
- The Neural Engine's memory. The footprint figures do not count it, and they do not count
  mapped weight files, so "equal to float16" above is a statement about the process's own
  footprint only.
- Why lookup tables make the decoder step faster on the Neural Engine.
- (Answered on 2026-12-12: why the Neural Engine computes the 2B encoder wrongly, and at which
  operations. See "2B on the Neural Engine", which has its own list of what is not measured.)
- Why the float16 speeds here are above those of docs/benchmarks.md. The second run shows it
  on a busy machine and only where the decoder is on the Neural Engine; what changed there was
  not looked for.
- The 2B candidates with all three models on the Neural Engine on the quick tier (the parity
  check fails there, so they were not run), and `2b-lin8` and `2b-pal8` with the encoder on
  the CPU.
- Clean mode, language detection, the decoder on the CPU and long recordings beyond the one
  84 s parity case: the quick tier ran in verbatim mode with the language given only.
- 6 bits for 2B, 4 bits for either model, and mixed bit widths inside one model.
- Group sizes other than 16, lookup tables with a scale per channel
  (`enable_per_channel_scale`), and linear quantization in other forms (asymmetric, per block).
- Earnings-22 on more than the quick tier's two sessions, which is where the 6-bit candidates
  showed their one consistent loss.
- Whether the result of another port (plain 8-bit ruins the 2B encoder) can be reproduced with
  its own settings: its conversion is not public.
- A download of the published 8-bit variants on any machine but the one that built them.

## How to repeat

From the repository root. `PY=work.nosync/venv/bin/python`, `SP="$HOME/Library/Caches/TranscribeKit/spm"`,
and `SCRATCH` is any empty folder for candidates, compiled copies and result files. The raw results
of the original runs are not kept in the repository.

```sh
export HF_HOME="$PWD/work.nosync/hf"
swift build -c release --scratch-path "$SP" --product ctk-parity

# The kept variants, from the float16 folders (2.5 and 8 minutes with 12 worker processes)
$PY -m ctk.compress --variant nano-8bit --workers 12      # -> work.nosync/coreml/nano-8bit
$PY -m ctk.compress --variant 2b-8bit --workers 12        # -> work.nosync/coreml/2b-8bit
$PY -m ctk.compress --variant nano-8bit --plan            # what is compressed, without building

# The other candidates of this report
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out $SCRATCH/packages/nano-lin8 --name nano-lin8 --method linear --bits 8
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out $SCRATCH/packages/nano-pal8 --name nano-pal8 --method palettize --bits 8
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out $SCRATCH/packages/nano-pal6 --name nano-pal6 --method palettize --bits 6 --keep-category depthwise
# one group of weights only, or all but one (the sensitivity tables)
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out DIR --name NAME --method palettize --bits 6 \
    --keep-category depthwise --only-name '^subsampler' --models AudioEncoder
$PY -m ctk.compress --source work.nosync/coreml/2b-fp16 --out DIR --name NAME --method linear --bits 8 \
    --keep-name '^subsampler' --models AudioEncoder

# Compiled models at a stable path (what was measured; the same compiler step as ctk.package)
xcrun coremlcompiler compile work.nosync/coreml/nano-8bit/AudioEncoder.mlpackage $SCRATCH/variants/nano-8bit   # and CrossKV, TextDecoder; copy config.json, tokenizer.json

# Steps 1 and 2: parity on the Neural Engine and on the recommended units
"$SP/release/ctk-parity" check --model-dir $SCRATCH/variants/nano-8bit --parity-dir work.nosync/parity/nano --units ne --json OUT.json
"$SP/release/ctk-parity" check --model-dir $SCRATCH/variants/nano-8bit --parity-dir work.nosync/parity/nano --units default
"$SP/release/ctk-parity" check --model-dir $SCRATCH/variants/2b-8bit --parity-dir work.nosync/parity/2b --units encoder=cpu,crosskv=ne,decoder=ne

# Step 3: the quick tier, one result file per set, then the scores and paired comparisons
for s in ls-clean ls-other oasr-ami oasr-e22 oasr-monsoon oasr-voxpopuli fleurs14 hush; do
  "$SP/release/ctk-parity" transcribe --model-dir $SCRATCH/variants/nano-8bit --manifest work.nosync/eval/manifests/$s-q.jsonl \
      --mode verbatim --language given --units ne --out $SCRATCH/eval/results/nano-8bit/ne/$s-q.verbatim.given.jsonl --resume
done
$PY -m ctk.eval.compare --manifest work.nosync/eval/manifests/ls-clean-q.jsonl \
    --a $SCRATCH/eval/results/nano-fp16/ne/ls-clean-q.verbatim.given.jsonl \
    --b $SCRATCH/eval/results/nano-8bit/ne/ls-clean-q.verbatim.given.jsonl --target truth --margin 0.10

# Step 4
$PY -m ctk.clean        # makes the next load a first load
"$SP/release/ctk-parity" bench --model-dir $SCRATCH/variants/nano-8bit --snapshot-dir SNAPSHOT --units ne --repeats 3
```

The original runs used small wrapper scripts to loop these commands over the candidates and
settings. They wrote one parity report (JSON and Markdown) per candidate and setting, benchmark
reports, compute plans, and the quick tier's result and score files. In those files the kept
variants appear under their experiment names: `nano-8s` is `nano-8bit` and `2b-8s` is `2b-8bit`
(the same weight files, byte for byte).

### The Neural Engine work of 2026-12-12

Same conventions as above, with `export HF_HUB_OFFLINE=1`. The build and evaluation of the
variant use only tools in the repository:

```sh
# The table of per-layer scales: measure 2B's ranges on the bundled clips, compare with the recipe, and
# fail if with it a SwiGLU product or an attention output projection could overflow on any input
$PY -m ctk.layer_scales --model 2b --check 2b-ne --certain

# The variant, from the recipes (1 minute and 8 minutes)
$PY -m ctk.export_encoder --model 2b --precision fp16 --recipe ne --out $SCRATCH/coreml/2b-fp16-ne
$PY -m ctk.export_decoder --model 2b --precision fp16 --kind explicit --out $SCRATCH/coreml/2b-fp16-ne
$PY -m ctk.compress --variant 2b-8bit-ne --source $SCRATCH/coreml/2b-fp16-ne --out $SCRATCH/coreml/2b-8bit-ne --workers 12
# (with the folders under work.nosync/coreml: conversion/build_all.sh 2b-fp16-ne 2b-8bit-ne)

# Compiled at a stable path, then parity and the quick tier as for any variant
xcrun coremlcompiler compile $SCRATCH/coreml/2b-8bit-ne/AudioEncoder.mlpackage $SCRATCH/variants/2b-8bit-ne   # and CrossKV, TextDecoder; copy config.json, tokenizer.json
"$SP/release/ctk-parity" check --model-dir $SCRATCH/variants/2b-8bit-ne --parity-dir work.nosync/parity/2b --units ne
# then ctk-parity transcribe on the eight quick-tier sets, as in Step 3, with --units ne

# The search for the cause: an encoder with one output per block
$PY -m ctk.export_encoder --model 2b --precision fp16 --taps --out $SCRATCH/builds/taps-fp16
$PY -m ctk.compress --source $SCRATCH/builds/taps-fp16 --out $SCRATCH/builds/taps-8bit --name taps-8bit --method palettize --bits 8 \
    --group-size 16 --keep-category depthwise --keep-name '^subsampler' --models AudioEncoder --workers 12
```

The analysis of that section (the per-stage error of the stream, the teacher-forced
sub-modules, the chained encoder and the held-out ranges) was run with scripts that are not
in the repository. What each measured, and on what, is described in the sections "Where the
Neural Engine goes wrong", "The cause: a fixed absolute error on every matrix product",
"Remedies, one at a time" and "How far to scale: the target". The stream was taken from the
float32 model on six bundled clips (indices 0, 4, 12, 23, 5 and 16). The held-out ranges came
from 25 utterances of each of the seven speech sets, every HushBench clip, and 14 made-up
signals.

Every load of a model from Python adds a Core ML cache entry of the model's size: seven chained
candidates left 232 GB before the runs were made to call `python -m ctk.clean` after each one.
The Mac's lid was closed for most of this work, and with it closed the jobs ran only in the
system's wake-ups: the times in the logs are not durations, and the speed figures are from the
stretches in which it was awake.

## Files on disk (not in git)

Paths that do not start with `work.nosync/` are under `$SCRATCH`, the folder of "How to repeat". None of this is in git.

| Path | What | Size |
| --- | --- | --- |
| `work.nosync/coreml/nano-8bit/` | the kept Nano variant as built by its recipe: three packages, `config.json`, `tokenizer.json`, `compression.json` | 0.47 GB |
| `work.nosync/coreml/2b-8bit/` | the kept 2B variant, the same | 2.18 GB |
| `work.nosync/release/huggingface/nano-8bit/`, `2b-8bit/` | their release form (`python -m ctk.package nano-8bit 2b-8bit`): compiled models and `manifest.json`. Not uploaded | 0.46 GB, 2.18 GB |
| `coreml/2b-fp16-ne/` | the float16 variant with the encoder recipe `ne`: three packages (CrossKV and TextDecoder equal to `2b-fp16`'s), `config.json`, `tokenizer.json` | 4.3 GB |
| `coreml/2b-8bit-ne/` | `2b-8bit-ne` as `python -m ctk.compress --variant 2b-8bit-ne` writes it. Not under `work.nosync/coreml`, so that `python -m ctk.package` does not pick it up before it is meant to go out | 2.2 GB |
| `variants/2b-8bit-ne/` | the same, compiled: what the parity checks and the quick tier load | 2.2 GB |
