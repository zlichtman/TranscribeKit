# Weight compression: 8-bit variants

Measured on 2026-12-11 on one Mac (Apple M5 Pro, 48 GB, macOS 27.2.1) with coremltools 9.0 and
the Swift tools built that day from commit `9214d2f`. One job ran at a time; the 1-minute load
average was between 1 and 4 during the speed runs (other apps, and at times an Xcode build that
is not part of this work). Nothing here was run on an iPhone.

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
- **2B on the Neural Engine, and so on an iPhone: not yet.** The 8-bit encoder is the first
  2B encoder of this project that the Neural Engine accepts (2.0 GB, 214 ms per window, no
  splitting into stages), but what it computes there is wrong: 33 of 57 parity cases, encoder
  error 0.45. The models are fine (the same files are right on the GPU and on the CPU); the
  Neural Engine's float16 arithmetic on this graph is not. `2b-8bit` therefore names the CPU
  for its encoder on iOS, which was not tried on a phone.
- **Recommended for publication**: `nano-8bit` now. `2b-8bit` as a smaller Mac variant if the
  owner wants one, with the iPhone caveat stated; it does not yet do what it was wanted for.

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
the float16 work found fragile (docs/research/11-precision-float16-ane.md); in 2B block 45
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
| table | rotary cos and sin tables (read by `mul` in the encoder, by `gather` in the decoder) | 4, 0.21 M | never: they are not weights, and 8-bit rotary tables are an avoidable error that other ports have (docs/research/15-existing-ports.md) |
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
(docs/research/17-evaluation-plan.md), not subtle ones: "no set worse" means no difference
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
docs/2b-rollout.md), and a weight error of 0.7% in the first linear layer is far above the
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
(docs/research/11-precision-float16-ane.md); 2B has twice the depth, a residual stream 8 to 10
times larger, and the amplification above. Which operations go wrong was not narrowed down.

What it would take is not splitting but a graph the Neural Engine computes well: report 11
lists the means (per-layer weight scales chosen from 2B's own ranges, with the outputs kept
below 2^8), none of which could be measured before an encoder existed that loads there. That
work was not started here. Until then the only setting for an iPhone is the encoder on the CPU,
which is what `2b-8bit` names for iOS. On the Mac's CPU that setting is right (53 of 57 parity
cases, the differences at margins below 0.06; on the quick tier no set worse than `2b-fp16` and
98.8% of the utterances with the original's tokens) and slow. Whether a phone has
the memory for it is not known.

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

## Recommendation

1. **Publish `nano-8bit`.** It is half the download of `nano-fp16`, it passed every step on
   both settings, and it is the faster of the two on the Neural Engine. On a Mac it is as good
   a default as `nano-fp16` on the measures here; `nano-fp16` remains closer to the original in
   tokens (99.4% against 98.5% with the encoder on the GPU). It should be tried on an iPhone
   before it is called the iPhone variant: nothing here ran on one.
2. **Do not publish a 6-bit Nano.** It saves 98 to 125 MB over `nano-8bit` and is the first
   step at which transcripts change where the original model was sure.
3. **`2b-8bit`: the owner's call.** For a Mac it is a sound variant (half the size, same word
   error rates, 15% faster, faster to load). For an iPhone it is not ready: the encoder would
   run on the CPU, and neither its speed nor its memory there is measured. Publishing it as
   "the 2B model for iPhone" would claim what was not measured.
4. **Do not publish a linear 8-bit variant** of either model: the lookup tables are better on
   every measure except 17 to 49 MB of size and the build time.
5. **Next step for 2B on a phone**: make the Neural Engine compute the 8-bit 2B encoder
   correctly (it loads; its numbers are wrong), then measure on a device. That is the work
   report 11 describes for per-layer weight scales, now measurable for the first time.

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
  cause was not looked for, and docs/benchmarks.md has not been measured again.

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

To publish them, these places name the four existing variants and would need the new ones
(none was changed here):

- `release/variants.json`: the measured facts per variant for the model card. Without an entry
  `python -m ctk.package` writes "not measured yet" in the card.
- The demo app's list of published models with their sizes, which is what it offers for
  download (the demo app is not part of the public repository).
- `Sources/transcribekit-cli/TranscribeKitCLI.swift`, lines 275 and 334: help texts that list the
  variants.
- The README's and the model card's variant tables.

Two cautions:

- `python -m ctk.package` with no arguments packages every folder under `work.nosync/coreml`,
  which now includes the new ones. Name the variants to package until they are meant to go out.
- On iOS the runtime follows `runtime.ios` of the config. For `2b-8bit` that is the CPU for the
  encoder, for the reason above. An app that overrides it with the Neural Engine gets wrong
  transcripts from this variant.

## Not measured

- Anything on an iPhone or iPad: loading, speed, memory, and whether the Neural Engine of a
  phone computes these models as the Mac's does. This includes `nano-8bit`.
- The Neural Engine's memory. The footprint figures do not count it, and they do not count
  mapped weight files, so "equal to float16" above is a statement about the process's own
  footprint only.
- Why lookup tables make the decoder step faster on the Neural Engine.
- Why the Neural Engine computes the 2B encoder wrongly, and at which operations.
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
- Nothing was uploaded.

## How to repeat

From the repository root; `PY=work.nosync/venv/bin/python`,
`SP="$HOME/Library/Caches/TranscribeKit/spm"`, `X=work.nosync/experiments/compression-2026-12-11`.

```sh
export HF_HOME="$PWD/work.nosync/hf"
swift build -c release --scratch-path "$SP" --product ctk-parity

# The kept variants, from the float16 folders (2.5 and 8 minutes with 12 worker processes)
$PY -m ctk.compress --variant nano-8bit --workers 12      # -> work.nosync/coreml/nano-8bit
$PY -m ctk.compress --variant 2b-8bit --workers 12        # -> work.nosync/coreml/2b-8bit
$PY -m ctk.compress --variant nano-8bit --plan            # what is compressed, without building

# The other candidates of this report
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out $X/packages/nano-lin8 --name nano-lin8 --method linear --bits 8
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out $X/packages/nano-pal8 --name nano-pal8 --method palettize --bits 8
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out $X/packages/nano-pal6 --name nano-pal6 --method palettize --bits 6 --keep-category depthwise
# one group of weights only, or all but one (the sensitivity tables)
$PY -m ctk.compress --source work.nosync/coreml/nano-fp16 --out DIR --name NAME --method palettize --bits 6 \
    --keep-category depthwise --only-name '^subsampler' --models AudioEncoder
$PY -m ctk.compress --source work.nosync/coreml/2b-fp16 --out DIR --name NAME --method linear --bits 8 \
    --keep-name '^subsampler' --models AudioEncoder

# Compiled models at a stable path (what was measured; the same compiler step as ctk.package)
xcrun coremlcompiler compile work.nosync/coreml/nano-8bit/AudioEncoder.mlpackage $X/variants/nano-8bit   # and CrossKV, TextDecoder; copy config.json, tokenizer.json

# Steps 1 and 2: parity on the Neural Engine and on the recommended units
"$SP/release/ctk-parity" check --model-dir $X/variants/nano-8bit --parity-dir work.nosync/parity/nano --units ne --json OUT.json
"$SP/release/ctk-parity" check --model-dir $X/variants/nano-8bit --parity-dir work.nosync/parity/nano --units default
"$SP/release/ctk-parity" check --model-dir $X/variants/2b-8bit --parity-dir work.nosync/parity/2b --units encoder=cpu,crosskv=ne,decoder=ne

# Step 3: the quick tier, one result file per set, then the scores and paired comparisons
for s in ls-clean ls-other oasr-ami oasr-e22 oasr-monsoon oasr-voxpopuli fleurs14 hush; do
  "$SP/release/ctk-parity" transcribe --model-dir $X/variants/nano-8bit --manifest work.nosync/eval/manifests/$s-q.jsonl \
      --mode verbatim --language given --units ne --out $X/eval/results/nano-8bit/ne/$s-q.verbatim.given.jsonl --resume
done
$PY -m ctk.eval.compare --manifest work.nosync/eval/manifests/ls-clean-q.jsonl \
    --a $X/eval/results/nano-fp16/ne/ls-clean-q.verbatim.given.jsonl \
    --b $X/eval/results/nano-8bit/ne/ls-clean-q.verbatim.given.jsonl --target truth --margin 0.10

# Step 4
$PY -m ctk.clean        # makes the next load a first load
"$SP/release/ctk-parity" bench --model-dir $X/variants/nano-8bit --snapshot-dir SNAPSHOT --units ne --repeats 3
```

The scripts that ran all of this, their logs and every raw result are kept outside git in
`work.nosync/experiments/compression-2026-12-11/`: `scripts/` (`build.sh`, `check.sh`,
`run_eval.sh`, `score.py`, `bench.sh`, `plan.py`, `tables.py`, the sensitivity scripts),
`results/` (parity JSON and Markdown per candidate and setting, benchmark reports, compute
plans), `eval/results/` and `eval/scores/` (the quick-tier result and score files), `logs/`.
In those files the kept variants appear under their experiment names: `nano-8s` is
`nano-8bit` and `2b-8s` is `2b-8bit` (the same weight files, byte for byte).

## Files on disk (not in git)

| Path | What | Size |
| --- | --- | --- |
| `work.nosync/coreml/nano-8bit/` | the kept Nano variant as built by its recipe: three packages, `config.json`, `tokenizer.json`, `compression.json` | 0.47 GB |
| `work.nosync/coreml/2b-8bit/` | the kept 2B variant, the same | 2.18 GB |
| `work.nosync/release/huggingface/nano-8bit/`, `2b-8bit/` | their release form (`python -m ctk.package nano-8bit 2b-8bit`): compiled models and `manifest.json`. Not uploaded | 0.46 GB, 2.18 GB |
| `work.nosync/experiments/compression-2026-12-11/` | every other candidate as packages (`packages/`, 17 GB) and compiled (`variants/`, 29 GB), with scripts, logs and results. The candidates can be rebuilt with the commands above; only `scripts/`, `logs/`, `results/` and `eval/` (40 MB) are needed to check this report | 46 GB |
| `work.nosync/experiments/verify-8bit-2026-12-11/` | the second run on the release form ("Checked a second time"): parity JSON, result files, scores | 7 MB |
