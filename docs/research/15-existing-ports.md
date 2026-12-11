# 15. Survey of existing ports of Cohere Transcribe 2

Research report. Scope: every public port of `CohereLabs/cohere-transcribe-2.0` and
`cohere-transcribe-2.0-nano` that we found (and of `cohere-transcribe-03-2026` where it
teaches something), read from model cards, file listings, Core ML `metadata.json` files
and published source. No third-party weights were downloaded and no third-party code was
run.

Read it as a dated snapshot, not as a ranking. Everything was read on 2026-12-09 and
2026-12-10. The figures quoted for other projects are their own, measured under their own
conditions, and were not reproduced here. Projects change, so check their pages for the
current state. If something here is wrong about your project, please open an issue.

## Status

Work in progress. Sections are written as each port is read; anything not yet written is not
done. Raw material for everything below is under `work.nosync/experiments/existing-ports/`.

- 2026-12-09 19:23 CST: report created.
- 19:30: Hub search refreshed (`hub_refresh/`): 413 repos match the search terms, 5 new since
  the earlier pass (among them `smdesai/cohere-transcribe-nano`, a Core AI build, and
  `NatiCha/sussivo-transcribe-2-coreml`). None of the 135 repos fetched earlier changed
  (`sha` compared). Cards, listings and small text files fetched for 77 more repos.
- 19:50: FluidAudio read in full (`CohereAsrConfig.swift`, `CoherePipeline.swift`,
  `CohereWordAligner.swift`, `Documentation/ASR/Cohere.md`, HEAD `21da845`, 2026-12-09).
  FluidInference's conversion code is NOT public: the card links
  `github.com/Alex-Wengg/model-lab`, which returns 404.
- 20:20: FINDING, read from the compiled graphs (`model.mil` is plain text inside every
  `.mlmodelc`; fetched with `scripts/fetch_graphs.py`, no weights):
  1. FluidVoice's Neural Engine build of Nano does not use the Core ML `silu` / `sigmoid`
     ops. It computes `x / (1 + exp(clip(-x, max 11)))` and marks this in its config as
     `"precise_activations": true`. Its GPU build of 2B uses the plain ops. So FluidVoice
     found the Neural Engine's own SiLU/sigmoid too inexact for this model.
  2. The same build multiplies each weight matrix by a power of two and multiplies the
     layer output back (`"encoder_rescaled": true`), Neural Engine build only.
  3. FluidInference's first exports squared with the Core ML `pow` op, which returns 1.0
     for small inputs on some Neural Engines (M2 Pro, macOS 15.6; FluidAudio #1242). Our
     own probes (`work.nosync/experiments/probe/probe_encoder_fp16.py` lines 25 and 30) use
     `x.pow(2)`, which coremltools 9.0 converts to that same `pow` op
     (`coremltools/converters/mil/frontend/torch/ops.py`, `def pow`); `torch.square(x)` and
     `x * x` convert to `mul`. Use `x * x`.
  4. The reference checkpoints are stored in bfloat16 (915 of 939 tensors in Nano), so
     float16 weights lose nothing in the mantissa; only magnitudes below 2^-14 lose bits.
- 2026-12-10 (second researcher, continuing): graphs fetched for 20 more Core ML repos
  (`fetch_graphs_run2.log`, 154 files, 83 `model.mil` + 41 `model.mlmodel` now on disk).
  BuilderHelm's export scripts read in full (`hub/BuilderHelm__*/files/conversion/*.py`):
  see "BuilderHelm" below. FluidInference cards and FluidAudio `Cohere.md` re-read: see
  "FluidInference / FluidAudio" below.
- 2026-12-10 (second researcher): DONE. All ports named in the assignment read (cards,
  graphs, and the public code of BuilderHelm, ShahirHF, transcribe.cpp, mlx-audio,
  cohere-whisper-coreai README, Rust README). 62 graphs condensed under
  `notes/condensed/` (`scripts/mil_condense.py`, `scripts/mil_survey.py`); the four
  FINDINGs verified (one correction: `torch.square` converts to `mul`, so BuilderHelm's Nano
  norm is safe); synthesis tables (a)-(d) written; one experiment run (RMSNorm input
  ranges on Nano). Not done: 2B INT8 settling experiment (needs the 2B slot), `.aimodel`
  graphs (Core AI) not read, smdesai Metal and several minor ONNX/GGUF repos only skimmed.

Scratch: `work.nosync/experiments/existing-ports/` (`hub/` cards, listings and small text
files per repo; `hub_refresh/` the refreshed search; `gh/` GitHub metadata; `scripts/`
fetch and graph-reading helpers; `exp/` my own experiments; `notes/` working notes).

## Per-port notes

### BuilderHelm (`BuilderHelm/Cohere-Transcribe-2-CoreML`, `-Nano-CoreML`): conversion code public

Source: model cards and `conversion/*.py` in the Hub repos (copies under
`work.nosync/experiments/existing-ports/hub/BuilderHelm__*/files/conversion/`). Apache 2.0.

- Split: encoder (subsampler + blocks + final norm + projector to 1024) and a one-token
  decoder. No timing heads. macOS 15 target (`minimum_deployment_target=ct.target.macOS15`,
  `export_encoder.py:117`). Converted with `compute_units=CPU_ONLY, skip_model_load=True`.
- Reuses the upstream `transformers` blocks: the stock mask helper (which does not convert)
  is bypassed by building the masks in the wrapper and passing them to each block
  (`export_encoder.py:53-64`): additive attention mask `(~valid)*-10000`, boolean
  `conv_mask`, RoPE cos/sin precomputed as buffers for 438 frames. So the upstream layers
  convert as long as the mask is built outside them.
- Encoder I/O: `input_features` fp32 `[1, 3500, 128]` (time-major, unlike FluidInference's
  `[1,128,3500]`), `feature_length` int32 `[1]`; out `encoder_hidden_states` fp32. The
  subsampler masks padded frames to zero after every stride-2 conv with the integer
  length `(L+1)//2` (`export_encoder.py:40-51`).
- RMSNorm (`conversion_precision.py:14-37`, 2B): `s = max|x|` (clamped ≥1e-3),
  `n = x/s`, `sum(n*n)` (MIL `mul`, not `pow`; `sum`, not `mean`, because the mean
  underflows when one channel dominates 1280), `+ (sqrt(D*eps)/s)^2`, times
  `rsqrt(.)*sqrt(D)*w`. The epsilon is staged as `(sqrt(eps)*1000/s)*0.001` so it stays
  representable in fp16. The **Nano** script uses `normalized.square().mean()`
  (diff of the two `conversion_precision.py`), which converts to `mul` + `reduce_mean`:
  the parsed Nano INT8 protobuf has 145 `reduce_mean`, 0 `pow` (the 2B one 289
  `reduce_sum`, 0 `pow`).
- **Pitfall in the INT8 step**: `linear_quantize_weights(weight_threshold=2048)` also
  quantized the RoPE tables: the parsed protobufs contain `cos_3_to_fp16_quantized` and
  `sin_3_to_fp16_quantized` (plus other non-weight constants). FluidInference q8
  (`cos_5_to_fp16_quantized`) and KitKatL do the same. Exclude non-weight constants
  (op-name config or a higher threshold) when we quantize.
- Feed-forward (2B only): `ScaledFeedForward`, `silu(gate)*(1/32)*up`, then
  `down_proj(...)*32`: "layer 45's SwiGLU product reaches ~26,645 ... overflows FP16 during
  down_proj accumulation on ANE" (`conversion_precision.py:40-64`).
- INT8: `linear_quantize_weights`, `linear_symmetric`, int8, `per_channel`,
  `weight_threshold=2048` (`quantize_encoder.py:22-24`), applied to the FP16 package.
- Decoder (`export_decoder.py`, `decoder_contract.py`): inputs `token_id [1,1]`,
  `position_id [1]`, the full `encoder_hidden_states [1,438,1024]` (cross-attention K/V
  are recomputed by every step), `encoder_length`, `key_cache`/`value_cache`
  `[L,1,4,512,128]`; outputs `logits`, `key_update`/`value_update` `[L,1,4,1,128]`: the
  host writes the new slot. 512 slots = the generation limit. Self-attention uses
  `torch.where(slot==pos, new, old)` to insert the current K/V before attending; masks
  additive -10000. fp16 norms only (no FFN scaling) in the decoder.
- Numbers (M5, macOS 27.3, Python harness, card): 2B INT8 encoder 1.98 GB on ANE 172 ms
  per 35 s window vs FP16 3.95 GB, which does not fit the ANE and falls back to CPU 607 ms
  (GPU under `.all` 176 ms, 18 GB transient RSS during MPSGraph compile). 2B FLEURS 280-clip
  macro 4.09% INT8 vs 4.13% FP16; 52/56 (INT8) and 54/56 (FP16) exact matches to PyTorch
  fp32 on the 28 test clips x 2 modes. First load of the 2B INT8 package 43.6 s, 0.22 s from
  a cached `.mlmodelc`. Nano INT8 full FLEURS (9,911 clips) macro 5.41%, warm p95 330 ms per
  clip, 3,447 of 3,455 encoder ops on the ANE.

### FluidInference / FluidAudio: conversion code not public (model-lab link 404)

Sources: FluidAudio `Documentation/ASR/Cohere.md` (HEAD `21da845`), the Hub cards of
`FluidInference/cohere-transcribe-2.0-nano-coreml` and `-2.0-coreml`.

- Split: encoder (+ `_v2/_v3` with block 8 and block 18/24 states as extra outputs), FP32
  alignment-head model (CTC 14,965 classes at 80 ms + word boundary at 10 ms), decoder step.
- Encoder I/O: `input_features` fp32 `[1,128,3500]` mel-major, `feature_length` int32;
  out `hidden_states` fp16 `[1,438,1024]`. Valid frames `floor((n-1)/2)+1` three times,
  computed in INT32 since v3 (fp16 was off by one on an M2 Pro).
- Decoder step `v3/v4`: `input_id`, `position_id` int32 `[1,1]`, `encoder_hidden_states`
  fp16 (cross K/V recomputed every step), additive fp16 masks `cross_attention_mask
  [1,1,1,438]` and `attention_mask [1,1,1,256]` (-1e4), `k_cache_i`/`v_cache_i`
  `[1,4,256,128]` fp16 in and out (whole cache copied in and out every step), logits fp32
  `[1,16384]`. 256 slots shared by the 6-token prompt: at most 251 output tokens per
  window; dense speech can fill it (#1237), the old 108-slot export silently dropped up to
  a third of the words (#1013). RoPE cos/sin gathered from fp32 tables by `position_id`.
- RMSNorm: scales by `max|x|` before squaring, normalises with the sum of squares (card,
  "How it was converted"); residual |x| reaches ~850 (Nano encoder), ~920 (Nano decoder),
  ~7,000 (2B encoder from block 8).
- 2B ships FP16 only: "With INT8 weights and fp32 compute, the encoder's output collapses
  ... per-frame cosine against fp32 down to -0.66 / 0.01 ... damage starts in layers 3–7
  ... blockwise INT8 (block 32) saves the English clip but not the Japanese one" (2B card,
  "Why no INT8"). This contradicts BuilderHelm (see Contradictions).
- Numbers (M5 Pro, macOS 27): Nano q8 encoder 41 ms / 35 s window on ANE (Python harness),
  70–95 ms in Swift; decoder 2.5–3.1 ms per token; whole `transcribeLong` 23.7 s clip
  0.37 s (64x), 147 s English 1.72 s (85x); footprint 40–80 MB. 2B FP16: encoder ~1.3 s per
  window (3.7 GB, so not on the ANE: compare BuilderHelm's 607 ms CPU fallback), decoder
  8.5 ms/token, 147 s in 6.6 s (22x), max RSS 4.2 GB. Parity: Nano 26/28 token-identical
  (q8 and f16), 2B FP16 28/28. Word times: 926/953 identical to fp32 with the q8 encoder on
  the ANE; fp16 encoder states drift on quiet frames (massive channels) and moved 2.9% of
  words by a frame; the GPU path keeps states ~20x closer to fp32.
- Runtime lessons (Cohere.md): INT8 encoder under `.all` goes to the GPU and materialises
  weights at full precision (+~10 GB, 78 s first call, #1045), so the default is
  `.cpuAndNeuralEngine`; read every Core ML output inside the autorelease pool of the
  prediction (leak of ~0.5 MB per step until E5 allocation failed, #1245); long audio =
  35 s windows, 5 s overlap, stitched at the longest common token run, or pause-aligned
  ≤20 s chunks for ja/zh (CER 20.0% to 3.8% ja, 26.9% to 11.9% zh); skip windows below
  -60 dBFS; ANE cold compile once per process (~3 min on M2 for the 03-2026 encoder).

### FluidVoice-Labs 8-bit builds (`cohere-transcribe-2.0-nano-coreml-8bit`, `-2.0-coreml-8bit`): code not public

Sources: cards, `cohere_v2.json`, compiled graphs (`notes/condensed/FluidVoice-Labs__*.txt`).
Mirrored byte-for-byte by `kaptionai/cohere-transcribe-2-nano-ane` and `neeeeser/*-8bit`
(same op counts in `notes/mil_survey.txt`).

- Split (Nano): `CohereEncoder1..4` (6 blocks each; 95.7/92.3 MB), `CohereCrossKV` (cross
  K/V for all layers from the encoder output, 9.5 MB), `CohereDecoderStep` (94.3 MB),
  `CohereTimingHeads` (fp32, CPU). 2B: one `CohereEncoder` (GPU build, not ANE).
- **Enumerated shapes, not one fixed window**: `windows` 5 s / 15 s / 35 s =
  501 / 1501 / 3501 mel frames, 63 / 188 / 438 encoder frames (`cohere_v2.json`); the
  encoder pieces carry `EnumeratedShapes` for these (`CohereEncoder2` signature
  `hidden_in [1, ?, 768]`, default 438, enumerated 63...). Short audio pays a 5 s or
  15 s encoder, not 35 s.
- Inputs: `features [1, 3501, 128]` fp32 time-major and a float `feature_mask [1, 3501]`
  (not a length), so no length arithmetic in the graph.
- RMSNorm (graph lines 13-22 of `CohereEncoder2`): `s = clip(max|x|, 1e-4)`,
  `y = x/s`, `mean(y*y)` (mul, not pow), `clip(., 2^-23)`, `rsqrt`, `* y * w`.
- **Weight rescaling** (`encoder_rescaled: true`): each linear's output is multiplied by
  a power of two right after the matmul (`linear_0 * 2^-2` for ff1 gate, `* 2^-3` up,
  `* 2^-7` down, `* 2^-8` q, `* 2^-9` k ...), so the stored weights were multiplied by
  2^k: this moves small weights out of the fp16 subnormal range before the 8-bit LUT and
  keeps fp16 matmul products representable. ANE build only.
- **Precise activations** (`precise_activations: true`): SiLU is
  `x / (1 + exp(clip(-x, max 11)))` with x pre-scaled (graph lines 25-30), not the MIL
  `silu`/`sigmoid` ops. The GPU 2B build uses the plain ops.
- Weights: `constexpr_lut_to_dense`, 8-bit LUT per 16 rows (card), encoder, cross-KV and
  decoder; timing heads fp32. Card warns: "On a CPU-only run ... the 8-bit encoder gives
  wrong text" (so the graph is tuned to ANE arithmetic).
- **Decoder step** (lines 1-90 of the decoder condensed file): inputs `token`,
  `position` int32 `[1]`, `self_keys/self_values [4,4,352,128]` fp16 (read-only),
  `cross_keys [4,8,128,438]` (pre-transposed K^T), `cross_values [4,8,438,128]`,
  `cross_mask` fp32; outputs `logits`, `new_keys`, `new_values` (only the new slot; the
  host writes it). GQA without repeating K/V: q is reshaped to `[1,4,2,128]` (4 KV groups
  x 2 query heads) and matmul'd against the 4-head cache. The current token's score is
  computed separately (`sum(q*k_new)`) and concatenated to the 352 past scores before one
  softmax over 353; slots `>= position` are masked with -1e4. RoPE cos/sin gathered from
  fp16 tables `[352,128]` by position; embedding gathered from an fp16 `[16384,1024]` table.
- Accuracy (card, Swift pipeline on ANE vs transformers fp32): Nano 8 English sets mean WER
  4.526 vs 4.531, 970/990 token-identical, FLEURS de/en/fr/ja/zh identical, 99.7% of word
  times within 40 ms. 2B (GPU): 3.839 vs 3.825, 982/990 identical. So **8-bit LUT (g=16)
  works for the 2B encoder** on the GPU.
- Speed: Nano "104x real time on a Mac's Neural Engine (M5 Max)" (no conditions given).

### KitKatL (`cohere-transcribe-2-coreml`, `-nano-coreml`; LiveTranscriber app): code not public

- Split: `Encoder` (mel `[1,3501,128]` fp32 + `length` int32 -> `cross_k`, `cross_v`
  `[L,8,438,128]`, `cross_bias`, `ctc_logits`, `boundary_logits`), `Decoder` (one step,
  `MLState` caches `k_cache/v_cache [L,4,512,128]` fp16, inputs `token`, `position`,
  `cross_k/v`, `cross_bias`; output `logits` only). iOS 18 / macOS 15.
- Nano: INT8 per-channel (`constexpr_blockwise_shift_scale`, int8). 2B: 4-bit
  (`constexpr_blockwise_shift_scale` with int4 data, 607 ops; the card says "4-bit
  palettized" but the graph is linear int4).
- RMSNorm: `clip(max|x|,1e-4)`, divide, **`pow(y, 2)`**, `reduce_mean`, `clip(.,1e-6)`,
  `rsqrt` (graph lines 65-74): exposed to the #1242 `pow` bug.
- Length arithmetic in **fp16** (`cast length -> fp16`, `floor((L+2-3)/2)+1`, lines 1-46):
  odd lengths above 2048 are not representable in fp16 (spacing 2), so masks can be off
  by one frame. Also the **RoPE cos/sin tables are INT8-quantized**
  (`cos_to_fp16_quantized`, scale 0x1.02p-7 = 1/127), an avoidable error of up to 0.4%.
- Cache update in the decoder via `slice_update` on the state (2 ops) and `read_state`.
- No published numbers, no code.

### DreamFoundries (`cohere-transcribe-2-coreml`, both models in one repo): code not public

- **30 s windows** (3000 mel frames, 375 encoder frames), input `input_features
  [1,3000,128]` fp32 + `valid_frames` int32. Encoder outputs `encoder_mask`, CTC logits,
  `word_timestamp_scale`, boundary logits and the per-layer cross K/V `[1,8,375,128]`.
  Decoder: explicit 256-slot cache in and out per step, cross K/V as inputs.
- INT8 per-channel encoder for **both** models, including 2B, "meant for the Neural
  Engine"; decoder FP16.
- RMSNorm: `scale = max|x| + 1e-4`, divide, **`pow`**, mean, plus a scaled epsilon
  `inverse(scale^2)*2^-24`, rsqrt (graph lines 66-76).
- **iPhone 17 Pro Max, iOS 27.2** (card; 27 min of real recordings, 77 windows of 30 s,
  on charge): Nano encoder 53 ms/window on ANE, decoder 5.4 ms/token on ANE (8.5 ms CPU),
  RTF 0.014 (71x), ~510 MB. **2B INT8 encoder on the ANE: 200 ms/window**, decoder
  10.5 ms/token, RTF 0.028 (36x), ~2.2 GB. First load 20-70 s, later 0.5-5 s. On a Mac
  (M5 Max) the decoder was faster on the CPU. Known issue: "Some first CTC frames can come
  out as NaN on the Neural Engine with the 2B encoder".

### ShahirHF (`ShahirHF/cohere-transcribe-2.0-nano-coreml`) + GitHub `shershah1024/cohere-transcribe-2.0-nano-coreml`: code public

Cloned to `work.nosync/src/shershah1024-cohere-transcribe-2.0-nano-coreml`
(`export/export_coreml.py` 600 lines, `swift/cohere_ane_bench.swift` 939 lines). Apache 2.0.

- **Fixed 20 s window** (`T_MEL = 2000`, `T_ENC = 250`), `MAX_DEC = 128` (line 26-28).
- All masks come from the host as float inputs: `mel_mask [1,2000]`, `sub_mask1 [1,1000]`,
  `sub_mask2 [1,500]`, `enc_mask [1,250]` (lines 455-462): no length arithmetic in the
  graph at all.
- RMSNorm (`safe_rmsnorm`, lines 40-43): `x.pow(2).mean()` + `max(eps, 1e-6)`; **no
  max-scaling and the `pow` op**. Nano's residual reaches |x|~850 (FluidInference card), so
  `x^2` can exceed 65504 in fp16; their results are still good on M1 (see Contradictions).
- Cross-attention K/V of all 4 decoder layers computed once inside the encoder
  (`[4,8,250,128]` fp16).
- Decoder: stateless, `torch.cat([cache(127 slots), k_cur])` then attention over 128;
  host shifts the `[4,4,127,128]` cache (avoids `scatter_nd` on the ANE). RoPE tables
  shipped as files (`dec_rope_cos.bin`, fp32 `[128,128]`).
- Compression: `OpPalettizerConfig(mode="kmeans", nbits=6|4, granularity=
  "per_grouped_channel", group_size=16, weight_threshold=2048)`; INT6 321.9 MiB, INT4
  213.8 MiB.
- **M1 8 GB, macOS 27.2.1** (card): 1 h of speech in 180 x 20 s windows: INT6 25.71 s
  (140x), INT4 24.87 s (144.8x); encoder 36.85 ms per 20 s window, decoder 1.81 ms/step;
  **peak RSS 67 MiB**, flat. ANE vs GPU vs CPU on one 8.76 s clip: INT4 ANE 108 ms, GPU
  492 ms, CPU 320 ms; INT6 GPU RSS 2,990 MiB vs 110 MiB on ANE. 48-clip 14-language set:
  INT6 6.42% WER vs PyTorch FP16 6.04% (43/48 exact); INT4 6.67% (28/48 exact). 99.74% of
  encoder ops on the ANE (`MLComputePlan`), confirmed with Instruments traces.

### simicvm (`simicvm/cohere-transcribe-2.0-nano-coreml`): code not public, best published Mac numbers

- **Multifunction encoder with 7 length buckets** `encode_512 ... encode_3584` (mel
  frames, steps of 512) sharing one deduplicated weight blob; input fp16 features and an
  fp16 `mel_mask`; output cross K/V. 409 MB.
- 8-bit k-means palettization `group_size=16` on **linear ops only**; convs kept FP16
  because "Global palettization degraded cross-attention parity due to inter-channel scale
  variance in BatchNorm-folded depthwise convs" (card). BatchNorm folded in FP64.
- **Stateful multifunction decoder**: `prefill` (6 prompt tokens at once) and decode
  buckets `decode_{64,128,256,512}_{128,256,448}` (self slots x cross frames), so
  attention cost follows the real cache length and audio length. States: `self_kv
  [1,32,512,128]` (4 layers x K/V x 4 heads packed) and `cross_kv [1,64,448,128]`. The
  cache write is arithmetic, not `slice_update`: `k_new = cache*keep_mask + k*write_proj`
  with one-hot host inputs (graph lines 1126-1132). Decoder in the ANE layout
  `[1, C, 1, 1]` with 1x1 `conv` projections. RMSNorm `clip(max|x|, 1, 65504)`, mul,
  mean, +1e-6. Batch-2 decoder (`DecoderB2`) for two chunks at once. Embedding on the host
  (`embed_tokens.bin`).
- **M4 Max**: 100% of 26,000 ops on the ANE (`MLComputePlan`); Open ASR 7-set average
  5.10% WER vs Cohere's 5.22% (69,985 clips); pooled RTFx 184.8x over 164 h of audio;
  256x on a 75-clip sanity slice vs 91.8x for PyTorch MPS bf16. iOS 18 / macOS 15.

### mattt (`mattt/cohere-transcribe-2.0-coreml`, `-nano-coreml`): code not public

- Encoder `mel [1,128,3501]` + `mel_length` int32 -> `cross_keys`, `cross_values`,
  `timestamp_states`, `boundary_states`; `WordAligner` fp32; `TextDecoder` with
  **all caches as `MLState`** (self `[1,4,512,128]` per layer and the cross K/V per layer)
  and **greedy argmax inside the graph** (`reduce_argmax`, output `token_ids`). Length
  masks are int32 comparisons (`less(int32 positions, mel_length)`). RMSNorm uses `pow`.
  2B encoder int8 per-channel; Nano FP16.

### NatiCha (`NatiCha/sussivo-transcribe-2-coreml`, 2B): code not public

- Three models: `SussivoFrontend` (audio `[1,560000]` -> log-mel in Core ML: conv-based
  STFT, `log`), `SussivoEncoderFixed35` (int8, 35 s), `SussivoDecoder` (384-slot cache in,
  new cache out, **argmax inside**: output `next_token`). RMSNorm: `scale = max|x| +
  0.01`, `mean(y*y)` (mul), `clip`, rsqrt, divided by the scale again and applied to x.
  Length arithmetic fp16 (`floor`). An INT8 2B encoder again.

### j-m-h (`j-m-h/cohere-transcribe-2-coreml`): code not public

- 2B encoder **split into 4 chunks of 12 blocks** (`2b_c0_0-12` ... `2b_c3_36-48`), each
  8-bit LUT (`constexpr_lut_to_dense`), input fp16 features and an fp16 `mel_mask`; the
  CTC/boundary heads ride along in the chunk that holds their block. Nano as one FP16
  model. Attention pre-scales q by 1/sqrt(d) before the matmul. RMSNorm with
  `max|x|+1e-4` scaling and `mul`.

### ysrdevs, theoyinbooke: code not public

- ysrdevs (Nano): `Frontend` model (audio -> mel in Core ML), `Encoder8` (8-bit LUT,
  `feature_mask` input, `pow`), `Timing8`, `Decoder8` with `MLState` caches
  `[1,4,512,128]` per layer and argmax + log-prob output.
- theoyinbooke (Nano): multifunction encoder `encode_8s / 16s / 35s` (800 / 1600 / 3504
  frames), int8; multifunction decoder `prefill_{8,16,35}s` + `decode_{8,16,35}s` with
  `MLState` self `[4,4,256,128]` and cross `[4,8,438,128]` caches, argmax inside.

### PageEcho (`PageEcho/cohere-transcribe-2.0-nano-coreml`): a pinned mirror

Byte-identical to FluidInference's first `q8/` (revision `dc066bf4`, the pre-#1242 graph
that still uses `pow`: confirmed in the graph, line 83). Its value is the measurements:
**iPhone 15 Pro (A17 Pro, 8 GB)**, FluidAudio v0.18.6, CPU+ANE: FLEURS 50 sentences per
language, ko CER 2.08 / ja 5.21 / en WER 5.79 vs Apple `SpeechTranscriber` 2.98 / 6.80 /
9.72; 66 min of Korean in 106.6 s (37x), one window ~0.54 s median; first load 18.5 s,
later 0.2 s; footprint 538-561 MB on the ANE vs 65 MB on CPU+GPU (but 4.5x real time
there). Lessons: cut windows at pauses (fixed 35 s windows skipped speech after a pause:
81 characters lost vs 21), the ANE does not run while the app is in the background,
silence gives empty text.

### JulianMess (`JulianMess/dictify-cohere-transcribe-2-nano-coreml`, Dictify app): code not public

- Encoder with `EnumeratedShapes` buckets of **200 / 400 / 800 / 1600 mel frames** (2-16 s;
  `cohere_manifest.json`), int8 per-channel (`constexpr_affine_dequantize`), outputs cross
  K/V directly; decoder **int4** (`constexpr_blockwise_shift_scale`, int4) with fp32 I/O,
  explicit 256-slot cache in/out, cross K/V `[4,1,8,200,128]` (so 16 s max per window).
  RMSNorm with `pow`, no max-scaling. A dictation-oriented build: short windows only.

### Glimpse-Dictation + transcribe.cpp (`glimpse-hq/transcribe.cpp`): code public

Cloned to `work.nosync/src/transcribe.cpp` (HEAD `6f60069`, 2026-12-07). C++/ggml runtime
(CPU, Metal, Vulkan) with a Core ML encoder for Apple Silicon.

- Nano: `-Q8_0-decoder.gguf` (145 MB; decoder, encoder projection, timing heads in ggml) +
  a Core ML **INT8 encoder with three functions: 35 s, 15 s and 10.24 s**
  (`-encoder-mf3.mlmodelc`, macOS 15; a single-function macOS 14 variant). The 2B ships
  GGUF only: "There is no Core ML encoder: on the Neural Engine the encoder's output drifts
  over its last blocks enough to break transcripts" (card).
- Converter `scripts/convert-cohere-v2-gguf-to-coreml.py` (459 lines), built directly
  with the MIL builder (`mb`), not traced:
  - **RMSNorm as LayerNorm over `[x, -x]`** (concat, zero mean, so variance = mean(x^2)),
    then slice back: "the ANE's LayerNorm keeps its statistics in range where an FP16 mean
    of squares overflows" (docstring, `def rms`).
  - **Residual stream carried divided by 64** (`RESIDUAL_SCALE = 64.0`, "The 2B residual
    stream passes 6900 by block 24"): the subsampler output projection, attention
    `linear_out`, conv `pointwise2` and FFN `down_proj` weights are multiplied by 1/64
    (FFN also by its 0.5 residual factor); RMSNorm is scale-invariant, so only epsilon
    changes (`eps / 64^2`); the tapped block outputs are multiplied back by 64.
  - SiLU written as `x * sigmoid(x)`; GLU `a * sigmoid(b)`; BatchNorm applied as a
    per-channel mul/add after the depthwise conv (not folded into its weights).
  - Lengths in **int32** (`halve = floor_div(L+1, 2)` on int32), masks from int32
    `less`; additive key mask -10000.
  - Attention: `matmul(q, k^T) * hd^-0.5 + mask`, `softmax`, `matmul`, `[1,H,T,d]`.
  - Splits the encoder into chained programs (a Core ML pipeline) when the FP16 weights
    exceed `STAGE_BYTES = 320_000_000` per stage; extra frame capacities become functions
    of one multifunction program (`--extra-frames`, needs int8 or palettized). Opset
    macOS 13. `--max-frames` default 3504.
  - INT8: `linear_symmetric`, `per_channel`; or k-means palettization 4/6/8 bits.
- Numbers (card, M2 Pro, ANE int8 encoder): FLEURS 9 languages 4.46% WER (clean style),
  LibriSpeech clean/other 2.04/3.60%; short clip median 58 ms; 554 s recording in 4.07 s
  (136x). Core ML encoder 26/28 exact on the test clips, full GGUF 28/28; 2B Q8_0 on Metal
  27/28.
- Runtime feature: dictionary boosting (fixed logit bonus to tokens that continue a
  dictionary term): 81% correct spellings of rare names vs 2% without, 1 in 31,192 words
  changed elsewhere.

### Core AI builds: mweinbach1 (`cohere-whisper-coreai`), Harry924 (`coreai-w6`), smdesai

**What Core AI is**: Apple's new public on-device inference framework in OS 27
(`developer.apple.com/documentation/coreai`), with open-source companions
`apple/coreai-models` (export recipes, Python primitives, Swift runtime utilities),
`apple/coreai-torch` (PyTorch frontend) and `apple/coreai-optimization` (compression),
all cloned under `work.nosync/src/` (HEADs 2026-12-07..09). Model files are `.aimodel`;
models are specialised per device (`AIModel.specialize(..., cache:)`). Report 16
(`docs/research/16-apple-platform-2026.md`) covers the framework itself.

`mweinbach/cohere-whisper-coreai` (cloned, HEAD `e9244ae`, 2026-12-08; README read):
- Bundles: Nano FP16 939 MB, Nano mixed 4/6-bit LUT 291 MB, 2B FP16 4,337 MB, 2B mixed LUT
  1,183 MB. Requires macOS 27.
- Runtime: **GPU, not ANE**. Encoder padded to a 7-bucket ladder `[512 ... 4096]` mel
  frames for static MPSGraph fusion (~14 ms Nano / ~74 ms 2B); stateful in-place KV
  cache via `coreai.slice_update`, reading only the populated prefix; Core AI's own
  `rms_norm`, `rope` and `scaled_dot_product_attention` ops; custom Metal kernels
  (`argmax_fp16_step`, `compact_cross_kv_fp16`) sharing one `MTLCommandQueue`, two
  decode steps in flight; Accelerate mel extractor (110 dB PSNR vs HF, 0.59 ms).
- **M3 Ultra, macOS 27.2**, 10.02 s English clip steady state: Nano FP16 198.7x RT
  (50.4 ms), 1,036 tok/s decode, 56/56 exact on the 14-language set; 2B FP16 68.0x
  (147 ms), 511 tok/s, 53/56 exact; cached load 0.25-0.9 s.

### k41ch3n (`k41ch3n/cohere-transcribe-2.0-GGUF-ANE`, FlashASR): code not public

- **2B encoder on the ANE, per-channel W8A16, split into 6 chained stages of 8 blocks**
  (`encoder-m3500.json`: `stages 6`, `max_layers_per_stage 8`; 1.99 GB of weights),
  **99.839% of ops on the ANE**; decoder runs in ggml on Metal (hybrid ANE + GPU).
- Graph (`notes/condensed/k41ch3n_model1.txt`, stage 2): Apple's ANE layout
  `[1, C, 1, T]` with 1x1 `conv` for every projection; **per-head attention** (8 heads
  unrolled, `einsum "nchw,nwhu->nchu"`), explicit max subtraction before the softmax
  (`select` with -65504 for the max, then -1e4 for masked keys), padded query rows zeroed.
  RMSNorm: `scale = 128 / max(max|x|, 1/8)`, `x*scale`, MIL **`square`** op, mean,
  `+ 2^-12`-ish epsilon, `sqrt`, divide. Lengths int32 (`valid_m`, clamped).
- **M2 Max, macOS 27.2.1**: encoder 201-203 ms per 35 s chunk on the ANE; 75 min Chinese
  recording in 28.9 s (156x) hybrid vs 56.8 s (79x) Metal only, CER 13.70% vs 13.77%
  (no loss from the ANE INT8 2B encoder). Footprint ~1.65 GB + 2.27 GB mmapped GGUF.

### Metal ports (no Core ML)

- `TypeWhisper/cohere-transcribe-2-nano-metal` and `-2-metal` (TypeWhisper app's own Metal
  engine; macOS 26+, also iPhone for Nano): decoder matrices 4-bit groups of 64 (fp16
  scale + min), output head 4-bit groups of 128 with "close calls" re-decided on the bf16
  embedding rows, encoder matrices and cross K/V int8 with an fp32 scale per row. Numbers
  (card): Nano 5.95% WER on their 5,010-clip 7-language set, **~590x real time on M5 Pro**
  (`speed-en-v1` set); 2B 4.98% WER, ~220x on M5 Pro (vs 68x CrispASR Q5_K GGUF). Code
  not public.
- `Aayush9029/cohere-transcribe-2.0-nano-metal` (Petal app; format of
  `BradleyFarquharson/cohere-metal`, MIT): FP16 weights mmapped 16 KiB-aligned straight
  into `MTLBuffer`s; folded at export: BatchNorm into the depthwise conv, QKV and gate/up
  concatenated, **decoder cross-attention K and V pre-multiplied by the encoder-to-decoder
  projection**; decoder 4-bit repacked on device. macOS 26 (Metal 4 tensor ops). No
  numbers.
- `smdesai/cohere-transcribe-metal`, `-nano`: see the per-repo cards under `hub/`
  (not read in detail; UNVERIFIED).

More Core AI builds (cards only; `.aimodel` graphs were not read):
- `coder543/cohere-transcribe-2.0-nano-glade` and `-2.0-glade` (Glade app): **W8A16 Core
  AI encoder and decoder, every entry point ANE-placed** (Nano 13 entry points; 2B encoder
  in **three 16-layer stages**), FP16 ANE word-boundary head, the CTC timestamp projection
  evaluated on the host over only the classes active in the chunk, and **continuous
  slot-refill batching of up to 16 chunks** (16 -> 4 -> 1 lanes during the tail). 18-min
  JFK speech, medians of 3 warm runs, including mel, decode and word timings:
  Nano **M5 Max 227x single lane / 449x 16 lanes; iPhone Duo (iOS 27.3) 195x / 494x;
  iPhone 15 Pro Max 116x / 234x**, 20 s clip 99.5 / 112.8 / 186.9 ms, peak 0.65-1.4 GB,
  WER 2.12%, identical tokens across devices and lane counts. 2B: M5 Max 96.7x / 144x,
  iPhone Duo 84x / 145x (4 lanes), iPhone 15 Pro Max 49x / 65x, peak 2.4-3.6 GB; cold
  specialisation 35-165 s, cached 0.04-0.5 s.
- `smdesai/cohere-transcribe-nano` (Core AI, iOS/macOS 27): encoder functions
  `encode_10s/20s/35s` (weight-shared), decoder step with a cache up to 512, alignment head
  `align_10s/20s/35s`; **100% ANE** (`mps.fullyPlacedOnANE`); fp16 and 8-bit k-means
  `g=16` (535 MB); 26/28 exact on the test clips, word times 1.0-1.3 ms mean difference.
  Techniques (card): max-abs RMSNorm with `reciprocal` in encoder layers 19-23 and all
  decoder layers, softmax axis permuted to dim 1, GLU as `chunk`+`sigmoid`, BatchNorm
  folded into the depthwise conv, the dilated alignment conv decomposed into shifted 1x1
  convs, cross K/V inside the encoder, embedding and RoPE lookups on the host (no
  `gather_nd`).
- `Harry924/cohere-transcribe-coreai-w6`: a Core AI build of the **03-2026** model
  (from `coder543/cohere-transcribe-coreai`, W8A16) with the encoder re-palettised to 6 bits
  (64-entry LUT per 16 output channels, from the bf16 weights): 2.24 -> 1.82 GB, iPhone 18
  Pro Max memory 2.5-2.7 -> 2.1-2.3 GB, English WER 8.0 -> 8.2%. Not Transcribe 2.

### mlx-audio and the mlx-community builds

`mlx_audio/stt/models/cohere_asr_v2/cohere_asr_v2.py` (579 lines, sparse checkout of
`Neywa-Labs/mlx-audio` HEAD `c69a7fc`, 2026-12-09): a direct port of the transformers
module: `nn.RMSNorm` (MLX's fused kernel, which accumulates in fp32), `nn.RoPE`
(non-traditional), `mx.fast.scaled_dot_product_attention`, GLU as `a * sigmoid(b)` with
the padded frames zeroed before the depthwise conv, the subsampler masked by length;
cross K/V cached once per chunk; growing `KVCache` (no fixed capacity; `max_tokens` 1024
per chunk); long audio split near quiet points into 35 s windows like the reference
frontend; alignment heads kept fp32 and excluded from quantization; bf16 default.
mlx-community 8-bit cards (M4 Pro, word timestamps on): Nano 113x real time, 0.7 GB peak,
54/56 identical to the transformers reference; 2B 51x, 2.7 GB, 51/56 (54/56 in fp32 MLX:
"most of the remaining differences come from bf16 precision").

### ONNX exports (onnx-community, LucaR84, diarizeapp, whisperian, Sporer/sherpa, ...)

Common split: encoder (mel -> every decoder layer's cross K/V, stacked
`[L,1,8,S,128]`) + decoder with a merged KV cache (prompt and steps in one graph,
`past`/`present` growing, or static 384 slots for sherpa-onnx). Quantization: dynamic
int8 (`MatMulNBits` W8A16 in diarizeapp), q4 / q4f16 (onnx-community, Transformers.js).
LucaR84 feeds only the valid frames (no mask), which equals the masked encoder for a single
clip. whisperian: 300 recordings, 9 with meaning-changing errors after conversion; the
timestamp outputs cost 17% speed and 7.4% memory. No Apple-specific technique here.

### Rust (`second-state/cohere_transcribe_rs`, mirrored as `bytefuture/cohere_transcribe_rs`)

MLX (Metal) and libtorch (CPU) backends, cloned at `work.nosync/src/cohere_transcribe_rs`.
M4 Pro, warm, 312 s file: Nano MLX 187x (3.9 GB peak), libtorch CPU 79x; 2B MLX 59x
(12 GB), CPU 27x. 56/56 identical to the reference on libtorch; MLX 55/56 because "The
MLX backend keeps the decoder weights in float16 for speed, which can flip a near-tie
between two tokens" (README). Long recordings decode their 35 s chunks as one batch.

## Verification of the four earlier FINDINGs

1. FluidVoice "precise activations": confirmed in `CohereEncoder2.mlmodelc/model.mil`
   (condensed lines 25-30): `x = linear*2^-2; e = exp(clip(-x, max 0x1.6p+3 = 11));
   silu = x / (e + 1)`. No `silu`/`sigmoid` op in any Nano ANE piece (op histogram in
   `notes/mil_survey.txt`: `exp` and `real_div`, no `silu`); the 2B GPU encoder has 147
   `silu` and 48 `sigmoid`.
2. FluidVoice weight rescaling: confirmed (power-of-two `mul` right after each `linear`,
   2^-2 ... 2^-9).
3. `pow` vs `mul`, checked in the installed coremltools 9.0 source
   (`work.nosync/venv/.../coremltools/converters/mil/frontend/torch/ops.py`):
   `def pow` (line 2049-2054) emits `mb.pow`; `def square` (line 7267-7271) emits
   `mb.mul(x, x)` ("mb.square is not supported in some backend"); `x * x` is `aten::mul`
   -> `mb.mul`. The compiled graphs agree: the `pow(x, 2)` ops seen in KitKatL,
   DreamFoundries, mattt, ysrdevs, theoyinbooke, JulianMess, PageEcho / FluidInference v1
   and ShahirHF's script all come from `x.pow(2)`, and no `pow` survives in FluidInference
   v3/v4. (`torch.square` would have given `mul`, so BuilderHelm's Nano `.square()` is
   safe; the earlier Status note saying it is `pow` was wrong.) Note also that coremltools 9.0 already rewrites `aten::rms_norm`
   (`torch.nn.functional.rms_norm`, `nn.RMSNorm`) into a max-abs-scaled form with
   `mb.square` (`def rms_norm`, lines 3105-3175, citing anemll): `x / (sqrt(mean((x/m)^2)
   + eps) * m)` with `m = max|x|` and **no clamp on m**, so an all-zero row gives 0/0 =
   NaN, and eps is effectively multiplied by m^2. The transformers module does not call
   `aten::rms_norm`, so this path is only taken if we write `F.rms_norm` ourselves.
4. bfloat16 checkpoints: confirmed from the safetensors headers: Nano 915 BF16 + 24 I64
   tensors, 2B 1,779 BF16 + 48 I64 (the I64 ones are `num_batches_tracked`). Every float
   tensor, BatchNorm running statistics included, is bf16.

## Graph-level formulations side by side (read from compiled graphs and code)

| Port | RMSNorm | Square op | SiLU / GLU | Attention | Lengths / masks | Encoder window | Cross K/V | Self cache | Weights |
|---|---|---|---|---|---|---|---|---|---|
| FluidInference v3 (2.0 Nano/2B) | `x/(max+1e-4)`, `sum(z*z)+1e-3`, rsqrt, `*sqrt(D)` | mul | `silu`, `sigmoid` ops | q pre-scaled, `[1,H,T,d]` matmul, additive -1e4, softmax fp16 | int32 input, but `cast` to fp16 before `floor_div` (lines 57-66): still fp16 arithmetic | fixed 3500 | recomputed each decoder step from `encoder_hidden_states` | in/out `[1,4,256,128]` per layer, whole cache copied | int8 per-channel (`constexpr_affine_dequantize`) Nano; fp16 2B |
| FluidVoice / kaptionai | `x/clip(max,1e-4)`, `mean(y*y)`, clip 2^-23 | mul | `x/(1+exp(clip(-x,11)))` | scale after matmul; decoder GQA via `[1,4,2,128]` reshape | float `feature_mask` input | enumerated 5/15/35 s | separate CrossKV model, K pre-transposed | read-only 352 slots, outputs new K/V only | 8-bit LUT per 16 rows + 2^k output rescale |
| BuilderHelm | `x/max`, `sum(n*n)` (2B) or `square().mean()` (Nano), scaled eps, `*sqrt(D)` | mul | upstream modules; 2B FFN `/32 ... *32` | upstream eager, -1e4 | int32, masks after each stride-2 conv | fixed 3500 | recomputed each step | in `[L,1,4,512,128]`, out new slot only | int8 per-channel encoder, fp16 decoder |
| KitKatL | `x/clip(max,1e-4)`, `pow`, mean, clip 1e-6 | **pow** | `silu`, `sigmoid` | scale after matmul | **fp16** floor arithmetic | fixed 3501 | from encoder | `MLState [L,4,512,128]`, `slice_update` | Nano int8; 2B int4 linear; **RoPE tables int8** |
| DreamFoundries | `x/(max+1e-4)`, `pow`, mean, `+inverse(s^2)*2^-24` | **pow** | `silu`, `sigmoid` | scale after matmul | fp16 floor | fixed **3000 (30 s)** | from encoder | in/out 256 | int8 per-channel both models |
| simicvm | `x/clip(max,1,65504)`, `mean(u*u)+1e-6` | mul | `silu` | encoder `[1,H,T,d]`; decoder `[1,C,1,1]` conv layout | fp16 `mel_mask` input | **7 buckets 512..3584** | `MLState`, prefill writes it | `MLState [1,32,512,128]`, one-hot `keep_mask/write_proj` update, **length-bucketed decode functions** | 8-bit k-means g=16 linear only (encoder), g=64 decoder |
| transcribe.cpp (Glimpse) | **LayerNorm over `[x,-x]`** | none | `x*sigmoid(x)` | `[1,H,T,d]`, -1e4 | **int32** `floor_div` | 35 / 15 / 10.24 s functions | ggml | ggml | int8 per-channel; **residual / 64** |
| k41ch3n (2B) | `x*128/max(max,1/8)`, `square`, mean, sqrt, div | `square` | `silu` | **per-head einsum, `[1,C,1,T]`**, explicit max-subtract | int32 clamped | fixed 3500, **6 stages** | ggml | ggml | int8 per-channel W8A16 |
| ShahirHF | plain `pow(2).mean()+max(eps,1e-6)` | **pow** | `silu`, `sigmoid` | `[1,H,T,d]` | **all masks host inputs** | fixed **2000 (20 s)** | inside encoder | `cat` of 127-slot input + new, host shifts | k-means 6/4-bit g=16 |
| mattt | `x/clip(max)`, `pow` | pow | silu | scale after | int32 `less` | fixed 3501 | `MLState` | `MLState` 512, **argmax in graph** | 2B int8, Nano fp16 |
| JulianMess | plain `pow`, mean | pow | silu | | `valid_enc_frames` input | enumerated 2/4/8/16 s | from encoder | in/out 256 | enc int8, dec **int4** |

## (c) Contradictions between ports, and the experiment that settles each

1. **Does INT8 work for the 2B encoder?** No (FluidInference: "per-frame cosine ... down to
   -0.66 / 0.01", even with fp32 compute; Glimpse: no 2B Core ML encoder, "drifts over its
   last blocks"). Yes (BuilderHelm INT8 per-channel 4.09% vs FP16 4.13% FLEURS-280,
   M5 ANE; DreamFoundries INT8 on the iPhone 17 Pro Max ANE; k41ch3n W8A16 on the M2 Max
   ANE, CER 13.70% vs 13.77% Metal Q8_0; coder543 W8A16 Core AI on the ANE; FluidVoice
   8-bit LUT g=16 on the GPU, 3.839 vs 3.825 WER; mattt and NatiCha ship int8 2B encoders).
   Six independent builds work, so the FluidInference result is most likely an artefact of
   their particular quantizer (UNVERIFIED: their code is not public). Settling experiment:
   per-output-channel symmetric INT8 of the 2B encoder weights in PyTorch fp32
   (`w_q = round(w / s) * s`, `s = max|w_row| / 127`), layer by layer, cosine of each block
   output and of the final encoder output against fp32 on the 28 test clips; then the same
   with coremltools `linear_quantize_weights(per_channel, weight_threshold=2048)` on an
   fp32-compute package. One heavy job; it needs the 2B model in fp32 (8.6 GB), so it waits
   for the 2B slot (AGENTS.md: one heavy job at a time).
2. **Does an unscaled fp16 RMSNorm work on Nano?** ShahirHF uses plain `pow(2).mean()` and
   reports 43/48 exact on M1 ANE; FluidInference says the Nano residual reaches |x|~850,
   "past fp16's square range" (850^2 = 722,500 > 65,504). Settled by the experiment in
   "Experiment: RMSNorm input ranges on Nano" below.
3. **Does the 2B FP16 encoder run on the ANE?** BuilderHelm: no, 3.95 GB exceeds the ANE's
   ~2 GB per-model limit and falls back to CPU (607 ms) under `CPU_AND_NE`. FluidAudio
   documents "~1.3 s per 35 s window (ANE)" for its 3.7 GB FP16 2B encoder, which matches
   the CPU fallback, not the ANE. j-m-h and k41ch3n split the 2B encoder into 4 and 6
   programs; coder543 into 3 x 16 layers. Experiment: `MLComputePlan` of a 3.7 GB fp16
   encoder vs the same split into 2-4 stages, on this M5 Pro.
4. **Is `pow` broken on the ANE?** Only on some ANEs: FluidAudio #1242 reports
   `(-0.000393)^2 -> 1.0` on an M2 Pro / macOS 15.6 and correct results on M5 Pro / macOS
   27; ShahirHF's `pow` build works on M1 / macOS 27.2.1. Avoid `pow` regardless; no
   experiment needed (we cannot test an M2 Pro here).
5. **Fixed 35 s window vs shorter windows.** FluidAudio sends every window through the
   full 3500-frame encoder ("a 7 s dictation pays the full window cost"); FluidVoice
   (5/15/35 s), Glimpse (10.24/15/35 s), simicvm (7 buckets), theoyinbooke (8/16/35 s),
   JulianMess (2-16 s), smdesai (10/20/35 s), mweinbach (7 buckets) all bucket. Accuracy
   effect of padding to a bucket vs to 35 s is unmeasured by anyone (masks make it exact in
   principle). Experiment: Nano encoder output on the 28 clips with T = 1000/1500/3500 and
   the same mask; compare to fp32 unpadded.
6. **Decoder on the ANE or the CPU?** DreamFoundries: ANE faster on iPhone (5.4 vs 8.5
   ms/token), CPU faster on an M5 Max Mac. FluidAudio: decoder placement moves time "by a
   few percent". Measure per device; make it a runtime option.
7. **Windowing for long audio.** FluidAudio: 35 s sliding windows with 5 s overlap and LCS
   token merge by default, pause-aligned 20 s chunks for ja/zh (CER 20.0 -> 3.8%); PageEcho:
   fixed 35 s windows skip speech after pauses, cut at pauses; mlx-audio and the reference
   processor: split near quiet points. Experiment: the long-form set of report 17 with each
   strategy.
8. **ANE in the background.** PageEcho: "The Neural Engine does not run in the background"
   (work stopped when the app was backgrounded); smdesai claims its 100%-ANE Core AI build
   enables "background-safe" transcription. Experiment on the iPhone: background a
   transcription with each compute-unit choice.
9. **FP16 encoder states for word timestamps.** FluidAudio: fp16 states on ANE/CPU drift on
   quiet frames and move words (2.9% by a frame); FluidVoice: 99.7% of word times within
   40 ms with an 8-bit ANE build; smdesai: 1.0 ms mean. The difference is probably the
   norm formulation; measure with our own build (report 14 owns word timing).

## (a) Techniques, who uses them, and the evidence

| Technique | Used by | Evidence it helps | Verdict for us |
|---|---|---|---|
| Max-abs-scaled RMSNorm (divide by max\|x\| before squaring) | FluidInference, FluidVoice, BuilderHelm, KitKatL, DreamFoundries, simicvm, NatiCha, j-m-h, mattt, ysrdevs, theoyinbooke, k41ch3n, smdesai; coremltools' own `rms_norm` converter | Nano residual ~850, decoder ~920, 2B ~7,000 (FluidInference); FluidInference: "a mean-scaled norm left those frames at zero" | Use. Clamp the scale (`max(m, 1e-4)` or `clip`) to avoid 0/0 on zero rows |
| Sum (not mean) of squares, times sqrt(D) | FluidInference v3, BuilderHelm 2B | BuilderHelm: mean "drops near ~7.8e-4 when one massive outlier dominates 1,280 channels" | Use (cheap) or keep mean with scaled values in [0,1]; measure |
| `x*x` (mul) instead of `pow` | FluidInference v3, FluidVoice, simicvm, NatiCha, j-m-h, BuilderHelm 2B | FluidAudio #1242 (garbage on M2 Pro ANE with `pow`) | Must |
| RMSNorm as `layer_norm` over `[x, -x]` | transcribe.cpp | its docstring; Nano Core ML encoder 26/28 exact | Candidate; costs a 2x-wide tensor; test against max-scaling |
| Residual stream divided by a constant (64), weights of residual-writing projections pre-scaled | transcribe.cpp | 2B residual 6,900 by block 24 | Candidate for the 2B; exact up to eps; combine with max-scaled norm |
| FFN product scaled `/32 ... *32` | BuilderHelm 2B | layer 45 SwiGLU product ~26,645 overflowed in `down_proj` accumulation on ANE | Use for 2B (exact, cost: 2 muls) |
| Power-of-two weight rescaling with output mul | FluidVoice | 8-bit LUT build matches fp32 (970/990 identical) | Candidate with LUT compression |
| SiLU via `exp(clip)` | FluidVoice (ANE build only) | build is token-identical on 97% of clips; no A/B published | Test: MIL `silu`/`sigmoid` vs exp form on the ANE, per-layer error |
| Additive mask -1e4 (fp16-safe) | nearly all | -65504/-inf risks NaN in fp16 | Use |
| Integer length arithmetic | transcribe.cpp, mattt, BuilderHelm, k41ch3n | FluidAudio #1242: fp16 frame count off by one on M2 Pro; KitKatL/DreamFoundries/NatiCha and even FluidInference v3 still do it in fp16 | Must: int32, or pass masks from the host |
| Masks from the host as inputs | ShahirHF (all 4), FluidVoice, simicvm, j-m-h | removes all length math from the graph | Use |
| Mask padded frames after every subsampler conv and before the depthwise conv | all graph ports | required for parity with padding | Must |
| BatchNorm folded into the depthwise conv | KitKatL, FluidInference, simicvm (fp64 fold), smdesai, cohere-metal | standard | Use; simicvm: keep those convs fp16 when palettizing |
| Cross K/V computed once per window (in the encoder or a separate model) | FluidVoice, KitKatL, DreamFoundries, mattt, simicvm, ShahirHF, JulianMess, NatiCha, theoyinbooke, smdesai | FluidInference and BuilderHelm recompute them every step from `encoder_hidden_states` (8 extra 438x1024x1024 projections per token) | Must |
| Decoder outputs only the new K/V slot; host writes it | FluidVoice, BuilderHelm | avoids copying the whole cache out each step | Use (or MLState) |
| `MLState` caches | KitKatL, mattt, simicvm, theoyinbooke, ysrdevs | simicvm: 100% ANE, 185x pooled | Candidate; compare with host-written slot on ANE |
| One-hot arithmetic cache write (`cache*keep + new*onehot`) | simicvm | ANE-resident, no `slice_update` | Candidate if `slice_update` falls off the ANE |
| GQA without repeat (q reshaped to `[1,4,2,d]`) | FluidVoice | no `tile` of the cache | Use |
| Length-bucketed decoder functions (cache 64/128/256/512 x cross 128/256/448) | simicvm | attention cost follows real length | Use for decoder speed |
| Multifunction / enumerated encoder lengths | FluidVoice, Glimpse, simicvm, theoyinbooke, JulianMess, smdesai, coder543, mweinbach | short audio no longer pays 35 s; simicvm/coder543 have the best speeds | Must |
| Encoder split into stages to fit the ANE (~2 GB / program limit) | k41ch3n (6), j-m-h (4), coder543 (3x16 layers), FluidVoice Nano (4), transcribe.cpp (`STAGE_BYTES` 320 MB) | 2B FP16 single program falls back to CPU (BuilderHelm) | Must for 2B |
| ANE layout `[1, C, 1, T]`, 1x1 conv projections, per-head einsum attention | k41ch3n, simicvm decoder | Apple ml-ane-transformers pattern; 99.8-100% ANE | Test vs `[1,T,C]` linear layout (FluidVoice gets ANE with linear) |
| Argmax inside the decoder graph | mattt, NatiCha, ysrdevs, theoyinbooke | avoids copying 16384 logits | Candidate; keep logits output for LM-free features (dictionary boost) |
| Embedding / RoPE lookup on host | simicvm, smdesai, ShahirHF | avoids `gather` on ANE, saves 32 MB duplicate | Candidate |
| Batched decoding of several windows | simicvm (B=2), coder543 (16 lanes, slot refill), Rust port | coder543: 227x -> 449x on M5 Max, 195x -> 494x on iPhone Duo | Use for long audio |
| INT8 per-channel encoder weights | BuilderHelm, DreamFoundries, KitKatL Nano, FluidInference Nano, Glimpse, k41ch3n, mattt, NatiCha | Nano: matches FP16; 2B: contradicted (see above) | Use; settle 2B |
| 8-bit k-means LUT g=16 | FluidVoice, simicvm (linear only), smdesai, ysrdevs | FluidVoice 2B 3.839 vs 3.825 | Strong candidate (finer than per-channel) |
| 6-/4-bit k-means g=16 | ShahirHF, KitKatL 2B (int4 linear), mweinbach (mixed 4/6) | ShahirHF INT6 43/48 exact, INT4 28/48 | INT6 viable for Nano, INT4 loses accuracy |
| FP32 alignment heads | FluidInference, FluidVoice, mlx-audio | "the CTC logits run past FP16" | Must |
| Fixed shapes compiled once, `.mlmodelc` cached | everyone | cold ANE compile 17-186 s, cached 0.2 s | Ship compiled, compile once on device |
| Autorelease pool around every prediction | FluidAudio #1245 | leak of 0.5 MB/step until E5 allocation failure | Must |
| Skip silent windows (-60 dBFS) | FluidAudio | saves encoder calls | Use |
| Pause-aligned chunking | FluidAudio (ja/zh), PageEcho, mlx-audio, reference processor | ja CER 20.0 -> 3.8%, zh 26.9 -> 11.9% | Use |
| Dictionary boosting (logit bonus) | transcribe.cpp | rare names 2% -> 81% correct | Feature candidate |
| N-gram repetition guard | BuilderHelm recommends | 1 loop in 9,911 FLEURS clips | Use a cheap guard |

## (b) The numbers to beat (best published, per axis, device class and model)

All third-party numbers; conditions differ (see each port). RTFx = audio seconds per
compute second.

| Axis | Nano, Mac | Nano, iPhone | 2B, Mac | 2B, iPhone |
|---|---|---|---|---|
| Throughput, single stream | 227x M5 Max, 18 min speech, Core AI W8A16 ANE (coder543); 198.7x M3 Ultra GPU Core AI (mweinbach); 184.8x pooled over 164 h, M4 Max ANE Core ML (simicvm); ~590x M5 Pro GPU on a speed set (TypeWhisper, conditions unclear) | 195x iPhone Duo, 116x iPhone 15 Pro Max (coder543); 71x iPhone 17 Pro Max (DreamFoundries); 37x iPhone 15 Pro (PageEcho/FluidAudio) | 96.7x M5 Max ANE (coder543); 68x M3 Ultra GPU (mweinbach); ~220x M5 Pro GPU (TypeWhisper, unclear); 156x M2 Max hybrid ANE+Metal, 75 min zh (k41ch3n) | 84x iPhone Duo, 49x iPhone 15 Pro Max (coder543); 36x iPhone 17 Pro Max (DreamFoundries) |
| Throughput, batched | 449x M5 Max 16 lanes (coder543) | 494x iPhone Duo, 234x iPhone 15 Pro Max (coder543) | 144x M5 Max (coder543) | 145x iPhone Duo 4 lanes (coder543) |
| Encoder per 35 s window | 41 ms M5 Pro ANE q8, Python harness (FluidInference); 36.9 ms per 20 s window on M1 (ShahirHF) | 53 ms per 30 s, iPhone 17 Pro Max (DreamFoundries) | 172 ms M5 ANE INT8 (BuilderHelm); 201 ms M2 Max ANE (k41ch3n) | 200 ms per 30 s, iPhone 17 Pro Max (DreamFoundries) |
| Decoder per token | 1.71-1.81 ms M1 ANE, 128-slot (ShahirHF); 2.5-3.1 ms M5 Pro (FluidInference); ~1 ms (1,036 tok/s) M3 Ultra GPU (mweinbach) | 5.4 ms iPhone 17 Pro Max ANE (DreamFoundries) | 8.5 ms M5 Pro (FluidInference); ~2 ms (511 tok/s) M3 Ultra GPU | 10.5 ms iPhone 17 Pro Max |
| Short-clip latency | 20 s clip 99.5 ms M5 Max (coder543); 58 ms median short clip M2 Pro (Glimpse); 50 ms for 10 s M3 Ultra GPU (mweinbach) | 20 s clip 112.8 ms iPhone Duo, 186.9 ms iPhone 15 Pro Max | 20 s clip 255 ms M5 Max | 234 ms iPhone Duo |
| Memory | 67 MiB peak RSS (ShahirHF, M1, ANE); 40-80 MB footprint (FluidAudio q8 ANE) | ~395-510 MB (DreamFoundries); 538-561 MB footprint (PageEcho) | 0.44 GB cached-load RSS (BuilderHelm INT8 ANE); 2.47 GB peak (coder543) | ~1.9-2.2 GB (DreamFoundries); 2.4 GB (coder543) |
| Size | 213.8 MiB INT4 / 321.9 MiB INT6 (ShahirHF); 291 MB mixed 4/6 (mweinbach); 345 MB INT8 encoder + 160 MB decoder (FluidInference) | same files | 1,183 MB mixed LUT (mweinbach); 1.36 GB Q4 Metal (smdesai); 1.98 GB INT8 encoder + 0.30 GB decoder (BuilderHelm) | ~2.1 GB (DreamFoundries) |
| Accuracy vs fp32 reference | 28/28 GGUF, 26/28 Core ML on the test clips (most ports); FluidVoice 970/990 token-identical, mean WER 4.526 vs 4.531; simicvm Open ASR 5.10% vs Cohere 5.22% | coder543: identical tokens across Mac and iPhones | FluidInference FP16 28/28; FluidVoice 982/990 identical; BuilderHelm INT8 4.09% vs FP16 4.13% | — |
| Cold first load | 16.7 s (BuilderHelm, M5); cached 0.04-0.2 s | 18.5 s first, 0.2 s later (PageEcho); 47.8-64.4 s cold (coder543) | 43.6 s INT8 package compile, 0.22 s cached (BuilderHelm) | 160-165 s cold (coder543); 20-70 s (DreamFoundries) |
| ANE placement | 100% of 26,000 ops (simicvm), 99.74% (ShahirHF), 3,447/3,455 (BuilderHelm) | 100% (smdesai, coder543) | 99.839% (k41ch3n) | all entry points (coder543) |

## (d) What none of them does well

- **No one publishes conversion code for the best ports.** FluidInference (model-lab 404),
  FluidVoice, simicvm, coder543, KitKatL, DreamFoundries: cards and graphs only. Public
  code: BuilderHelm (simple, no ANE-specific layout), ShahirHF (20 s, unscaled norm),
  transcribe.cpp (MIL builder, Nano only on Core ML), mweinbach (Core AI, GPU).
- **Short-audio latency on the ANE with full accuracy.** Fixed 35 s windows (FluidAudio,
  BuilderHelm, KitKatL, DreamFoundries) waste most of the encoder on dictation; bucketed
  ports either drop word timestamps or do not publish parity per bucket.
- **2B on the ANE with published parity.** Only BuilderHelm gives an accuracy comparison
  (280 clips); k41ch3n is Chinese-only; DreamFoundries publishes no accuracy and reports
  NaN CTC frames; coder543 gives one English WER.
- **Per-device evidence across generations.** Almost everything is measured on one M4/M5
  Mac; the #1242 `pow` bug shows older ANEs (M1/M2, A15-A17) behave differently. Nobody
  tests M1/M2 ANE and an older iPhone systematically (ShahirHF on M1 and PageEcho on A17
  Pro are the exceptions).
- **Word timestamps from fp16 ANE states.** FluidAudio documents the drift and recommends
  the GPU; nobody fixes it on the ANE with a better norm and shows the timing error.
- **Energy and thermals.** No port publishes energy per audio hour; only PageEcho and
  coder543 mention thermal state.
- **Long-form quality.** Only FluidAudio (ja/zh pause chunks) and FluidVoice (11 long
  files) measure long recordings; the seam merge (LCS) is not evaluated against the
  reference processor's quiet-point splitting.
- **Streaming / partial results.** None.
- **Background execution on iOS.** Untested except PageEcho's negative observation.

## Experiment: RMSNorm input ranges on Nano (settles contradiction 2 in part)

Script `work.nosync/experiments/existing-ports/exp/norm_input_ranges.py`, output
`exp/norm_input_ranges.json` and `.log`. Nano reference (transformers 5.27.0, fp32, CPU,
eager), forward hooks on all 174 RMSNorm modules, the 28 upstream test clips, greedy
`generate` (language given). Per row (one encoder frame or one decoder token) in fp32:

| | rows | norms with any row max\|x\| > 256 | rows with max\|x\| > 256 (x^2 > fp16 max) | rows with mean(x^2) > 65504 | rows with sum(x^2) > 65504 | largest \|x\| | largest mean(x^2) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Encoder (145 norms incl. q/k norms) | 2,946,125 | 20 (blocks 19-23 + `out_norm`) | 2,985 (183-184 frames per norm from block 20 on, i.e. ~3% of frames) | 0 | 3,695 | 875 (`out_norm`) | 3,090 |
| Decoder (29 norms) | 399,670 | 10 (layers 1-3 + final norm) | 1,120 (112 per norm = 4 per clip) | 0 | 1,120 | 924 | 1,782 |

Reading: (1) the **mean** of squares never overflows fp16 (max 3,090), so a norm that
computes `mean(x^2)` with fp32 or fused accumulation is safe; (2) the **elementwise
square** overflows on ~3% of encoder frames from block 20 on and on 4 decoder tokens per
clip in layers 1-3 (consistent with fixed prompt positions acting as attention sinks;
which positions is UNVERIFIED), so a literal fp16 `x*x` or `pow` followed by `reduce_mean`
gives inf for those rows unless the hardware widens it; (3) a **sum** of squares (as
FluidInference/BuilderHelm use after max-scaling) is only safe *because* of the
max-scaling. The q/k norms never exceed 256. This matches smdesai's note ("Encoder layers
19-23 and decoder layers 0-3 exhibit large residual activations") and FluidInference's
|x|~850/920. ShahirHF's unscaled `pow().mean()` build working on the M1 ANE therefore
means either the ANE keeps the square/mean wider than fp16 or the affected rows matter
little to the output; UNVERIFIED, and not something to rely on across ANE generations.
Recommendation: max-scale every RMSNorm input (clamped scale), square with `mul`.

## Recommendations for our export and runtime (from this survey)

1. RMSNorm: `m = max(max|x|, 1e-4)`; `y = x/m`; `mean(y*y)` (mul) `+ eps/m^2` (or clip);
   `rsqrt`; `* y * w`. Never `pow`; avoid coremltools' `aten::rms_norm` path (unclamped).
   For the 2B also scale the FFN product (/32 ... x32, BuilderHelm) and consider the
   /64 residual carry (transcribe.cpp).
2. No length arithmetic in fp16: masks from the host (ShahirHF, FluidVoice) or int32.
3. Encoder: multifunction length buckets (simicvm 512-step buckets or FluidVoice 5/15/35 s),
   ANE; 2B split into 3-6 programs under ~2 GB each (k41ch3n, coder543, j-m-h).
4. Cross K/V once per window, out of the encoder (or a tiny CrossKV model); never
   recompute per token (FluidInference, BuilderHelm do).
5. Decoder: read-only cache + new-slot output (FluidVoice) or `MLState` (simicvm), GQA by
   reshaping q, length-bucketed decode functions, prompt prefill in one call, embedding and
   RoPE on the host; capacity at least 256 slots per window (FluidAudio #1013), 512 to
   match `max_length`.
6. Compression: start from INT8 per-channel or 8-bit k-means g=16 on linear weights only;
   exclude RoPE tables and depthwise convs; keep alignment heads fp32.
7. Runtime: compile once and cache `.mlmodelc`; autorelease pool per prediction; batch
   windows for long audio (coder543); pause-aligned chunking; skip silent windows; a
   repetition guard; compute units configurable per model (decoder CPU vs ANE differs by
   device).
