# 14. Decoding behaviour and features beyond a plain transcript

Research report. Scratch files (scripts, logs, JSON results) are under
`work.nosync/experiments/decoding/` (`dcommon.py` = shared helpers, `align_np.py` = the NumPy
re-implementation of the word-timestamp post-processing, `heads_torch.py` = the proposed
fixed-shape alignment-head model, `longaudio.py` = long-audio builders and chunking strategies,
`eNN_*.py` = experiments, `out/` = results and logs). All model runs: Nano, PyTorch 2.7.1 float32 on
the CPU, transformers 5.27.0 (the reference), unless stated. Timings were taken on a shared, busy
M5 Pro and are indicative only.

## Status

Started 2026-12-09 19:23 by a first researcher (cut off), resumed and finished 2026-12-10 by a
second one, who re-ran and checked every result of the first before relying on it.

- [x] 1. Word timestamps: specification, NumPy re-implementation reproducing `samples.json` (1906 of
  1906 words in both `words` and `ctc_words`, 56 of 56 clip-modes), long audio (822 of 822 words equal
  to the reference's own code paths on 4 multi-chunk files), Core ML heads model built and measured,
  encoder-tap precision per compute unit measured.
- [x] 2. Long audio. [x] 3. Robustness. [x] 4. Prompt tokens. [x] 5. Beam search. [x] 6. Modes.
- [x] 7. Prioritized list. **Done 2026-12-10.** Sections appear in the order they were finished
  (1, 3, 4, 2, 6, 5, 7). Left behind: `work.nosync/experiments/decoding/out/` (about 0.54 GB, mostly
  `align_dump/` and the two `AlignmentHeads` packages in `out/coreml/`); Core ML caches cleaned
  with `ctk.clean`.
- Open (UNVERIFIED): cost of two extra encoder outputs in isolation; a real VAD model; the model
  card's `bcn_weather.mp3` disfluency example (not downloaded); torchaudio's tie-breaking on free
  frames checked by reading only.

---

## 1. Word timestamps and forced alignment

### 1.0 Summary

- Two small heads on **intermediate encoder states** time the words: a CTC head on the output of
  encoder block 8 (both models) gives each word's span at 80 ms, and a word-boundary head on the
  output of block 18 (Nano; block 24 in 2B) plus the log-mel features gives start/end scores per
  10 ms frame. A small dynamic program then moves each CTC start/end by at most 48 frames to the
  best boundary score. All of the post-processing is cheap host code (13 ms in NumPy for a 26 s clip;
  less in Swift).
- **Verified:** a NumPy-only implementation written from this specification (`align_np.py`, no
  torch, no torchaudio) reproduces `words` and `ctc_words` of `tests/samples.json` exactly: **1906 of
  1906 words, 56 of 56 clip-modes** (`e02_verify_alignment_numpy.py`, re-run 2026-12-10). On long
  audio (2 to 3 chunks, 67 to 84 s) it equals the reference's own `_align_row`/`_audio_outputs` and
  `_align_text_across_chunks` code paths for **822 of 822 words** (`e09_long_alignment.py`,
  `out/e09_long_alignment.json`; see 1.6 for the one caveat).
- **Core ML:** one extra model, `AlignmentHeads` (13.4 M parameters Nano = 54 MB float32; 21.2 M =
  85 MB for 2B), and **two extra encoder outputs**, the residual stream after block 8 and after block
  18 (Nano) / 24 (2B), `[1, 438, D]` each. The heads must run in **float32** (float16 overflows the
  group norm: NaN boundaries, 0 of 953 words right). With float32 heads, word times are bit-exact on
  CPU and GPU (953 of 953). Cost: 11 to 15 ms per 35 s window (float32 GPU/CPU).
- **The encoder taps' precision decides the accuracy.** With the float16 encoder on the **GPU**,
  949 of 953 words are identical and 952 within 10 ms (one Japanese word off by 80 ms). On the **CPU**
  or the **Neural Engine** in float16 a few clips go badly wrong: one German word moved 4.4 s (CPU),
  one Vietnamese word 1.9 s (NE); 932 and 937 of 953 identical (`e08_coreml_heads.py`,
  `out/e08_taps.log`). Recommendation: when word timestamps are requested, run the encoder on the GPU
  (or in float32) until the precision work (report 11) fixes the CPU/NE float16 encoder, and gate
  every encoder build on this word-time check.
- Two reference quirks the library should know about: (a) in Chinese and Japanese, a character that
  is not in the decoder vocabulary (byte-fallback tokens) is **silently left out of the word list**
  (12 of 91 characters in one bundled zh clip); a one-line change times them (1.7); (b) the word
  texts are the tokenizer-normalized text (full-width punctuation, `¾` -> `3⁄4`), not the transcript's
  own characters.

### 1.1 Data flow

```
audio chunk (<= 35 s) -> log-mel features F [n, 128]  (n valid frames of 10 ms; same features as transcription)
  -> encoder (one pass, shared with transcription)
       taps: H8  = residual stream after block 8           [s, D]   (hidden_states[9])
             H18 = residual stream after block 18 (Nano)   [s, D]   (hidden_states[19]; 2B: block 24, hidden_states[25])
       (before the encoder's final RMSNorm; s = ceil(n / 8) valid encoder frames)
  -> AlignmentHeads (Core ML, float32)
       ctc_logits      [s, 14965]   = H8 @ Wc^T + bc                       (80 ms frames)
       boundary_logits [n, 2]       = word-boundary head(H18, F)          (10 ms frames; start, end)
  -> host (Swift): text side (words -> CTC labels), CTC forced alignment, boundary placement, times
```

Sources: `modeling_cohere_asr_v2.py` lines 1101-1103 (CTC head = 1x1 Conv1d), 1144-1292 (masked group
norm, blocks, projector, boundary head, `CohereAsrV2AlignmentHead.forward`, which reads
`encoder_hidden_states[layer + 1]`), 1318 (`_keep_in_fp32_modules_strict = ["alignment_head"]`: the
reference itself never runs the heads below float32); `processing_cohere_asr_v2.py` lines 47-106
(placement DP), 409-785 (`align_word_timestamps` and helpers). Config: `alignment_head_config` =
`{word_timestamp_layer: 8, word_boundary_layer: 18 (2B: 24), vocab_size: 14965, hidden_size: 256,
kernel_size: 5, word_boundary_dilations: [1, 2, 4, 8]}`, activation GELU (exact, erf), processor
`word_boundary_window_frames 48, word_boundary_penalty 0.05, word_boundary_min_duration_frames 6,
subsampling_factor 8`. Weights: 34 tensors named `alignment_head.*` in `model.safetensors`
(list in `out/nano_alignment_head_weights.npz`).

### 1.2 The heads (what the Core ML model computes)

Notation: D = encoder width (768 Nano, 1280 2B), C = 256, V = 14965 (14964 CTC classes + blank at id
14964), n = valid spectrogram frames, s = ceil(n/8) valid encoder frames (the encoder's own
`floor((x-1)/2)+1` three times).

CTC (word timestamp) head:
- `ctc_logits[t, v] = sum_d H8[t, d] * W[v, d, 0] + b[v]` (weight `word_timestamp_head.8.weight
  [14965, 768, 1]`, bias `[14965]`). No norm, no activation. Logit ranges seen: -7475 to +2690, so
  it must stay float32 (float16 GPU heads: max abs error 1.0, CPU 42).

Word-boundary head (all in float32):
1. Projector, per spectrogram frame:
   `P[8t + k, :] = H18[t, :] @ Wp^T + bp + E[k, :]` for k = 0..7 (`encoder_projection [256, D]`,
   `subframe_embeddings [8, 256]`), i.e. each encoder frame repeated 8 times with a learned offset per
   sub-frame, cut (or zero-padded) to n frames. Then `X = P^T + Conv1d(F^T; mel_projection [256, 128, 5],
   padding 2)` -> `[256, n]`. The mel convolution's zero padding at the edges means the **feature rows
   after the last valid frame must be exactly 0** (the Swift front end already writes zero rows).
2. Four residual blocks, dilation d in (1, 2, 4, 8):
   `Y = MaskedGroupNorm(X)` (one group over all 256 channels and the valid frames: mean and biased
   variance over C x n valid values, eps 1e-5, then per-channel affine `norm.weight/bias`, then
   multiplied by the mask so padding frames are 0);
   `Y = Conv1d(Y; conv [256, 256, 5], dilation d, padding 2d)`; `Y = GELU(Y)` (erf form);
   `Y = Conv1d(Y; pointwise_conv [256, 256, 1])`; `X = X + Y`.
3. `boundary_logits = Conv1d(X; classifier [2, 256, 1])^T * mask` -> `[n, 2]`: channel 0 = word
   start, channel 1 = word end.

Masking makes the valid outputs independent of padding: the normalized input of every conv is 0
on padding frames, which is what "same" zero padding gives an unpadded sequence. Checked: the
fixed-shape module (`heads_torch.py`, 3500 frames + mask, zeros after n) equals the reference to
1.9e-5 on the boundary logits and exactly on the CTC logits, 953 of 953 words exact (`e08`, stage
torch).

Proposed Core ML model `AlignmentHeads` (float32, iOS 18 / macOS 15 ML program, built in
`e08_coreml_heads.py`, package in `out/coreml/`):

| | name | shape | note |
| --- | --- | --- | --- |
| in | `tap_ctc` | `[1, 438, D]` | encoder `tap_block_08` (float16 from the encoder is fine to pass; cast inside) |
| in | `tap_boundary` | `[1, 438, D]` | encoder `tap_block_18` (2B: `tap_block_24`) |
| in | `input_features` | `[1, 3500, 128]` | the same array the encoder got; rows >= n zero |
| in | `feature_mask` | `[1, 3500]` | 1 for valid frames |
| out | `ctc_logits` | `[1, 438, 14965]` float32 | rows >= s are garbage; use rows < s |
| out | `boundary_logits` | `[1, 3500, 2]` float32 | 0 on padding |

Measured (fp32 package, one 10 s clip padded to 35 s, median of 10, busy machine): CPU 14.6 ms,
GPU 11.4 ms; `CPU_AND_NE` runs float32 on the CPU (14.8 ms). Float16 would be 2.7 ms on the GPU but
is unusable (above). Work per window (Nano): CTC 438 x 768 x 14965 = 5.0 GMAC, boundary head about
6.2 GMAC (mostly the four 256x256x5 convolutions over 3500 frames). Output size: the CTC logits are
26 MB of float32 per window; reading them is a copy, but a leaner variant is possible: output
`logsumexp` per frame `[438]` plus the logits, or let the host compute only the label columns it
needs (`tap_ctc` x the needed rows of W, coder543's approach, report 15), which needs W on the host
(23 MB float16 / 46 MB float32). Recommendation: ship the simple model first; optimize only if the
copy shows up in profiles.

Encoder change: two extra outputs, `tap_block_08` and `tap_block_18` (`[1, 438, D]`, 0.67 MB each in
float16 for Nano). The encoder export already supports taps (`conversion/ctk/encoder.py` lines
414-489, `taps=True` emits all 25); it needs an option to emit only the two the heads read. Either
ship two encoder builds (with/without taps) or always emit them; the cost of two extra outputs was not
measured in isolation (UNVERIFIED, expected small: they are existing tensors in the graph).

### 1.3 Text side: words and CTC labels

For each chunk's transcript `text` (as `processor.decode(..., skip_special_tokens=True)` gives it)
and its language:

1. `no_space = language in {ja, zh}`, or with `language = nil`, `2 * (# letters that are CJK
   ideographs or kana) > # letters` (letters = Unicode category L*; ranges in
   `processing_cohere_asr_v2.py` lines 109-127).
2. Words:
   - spaced languages: apply the **decoder tokenizer's normalizer** (SentencePiece precompiled
     charsmap, then prepend `▁`, then every `" "` -> `▁`), cut before every `▁` (Metaspace,
     `split=True`, `prepend_scheme="never"`), and turn each piece back into a string with the decoder
     chain (`▁` -> space, byte fallback, fuse, strip one leading space). In effect: the normalized
     text split at single spaces. Note: consecutive spaces give empty-word pieces (a lone `▁`, no
     labels, dropped).
   - ja/zh: the decoder tokenizer's **pieces** (`tokenizer.tokenize(text)`, i.e. normalize + BPE),
     each turned into a string on its own; a character outside the vocabulary becomes 3 byte pieces
     that each decode to U+FFFD (see 1.7).
3. Labels of each word: `NFKC(word).casefold()` (Python's full case folding: `ß` -> `ss`, `ς` -> `σ`;
   differs from lowercasing on 81 German and 313 Greek FLEURS sentences, `e06`), then the
   **alignment tokenizer** (`alignment_tokenizer/tokenizer.json`, BPE with byte fallback, 14716
   entries; normalizer: whitespace runs -> one space; Arabic decimal separator U+066B between digits
   -> `.`; delete every `\p{C}`, `\p{P}`, `\p{S}` except a `.` between digits; strip; charsmap; prepend
   `▁`; spaces -> `▁`), then drop the blank id 14964 (the word-start piece `▁`). A word with no labels
   (punctuation only) is not timed and not output.
4. `labels` = all words' labels concatenated; `repeats` = number of adjacent equal labels.

Swift does not need a second BPE tokenizer (verified by the first researcher, re-checked here from
`e06`/`e07` logs): every one of the alignment tokenizer's 21,107 merges is a decoder merge, in the same
order, and none of the decoder's 1,962 extra merges can apply to normalized text. So: normalize the
word (NFKC, casefold, the delete regex), **encode it with the decoder BPE**, and map each id through a
static table `decoder id -> CTC id` (`out/e06_decoder_to_ctc_table.json`; byte tokens map to byte
tokens). Equal to the alignment tokenizer on all 43,547 distinct (language, word) pairs of the FLEURS
test transcriptions. The precompiled charsmap can be skipped on the label path (after NFKC and the
delete regex it changes no letter or digit: `e06` part B), but **not** on the word-splitting path: it
rewrites 1034 of 9967 FLEURS/model texts (full-width punctuation, vulgar fractions), and the
reference's output words carry the rewritten text. swift-transformers (Apache 2.0, cloned under
`work.nosync/src/swift-transformers`, `Sources/Tokenizers/Normalizer.swift` lines 269-360) has a
charsmap implementation to reuse or port; the alternative is to output the transcript's own
characters (a deliberate, documented deviation).

What Swift needs that it lacks today: a BPE **encoder** with byte fallback (the current `Tokenizer`
only decodes: `Sources/TranscribeKit/Tokenizer.swift` lines 3-14), the charsmap, NFKC
(`precomposedStringWithCompatibilityMapping`), full case folding (a 297-entry exception table on top
of `lowercased()`, from `e06` part D, is the safe route; Foundation's `.caseInsensitive` folding is
UNVERIFIED against Python's `casefold`), and the delete regex (ICU supports `\p{..}`, look-behind and
`[[...]&&[^.]]` set intersection; to be unit-tested on the FLEURS corpus).

### 1.4 CTC forced alignment (one chunk)

1. `F = ceil(n / 8)` head frames. If `F >= L + R` (L labels, R repeats) use `split = 1`, else if
   `2F >= L + R` use `split = 2` (each frame's log-probs repeated twice), else: no times, all words
   unaligned, error "too few frames".
2. `logp = log_softmax(ctc_logits[:F])` in float32 over all 14965 classes, repeated `split` times
   per frame.
3. Viterbi CTC alignment exactly as torchaudio 2.7.1 `forced_align` (CPU): states `S = 2L + 1`
   (even = blank, odd = label `i // 2`), float32 sums, the same pruned window (`start`/`end` updated
   per frame from `T - t <= L + R` and `t <= L + R`), transitions stay (0) / advance one (1) / skip a
   blank (2, only into a label differing from the previous label); ties resolved in that order of
   preference: skip only if strictly greater than both, advance only if strictly greater than both,
   else stay; the path ends in the last label or the final blank, whichever is greater (blank on a
   tie). `align_np.forced_align` is a line-by-line port of
   `fetched/torchaudio/src_libtorchaudio_forced_align_cpu_compute.cpp`.
4. Spans: maximal runs of equal non-blank frame labels (`merge_tokens`), `[start, end)` in head frames,
   times `step = 8 / split` spectrogram frames: `(start * step, end * step)`.
5. Each word's CTC span: its first label's start, its last label's end. `ctc_words` time =
   `(start * 0.01, min(end, n) * 0.01)` seconds, rounded to 2 decimals at the output.

### 1.5 Boundary placement (refines to 10 ms)

- Scores: `S = log_sigmoid(boundary_logits[:n])` in float32, widened to float64, with the last row
  repeated once (`n + 1` positions, so a word can end at the very end).
- Anchors: the CTC spans in spectrogram frames, in order `a_0 = start_0, a_1 = end_0, a_2 = start_1,
  ...` (2W boundaries).
- Boundary b (start if even, end if odd) may take position p in `[max(0, floor(a_b - 48)),
  min(n, ceil(a_b + 48))]` with local score `S[p, b % 2] - 0.05 * |p - a_b|`. Constraints:
  `end_i >= start_i + 6` and `start_{i+1} >= end_i`. Maximize the sum (DP over boundaries with a
  running prefix maximum; among equal prefix maxima take the **latest** position; at the end take the
  **first** position of the maximum). If some boundary has no reachable position, the placement is
  infeasible: every word keeps its CTC times and the error says so.
- Times: `(start * 0.01, end * 0.01)`, rounded to 2 decimals.
- Cost: O(W x 97 x 97) at worst; 13 ms in NumPy/Python for a 26 s Korean clip including the Viterbi
  (`e08` timing stage). Swift will be faster; not a concern.

### 1.6 Long audio

- **Generated transcripts** (the normal case): each chunk is aligned alone (1.3-1.5) and its times are
  shifted by the summed durations of the previous chunks (`n_i * 0.01 s`; the reference uses the
  feature frames, which equal the chunk's samples / 160). Equal to the reference on the 4 multi-chunk
  files (`e09`).
- **Forced alignment of a given text** across chunks (`_align_text_across_chunks`, lines 586-690): the
  labels are aligned over a moving window of the current chunk and the next two, with "free frames"
  (all log-probs 0) appended so the text may end anywhere; the alignment up to the next chunk cut is
  kept only if the path is on a blank on both sides of the cut, otherwise the window grows by one
  chunk; labels that land past the audio are reported as unaligned words. Head frames are then mapped
  to spectrogram frames from each chunk's own start, ends capped at the chunk end. Ported as
  `align_np.align_across_chunks`; equal to the reference on the same 4 files (where it also equals the
  per-chunk result). Caveat: torchaudio is not installed, so these runs used the NumPy Viterbi as the
  primitive inside the reference's own code; the primitive itself is proven by the 56 clip-modes, but
  its tie-breaking on free frames (many exact ties) is verified by reading the C++ only.
- **A text longer than the audio is not flagged; it is squeezed in** (`e09b_unaligned.py`,
  `out/e09b.log`): the full 145-word transcript of the 84 s clip aligned against only its first
  50 s (or 70 s) of audio times all 145 words, with no unaligned words and no error; the words that are
  not in the audio are packed into the last frames (last word 69.64-69.70 s, the 6-frame minimum).
  Free frames are only added while the window has not reached the last chunk, or when the labels
  outnumber the frames. NumPy equals the reference here too (timed and unaligned words). So
  "unaligned_words" only appears when the text has more CTC labels than the audio has frames; the
  model card's wording ("such as the end of a transcript that runs past the audio") overstates it. A
  library offering forced alignment should add a check: per-word CTC confidence (mean probability
  of the word's labels on its path frames, from the Viterbi emissions) and flag words below a
  threshold, or compare the label count with the CTC head's own greedy count (section 3).

### 1.7 Chinese and Japanese characters outside the vocabulary

The four bundled ja/zh clips contain 17 characters that the decoder writes as byte-fallback tokens
(e.g. `磁`, `俄`, `亥`, `穿`, `裤`). The reference splits ja/zh into pieces and decodes each piece alone,
so each byte piece becomes U+FFFD, which has no CTC label: these characters get **no timestamp and do
not appear in `words`** (1 of 33 characters in `ja_jp-1744`, 12 of 91 in `cmn_hans_cn-1759`; checked
against `samples.json`). Variant (`e11_cj_byte_fallback.py`, `out/e11.log`): fuse each run of byte
pieces into its UTF-8 text before labelling. All characters are then timed with plausible spans (e.g.
`磁` 3.84-4.00 s), and 22 to 60 of the neighbouring words keep identical times while 2 to 5 move by up
to 0.49 s (their span no longer absorbs the untimed character). Recommendation: reproduce the
reference by default for parity tests, and offer the fused variant (fuse per character, not per run,
so `俄亥俄` gives three words) as the library default once the evaluation plan (report 17) has a
timing benchmark to confirm it; it is a deviation from the reference.

### 1.8 Comparison with other ports (report 15)

- FluidAudio's design (float32 alignment-head model, encoder `_v2/_v3` with block 8 and block 18/24
  states as extra outputs) is the design measured here; agreed.
- FluidAudio: "fp16 encoder states drift on quiet frames and moved 2.9% of words by a frame; the GPU
  path keeps states ~20x closer". Our measurement agrees on the GPU (0.4% of words differ, 0.1% by
  more than 10 ms) and shows the CPU/NE float16 paths are worse than "a frame": 2.2% / 1.7% of words
  differ and single words move by seconds when the CTC path changes. smdesai's "1.0-1.3 ms mean
  difference" on a 100% ANE build is plausible only with a better-conditioned encoder (their norm
  formulation); not reproduced here.
- coder543 evaluates the CTC projection on the host over only the active classes: a valid
  optimization (1.2), not needed for correctness.

### 1.9 What to build (word timestamps)

1. Export: encoder option to emit `tap_block_08` and `tap_block_{18|24}`; `AlignmentHeads` float32
   model (from `heads_torch.py`, which takes the weights from the snapshot). Parity check: word times
   equal to `samples.json` with reference taps (must be 953/953 per mode), and the word-time
   comparison of `e08` (taps stage) for every encoder build and compute unit.
2. Swift (`Sources/TranscribeKit/`): `WordAligner.swift` (text side 1.3, Viterbi 1.4, DP 1.5,
   offsets 1.6), `BPEEncoder` in `Tokenizer.swift` (needed also for prompt text features later), the
   `decoder id -> CTC id` table generated at export time into the variant folder, `CaseFolding`
   table, charsmap. Public API: `TranscriptionOptions.wordTimestamps: WordTiming? = nil` with
   `.boundaryRefined` (10 ms, default) and `.ctc` (80 ms, skips the boundary head's 6 GMAC);
   `Transcription.words: [TimedWord]` (`text`, `start`, `end`, `chunkIndex`) and
   `alignmentIssues`; a separate `align(audio:text:language:)` for forced alignment.
3. Tests: the 56 clip-modes of `samples.json` (words and ctc_words, exact, with fp32 heads and
   reference taps from the parity dumps), plus the 84 s long clip.

---

## 3. Robustness

All runs: reference, Nano, CPU, greedy, verbatim, `max_length` 512 (506 new tokens). Scripts
`e12_robustness.py` (`out/e12_robustness.json`), `e17_short_padding.py`, `e13_langid_short.py`,
`e18_ctc_consistency.py`. "Tokens" counts the generated ids including end-of-text. Decode times are
PyTorch-on-CPU wall clock on a busy machine (for scale only; the Swift port is about 2 ms per token).

### 3.1 Non-speech: the model is quiet

| input | output | tokens |
| --- | --- | --- |
| digital silence 0.5 s, 5 s, 30 s (language given or `nil`) | `""` | 2 (`▁`, end) |
| white noise 10 s at -60, -30, -10 dBFS (given or `nil`) | `""` | 2 |
| brown-ish noise -20 dBFS, 440 Hz tone, C-E-G chord, 100-4000 Hz sweep, a 20 s harmonic melody | `""` | 2 |
| speech + the melody at 0 dB | correct transcript (60 tokens) | |
| 25 s of -40 dBFS noise after the speech (second chunk) | second chunk `""` | 2 |

`<|nospeech|>` (id 1) **never** appeared, in any experiment: non-speech gives `▁` then end-of-text,
i.e. an empty string. A library cannot use `<|nospeech|>` as a signal; "empty text" is the signal.
This agrees with the model card's HushBench figure (0.61% of non-speech clips with output for Nano)
and with PageEcho's "silence gives empty text" (report 15).

### 3.2 Very short audio: hallucinations below about 0.3 s

| input | output |
| --- | --- |
| 0, 1 or 160 samples | `""` after **506 tokens** of `<unk>` (id 0): 0 or 1 feature frames; 4.1 s of CPU each |
| 320 samples (20 ms) of zeros | "And that's it for today's video." |
| 480 / 800 / 1600 / 3200 samples of zeros | "And then finally," / "So, yeah." / "MM" / "Thank you." |
| 4800 samples (0.3 s) of zeros | `""` |
| -50 dBFS noise, 0.05 / 0.1 / 0.3 s | "I mean, it's a bit of a..." / "Thank you." / "Thank you." |
| first 0.05 s of an English clip | "So, uh, yeah, I mean, it's, it's a good idea." (21 tokens) |
| the same audio **padded with zeros to 1 s** | `""` in every one of these cases |

Padding inputs shorter than 1 s with digital silence to 1 s removed every hallucination above
(`e17`, 9 of 9 non-speech cases). On real short speech (the first word, the first 0.5 s and 1 s of
the 14 short clips) padding changes the text in about half the cases, for the better as often as for
the worse ("Depuis la fondation" instead of "Et puis la fonte..." but "Congressman." instead of
"Congress."): under 1 s the model is unreliable either way. Audio of 1 s or more is never padded, so
the guard cannot change results on normal speech. The Swift library already rejects fewer than 320
samples (`FeatureExtractor.minimumSampleCount`), which removes the 506-token `<unk>` case.

### 3.3 Clipping, wrong language token, language detection on short clips

- Clipping: English clip amplified x4, x16, x64 and hard-clipped to +-1: transcript identical to the
  clean one in all three cases.
- Wrong language token: English audio with `<|de|>`, `<|ja|>`, `<|zh|>`: **identical** English
  transcript (no translation, no transliteration). German with `<|en|>`: identical German. Japanese
  with `<|en|>` / `<|ko|>`: the first word is written in the wrong script ("Ross B数が..." for
  "ロスB数が...", "로スB数..."), the rest is unchanged. The language token mostly biases the first
  token. Note for chunk joining and word timing: they follow the *given* language, so a wrong `ja`/`zh`
  token on spaced speech joins chunks without spaces and times token by token.
- Language detection (`<|unklang|>`) vs the given language on windows starting at the first word
  (`e13`, 28 clips): output identical in 24/28 at 1 s, 24/28 at 2 s, 27/28 at 3 s, 26/28 at 4 s, 27/28
  at 6 s and 27/28 on the full clips. At 1 s the failures are gross (Greek "Ο σκεπτό του." -> "保育当中。",
  Polish -> Spanish-looking text); from 3 s on the differences are a character or a numeral style
  ("二十九岁" -> "29岁"). This confirms the card's advice: pass the language for clips under 3-4 s, and
  merge VAD segments shorter than 4 s before transcribing them with detection.

### 3.4 Repetition loops

- One word ("funding", 0.36 s) looped 60 times (21.6 s): output "Funny, funny, funny, ..." until the
  **506-token limit** (about 250 repetitions for 60 in the audio): a real runaway loop, 4.1 s of CPU.
- A whole sentence looped 3 times: transcribed 3 times, correctly, 106 tokens (no loop).
- 20 s of silence inside a sentence: correct, no loop.
- On all 28 bundled clips and all long-audio runs (section 2) no chunk reached the limit. The highest
  rate on the bundled clips is 6.8 tokens per second of audio (Greek, `el_gr-1716`, 171 tokens in
  25.2 s, `out/e01_summary.json`).

### 3.5 Negative result: the CTC head cannot police the decoder

Idea tested (`e18`): compare the decoder transcript's CTC label count with the CTC head's own
greedy (argmax) path to catch hallucinations and loops. It does not work: the CTC head's argmax is the
same junk class (id 8834, the piece `διαίτε`) on every frame, 600 logits above the rest, and even
with that class excluded its greedy count is 2-3x the true label count. The head is only usable for
forced alignment (it was trained with Bayes-risk CTC for timing, model card), where only the target
labels and the blank compete. Don't build a guard or a "CTC transcript" on it.

### 3.6 Guards for the library (none changes results on normal speech)

1. **Pad audio shorter than 1 s with zeros to 1 s** (`TranscriptionEngine.transcribe`, before
   feature extraction; per chunk, only the last chunk of long audio can be that short, see 2).
   Evidence 3.2. Keep the existing 320-sample minimum as an error, or relax it to "pad" too.
2. **Token budget tied to audio length**: `maxNewTokens = min(506, 16 + ceil(12 * seconds))` per chunk
   (1.8x the highest observed rate plus slack; 436 for a 35 s chunk). On the looped word it stops at
   275 instead of 506 tokens. Report `reachedTokenLimit` as today. It never triggers on the bundled
   or long-audio runs (max 6.8 tok/s).
3. **Repetition stop**: stop a chunk when its output ends with the same k-gram of token ids
   (k = 1..8) repeated R = 8 times in a row, mark the chunk `repetitionDetected` (keep the text up to
   that point). Checked offline on token ids (`e19_repetition_guard.py`, `out/e19.log`): with R = 4,
   6, 8, 12 or 16 it fires on **0 of 232 normal outputs** (the 56 published transcripts, every
   long-audio output of section 2 and the 16 real-recording transcripts of section 6, several thousand
   words) and on both loops found in this research: the looped word (fires at token 19 of 506 with
   R = 8) and a **natural loop** under babble noise, where greedy decoding of a 10 s Dutch clip ended
   in "een beetje een beetje ..." for 337 tokens (`e15`, fires at token 60). A genuine 8-fold
   repetition in the audio would also be cut; acceptable. Cost: a few comparisons per token.
4. **Skip silent chunks**: if a chunk's RMS is below -60 dBFS, return `""` without running the
   models (FluidAudio does this). The model already returns `""` for these (3.1), so this only saves
   about one encoder pass plus two decoder steps per silent chunk.
5. **Language**: when `language == nil` and the audio is under 3 s, document (and optionally warn)
   that detection is unreliable (3.3). There is no detected-language output to return: the model
   does not emit a language token.
6. Non-finite samples and empty audio are already rejected (`TranscriptionEngine.transcribe`).

---

## 4. The prompt's other controls (undocumented tokens)

The vocabulary has ids 0-254 as special tokens: `<|nospeech|>` 1, `<|pnc|>` 5, `<|nopnc|>` 6, `<|itn|>`
8, `<|noitn|>` 9, `<|timestamp|>` 10, `<|notimestamp|>` 11, `<|diarize|>` 12, `<|nodiarize|>` 13,
`<|spkchange|>` 14, `<|audioseparator|>` 15, `<|emo:undefined|>`..`<|emo:angry|>` 16-20, 183
language codes 21-204 (`<|unklang|>` 21), `<|spk0|>`..`<|spk15|>` 205-220, `<|verbatim|>` 221,
`<|clean|>` 222, `<|spltoken2..33|>` 223-254. The chat template only ever writes `▁ <|startofcontext|>
<|startoftranscript|> <|pnc|> <|verbatim|or|clean|> <|lang|or|unklang|>` and rejects the other 169
language codes. These are inherited from the Canary-style NeMo vocabulary.

Experiment (`e14_prompt_tokens.py`, `out/e14_prompt_tokens.json`): 6 clips (en, de, fr, es, ja, zh, the
longer clip of each), 27 prompt variants each: `<|nopnc|>` in place of `<|pnc|>`; each of itn, noitn,
timestamp, notimestamp, diarize, nodiarize and the five emotion tokens inserted either just before the
language token or after it (as the last prompt token); no mode token; a Canary-order prompt.

| variant family | outputs differing from the baseline (of 6) | what changed |
| --- | --- | --- |
| `<|nopnc|>` (also with `<|noitn|>`, or no mode token) | 1 (fr) | one word at a near-tie ("av..." vs "à b..."); **punctuation and casing kept** |
| any token inserted **before** the language token | 0-1 per token | only the zh `。` vs `,` near-tie that also flips between modes (`samples.json`) and in float16 |
| any token appended **after** the language token | 1-3 per token, inconsistent | English lowercased with punctuation dropped (noitn, diarize, nodiarize, emo:happy/sad/angry), the first word dropped (emo:undefined), a stray "." at the start (timestamp, fr); German never changed |

No variant produced timestamp, speaker or emotion tokens; the only special id ever generated
besides end-of-text was `<|es|>` (169), emitted inside the Spanish output with two appended
variants. Conclusion: `<|nopnc|>`, `<|itn|>`/`<|noitn|>`, `<|timestamp|>`, `<|diarize|>` and the
emotion tokens are **not trained controls** in this checkpoint. Placed where the template's tokens go
they are ignored; placed after the language token they push the decoder out of distribution and
change the output in random ways. The library should expose only language and mode, build the prompt
exactly as the template does (the Swift `Tokenizer.promptIDs` already does), and never offer these
tokens. Punctuation-free or ITN-free text must come from post-processing (section 6).

---

## 2. Long audio

### 2.1 What the reference does (already ported, `AudioChunker.swift`)

Audio up to 35 s is one chunk. Longer audio is cut one chunk after another: the cut is the start of the
quietest 0.1 s window (RMS energy, 1600-sample windows on a 1600-sample stride) in the last 5 s before
`start + 35 s`; chunks don't overlap; each chunk is transcribed alone with the same prompt and the
texts are joined with a space (none for ja/zh). No VAD, no overlap, no text merging, no carried
context.

### 2.2 Experiment

`e10_long_audio.py`, `longaudio.py`, results `out/e10_long_built.json`, `out/e10_long_real.json`,
summary `s10_summarize.py`. Strategies, each chunk transcribed alone with the reference (verbatim,
language given):

- `reference_energy`: the reference's own split (via `ctk.reference.chunk_bounds`).
- `fixed_35s`: hard cuts every 35 s, no search.
- `pause_30s` / `pause_20s`: an energy VAD (25 ms frames, quiet = below the file's 15th-percentile
  frame energy + 3 dB): cut in the middle of the longest quiet run between max/2 and max seconds
  after the chunk start (the "pause-aligned" chunking of FluidAudio and PageEcho, and "VAD segments
  merged up to a maximum" in effect).
- `sliding_35s_hop30_lcs`: 35 s windows every 30 s (5 s overlap), token sequences merged at the
  longest common token run in the overlap (FluidAudio's default).

Audio: (a) **built**, per language, the two bundled clips in the order short-long-short-long-short-long
(67-105 s), either as recorded ("natural": the clips' own leading/trailing silences stay) or "tight"
(each clip trimmed to 0.1 s around its first and last word, so cuts are forced into running speech);
word positions are known from `samples.json`, so a cut can be checked against word intervals. The
"oracle" transcribes each placed clip alone (cuts exactly between sentences). (b) **real**: four long
English recordings from `work.nosync/src/transcribe.cpp/samples` (`dots-full` 306 s, `death` 233 s,
`love-loss` 197 s, `whole-earth` 84 s; 13.7 min; their provenance is unrecorded in that repo, so they
were used only locally, nothing was downloaded). No ground truth; strategies are compared with each
other and the energy at each cut is reported.

### 2.3 Results

Built audio, all 14 languages (WER; CER for ja, ko, zh; punctuation and case removed):

| strategy | tight: cuts inside a word | tight: vs oracle | tight: vs FLEURS ref. | natural: cuts inside a word | natural: vs oracle | natural: vs FLEURS ref. |
| --- | --- | --- | --- | --- | --- | --- |
| oracle (clips alone) | - | - | 13.68% | - | - | 11.88% |
| reference_energy | **2 / 27** | **1.51%** | 13.77% | 1 / 38 | 3.19% | 13.71% |
| fixed_35s | 23 / 27 | 4.70% | 13.32% | 7 / 36 | 1.55% | 12.03% |
| pause_30s | 2 / 43 | 2.64% | 12.99% | 0 / 56 | 2.70% | 13.02% |
| pause_20s | 3 / 67 | 1.81% | 13.86% | 0 / 97 | 3.31% | 13.38% |
| sliding + LCS (my merge) | 25 / 29 | 20.2% | 26.1% | 34 / 42 | 34.0% | 38.8% |

- **How often the reference split cuts inside a word:** 2 of 27 cuts on running speech (both inside
  the same long Greek word, `εξαφανιστεί`, at 34.5 s and 65.3 s) and 1 of 38 with natural pauses (a
  Portuguese "podem"). A hard 35 s cut lands inside a word 23 of 27 times on running speech.
- **What a bad cut costs:** little, with this model. Against the oracle, the hard cuts cost 56 word
  errors in the spaced languages on tight audio vs 33 for the energy split (about one to two words
  per cut inside a word); against the FLEURS references all non-LCS strategies are within 1 point of
  each other and of the oracle. Most "vs oracle" differences are not seam damage at all but the model
  writing the same words differently in a different context (zh: `Mala Ballasbah-Lamanian` vs a
  phonetic `妈拉巴拉斯巴拉曼`, `15` vs `十五`, `二十九` vs `29`; vi `mọi` vs `mỗi`), which is why the
  oracle comparisons are noisy (zh alone is 69 of the 105 natural-audio differences of the energy
  split).
- **Pause-aligned 20 s chunks are not better than the reference split**, including for ja and zh (ja
  0 vs 6 differences, zh 10 vs 7 on tight audio; zh 69 vs 70 natural, both style). They cost about
  twice as many chunks (81 vs 41), so more encoder passes, and shorter context. I disagree with the
  conclusion drawn from FluidAudio's "ja CER 20.0% -> 3.8%, zh 26.9% -> 11.9%" (report 15): its
  baseline was 35 s sliding windows **with LCS stitching**, not the reference's quiet-point split;
  the gain is better explained by avoiding the stitching, which is fragile (below), than by the 20 s
  length. Their measurement is not reproduced here; mine says the reference's split already cuts at
  pauses (every one of its 24 cuts on the real recordings is 7 to 24 dB below the file's median frame
  energy).
- **Overlap + LCS stitching** failed badly on the built audio (20-34% difference): the built files
  repeat the same two sentences, so the longest common token run in the 5 s overlap often matches the
  wrong copy and duplicates or drops a sentence. This is partly an artifact of the test audio, but
  it is also a real failure mode (repeated phrases, chants, lists). On the real recordings the same
  merge agreed with the energy split to within 0-2 words per file.
- **Real recordings** (`e10_long_real.json`): all five strategies agree with the reference split to
  within 0 to 4 words of 216-828 per file (total 2,321 words); no chunk hit the token limit. The hard
  35 s cuts land in speech (up to +6.6 dB above the median frame energy) yet cost at most 4 words per
  5 minutes.

### 2.4 Recommendation

- **Default: keep the reference's energy split** (already implemented and verified bit-exact). It
  cuts at pauses, avoids words almost always, needs no overlap, no merge and no extra model, and makes
  the Swift output comparable to the reference on long audio. Measured cost of a bad cut is about one
  to two words, so there is little left to win.
- **Option `ChunkingStrategy.pauseAligned(maxSeconds:)`** (default 30, 20 allowed): an energy VAD cut
  at the longest pause. Useful when the caller wants shorter latency per chunk (first text sooner,
  streaming-like progress) or has audio with long silences to skip; not for accuracy. Effort: small
  (the frame energies exist; 100 lines in `AudioChunker.swift`).
- **Do not implement overlap + LCS stitching** as a default: it adds about 17% more encoder work (5 s of every 30 s twice), and its
  failure mode (duplicated or lost sentences on repeated content) is far worse than the error it
  prevents.
- **Skip silent chunks** and **merge short VAD segments**: if a caller supplies its own segments (e.g.
  from Apple's `SpeechDetector` or a Silero VAD), merge neighbours shorter than 4 s up to 30-35 s
  before transcribing (model card limitation section; and 3.3: detection is unreliable under 3 s).
- The last chunk can be very short (the split leaves whatever remains): apply the < 1 s padding guard
  (3.2) per chunk.
- A real VAD model (Silero, FluidAudio's) was not tested: no third-party weights may be downloaded
  for this research (UNVERIFIED whether it beats the energy split; given the numbers above it has at
  most about 1 word in 300 to gain on clean speech; it may matter in noise, where an energy split can
  pick a loud pause).

---

## 6. Transcript modes: verbatim vs clean

`e16_modes.py`, `out/e16_modes.json`. The model card's own example (`bcn_weather.mp3`) was not
downloaded (no downloads without the owner's OK); its published outputs show what clean is meant to
do: "it was, uh, 35 degrees" -> "it was 35 degrees", "will go go down" -> "will go down", "minus, uh,
20" -> "minus 20".

- **Read speech (the 28 FLEURS clips): clean == verbatim in 27 of 28**; the 28th differs by one zh
  `。`/`,` (a near-tie). Clean is not a rewrite: no rephrasing, no number or casing changes.
- **Real recordings** (8 files, 2,463 verbatim words, `transcribe.cpp/samples`): clean differed
  only where verbatim had fillers: `dots-full` "I'm, uh," -> "I'm", "uh," deleted, "and, uh," -> "and"
  (3 of 3 fillers removed, the commas that went with them too); one casing change ("Catalog," ->
  "catalog,") in `whole-earth`. Everything else identical (jfk, death, love-loss, product-names, a
  2-speaker mix, German).
- **Spliced disfluencies** (16 clips in 8 spaced languages, a word repeated at one third of the clip,
  or 3 words restarted after a 0.15 s gap, built from the boundary-head word times):

  | spliced | shown in verbatim | removed by clean, of those shown |
  | --- | --- | --- |
  | repeated word ("Through, through") | 8 of 16 | 4 of 8 |
  | 3-word restart | 9 of 16 | 4 of 9 |
  | 1 s pause inserted mid-sentence | n/a | verbatim and clean identical in 16 of 16 |

  Verbatim itself often normalizes an artificial repetition away (the spliced audio lacks the prosody
  of a real one), and clean removes about half of those it sees. Spliced audio is a weak proxy for real
  disfluency; the card reports 84.4% disfluency F1 for Nano on a real verbatim benchmark (Nyra), which
  is the better number.

**What clean leaves for a later LLM clean-up pass**: anything beyond deleting fillers and (some)
repetitions: self-corrections and restarts that are not literal repeats ("we'll go on Monday, no,
Tuesday"), false starts that are kept (half of the literal ones above), sentence segmentation and
paragraphs, casing and punctuation style, inverse text normalization choices (numbers are already
written as digits in both modes: "fiscal 2005", "10 agents"), names (FLEURS shows phonetic misspellings
such as "Oroctive 2002" for "Octave 2002"), and speaker turns (no diarization: section 4). The library's
`TranscriptPostProcessor` hook is the right place; nothing in the model needs to change. Recommendation:
keep `verbatim` as the default (it is the reference default and the input an LLM pass wants), document
`clean` as "removes fillers and most literal repetitions, otherwise identical", and make no promises
beyond that.

---

## 5. Decoding strategies: greedy vs beam search

`e15_beam.py`, `out/e15_beam.json`: reference `generate` greedy vs `num_beams=4` (transformers'
defaults otherwise: length penalty 1.0, no early stopping), on the 28 clips and on the 14 short clips
with white noise at 10 dB and 0 dB SNR and with a babble of 3 other bundled clips at 0 dB. Errors
against the FLEURS references (WER; CER for ja/ko/zh; case and punctuation removed).

| set | greedy | beam 4 | outputs differing | beam time / greedy (PyTorch CPU) |
| --- | --- | --- | --- | --- |
| clean, 28 clips | 132 / 1111 = 11.9% | 143 / 1111 = 12.9% | 10 / 28 | 1.51 |
| white noise 10 dB, 14 clips | 28 / 312 = 9.0% | 28 / 312 = 9.0% | 2 / 14 | 1.35 |
| white noise 0 dB | 65 / 312 = 20.8% | 55 / 312 = 17.6% | 7 / 14 | 1.39 |
| babble 0 dB | 417 / 312 = 134% | 260 / 312 = 83% | 8 / 14 | 1.25 |
| babble 0 dB without the one greedy loop | 275 / 312 | 260 / 312 | | |

- On clean speech beam search **changes outputs at near-ties only** (casing "Darwinek" -> "darwinek",
  commas, a space in a Korean name) and is slightly **worse** overall: the one large change is the zh
  clip, where beam writes the Latin-script name `Mala Ballasbah-Lamanian` as `马拉·巴拉斯巴拉曼斯`
  (12 -> 26 character errors). One fr word improves ("avec" -> "à bec", matching the reference).
- In heavy noise it helps a little (0 dB white: -3.2 points), and under babble it avoided the one
  greedy repetition loop (section 3.6); excluding that clip the gain is 5% relative. Babble at 0 dB
  makes both transcribe the interfering speakers (error rates above 80%): a separation problem, not a
  decoding one.
- Word timestamps: the reference refuses `return_alignment_logits` with `num_beams > 1`
  (`modeling_cohere_asr_v2.py`, `generate`, "needs greedy or sampled decoding, one sequence per
  input"); this is only an API restriction (alignment works on any text), but it means the published
  word-timing numbers are for greedy transcripts.

**What a Core ML decoder would need**: the current decoder is batch 1 with an explicit 512-slot cache
passed in and out per step (or one float16 `MLState`; `docs/decoder-export.md`). Beam search needs B
caches: either B host-side cache buffers (Nano: 2 x 4 layers x 4 heads x 512 x 128 float16 = 4 MB per
beam; 2B 8 MB) with one prediction per beam per step and a pointer swap to reorder (no copy when a beam
is duplicated until it diverges; copy on write), which costs B times the decoder time (decoding is
already three quarters of the run time: STATUS 2026-12-10), or a decoder exported with a batch
dimension B (one call per step, a gather on the cache for reordering, which `MLState` cannot do
without a copy). Plus host logic: log-softmax over 16384 per beam, top-2B selection, length
normalization, end handling.

**Recommendation: do not implement beam search.** It does not improve clean speech, gains a few
points only in very noisy audio, costs 1.3-1.5x on PyTorch and likely 3-4x on the batch-1 Core ML
decoder, and its one clear win (escaping a loop) is achieved for free by the repetition stop
(3.6). If ever wanted, a cheaper fallback is: on `repetitionDetected`, re-decode only that chunk with
B = 4 (cost only on failures).

---

## 7. Prioritized features and guards for the library

Effort: S = under a day, M = 1-3 days, L = a week or more (one engineer, including tests).

| # | item | where | evidence | effort |
| --- | --- | --- | --- | --- |
| 1 | Pad chunks shorter than 1 s with zeros to 1 s | `TranscriptionEngine.transcribe` (per chunk, before `FeatureExtractor.features`) | 3.2: removes all 9 short-input hallucinations; audio >= 1 s untouched | S |
| 2 | Repetition stop (k-gram, k <= 8, R = 8) + `ChunkTranscription.repetitionDetected` | `GreedyDecoding.run` (ring buffer), `Transcription.swift` | 3.6: 0 / 232 false fires, catches both loops (one natural, under noise) | S |
| 3 | Token budget `min(506, 16 + 12 x seconds)` per chunk as the default `maximumTokensPerChunk` | `TranscriptionEngine` / `TranscriptionOptions` | 3.4: max observed 6.8 tok/s; bounds loops the k-gram stop misses | S |
| 4 | Word timestamps (reference-exact) | export: encoder taps 8 and 18/24 + `AlignmentHeads` fp32 (`heads_torch.py`); Swift: `WordAligner.swift`, BPE encoder + decoder-to-CTC table in `Tokenizer.swift`, charsmap, case folding; API `TranscriptionOptions.wordTimestamps`, `Transcription.words` | 1: NumPy port 1906/1906 + 822/822 long-audio words; Core ML fp32 heads 953/953 | L (M export + M/L Swift text side + tests) |
| 5 | Word-timestamp accuracy gate per encoder build and compute unit (encoder on GPU when timestamps are on, until the CPU/NE float16 encoder passes) | parity tool (`ctk-parity`), `Transcriber.Configuration` | 1.0/1.8: GPU fp16 949/953 exact, CPU 932 (one word off 4.4 s), NE 937 (1.9 s) | S (check) + depends on report 11 |
| 6 | Forced alignment API `align(audio:text:language:)` with per-word confidence and a "text longer than audio" warning | `WordAligner.swift` | 1.6: the reference squeezes a too-long text in silently | M (after 4) |
| 7 | Time ja/zh characters written with byte-fallback tokens (fuse per character) as an option, later default | `WordAligner.swift` | 1.7: 17 characters untimed in 4 clips; fused variant times all | S (after 4) |
| 8 | Skip chunks below -60 dBFS (return "" without running the models) | `TranscriptionEngine.transcribe` | 3.1: model already returns ""; saves an encoder pass | S |
| 9 | Short-audio language warning (detection under 3 s unreliable) and docs: pass `language` | `TranscriptionOptions` docs, optional `Transcription.warnings` | 3.3: 24/28 at 1-2 s, gross errors | S |
| 10 | Optional `pauseAligned(maxSeconds:)` chunking for lower latency per chunk | `AudioChunker.swift` | 2.3: same accuracy as the reference split, more chunks | S |
| 11 | External VAD segments input (merge < 4 s neighbours up to 30-35 s) | `Transcriber` API | 2.4, model card | M |
| 12 | Keep only `language` and `mode` in the prompt; never expose other special tokens | `Tokenizer.promptIDs` (already so) | 4: no undocumented token is a trained control | none |
| - | Not recommended: beam search (5), overlap + LCS stitching (2.3), a CTC-based hallucination check (3.5), float16 alignment heads (1.2) | | | |
