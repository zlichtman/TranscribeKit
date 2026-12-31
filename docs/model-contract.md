# Model contract

This is the interface between the three parts of the project: the Python conversion
(`conversion/`), the Core ML models it produces, and the Swift runtime (`Sources/`).
Change it here first, then in code.

Reference: `transformers` 5.27.0, `CohereAsrV2ForConditionalGeneration`, float32, CPU,
eager attention, greedy decoding, batch size 1.

## 1. Models and sizes

| | Nano | 2B |
| --- | --- | --- |
| Source repo | `CohereLabs/cohere-transcribe-2.0-nano` | `CohereLabs/cohere-transcribe-2.0` |
| Short name (`--model`) | `nano` | `2b` |
| Encoder width `D` | 768 | 1280 |
| Encoder blocks | 24 | 48 |
| Encoder heads / head dim | 8 / 96 | 8 / 160 |
| Decoder layers `L` | 4 | 8 |
| Decoder width | 1024 | 1024 |
| Decoder heads / KV heads / head dim | 8 / 4 / 128 | 8 / 4 / 128 |
| Vocabulary | 16384 | 16384 |

Fixed sizes shared by both:

- `T = 3500` feature frames: 35 s at a 10 ms hop, the reference's `max_audio_clip_s`.
- `S = 438` encoder frames: each of the three stride-2 stages maps a length `n` to
  `ceil(n / 2)`, so `S = ceil(ceil(ceil(3500 / 2) / 2) / 2)`.
- `N = 512` decoder positions: the reference's `max_length`, which counts the prompt.

For audio with `n` valid feature frames, the number of valid encoder frames is
`s = ceil(ceil(ceil(n / 2) / 2) / 2)`.

## 2. Core ML models

There are two layouts of a variant folder, told apart by `format_version` in `config.json`.
This section describes format 1, the layout of the variants published with version 0.1.0.
Format 2 holds the same computation in two models with several functions each (an encoder
function per input length, and a decoder that starts a chunk in one call) and runs faster;
it is described in [windows.md](windows.md). The Swift runtime reads both. Sections 1, 3, 4,
5 and 7 hold for both formats.

A format-1 variant is one folder holding three models, the tokenizer and a config:

```
<variant>/                 e.g. nano-fp32, nano-fp16, 2b-fp16
  AudioEncoder.mlmodelc    (or .mlpackage during development)
  CrossKV.mlmodelc
  TextDecoder.mlmodelc
  tokenizer.json           copied unmodified from the source repo
  config.json              written by the conversion, see section 6
```

Tensors that only travel from one model to the next (`encoder_output`, `cross_keys`,
`cross_values`) are float16 in float16 builds and float32 in float32 builds. Swift never
reads them; it hands the output array of one model to the next. Tensors Swift reads or
writes (`input_features`, masks, `logits`) are always float32, and token inputs are int32.

### 2.1 AudioEncoder

| | Name | Shape | Meaning |
| --- | --- | --- | --- |
| in | `input_features` | `[1, 3500, 128]` float32 | Log-mel features, row `t` is frame `t`. Rows at and after `n` are 0. |
| in | `feature_mask` | `[1, 3500]` float32 | 1 for `t < n`, else 0. |
| out | `encoder_output` | `[1, 438, D]` | The encoder's `last_hidden_state` (after the final norm). Rows at and after `s` are unspecified. |

The graph multiplies the features by the mask, derives each later stage's mask by taking
every second element of the previous one, masks padded keys in attention with an additive
`-1e4`, and zeroes padded frames before each depthwise convolution. For valid frames the
result equals the reference run on the unpadded clip (measured: max abs difference
1.3e-6 in PyTorch float32).

### 2.2 CrossKV

Computes, once per audio chunk, the cross-attention keys and values of every decoder
layer.

| | Name | Shape | Meaning |
| --- | --- | --- | --- |
| in | `encoder_output` | `[1, 438, D]` | From AudioEncoder. |
| out | `cross_keys` | `[L, 8, 438, 128]` | Layer `l`: `k_norm(k_proj(projector(encoder_output)))` split into 8 heads. |
| out | `cross_values` | `[L, 8, 438, 128]` | Layer `l`: `v_proj(projector(encoder_output))` split into 8 heads. |

`projector` is the reference's `multi_modal_projector` (a bias-free linear layer from `D`
to 1024). Cross-attention uses no rotary embedding.

### 2.3 TextDecoder

One call consumes one token and returns the logits for the next one. Two forms exist
while we measure which is better; the conversion can build either and `config.json` says
which one a variant holds (`decoder.kind`).

Shared inputs and outputs:

| | Name | Shape | Meaning |
| --- | --- | --- | --- |
| in | `input_ids` | `[1, 1]` int32 | The token to consume. |
| in | `position` | `[1]` int32 | Its 0-based index in the sequence (0 for the first prompt token). |
| in | `cross_keys` | `[L, 8, 438, 128]` | From CrossKV. |
| in | `cross_values` | `[L, 8, 438, 128]` | From CrossKV. |
| in | `encoder_mask` | `[1, 438]` float32 | 1 for encoder frames before `s`, else 0. |
| out | `logits` | `[1, 16384]` float32 | Next-token logits (no softmax). |

The graph builds the rotary embedding for `position` from a constant table, and masks
self-attention so that only cache slots at or before `position` are visible.

`kind: "explicit"` is the default, saved as `TextDecoder`. It passes the cache in and
returns only the new slot:

| | Name | Shape |
| --- | --- | --- |
| in | `self_keys` | `[L, 4, 512, 128]` |
| in | `self_values` | `[L, 4, 512, 128]` |
| out | `new_keys` | `[L, 4, 1, 128]` |
| out | `new_values` | `[L, 4, 1, 128]` |

The cache arrays are float16 in float16 builds and float32 in float32 builds. The caller
owns the two cache arrays, starts them at zero for each chunk, and copies `new_keys` (after
`k_norm` and the rotary embedding) and `new_values` into slot `position` after each call.
Measured from Swift on Nano in float16: about 1.9 ms per step on the CPU, 2.9 ms on the
Neural Engine and 9 ms on the GPU, so the decoder defaults to the CPU.

`kind: "stateful"` keeps the cache in Core ML state (iOS 18, macOS 15) and is saved as
`TextDecoder-stateful`. It exists in float16 only, because Core ML states cannot be
float32:

| | Name | Shape |
| --- | --- | --- |
| state | `self_cache` | `[2L, 4, 512, 128]` float16: keys in rows 0 to L-1, values in rows L to 2L-1 |

Each call blends this token's keys and values into slot `position` and writes the state
once. A new chunk starts from a fresh state. It is one state, read before it is written,
because on macOS 27.2 the Core ML CPU backend refuses to load a model that writes two
states or reads a state after writing it. It is slower than the explicit kind on the CPU
(3 to 6 ms per step) and is kept for comparison.

## 3. Prompt and decoding loop

The prompt is six tokens: `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`,
then `<|verbatim|>` or `<|clean|>`, then the language token, or `<|unklang|>` to let the
model detect the language.

| Token | Id | Token | Id | Token | Id |
| --- | --- | --- | --- | --- | --- |
| `▁` (decoder start) | 13764 | `<|verbatim|>` | 221 | `<|endoftext|>` (EOS) | 3 |
| `<|startofcontext|>` | 7 | `<|clean|>` | 222 | `<pad>` | 2 |
| `<|startoftranscript|>` | 4 | `<|unklang|>` | 21 | | |
| `<|pnc|>` | 5 | | | | |

Language tokens: ar 28, de 76, el 77, en 62, es 169, fr 69, it 97, ja 98, ko 110, nl 60,
pl 148, pt 149, vi 194, zh 50.

Greedy loop, equal to the reference's `generate` with its defaults:

1. Feed the six prompt tokens at positions 0 to 5. Keep only the last logits.
2. Take the argmax. If it is EOS, stop. Otherwise append it to the output and, if the
   sequence (prompt plus output) has reached 512 tokens, stop.
3. Feed that token at the next position and go to step 2.

Ids 0 to 254 are special tokens and are dropped from the text.

The Swift runtime adds three guards to this loop, on by default and each with a switch
(`TranscriptionOptions`). They are not part of the reference. The parity harness runs with
them on, and they change none of the reference cases:

- A chunk shorter than 1 s is padded with zeros to 1 s before feature extraction. On audio
  of a fraction of a second the model invents sentences; padded, it returns nothing.
- Generation stops when the output ends in 8 consecutive repeats of one group of 1 to 8
  tokens, or (from version 0.5) in 4 of a group of 9 to 60. The chunk is then decoded again as two
  halves that overlap, and keeps the first text only if a half loops too.
- A chunk generates at most `16 + ceil(12 × seconds of its audio)` tokens.

The two stops only end generation earlier, so but for the second try a guarded output is
always a prefix of the unguarded one. Measurements: `docs/swift-runtime.md`.

## 4. Audio front end

Input is mono float32 at 16 kHz. Per chunk of at most 560,000 samples (35 s), with `m`
samples:

1. Dither: add `1e-5 * noise`, where `noise` is what `torch.randn(m)` returns from a CPU
   generator seeded with `m`. Dither 0 disables it.
2. Pre-emphasis: `y[0] = x[0]`, `y[i] = x[i] - 0.97 * x[i-1]`.
3. STFT as `torch.stft(n_fft=512, hop_length=160, win_length=400, center=True,
   pad_mode="constant")` with a symmetric Hann window of 400 samples (zero-padded to 512,
   centered). That gives `1 + m // 160` frames, of which the first `n = m // 160` are used.
4. Power spectrum (257 bins), then the 128-bin mel filterbank (0 to 8000 Hz, Slaney scale,
   Slaney normalization, as `transformers.audio_utils.mel_filter_bank` builds it).
5. `log(mel + 2^-24)`.
6. Per mel bin over the `n` frames: subtract the mean, divide by `std + 1e-5`, where the
   standard deviation uses `n - 1` in the denominator. The sums are float32 in PyTorch's
   summation order.

A chunk has at least 2 frames (320 samples). Below that the reference's normalization is
undefined (it returns NaN), and the port rejects the audio.

The reference features of a chunk are those of the chunk processed alone, as a batch of
one. In a batched call the reference pads the shorter chunks, and for a silent chunk that
changes its features (by up to 0.1 without dither).

Long audio: a clip of at most 35 s is one chunk (the reference takes a shortcut at 30 s
that gives the same result). A longer one is cut repeatedly. With the current chunk
starting at `start`, the search span is the last 80,000 samples before `start + 560,000`.
Windows of 1,600 samples start at offsets 0, 1,600, ... strictly below `span - 1,600`, so
the window that would end at the span's end is not examined. The cut is the start of the
window with the lowest `sqrt(sum(x^2) / 1600)`, computed in float32 in PyTorch's summation
order, and the first window wins a tie. The next chunk starts at the cut. Chunks do not
overlap, and the last chunk always has at least 3,201 samples.

Joining: each chunk's text is stripped (as Python's `str.strip` does), empty chunks are
dropped, and the rest are joined in order. The separator is nothing if the prompt's
language is Japanese or Chinese, and a space otherwise. With language detection it is
nothing if more than half of the letters of the text are CJK ideographs or kana, and a
space otherwise.

## 5. Parity dumps

`python -m ctk.dump_reference` writes one folder per case under
`work.nosync/parity/<model>/<case>/`, where `<case>` is `<sample_id>__<mode>`:

| File | Type | Content |
| --- | --- | --- |
| `meta.json` | JSON | See below. |
| `audio.npy` | float32 `[m]` | The waveform given to the feature extractor. |
| `features.npy` | float32 `[n, 128]` | The reference features, valid frames only. |
| `encoder_output.npy` | float32 `[s, D]` | The reference encoder output, valid frames only. |
| `logits.npy` | float32 `[k, 16384]` | Row `i` is the logits whose argmax is `token_ids[i]`. |

`meta.json` holds: `model`, `source_repo`, `revision`, `sample_id`, `language` (null for
detection), `mode`, `dither`, `num_samples`, `num_feature_frames`, `num_encoder_frames`,
`prompt_ids`, `token_ids` (what was generated after the prompt, ending with EOS when the
model emitted it), `text`, `expected_text` and `matches_expected` (against the source
repo's `tests/samples.json`), and the library versions.

Arrays are NumPy `.npy` version 1.0, little-endian, C order.

## 6. `config.json` of a variant

```json
{
  "format_version": 1,
  "variant": "nano-fp16",
  "source_repo": "CohereLabs/cohere-transcribe-2.0-nano",
  "source_revision": "<commit sha>",
  "precision": "fp16",
  "encoder": {"hidden_size": 768, "num_layers": 24, "max_feature_frames": 3500,
              "max_encoder_frames": 438, "num_mel_bins": 128},
  "decoder": {"kind": "explicit", "num_layers": 4, "hidden_size": 1024, "num_heads": 8,
              "num_kv_heads": 4, "head_dim": 128, "vocab_size": 16384, "max_tokens": 512},
  "frontend": {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
               "preemphasis": 0.97, "dither": 1e-05, "max_audio_clip_s": 35,
               "overlap_chunk_second": 5, "min_energy_window_samples": 1600},
  "tokens": {"decoder_start": 13764, "start_of_context": 7, "start_of_transcript": 4,
             "pnc": 5, "verbatim": 221, "clean": 222, "unklang": 21, "eos": 3, "pad": 2,
             "last_special_id": 254,
             "languages": {"ar": 28, "de": 76, "el": 77, "en": 62, "es": 169, "fr": 69,
                           "it": 97, "ja": 98, "ko": 110, "nl": 60, "pl": 148, "pt": 149,
                           "vi": 194, "zh": 50}},
  "runtime": {"macos": {"encoder": "gpu", "crosskv": "gpu", "decoder": "cpu"},
              "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "cpu"}}
}
```

`format_version` is 1 for the layout of section 2 and 2 for the layout of
[windows.md](windows.md), whose section 3 lists the keys format 2 adds (`encoder.windows`,
`decoder.prompt_tokens`, `decoder.cross_frames`, `decoder.cache_slots`, and in `runtime`
a list of windows and compute units for single windows) and the one it drops (`crosskv`).

`runtime` is optional. It names, per platform, the compute units each model of this variant
should run on when the caller does not choose: `cpu`, `gpu` (CPU and GPU), `ne` (CPU and
Neural Engine) or `all`. The conversion writes the setting that measured best for the
variant, and the Swift runtime falls back to its platform defaults when the field is
absent. The best setting differs between variants: for example `2b-fp16` matches the
reference in every case with the encoder on the GPU and the decoder on the Neural Engine,
but not with the decoder on the CPU.

For `ios` a conversion names `ne` (float16 variants) or `cpu` (float32 variants), never the
GPU: Core ML's GPU path needs more address space than an iPhone app has and stops the app
when it runs out (docs/benchmarks.md, "On an iPhone"). The Swift runtime does not follow a
`gpu` or `all` given for `ios` either, since variants published before this was found name
it: it uses `ne` for a float16 variant and `cpu` for a float32 one.

In Swift this is `ComputeUnits.recommended`, the default for all three models; a caller's
own choice for a model overrides it. A unit name the runtime does not know makes the
variant folder invalid. Platforms and model keys it does not know are ignored, so that a
later conversion can add them.

`weights` is optional and informational. A variant made by `python -m ctk.compress` from a
float16 variant (docs/compression.md) records there the variant it was made from
(`base_variant`) and, per model (`encoder`, `crosskv`, `decoder`), how its weights are
stored: `method` (`palettize` for lookup tables, `linear`, or `none` for a model left in
float16), `bits`, `group_size` for lookup tables, and the categories of constants that were
compressed. In such a variant `precision` stays `fp16`: it names the precision of the
computation and of the tensors that travel between the models, which weight compression
does not change, and it is what the runtime's rules for float16 follow. The Swift runtime
does not read `weights` (its decoder ignores keys it does not know; checked by loading
such folders with `ctk-parity`).

## 7. Parity tolerances

Measured on Nano (reports in `docs/`). A stage is compared with the reference
dump while fed the reference's own input for that stage, so an error cannot hide behind an
earlier one.

| Stage | float32 build | float16 build |
| --- | --- | --- |
| Swift features vs `features.npy` | max abs 1e-3 | same |
| `encoder_output` (valid frames) | relative RMS 1e-3 | reported per clip; not a pass criterion |
| `logits` along the reference tokens | max abs 1e-3 | argmax equal except at near-ties (below) |
| Tokens and text, end to end | equal to the reference in every case | equal except at near-ties (below) |

The encoder tensor is not a pass criterion in float16 because some clips are sensitive in
the model itself. In blocks 19 and 20 a few units read the handful of very large channels
of the residual stream and write back into them, so a frame at the threshold where those
channels switch on can be flipped by a perturbation as small as float16 rounding. Two of
the 28 clips have such a frame and six more are sensitive without flipping; even the
float32 reference moves by 9e-4 on one of them when its input is only padded. Measured
float16 error against the reference, relative RMS over valid frames, median and worst clip:
0.2% and 2.8% on the GPU, 1.3% and 15% on the CPU, 2.3% and 20% on the Neural Engine. Fed
to the reference decoder, every one of those float16 encoders gives the reference's tokens
in 55 of the 56 cases, the exception being the first near-tie below. Details: `docs/encoder-export.md`.

Text equality in float16 holds except at near-ties. Float16 logits differ from the
reference's by up to about 0.03 on the GPU, 0.26 on the CPU and 0.44 on the Neural Engine
(0.07 there with the decoder's weight-scaling rewrite), so a step where the reference's own
top two logits are closer than that can go either way. Of the 4,100 steps in the 56 Nano
cases, six have a margin below 0.05:

| Case | Step | Top two tokens | Margin |
| --- | --- | --- | --- |
| `cmn_hans_cn-1759`, verbatim | 61 | "。" over "," | 0.0006 |
| `cmn_hans_cn-1759`, clean | 61 | "," over "。" | 0.0009 |
| `el_gr-1716`, verbatim | 93 | "▁το" over "▁τον" | 0.030 |
| `el_gr-1716`, clean | 93 | "▁το" over "▁τον" | 0.029 |
| `fr_fr-1735`, clean | 105 | "▁avec" over "▁à" | 0.031 |
| `en_us-1852`, clean | 64 | "2" over "2." | 0.034 |

A float16 build passes if, wherever its tokens first differ from the reference's, the
reference's margin at that step is below the logit error measured for that build on those
compute units. Precisely:

- The margin is the reference's logit of its own token minus its logit of the build's
  token. That is the top-two gap when the build picked the reference's runner-up, and
  larger otherwise.
- The logit error is the largest max-abs difference of the teacher-forced logits over all
  cases, measured in the same run, with the same build on the same compute units.
- A difference in a long-form case cannot be judged, because its dump holds no logits. It
  is a failure.

Every difference is reported with both numbers. A difference at a step with a larger
margin is a failure. A float32 build may have no difference at all.

The feature tolerance holds for audio with content in every mel band (measured: 2.4e-4 on
the 28 bundled clips). Where a bin's log-mel standard deviation over the chunk is below 1e-4
(digital silence, or an empty band; in the dumps, which hold normalized features, a bin
whose standard deviation is below 10/11), the normalization magnifies PyTorch's own
float32 FFT rounding, up to 0.06 on 31 s of dithered zeros. The reference is not
reproducible in such bins, so they are left out of the max-abs check and reported
separately.

Quantized builds are judged on text: word error rate against the reference transcripts.

## 8. Published variant manifest

A published variant folder holds `manifest.json`, written by `python -m ctk.package`. It is
the download list: a runtime that fetches the variant reads nothing else to know what to
fetch. It is at most 1 MB. Fields a runtime relies on:

- `format_version`: integer, `1`. A runtime refuses another value.
- `variant`: the variant's name, equal to its folder name in the repository. Variant names
  are letters, digits, `.`, `_` and `-`, not starting with `.`.
- `total_size`: integer bytes, the exact sum of the `size` of every entry of `files`.
- `files`: one entry per file of the folder except `manifest.json` itself, each
  `{"path", "size", "sha256"}`:
  - `path` is relative to the variant folder with `/` separators: no empty, `.` or `..`
    component, no leading `/`, no backslash or NUL;
  - paths are unique when compared ignoring case and Unicode normalization, and none is both
    a file and the folder of another;
  - no path is `manifest.json` or `.transcribekit-download.json`, in any case;
  - `size` is in bytes; `sha256` is 64 lowercase hexadecimal digits.

Other fields (`source_repo`, `models`, `compiler` and so on) are informational. A repository
serves the folder at `<repo>/<variant>/` under any revision. A runtime fetches
`<variant>/manifest.json` first, then each listed path at the commit the manifest response
names (the `X-Repo-Commit` header). The manifest is authenticated only by TLS and by trust
in the repository; an app can pin its SHA-256. The SHA-256 of the manifest identifies a
version of the variant: two revisions with the same manifest have the same files. The Swift
implementation is `HuggingFaceModelStore` (`docs/model-download.md`).

## 9. Optional word aligner

This is a separate directory, independent of the transcription variant. It contains
`WordAligner.mlpackage` (or its compiled `.mlmodelc`), `tokenizer.json` and
`alignment_tokenizer.json`. The tokenizers come from the same Nano snapshot as the
weights. The first splits Japanese and Chinese text into pieces. The second produces the
CTC labels for each word or piece. Its standalone `▁` (14964) is the blank.

| Direction | Name | Float32 shape | Meaning |
| --- | --- | --- | --- |
| in | `input_features` | [1, 3500, 128] | Same as section 2.1 |
| in | `feature_mask` | [1, 3500] | Same as section 2.1 |
| out | `timestamp_logits` | [1, 438, 14965] | CTC logits, first `ceil(n / 8)` rows valid |
| out | `boundary_logits` | [1, 3500, 2] | Word start and end logits, first `n` rows valid |

The CTC head reads the residual stream after block 8, the boundary head after block 18
(zero based), both before the final norm. Neither the speech decoder nor the last five
encoder blocks are needed. In each boundary convolution block, group normalization is
over all channels and **valid** feature frames, with a population variance. The boundary
projector uses both the encoder states and the original features.

The export keeps the subsampler's 4,096-input linear projection in float32. Other
weights use float16. To reduce rounding of small outputs on the Neural Engine, the
projection runs at 128 times its original scale. Across the first 19 blocks,
the two feed-forward down projections run at 4 times, the convolution module's
second pointwise projection at 8 times and the attention output at 16 times.
The encoder divides out each power of two immediately after that operation. This
leaves the original float32 function unchanged. These settings are specific to
the alignment export. They leave published ASR variants unchanged.

Align the text of each final, non-overlapping transcription chunk independently. Use
its real start sample for the time offset, including after a retry. A CTC state consumes
80 ms, or 40 ms with each frame duplicated when labels and mandatory blanks won't fit
otherwise. Use the first and last occupied frames of each word as anchors. Maximize
the sum of log-sigmoid boundary scores less 0.05 per 10 ms frame moved, within 48 frames
of each anchor, with a minimum word length of 6 frames and no overlap. The last score
is also available at the end of the audio. If no such placement exists, retain the CTC
spans. Never assign times to labels for which no CTC path exists.
