# Swift front end (assignment D)

The Swift package skeleton and everything in Swift that does not touch Core ML: audio
loading, feature extraction, dither, chunking and tokenizer decoding, with fixtures that
prove each one against the Python reference (`transformers` 5.27.0, torch 2.7.1, Nano
snapshot `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`).

## Contract changes needed

No name, shape or format of the contract changes. These are clarifications that the
contract should state, because the Swift code had to decide them:

1. **Section 4, joining chunk transcripts.** The reference (`CohereAsrV2Processor.decode`
   with `audio_chunk_index`) also drops chunks that are empty or only whitespace. It strips
   the rest with Python's `str.strip` (whose whitespace set includes U+001C to U+001F and
   U+0085). For language detection (`<|unklang|>`), it joins without a space when more than
   half of the letters (general category L*) are CJK ideographs or kana. Swift implements
   all of this (`Tokenizer.joinChunkTranscripts`).
2. **Section 4, minimum length.** The normalization divides by `n - 1`, so a chunk needs at
   least 2 frames (320 samples, 20 ms). The reference returns NaN features below that;
   Swift throws `FeatureExtractionError.audioTooShort`. Only whole clips can be that short:
   a final chunk of long audio always has at least 3,201 samples.
3. **Section 4, chunk cuts.** The window energies must be computed in float32 with
   PyTorch's summation order, or near-ties can resolve differently. Swift does this.
4. **Section 7, feature tolerance.** Keep 1e-3 max abs; do not tighten it much further. The
   measured worst case is 9.1e-4, for dithered digital silence. That is PyTorch's own
   float32 FFT rounding, magnified by the normalization of nearly constant bins (see
   "Features" below). Speech is at most 2.4e-4.

## Status

Last updated: 2026-12-10. All work items are done; nothing in the assignment is left open.

| Piece | State |
| --- | --- |
| `conversion/ctk/swift_fixtures.py` | done; 51 files, 2.63 MB, deterministic |
| `Package.swift`, targets | done; no warnings (Swift 6 mode, macOS and iOS 18 builds) |
| ParityKit (`.npy` reader, metrics) | done |
| Dither (torch.randn port) | done, bit-exact |
| FeatureExtractor | done, within 2.4e-4 of the reference on speech |
| AudioChunker | done, identical boundaries |
| Tokenizer | done, byte-identical |
| AudioLoader | done, bit-identical on the 16 kHz test clips |
| Tests | 31 tests in 8 suites, all pass |

## Commands

Run from the repo root.

```sh
# Regenerate the fixtures (needs only the processor, not the weights)
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.swift_fixtures

# Build and test. Without CTK_SNAPSHOT_DIR, the tokenizer suite and the test-clip test are skipped
# with a message saying what to set.
swift build --scratch-path "$HOME/Library/Caches/TranscribeKit/spm"
CTK_SNAPSHOT_DIR="$PWD/work.nosync/hf/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8" \
  swift test --scratch-path "$HOME/Library/Caches/TranscribeKit/spm"

# iOS compile check of the library
swift build --scratch-path "$HOME/Library/Caches/TranscribeKit/spm-ios" \
  --triple arm64-apple-ios18.0 --sdk "$(xcrun --sdk iphoneos --show-sdk-path)" --target TranscribeKit
```

A clean build (`rm -rf` of the scratch path, then `swift build --build-tests`) printed
0 warnings. Every number below is printed by the tests: each comparison prints a line
such as `features odd (...), dither on: n=40960 maxAbs=1.299e-04 ...`.

## Package layout

`Package.swift`: tools 6.0, Swift 6 language mode, macOS 15 and iOS 18, no dependencies.

- Library `TranscribeKit` (`Sources/TranscribeKit/`):
  - `Language` (the 14 languages, raw value = code, `promptToken`, `separatesWordsWithSpaces`).
  - `TranscriptMode` (`verbatim`, `clean`).
  - `DecodingOptions` (language or nil for detection, mode, dither).
  - `TranscriptPostProcessor`: a protocol, `func process(_:) async throws -> String`. It is
    the hook for a later clean-up pass; nothing implements it yet.
  - `AudioLoader`, `FeatureExtractor` and `LogMelFeatures` (with `encoderInput()`, the
    `[1, 3500, 128]` layout and mask), `AudioChunker`, `Tokenizer`.
  - Internal pieces:
    - `TorchRandom` and `MersenneTwister`: the torch.randn port.
    - `TorchSum`: torch's float32 cascade sum.
    - `SpectralTables`: the Hann window and the mel filterbank.
  - All public types are `Sendable` value types, apart from the caseless `AudioLoader`
    namespace.
- Support target `ParityKit` (`Sources/ParityKit/`, `package` access, not a product):
  - `NpyArray`: `.npy` 1.0, little-endian, C order; float16, float32, float64, int32, int64.
  - `Comparison`: max abs, mean abs, relative RMS and cosine, all summed in float64.
  - `ULPComparison`: differing count and max ulp distance.
- Tests `TranscribeKitTests` (Swift Testing), fixtures in
  `Tests/TranscribeKitTests/Fixtures/` (bundled as a resource).

## Components, design and measured results

### Dither (`TorchRandom`): bit-exact

This is a port of PyTorch 2.7's CPU `normal_kernel` for float32:
- The MT19937 generator is seeded as `manual_seed(m)`.
- For m >= 16, every position first gets a float uniform `(u32 & 0xFFFFFF) * 2^-24`. Then
  Box-Muller runs on blocks of 16 (`normal_fill_16`). If m is not a multiple of 16, the
  last 16 positions get fresh uniforms and are transformed again.
- For m < 16, values come one at a time from `normal_distribution<double>`, which uses
  53-bit uniforms and caches the sine branch for the next value.

The one subtle point: PyTorch's build fuses `std::sin` and `std::cos` into a single
`sincosf` call. Swift calls `__sincosf_stret` to match. Separate `sinf`/`cosf` calls differ
by up to 2 ulp in about 1% of values (experiment `e02_randn_variants.py`). The `+ 0` of
`* std + mean` is kept, because it turns -0 into +0 as PyTorch does.

Measured: all 27 fixture lengths are bit-exact (0 differing values, max ulp distance 0).
- Lengths: 1 to 17, 31, 32, 33, 48, 100, 1000, 4097, 8000, 51203 and 96001.
- That covers the scalar path, exactly 16, partial blocks and long vectors.
- Command: the `swift test` above, suite "Dither", lines `randn(m) seed m: ...`.
- A further test checks the generator against the C++ standard's value: the 10,000th
  output of `mt19937(5489)` is 4123659995.

### FeatureExtractor: matches the reference to its own FFT rounding

The extractor follows contract section 4 step by step, in the reference's float32
arithmetic:
- Dither: `x += Float(1e-5) * noise`.
- Pre-emphasis: `x[i] - Float(0.97) * x[i-1]`.
- Centered frames, with 256 zeros of padding on each side and the 400-sample window
  centered in 512.
- Power is `sqrt(re^2 + im^2)^2`, as the reference computes it.
- The filterbank product uses `vDSP_mmul`, then `log(mel + 2^-24)`.
- The normalization runs in float32, using PyTorch's own sums.

Choices that came from measurement (scripts in `work.nosync/experiments/swift-frontend/`):

- **Mel filterbank:** computed in Swift in float64 scalar steps exactly as
  `mel_filter_bank` does them: rounded to float32, then multiplied in float64 by the Slaney
  norm and rounded again. Bit-exact: 0 of 32,896 entries differ.
- **Hann window:** `Float(i) * Float(2 pi / 399)`, a correctly rounded cosine, then
  `* -0.5 + 0.5`. PyTorch uses its own vectorized cosine, so 9 of 400 entries differ by
  6e-8 (one rounding of the cosine). With libm `cosf` 13 entries would differ; with vForce,
  73. The test prints `differing=9 ... maxAbs=5.960e-08`.
- **Normalization with PyTorch's sums:** the reference sums over frames with
  `cascade_sum`. `TorchSum` ports it, and `e09_normalization_steps.py` confirms that it
  equals torch's sum over frames in 128 of 128 bins. The normalized output also includes
  the masked frame `n`. This matters: in a bin whose mel is far below the 2^-24 guard, the
  log-mel is nearly constant and its standard deviation is about 1e-5. One rounding of the
  mean then turns into about 0.1 of output. With float64 statistics, dithered silence
  differed by 0.125; with the port it is 9.1e-4. Undithered silence, where the reference's
  output is pure float32 round-off, now matches exactly (0).
- **FFT in double precision:** the FFT is vDSP's real DFT in double precision, rounded to
  float32. `e07_fft_precision.py` reproduces the reference with the FFT replaced by an
  exact float64 FFT and every other step done by PyTorch. That differs from the reference
  by up to 1.8e-4 on the synthetic waveforms and 9.1e-4 on silence: PyTorch's own float32
  FFT (pocketfft) rounding is the floor. With a float32 vDSP FFT, Swift was at 2.0e-4 and
  1.07e-3, the latter failing 1e-3. With the double-precision DFT, Swift equals the floor
  (silence: 9.125e-4 in both).

Measured, Swift against the reference fixtures (max abs / mean abs / relative RMS), from
the `swift test` above, suite "FeatureExtractor":

| Waveform | Dither on | Dither off |
| --- | --- | --- |
| short, 8,000 samples, 50 frames | 2.16e-5 / 3.1e-7 / 1.0e-6 | 4.76e-5 / 3.3e-7 / 1.6e-6 |
| odd, 51,203 samples, 320 frames | 1.30e-4 / 5.0e-7 / 2.1e-6 | 1.34e-4 / 5.3e-7 / 2.3e-6 |
| long, 96,001 samples, 600 frames | 1.02e-4 / 5.1e-7 / 2.0e-6 | 1.81e-4 / 5.0e-7 / 2.1e-6 |
| silence, 8,000 zeros, 50 frames | 9.13e-4 / 2.2e-7 / 1.2e-5 | 0 (exact) |

All pass the contract's 1e-3. To show that the test would catch a wrong dither, Swift
without dither against the reference with dither differs by 1.9e-2 to 3.3e-2.

On the 28 snapshot speech clips (real audio, up to 2,580 frames, 6.25 M values; a one-off
measurement, because these features do not fit the fixture budget):
- dither on: max abs 2.44e-4, mean abs 2.07e-7;
- dither off: max abs 1.48e-4, mean abs 2.14e-7.
- The worst clip both times is `pl_pl-1769__row_000040`.
- Commands (`<out>` was a scratch folder; the dump is about 48 MB):

```sh
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python work.nosync/experiments/swift-frontend/e10_clip_features.py <out>
cd work.nosync/experiments/swift-frontend/bench
swift build -c release --scratch-path "$HOME/Library/Caches/TranscribeKit/spm-bench"
"$HOME/Library/Caches/TranscribeKit/spm-bench/release/bench" "$CTK_SNAPSHOT_DIR/tests/audio" <out>
```

Speed in a release build, with no arguments to `bench`. Other jobs were running on the
machine, so these numbers are indicative:
- 22.7 ms per 35 s chunk with dither;
- 12.4 ms without dither;
- 0.5 ms for the chunk boundaries of 100 s.

### AudioChunker: identical boundaries

This is the fast path of `__call__` (at most 30 s is one chunk), then
`_split_audio_chunks_energy`:
- Up to 35 s is one chunk.
- Beyond that, a cut goes at the start of the quietest 1600-sample window in the last 5 s
  of each 35 s span. Windows start every 1600 samples, and the window that would end
  exactly at the span's end is not examined.
- The first window wins a tie.
- Python's `round` (half to even) is used for the sizes.
- The energies, `sqrt(mean(w*w))`, use `TorchSum`, so they are bit-exact with PyTorch:
  `e03_cascade_sum.py 4` shows 0 of 2,000 energies differ, against 507 with 8 lanes.
- The parameters are those of the `frontend` section of the variant's config.json, with
  the reference's defaults.

The fixture is a synthetic 100 s waveform. Its recipe is a hash-based noise times a
piecewise-constant amplitude, every operation exact or one correctly rounded float32
product, so Swift regenerates it bit for bit; the test checks its SHA-256 first. The
amplitude has quiet points programmed into the search regions:
- two windows of equal amplitude, decided by the noise itself;
- an exact-zero span covering two windows (a tie at 0);
- zeros in the window that is not examined;
- two quiet spans of close amplitude.

The reference's chunks are recorded during a real `__call__`. The 7 prefixes are 0.5 s,
30 s, 30 s + 1, 35 s, 35 s + 1, about 77 s, and 100 s. All boundaries are identical, for
example `[[0, 532800], [532800, 1020800], [1020800, 1512000], [1512000, 1600000]]` for
100 s. The test also covers empty audio, silence at 31 s, and constant audio (first window
wins).

### Tokenizer: byte-identical

The tokenizer reads `model.vocab` and `added_tokens` of tokenizer.json, and checks that ids
are exactly 0 ..< 16384 and that every added token is in the vocabulary. Prompt ids are
looked up by token text. Decoding follows tokenizer.json's decoder chain with the
`tokenizers` library's semantics:
- Special (added, `special: true`) tokens are skipped before the chain, so they do not
  break a byte run.
- `▁` becomes a space.
- `ByteFallback`: a run of `<0xNN>` tokens becomes its bytes if they are valid UTF-8,
  otherwise one U+FFFD per token in the run.
- `Fuse`, then `Strip` of one leading space.
- Finally, Python's `str.strip`.

Results, from the `swift test` above with `CTK_SNAPSHOT_DIR`, suite "Tokenizer":
- All 56 expected transcripts (28 clips, 2 modes) decode byte-identically: 56 of 56. Each
  input is prompt, transcript ids, then EOS, as `generate` returns it. The reference
  decodes each to exactly the `samples.json` transcript.
- 169 of 169 edge cases are byte-identical: 150 random sequences, plus hand-made byte runs.
  These include invalid UTF-8, overlong forms, surrogates, code points above U+10FFFF,
  split code points, Python-only whitespace such as U+001C, U+0085 and U+3000, and ids past
  the vocabulary.
- 21 of 21 chunk joins are byte-identical: all 14 languages with empty and whitespace-only
  chunks in between, plus detection-mode cases for zh, ja, en, ko, zh+en, en+ja+ko and
  all-empty. The reference is `processor.decode(rows, audio_chunk_index=...)`.
- Prompt ids for all 14 languages, both modes, and detection equal the contract table.
  The special ids are exactly 0 to 254.

### AudioLoader: bit-identical at 16 kHz

The loader uses `AVAudioFile` and reads until the file is exhausted. A single
`read(into:)` can return fewer frames than asked for before the end: float32 WAVs stopped
at a multiple of 1024 frames, losing up to 1,023 frames. That was found by the test and
fixed. Channels are averaged in float32. Audio at another rate goes through
`AVAudioConverter` (mastering algorithm, maximum quality). 16 kHz input is returned
untouched, and `load(samples:sampleRate:)` passes 16 kHz samples through.

Measured:
- All 28 snapshot test clips decode to exactly the reference's float32 samples (SHA-256
  equal, 28 of 28).
- Float32 and int16 WAVs read back exactly (int16 as `x / 32768`).
- Stereo 8, 22.05, 44.1 and 48 kHz sines resample to exactly 32,000 samples for 2 s. In
  the interior they are within 3.9e-7 (8 kHz) and 6e-8 (the others) of the ideal 16 kHz
  signal.

## Deviations from the reference

- **Features are not bit-exact.** The FFT, the filterbank product and the logarithm round
  differently: libm `logf` against PyTorch's vectorized log, with 0 to 28 values per
  waveform 1 ulp apart (`e09`). The errors are listed above.
- **Hann window:** 9 of 400 entries are one cosine rounding apart (6e-8).
- **Audio shorter than 320 samples:** the reference returns NaN features; Swift throws.
- **Negative token ids:** the reference raises `OverflowError`; Swift drops them, as both
  do for ids past the vocabulary.
- **Resampling:** the reference resamples non-16 kHz files with soxr, Swift with
  `AVAudioConverter`. They are not compared, because all test clips are 16 kHz.

## Open problems

- **Dithered digital silence is at 9.1e-4**, close to the 1e-3 tolerance. Any chunk that
  is digital silence throughout, or whose low or high bins are empty throughout, has bins
  this ill-conditioned. Going lower would need a bit-exact emulation of pocketfft's
  float32 real FFT. Its log and matmul rounding would then become the next floor. It does
  not seem worth it unless the encoder turns out to be sensitive to these bins.
- **Bit-exactness depends on the PyTorch build.** The `TorchSum` and `TorchRandom` ports
  rely on PyTorch 2.7.1's arm64 CPU build: 4-lane vectors, a scalar `normal_fill_16`, and
  fused sincos. A different torch version could change the reference; the fixtures would
  show it.
- **Untested formats:** compressed files (MP3, AAC) and AVFoundation's frame count for
  them are untested. Only WAV is covered.
- **No speed work yet.** Dither (MT19937 in Swift arrays) is about half of the 23 ms per
  chunk.

## Review

Independent review, 2026-12-10, of commit `17212f2` (Package.swift, Sources/, Tests/,
conversion/ctk/swift_fixtures.py). Where this section and the sections above disagree, this
section is the later finding. Scripts are in `work.nosync/experiments/swift-frontend-review/`
(`r01` to `r04`; the temporary Swift test that read their output is kept there as
`ReviewAttackTests.swift.txt` and is no longer in `Tests/`). Timing was not re-measured
beyond one bench run, and other jobs were running on the machine.

### Verdict

The piece can be built on. Dither, chunker, tokenizer and mel filterbank hold up exactly
under new inputs, and features match on every signal with content. Two findings change what
the report claims:
- The feature tolerance does not hold on long dithered digital silence. That is the
  reference's own float32 FFT rounding, not a Swift defect, but it changes contract
  clarification 4.
- The reference's features of a chunk of long audio depend on the other chunks in the batch.
  This is a new contract point, and it affects how parity dumps of long audio must be made.

### Reproduced

Every number in the sections above that I re-ran came out the same:
- The 31 tests pass with and without `CTK_SNAPSHOT_DIR`. Unset, the Tokenizer suite and the
  test-clip test are skipped with the message.
- Every printed figure in "Measured" matches: randn 27 of 27 bit-exact; Hann 9 differing,
  5.96e-8; filterbank 0 of 32,896; the feature table, all 8 cells; dither-off-against-on
  1.9e-2 to 3.3e-2; chunks of all 7 prefixes; 56, 169 and 21 of 21 tokenizer cases; 28 of 28
  clips; resampled sines 3.874e-7 and 5.96e-8.
- A clean build in a fresh scratch path printed 0 warnings (`swift build --build-tests`). The
  iOS device build of the library and an iOS simulator build of the package both complete.
- `python -m ctk.swift_fixtures` regenerates all 51 files byte-identically (`diff -r` against a
  copy). The total is 2.63 MB, under 3 MiB.
- From the experiments: `e03_cascade_sum.py 4` gives 0 of 2,000 energies; `8` gives 507.
  `e09` gives 0 of 128 bins and 28 log values 1 ulp apart. `e02` gives 2,520 of 216,529
  values differing with separate sin/cos, which is 1.2%. `e07` gives 1.785e-4 and, for
  silence, 9.125e-4.
- The 28 speech clips (`e10` + bench) give 2.444e-4 and 1.483e-4, worst clip
  `pl_pl-1769__row_000040`.
- Bench: 21.0 / 11.9 / 0.5 ms, against 22.7 / 12.4 / 0.5 reported (indicative).

### Attacks

Inputs were generated by `r01_attack_inputs.py <out>`:
- new seeds, at 0.1 s; 47,999 samples (one short of a frame); exactly 35.0 s; 35.01 s; 61 s;
- 2 s and 61 s of zeros;
- a DC offset under a signal; a constant 0.25;
- a signal clipped at full scale.

For each, the reference's chunks were recorded during a real `__call__`. The reference's
features of each chunk were taken twice: as `__call__` returns them for the whole clip
(batched), and for the chunk given alone. Swift ran through `AudioChunker` and
`FeatureExtractor`.

- **Chunks:** identical in all 10 cases. These include 35.01 s → `[0, 542400), [542400,
  560160)` and 61 s → two chunks, and both runs of zeros (a tie at 0 everywhere: the first
  window wins).
- **Dither:** torch.randn is bit-exact for 11 more lengths: 18, 63, 64, 65, 255, 256, 257,
  1600, 27,360, 47,999 and 560,000.
- **Features, signals with content:** the max abs difference is 1.7e-5 to 2.9e-4 across the
  0.1 s, frame-minus-one, 35 s, 35.01 s (both chunks), 61 s (both chunks), DC-offset,
  constant-DC and clipped inputs, dither on and off. All are within 1e-3.
- **Features, digital silence:** undithered zeros match exactly (0). Dithered zeros do not
  meet 1e-3:

  | Zeros | Swift vs reference (alone) |
  | --- | --- |
  | 0.5 s (fixture) | 9.1e-4 |
  | 2 s | 1.88e-3 |
  | 30 s (first chunk of 61 s) | 2.11e-2 |
  | 31 s (second chunk of 61 s) | 5.66e-2 |

  `r02_silence_floor.py` recomputes the reference with only its STFT replaced by an exact
  (float64) FFT of the same float32 frames. That variant differs from the reference by
  exactly the same amounts (1.876e-3 at 2 s, 5.657e-2 at 31 s). So the error is the
  reference's float32 FFT rounding, magnified in the 11 of 128 bins whose log-mel standard
  deviation is below 1e-4. Swift adds nothing to it, and no port without a bit-exact pocketfft
  can do better. The relative RMS stays at 1.4e-4 or less, and the mean abs at 7.5e-7 or less.
- **The reference depends on the batch.** In `__call__`, the chunks of one clip are
  zero-padded to the longest. The normalization sums then run over the padded frames, in a
  different cascade order. The first chunk of 61 s of zeros (3,000 frames, padded to 3,101)
  differs from the same chunk processed alone by 2.99e-3 with dither and by 0.116 without.
  On the 61 s signal the difference is 9.5e-7. Swift computes each chunk alone, which is the
  right definition for a library; against the batched reference, undithered silence is
  0.116 off.
- **Decoding:** `r01` writes 16 more adversarial id sequences, all byte-identical:
  - an empty list, and only special tokens;
  - special tokens inside a valid byte run (skipped, so the run still decodes);
  - a text token inside a byte run (it splits the run);
  - lone continuation bytes, truncated 4-byte sequences, overlong 3-byte forms, `FE FF`;
  - a BOM, `NUL`, U+00A0, U+3000 and U+200B (the last not stripped);
  - an EOS in mid-text.

  Python's `str.isspace` set, enumerated over all code points, is exactly
  `PythonText.whitespace`. Negative ids: confirmed, the reference raises `OverflowError: number
  too small to fit in target type` for `[-1]` and `[5, -3]`.
- **AudioLoader against `transformers.audio_utils.load_audio`:** this installation has no
  torchcodec, so the reference is soundfile + soxr HQ.
  - 16 kHz stereo and 3-channel float WAVs: bit-identical (max abs 0).
  - Resampled pure tones (44.1 kHz stereo, 8 kHz mono): within 1.6e-7 and 2.2e-6 away from
    the first and last 800 samples. At the edges they reach 4.3e-4 and 8.5e-3, from the
    filters' different start-up.
  - With broadband noise reaching the Nyquist frequency (44.1 kHz stereo float32 and int16,
    22.05 kHz mono, 8 kHz mono): 1.2e-2 to 3.3e-2 max abs (relative RMS 2 to 4%).
    `r03_resampler_spread.py` shows this is ordinary disagreement between good resamplers in
    the transition band: soxr HQ against scipy's polyphase resampler differs by 1.4e-2 to
    4.1e-2 on the same files, and 100% of the energy of the soxr HQ-VHQ difference lies above
    7 kHz (above 3.6 kHz for 8 kHz input).
  - **Length was a defect (fixed):** 132,301 frames at 44.1 kHz gave 48,000 samples. The
    reference gives 48,001: it pads to `ceil(n * 16000 / sr)`. The sample count seeds the
    dither, so a different count also changes all of the noise.

### Fixed

- `AudioLoader.load(samples:sampleRate:)` now pads or trims resampled audio to the
  reference's `ceil(n * 16000 / rate)`. The rounding is the same as Python's. A new test,
  `resampledLengthIsTheReferences`, covers 6 count and rate pairs; the first of them failed
  before the fix. All 6 noisy and tone files of `r01` now have the reference's length.
- `LogMelFeatures` gains `public init(frameCount:values:)` (precondition on the size), so
  that the parity tool can lay the reference's `features.npy` into the encoder input as
  contract section 7 asks. Before, outside code could not construct the type. This is
  additive; a test was added.
- `AudioChunker.chunks(of:)` now has a precondition with a message on a zero window length
  and on non-finite seconds. Before, it trapped inside `stride` (window 0) or in `Int(_:)`.
- Doc comments added to public API that had none:
  - the error types and their undocumented cases;
  - `FeatureExtractor`'s constants;
  - `AudioChunker.sampleRate`;
  - `Tokenizer`'s token names.
- Corrected comments:
  - `Tokenizer`'s comment now says negative ids are dropped where the reference raises.
  - `DecodingOptions.dither` no longer says the default "reproduces its output exactly": the
    noise is reproduced bit for bit, the features are not.
  - `AudioLoader`'s comment now describes where its resampler differs.

After the fixes there are 32 tests in 8 suites. All pass with and without
`CTK_SNAPSHOT_DIR`. A clean build has 0 warnings, and the iOS device build of the library
compiles.

### Deviations from the reference: judgement

- **Negative ids dropped:** right for a library. Ids come from an argmax and are never
  negative, and dropping them is consistent with dropping ids past the vocabulary. Trapping
  would turn a caller's bug into a crash. It is now documented in `decode`.
- **Throwing below 320 samples:** right. Confirmed: the reference returns NaN features for 0,
  1, 159, 160 and 319 samples, and finite ones from 320. A NaN encoder input is never
  useful. The later `transcribe` API should decide whether such a clip throws or yields an
  empty transcript.
- **CJK joining under detection:** Swift does what the reference does. That is right for
  parity, and the heuristic is documented. The letter categories come from Python 3.12's
  Unicode 15.0 tables and Swift's own. They can differ only for letters assigned later,
  which this model does not produce.

### Contract clarifications proposed above

1. **Joining: correct.** Suggested wording: "Each chunk's text is stripped (Python
   `str.strip`, whose whitespace includes U+001C to U+001F and U+0085). Chunks whose text is
   empty are dropped, and the rest are joined in chunk order. The separator is nothing if the
   prompt's language token is `<|ja|>` or `<|zh|>`, and a space otherwise. Under
   `<|unklang|>` it is nothing if more than half of the letters (Unicode category L*) of the
   text joined without a separator are CJK ideographs or kana (the ranges of
   `_is_chinese_or_japanese_char`), and a space otherwise."
2. **Minimum length: correct.** Verified: NaN below 320 samples. Suggested wording: "A chunk
   has at least 2 frames (320 samples); the reference's normalization is undefined (NaN)
   below that, and the port rejects such audio. Chunks of split long audio always have at
   least 3,201 samples." The 3,201 follows from the windows examined, which end at least
   3,200 samples before the end of the span.
3. **Chunk cuts: correct, but incomplete.** The contract's sentence also lacks the window
   rule that decides the cuts. Suggested wording: "The search span is the last 80,000
   samples before `start + 560,000`. Windows of 1,600 samples start at offsets 0, 1,600, …
   strictly below `span - 1,600`, so the window that would end at the span's end is not
   examined. The cut is the start of the window with the lowest `sqrt(sum(x^2) / 1600)`,
   computed in float32 in PyTorch's summation order (`cascade_sum`, 4-lane), and the first
   window wins a tie. Another order changes energies by an ulp and can flip near-ties
   (measured: 507 of 2,000 energies differ with 8 lanes)."
4. **Feature tolerance: incorrect as worded.** 9.1e-4 is not the worst case: dithered zeros
   reach 1.9e-3 at 2 s and 5.7e-2 at 31 s. Suggested wording: "Swift features vs the
   reference: max abs 1e-3 on audio with content in every mel band (measured: 2.4e-4 on the
   28 clips, 2.9e-4 on synthetic signals). In bins whose reference log-mel standard
   deviation over the chunk is below 1e-4 (digital silence with dither, or bands empty
   throughout), the reference's own float32 FFT rounding is magnified up to 6e-2 on a 31 s
   chunk. There, judge by relative RMS (1e-3) instead." A further point to add to section 4
   or 5: "The reference features of a chunk are those of the chunk processed alone (a batch
   of one). In a batched `__call__` the normalization sums run over padding, which changes
   silent bins by up to 0.12."

### Open

- **Dithered digital silence fails 1e-3**, as above. This is not fixable without a bit-exact
  pocketfft emulation, and even that would only move the floor to the log and matmul
  rounding. It matters only if the encoder is sensitive to these bins. Reproduce:

  ```sh
  HF_HUB_OFFLINE=1 work.nosync/venv/bin/python work.nosync/experiments/swift-frontend-review/r02_silence_floor.py
  ```

- **Parity dumps of long audio** (another engineer's `conversion/ctk/reference.py`, line 135)
  take each chunk's features from the batched `__call__`. For long audio with silence these
  are not the per-chunk reference (see above). Reproduce with
  `r01_attack_inputs.py <out>`: see the printed `zeros_61s chunk 0 ... batched-vs-alone` line.
- **API notes, not changed** (each is cheap now and breaking later):
  - `Language` and `TranscriptMode` are enums. If a later model adds a language, clients'
    exhaustive switches break; a `RawRepresentable` struct with static members would not.
    The brief asked for an enum, so it stays.
  - `DecodingOptions` is `Codable`. That freezes its stored properties as an archive format,
    and `dither` is a feature-extraction setting living in decoding options.
  - `Tokenizer.joinChunkTranscripts` is a static that does not use the vocabulary. It may
    belong to the later transcript type.
  - The sample rate is declared three times with two types: `AudioLoader.sampleRate` is a
    `Double`, while `FeatureExtractor.sampleRate` and `AudioChunker.sampleRate` are `Int`s.
- **Not covered:**
  - compressed formats (MP3, AAC; their frame counts and encoder delay);
  - concurrent use of one `FeatureExtractor` from several tasks (the shared vDSP setup relies
    on vDSP's documented thread safety);
  - `AudioLoaderTests.writeWAV` leaves its temporary folders behind.
