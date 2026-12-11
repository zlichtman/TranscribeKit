# Swift runtime (assignment E)

The Core ML runtime of the Swift package: model loading, the decoding loop, the public API, the
command-line tool `transcribekit-cli`, and the parity harness `ctk-parity`, which proves each stage
against the Python reference. Nano only. Machine: M5 Pro, macOS 27.2, Swift 6.4.2, shared with a
decoder review and precision experiments (load averages 5 to 8 during every measurement), so every
timing is indicative; the timings that matter were repeated, as noted.

## Contract changes needed

No name, shape or format changes. Four points the contract should state:

1. **Section 7, float16 text criterion.** "Within about 0.01 of each other" does not describe what a
   float16 decoder on the CPU can flip. With the default units (CrossKV on the GPU, decoder on the
   CPU), nano-fp16 picks another token at `en_us-1852__row_000300__clean` step 64, where the
   reference's own top-two gap is **0.034** ("2" 18.5303 against "2." 18.4963). The float16 CPU
   decoder's logits are off by up to 0.27 (median 0.20 per clip, below), so any step with a gap
   below roughly 0.3 can flip in principle. The harness keeps 0.01 (the contract's value) and
   reports this case as a failure. The owners of section 7 must choose: accept float16 differences
   up to the measured logit error, or require a decoder whose error is smaller (the GPU float16
   decoder: 0.018 on that clip; or float32, 4e-5).
2. **Section 7, features: how to find ill-conditioned bins in a dump.** The dumps hold normalized
   features, not the log-mel, so "reference log-mel standard deviation below 1e-4" cannot be read
   directly. Normalization maps a bin's standard deviation `sigma` to `s = sigma / (sigma + 1e-5)`
   exactly, so `sigma < 1e-4` is `s < 10/11`. The harness uses that. No bundled clip has such a bin.
3. **Section 7, encoder float32.** As the encoder report proposed, judged by relative RMS (1e-3,
   from the brief), not max abs 1e-4: es_419-1729 reaches max abs 4.2e-4 on the GPU at relative
   RMS 6.9e-5.
4. **Section 5, long-form dumps.** They hold no per-chunk logits, so a token difference in a long
   clip cannot be judged against the reference's gap. Dumping `logits` per chunk would close that.

Two clarifications, no change: `tokens.languages` in `config.json` is authoritative for what a
variant supports (`tokenizer.json` has more language tokens, for example `<|sw|>`); and the
runtime rejects a variant whose tokenizer ids disagree with `config.json`.

## Status

Done; everything in the assignment is built, run and reported. History:

- 2026-12-10 01:3x: started; read the briefs, contract, STATUS, AGENTS, the earlier reports.
- 01:45: library runtime and CLI built; CLI transcribed `en_us-1671` to the reference's ids.
- 01:50: ParityKit and `ctk-parity`; 65 tests pass.
- 02:01 to 02:06: final parity runs, twice each (identical results); then further unit settings,
  benchmarks and memory.

## Commands

From the repo root (path quoted; `SNAP` is the Nano snapshot).

```sh
SNAP="$PWD/work.nosync/hf/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"
SPM="$HOME/Library/Caches/TranscribeKit/spm"

# Build (debug, release) and test. The model tests run only with CTK_MODEL_DIR and CTK_PARITY_DIR,
# the tokenizer tests only with CTK_SNAPSHOT_DIR; otherwise they are skipped with a message.
swift build --scratch-path "$SPM"
swift build -c release --scratch-path "$SPM"
CTK_SNAPSHOT_DIR="$SNAP" CTK_MODEL_DIR="$PWD/work.nosync/coreml/nano-fp16" CTK_PARITY_DIR="$PWD/work.nosync/parity/nano" \
  swift test --scratch-path "$SPM"

# iOS compile check
swift build --scratch-path "$HOME/Library/Caches/TranscribeKit/spm-ios-rt" --triple arm64-apple-ios18.0 \
  --sdk "$(xcrun --sdk iphoneos --show-sdk-path)" --target ParityKit   # builds TranscribeKit too

# Transcribe
"$SPM/release/transcribekit-cli" clip.wav --model-dir work.nosync/coreml/nano-fp16 --language en [--mode clean] \
  [--encoder-units ne --crosskv-units gpu --decoder-units cpu] [--json]

# Parity: all 56 cases and the long clip; exits 1 on any failure
"$SPM/release/ctk-parity" check --model-dir work.nosync/coreml/nano-fp16 --parity-dir work.nosync/parity/nano \
  [--units default|cpu|gpu|ne|all|encoder=ne,crosskv=gpu,decoder=cpu ...] [--cases en_us,longform] \
  [--stages features,encoder,decoder,e2e] [--json out.json] [--markdown out.md]
work.nosync/experiments/swift-runtime/run_parity.sh <round>     # the three required runs
work.nosync/experiments/swift-runtime/run_parity_extra.sh        # further unit settings

# Benchmark the public API on the 28 bundled clips (warm-up clip, then N passes)
"$SPM/release/ctk-parity" bench --model-dir work.nosync/coreml/nano-fp16 --snapshot-dir "$SNAP" --repeats 3
```

Results (Markdown tables per case, JSON, logs) are in `work.nosync/experiments/swift-runtime/results/`.

Builds: a clean build (`--build-tests`, fresh scratch path) printed 0 warnings; the iOS 18 device
build of TranscribeKit and ParityKit printed 0 warnings. Swift 6 language mode throughout.

## What was built

`Package.swift`: library product `TranscribeKit` (no third-party dependency), executable product
`transcribekit-cli`, executable `ctk-parity`, support target `ParityKit`, tests. swift-argument-parser
(`from: "1.5.0"`, resolved 1.8.x) is a dependency of the two executables only.

`Sources/TranscribeKit/`:

| File | Access | What |
| --- | --- | --- |
| `Transcriber.swift` | public | the actor: load, `transcribe(contentsOf:)`, `transcribe(samples:sampleRate:)`, `Configuration`, `ModelInfo` |
| `TranscriptionOptions.swift` | public | options; `TranscriptionProgress` |
| `Transcription.swift` | public | `Transcription`, `ChunkTranscription`, `TranscriptionTimings` |
| `TranscriptionError.swift` | public | the one error type |
| `ComputeUnits.swift` | public | the library's compute-unit type |
| `ModelStore.swift` | public | `ModelStore` protocol, `ModelDownloadProgress`, `LocalModelStore`, the one-call `transcribe` functions |
| `HuggingFaceModelStore.swift`, `ModelDownloadError.swift` | public | the store that downloads a variant on first use, and its errors (added later; `docs/model-download.md`) |
| `VariantDownload.swift`, `FileDownload.swift`, `HTTPClient.swift`, `DownloadCoordinator.swift`, `DownloadFiles.swift`, `ModelManifest.swift` | internal | the download itself: manifest, files, HTTP, locking and coordination |
| `Language.swift`, `TranscriptMode.swift` | public | now structs (below) |
| `TranscriptPostProcessor.swift` | public | unchanged protocol |
| `ModelFolder.swift` | package | variant folder: files, config and tokenizer checks, option checks and prompt |
| `VariantConfiguration.swift` | package | `config.json` (all contract keys) and what this runtime can run |
| `CompiledModelCache.swift` | package | `.mlpackage` to `.mlmodelc`, cached under Caches |
| `CoreMLModels.swift` | package | loads the three models, checks every input and output against contract and config |
| `TextDecoderSession.swift` | package | the explicit-cache decoder: cache arrays, per-chunk start, step |
| `GreedyDecoding.swift` | package | contract section 3 loop, `Argmax` (vDSP) |
| `MultiArrays.swift` | package | stride-aware fills, reads, slot copy; float16 through vImage |
| `TranscriptionEngine.swift` | package | the synchronous pipeline; also the stage entry points for the harness |
| `ChunkJoining.swift`, `AudioFormat.swift`, `ProcessMemory.swift` | package | chunk joining, the one sample rate, footprint for the tools |
| front end (`AudioLoader`, `FeatureExtractor`, `AudioChunker`, `Tokenizer`, ...) | package | from assignment D, reshaped (below) |

`Sources/ParityKit/`: `NpyArray`, `Comparison` (unchanged), `ParityThresholds` (the thresholds table),
`ParityCase` (dump folders, `TopTwo`), `StageChecks` (the four stages), `ParityRun` (run, Markdown).
`Sources/ctk-parity/CTKParity.swift`, `Sources/transcribekit-cli/TranscribeKitCLI.swift`: argument parsing
only. `Tests/TranscribeKitTests/RuntimeTests.swift` and `ModelTests.swift` are new.

## Public API and the reason for each decision

```swift
let transcriber = try await Transcriber(modelDirectory: url)            // or (model: "nano-fp16", store: LocalModelStore(root:))
let result = try await transcriber.transcribe(contentsOf: audioURL,
    options: TranscriptionOptions(language: .english, mode: .verbatim))  // or transcribe(samples:sampleRate:options:)
result.text; result.chunks[0].tokenIDs; result.timings.realTimeFactor

let text = try await transcribe(audioURL, modelDirectory: url)           // the one-call entry point
```

- **`Transcriber` is an actor with its own serial `DispatchSerialQueue` as executor.** A transcription
  mutates state that must not be shared (the decoder cache and the reused input arrays); an actor gives
  that guarantee to callers under Swift 6 strict concurrency with no locks and no `@unchecked
  Sendable`. Core ML predictions are synchronous and long, so running them on the cooperative pool
  would hold one of its few threads; the custom executor keeps that work on a dedicated queue.
  Calls made concurrently on one transcriber wait their turn; load two for parallel work.
- **Loading does the slow work.** `init` checks the folder, compiles packages once (cached by a key over
  path, file sizes, modification dates and OS version), loads, checks every model input and output
  against the contract and config, and runs each model once. The warm-up was added after measuring that
  the first prediction of a freshly loaded GPU encoder costs about 2.5 s (the bench's first
  transcription: 2.46 s for nano-fp16, 3.14 s for nano-fp32); with it, a single-clip CLI run spends 25
  to 49 ms in the encoder (below).
- **`transcribe(_:modelDirectory:options:)`**: the owner's one call, returning a `String`. It loads per
  call (documented). The download path is a separate seam: `protocol ModelStore { func directory(for
  name: String) async throws -> URL }`, with `LocalModelStore` (`<root>/<name>`) as the only
  implementation and `Transcriber(model:store:)` using it. No network code, no repository name.
- **`TranscriptionOptions`** (not `Codable`: it carries a callback and a post-processor, and its stored
  properties should not be an archive format): `language` (`nil` detects), `mode`, `dither` (default
  1e-5, the reference's), `maximumTokensPerChunk` (generated tokens per 35 s chunk, end-of-text not
  counted; `nil` means the model's 512 positions), `progress` (`@Sendable`, called before each chunk and
  after each token, on the transcriber's queue), `postProcessor` (applied to the joined text; its errors
  pass through unchanged, `unprocessedText` keeps the model's text).
- **`Transcription`**: `text`, `unprocessedText`, `chunks` (`sampleRange`, `text`, `tokenIDs` without
  prompt and end-of-text, `reachedTokenLimit`), `language`, `mode`, `timings` (audio duration, audio
  loading, features, encoder, CrossKV, decoding, detokenization, post-processing, total, decoder steps,
  generated tokens; computed `tokensPerSecond` and `realTimeFactor = total / audio`). `Codable`, so a
  result can be stored. "Why did generation stop" is a `Bool`, not an enum, so it cannot grow and break
  switches.
- **`ComputeUnits`** is the library's own struct (`.cpuOnly`, `.cpuAndGPU`, `.cpuAndNeuralEngine`,
  `.all`), one per model in `Transcriber.Configuration`; no Core ML type appears in any public
  signature, so a Core AI backend can be added behind the same API. Defaults: macOS encoder and CrossKV
  `.cpuAndGPU`, decoder `.cpuOnly`; iOS encoder and CrossKV `.cpuAndNeuralEngine`, decoder `.cpuOnly`.
  **The iOS defaults are provisional until measured on a device.**
- **`TranscriptionError`**, one enum whose cases say what to do: `modelNotFound(URL)` (the missing path),
  `invalidModel(URL, reason:)` (replace the folder), `modelLoadingFailed(model:reason:)` and
  `predictionFailed(model:reason:)` (try other compute units; non-finite logits land here),
  `audioUnreadable(URL, reason:)`, `invalidAudio(reason:)` (bad rate, NaN or infinite samples),
  `audioTooShort(sampleCount:minimum:)`, `unsupportedLanguage`, `unsupportedTranscriptMode`,
  `invalidOptions(reason:)`. Cancellation throws the standard `CancellationError` (checked before every
  decoder step and chunk), as Swift concurrency code expects; a cancelled transcriber stays usable
  (tested).
- **Audio shorter than 320 samples throws `audioTooShort`** rather than returning "": a clip of under
  20 ms is almost always a caller's mistake, and the reference itself produces NaN there.

### Front-end reshaping (the review's four points)

- **`Language` and `TranscriptMode` are now `RawRepresentable` structs** with static members
  (`.english`, `.verbatim`, ...). An enum would break every client's exhaustive `switch` when a model
  adds a language; the set a model supports is data (`config.json`), exposed as
  `Transcriber.supportedLanguages`. They encode as the bare string, exactly as the enums did.
- **`DecodingOptions` is gone**, replaced by `TranscriptionOptions` (not `Codable`; dither sits with the
  other per-call settings of the whole pipeline).
- **One sample rate**: `AudioFormat.sampleRate` (`package`); the three former declarations now read it.
- **`joinChunkTranscripts`** moved from `Tokenizer` to `ChunkJoining.join` (it never used the vocabulary).
- **The front-end types (`AudioLoader`, `FeatureExtractor`, `LogMelFeatures`, `AudioChunker`, `Tokenizer`
  and their errors) are now `package`**, not public: users never need them, and every public type is a
  promise. The harness and tests, in the same package, still use them. Their errors are mapped to
  `TranscriptionError`. `Tokenizer.promptIDs` now returns `nil` for a token the vocabulary lacks.

## Core ML runtime details

- Encoder input: one `[1, 3500, 128]` and one `[1, 3500]` float32 array, allocated once, refilled per
  chunk. `encoder_output` goes to CrossKV, and `cross_keys`/`cross_values` to the decoder, as the
  `MLMultiArray`s Core ML returned: never converted or copied.
- Decoder: `self_keys`/`self_values` in the type the config's precision and the model description state
  (float16 in fp16 builds; checked at load), zeroed per chunk; one feature provider per chunk whose
  arrays are refilled in place; outputs written by Core ML into arrays allocated once
  (`MLPredictionOptions.outputBackings`); `new_keys`/`new_values` copied into slot `position` with a
  stride-aware copy; each prediction inside `autoreleasepool`; argmax with `vDSP_maxvi` (first index on
  a tie, as `torch.argmax`; tested) plus a `vDSP.sum` finiteness check.
- Output backings: an interleaved A/B (3 rounds, 4 clips, release; binaries kept in the scratchpad
  during the session) showed no measurable step-time difference on this busy machine (fp16 1.94 to 3.26
  ms with, 2.79 to 3.11 without); they are kept because a step then allocates no tensors.
- Our step costs what the decoder engineer's bare loop costs: interleaved on the same compiled model
  (3 rounds), `bench_decoder.swift` fp16 CPU 2.51 to 2.56 ms per step against ours 2.23 to 2.70
  (teacher-forced decoder stage, which also copies the logits); fp32 4.97 to 6.84 against 6.08 to 6.11.
  The engineer's 1.9 ms was measured on a quieter machine; this session never had one.

## Parity

Release build, platform-default units unless named, all 56 cases plus the long clip, each run twice
(`run_parity.sh 1` and `2`): both rounds gave identical encoder errors, logit errors, tokens and texts.
Thresholds (top of `Sources/ParityKit/ParityThresholds.swift`): features max abs 1e-3 on bins with
content; float32 encoder relative RMS 1e-3, logits max abs 1e-3, no token difference; float16 encoder
and logits reported only, token differences accepted only where the reference's top-two gap is below
0.01.

| Stage | nano-fp32 (default) | nano-fp16 (default) | nano-fp16, encoder on NE |
| --- | --- | --- | --- |
| a. Features, max abs | median 3.0e-5, worst 2.44e-4 (pl_pl-1769); 56/56 | same | same |
| b. Encoder, rel. RMS | median 1.6e-6, worst 6.9e-5 (es_419-1729); max abs worst 4.2e-4; 56/56 | median 2.0e-3, worst 2.75e-2 (ko_kr-1679); lowest cosine 0.99962 | median 2.3e-2, worst 0.201 (ko_kr-1679); max abs worst 0.53; lowest cosine 0.9797 |
| c. Decoder, logits max abs | median 2.3e-5, worst 4.2e-5; argmax 4100/4100; 56/56 | median 0.196, worst 0.267 (nl_nl-1689); argmax 4098/4100; 55/56 | same as default (CrossKV and decoder unchanged) |
| d. End to end, tokens equal | **57/57** (texts 57/57) | 55/57 (texts 55/57) | 55/57 (texts 55/57) |
| Verdict | **PASSED 57/57** | FAILED 56/57 | FAILED 55/57 |

Commands: `work.nosync/experiments/swift-runtime/run_parity.sh 1` (and `2`), which runs
`ctk-parity check --model-dir work.nosync/coreml/<variant> --parity-dir work.nosync/parity/nano --units <setting>`
with `default`, `default`, `encoder=ne`. Per-case tables: `results/<name>-r1.md`.

Every token difference against the reference (no others exist in these runs):

| Run | Case | Stage | Step | Reference → ours | Reference top-two gap | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| fp16 default, fp16 encoder NE | cmn_hans_cn-1759__row_000709__verbatim | c and d | 61 | 13859 "。" → 13784 "," | 0.00059 | accepted (near-tie) |
| fp16 default, fp16 encoder NE | en_us-1852__row_000300__clean | c | 64 | 13838 "2" → 4604 "2." | 0.034 | **fails** |
| fp16 default | en_us-1852__row_000300__clean | d | 64 | 13838 → 4604 (text ends "2002." for "2002") | 0.034 | **fails** |
| fp16 encoder NE | fr_fr-1735__row_000425__clean | d | 101 | 831 → 11196 ("pinson émigrant" for "immigrant"; 116 tokens for 118) | 0.092 | **fails** |

Reading the stages against each other:

- **Swift features change no token** (question of the brief): in float32, end to end (Swift features) and
  teacher-forced (reference encoder output) agree with the reference everywhere, including the
  0.00059 near-tie. Features differ by at most 2.44e-4, as assignment D measured.
- **The en_us-1852 flip comes from the float16 decoder on the CPU**, not from features or encoder: stage
  c, fed the reference encoder output, already flips it. Varying units on that case (decoder stage
  only, `--cases en_us-1852__row_000300__clean --stages decoder --units ...`):

  | CrossKV / decoder | logits max abs | step 64 |
  | --- | --- | --- |
  | GPU / CPU (default) | 0.173 | flipped |
  | CPU / CPU | 0.187 | equal |
  | NE / CPU | 0.160 | equal |
  | GPU / GPU | 0.018 | equal |
  | GPU / NE | 0.105 | equal |
  | CPU / GPU | 0.069 | equal |

  The CPU decoder's float16 error (0.16 to 0.19 here, 0.27 worst over all clips) is five times the gap;
  whether it flips depends on chance combinations. Only the GPU decoder is ten times more exact, at
  about 6.5 ms per step against 1.3 to 2.7.
- **The fr_fr-1735 difference comes from the Neural Engine encoder** (relative RMS 0.12 on that clip,
  against 2e-3 median on the GPU); the decoder stage on the same case agrees at every step.

### Long clip (`longform/long_en_90s`, 84.22 s, end to end)

In all three settings and both rounds: chunk boundaries equal to the reference's ([0, 497600),
[497600, 1028800), [1028800, 1347520)); per-chunk ids equal (94, 92 and 48 tokens, the reference's 95,
93, 49 including end-of-text); joined text equal, "outline. With" included. RTF 0.0236 (fp32), 0.0096
(fp16), 0.0095 (fp16, encoder NE), in the parity process (`results/*-r1.json`).

### Further unit settings (not required; for the decision on defaults)

`work.nosync/experiments/swift-runtime/run_parity_extra.sh` (one round each):

| Variant, units | Encoder rel. RMS median / worst | Logits max abs median / worst | Step (ms, median) | Token differences (gap) | Verdict |
| --- | --- | --- | --- | --- | --- |
| fp16, CrossKV on CPU | 2.0e-3 / 2.75e-2 | 0.193 / 0.275 | 1.91 | cmn_hans_cn-1759 both modes, step 61 (0.00059, 0.00087) | PASSED 57/57 |
| fp16, decoder on GPU | 2.0e-3 / 2.75e-2 | 0.020 / 0.032 | 8.20 | cmn_hans_cn-1759 verbatim, step 61 (0.00059) | PASSED 57/57 |
| fp16, all three on NE | 2.3e-2 / 0.201 | 0.230 / 0.404 | 1.79 | cmn_hans_cn-1759 clean, step 61 (0.00087), stages c and d | PASSED 57/57 |
| fp32, all three on CPU | 1.9e-6 / 3.1e-5 | 2.3e-5 / 4.6e-5 | 4.59 | none | PASSED 57/57 |

These passes do not make those settings better defaults: with logit errors of 0.2 to 0.4 they pass
because no near-tie between 0.01 and about 0.3 happened to flip on these 56 cases. Only the GPU decoder
(0.03 worst) and float32 are accurate enough to rule that out, and the GPU decoder costs about four
times the CPU's step time. The all-NE result is notable for the researcher: the NE encoder's 0.2 error
did not change a token here, while with CrossKV and decoder elsewhere it changed fr_fr-1735.

## Timings and real-time factor

`ctk-parity bench --model-dir work.nosync/coreml/<variant> --snapshot-dir "$SNAP" --repeats 3`: the public
API (`Transcriber.transcribe(contentsOf:)`, WAV decoding included), release build, default units,
language given, verbatim, 28 bundled clips (488.4 s of audio) per pass, after one warm-up clip. Run twice
per variant (rounds interleaved fp16, fp32, fp16, fp32); fastest pass of each round, seconds summed over
the 28 clips (`results/bench-<variant>-r<round>.txt`):

| Variant, round | Loading | Features | Encoder | CrossKV | Decoding | Total | ms / decoder step | Tokens/s | RTF (x real time) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nano-fp16, 1 | 0.02 | 0.14 | 1.41 | 0.06 | 4.53 | 6.16 | 2.07 | 453 | 0.0126 (79x) |
| nano-fp16, 2 | 0.02 | 0.16 | 1.65 | 0.07 | 4.98 | 6.88 | 2.27 | 412 | 0.0141 (71x) |
| nano-fp32, 1 | 0.02 | 0.15 | 3.76 | 0.13 | 10.46 | 14.52 | 4.78 | 196 | 0.0297 (34x) |
| nano-fp32, 2 | 0.02 | 0.15 | 3.55 | 0.11 | 10.31 | 14.14 | 4.71 | 199 | 0.0289 (35x) |

Per clip: encoder 50 to 59 ms (fp16, GPU) and 127 to 134 ms (fp32, GPU) per 35 s window, CrossKV 2 to
5 ms, features 5 ms. Decoding is 72 to 74% of the time. 2,190 decoder steps per pass; detokenization
1 ms in all. Texts equal to `samples.json`: 28/28 (fp32), 27/28 (fp16: the cmn_hans_cn-1759 near-tie).
Model load (compiled models cached, warm-up included): 1.13 to 1.18 s (fp16), 2.01 to 2.04 s (fp32); the
first transcription after load then took 0.19 to 0.24 s (fp16) and 0.46 to 0.50 s (fp32), against 2.46 s
and 3.14 s in a run before the warm-up was added (`ctk-parity bench`, same command).

Single transcription in a fresh process (`/usr/bin/time -l "$SPM/release/transcribekit-cli"
"$SNAP/tests/audio/en_us-1852__row_000300.wav" --model-dir work.nosync/coreml/<variant> --language en --json`,
25.68 s of audio, twice each):

| Variant | Load + warm-up (s) | Encoder (ms) | Decoding (ms, 71 steps) | Total (ms) | RTF | Peak physical footprint | Wall time of the process |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nano-fp16 | 1.86 / 1.40 | 49 / 25 | 172 / 184 | 234 / 224 | 0.0091 / 0.0087 | 323 / 311 MB | 2.36 / 1.78 s |
| nano-fp32 | 5.20 / 2.63 | 89 / 133 | 460 / 449 | 563 / 602 | 0.0219 / 0.0234 | 517 / 491 MB | 5.97 / 3.42 s |

The peak footprint is the kernel's `ledger_phys_footprint_peak` (also `/usr/bin/time -l`'s "peak memory
footprint", identical). Over a whole bench process (29 transcriptions) it stayed at 318 to 321 MB
(fp16) and 499 MB (fp32): no growth across predictions.

## Tests

`swift test` (command above): 65 tests in 13 suites pass, the 32 earlier ones included (their API
changes adjusted). New without models: cache-slot copy (float32, float16, padded strides), dense
strides, float16 round trip and round-to-nearest-even, argmax (first of equal maxima, NaN and
infinities rejected), the greedy loop with a scripted decoder (end-of-text, positions in order, 512
limit = 506 tokens and 511 steps, end-of-text at the last position, token limit, end-of-text first,
cancellation before and during the loop), config parsing (the contract's example, six incompatible
configs, a missing key), folder validation (valid, compiled preferred, missing folder and file,
tokenizer disagreeing with config, stateful kind), option validation, `LocalModelStore`, compile-cache
key, timings, compute units, default options. With models (`CTK_MODEL_DIR`, `CTK_PARITY_DIR`):
samples to the reference tokens with progress events and timings, the one-call function on a WAV,
token limit and post-processor, rejections (short audio, unsupported language, NaN, missing file),
cancellation and reuse, and all four stages on one clip. Final code: 65 of 65 pass with nano-fp16
(model suite 8.9 s) and with nano-fp32 (16.6 s); without `CTK_MODEL_DIR` the model suite is skipped with
its message.

## Open problems

1. **float16 decoder on the CPU flips a 0.034 near-tie** (above). Not a runtime defect; for the
   contract and the precision researcher. A mixed variant (float16 encoder, float32 decoder) would need
   the conversion to emit a CrossKV that takes float16 encoder output and emits float32 keys; Swift must
   not convert between models.
2. **The Neural Engine encoder changes a token** (fr_fr-1735, gap 0.092): known precision problem, being
   worked on by the researcher.
3. **Timings are from a shared, busy machine** (load average 5 to 8): repeat on a quiet one and on an
   iPhone before fixing defaults. iOS defaults are provisional.
4. **No pipelining of long audio**: the encoder of chunk i+1 (GPU) could run while chunk i decodes (CPU).
   Not done; parity first.
5. **Compiled-model cache entries are never removed.** A package re-saved in place gets a new key and a
   fresh compile (seen: the two fp16 decoder packages' `Manifest.json` were rewritten at 01:50 by
   someone else's tool, with weights unchanged, and were recompiled in 0.3 s); old entries stay until
   the system purges Caches.
6. **Decoding is 72 to 74% of the time** (below): the next speed work is the decoder (embedding and
   masks on the host, length-bucketed cache, or the Neural Engine with a fixed CrossKV precision).
7. Compressed audio formats remain untested (front-end open item).

## Not done

Nothing in the assignment is left out. Not attempted, by the rules: model numerics, the 2B model,
commits.

---

## 2026-12-10, round 2 (assignment H)

Harness near-tie rule as in contract section 7, compute units from `config.json` (`runtime`), the three
guards of report 14, clearer audio-file errors, and the live resampling question.

### Status

- 11:28: started; read AGENTS, STATUS, contract (3, 6, 7), this report, demo-app.md, report 14 sections 3 and
  7, and the code. Free disk 677 GB.
- 11:40: errors, compute units, guards and the harness rule built, with tests; first parity batch (four runs).
- 11:50: incremental live resampling built and tested; demo app built and tested (14 of 14).
- 11:52: the conversion engineer rebuilt `nano-fp16` and `nano-fp32` with a `runtime` field; the Nano runs were
  repeated on the new folders (below). The 2B folders did not change during this round.
- 12:00: done. Everything in the assignment is built, tested and run, the optional item 5 included.

### Public API changes, and why

| Change | Why |
| --- | --- |
| `ComputeUnits.recommended` (new value). `Transcriber.Configuration.default` is now `.recommended` for all three models; the old values moved to `Configuration.platformDefault`. `Configuration.init` parameters default to `.recommended`. | A caller who does not choose gets what the variant's `config.json` recommends for this platform (`runtime`, contract 6), and the platform default for any model it names nothing for or when the field is absent. One value per model keeps partial overrides natural: `Configuration(encoderComputeUnits: .cpuAndGPU)` overrides the encoder only. Every existing call site still compiles; only code that read `Configuration.default.encoderComputeUnits` expecting a processor now reads `.recommended` (use `platformDefault`). |
| `ModelInfo.configuration` now holds the units actually used (never `.recommended`); new `ModelInfo.hasRecommendedComputeUnits`. `ModelDescription.recommendedConfiguration` and `.hasRecommendedComputeUnits` (new). | A caller and a model picker can see what `.recommended` became without loading. |
| `TranscriptionOptions.padsShortAudio`, `.stopsRepetitionLoops`, `.limitsTokensToAudioLength` (new, all `true` by default; new init parameters after `maximumTokensPerChunk`, defaulted). `TranscriptionOptions.shortAudioPaddingDuration` (1 s) and `tokenBudget(sampleCount:)`. | The three guards of report 14, each on by default and each with a switch. `maximumTokensPerChunk` keeps its meaning; with the budget on, the smaller limit applies. |
| `ChunkTranscription.repetitionDetected` (new; decodes as `false` from results stored before it existed). | Marks a chunk the repetition stop ended. The tokens are kept as generated, repeats included: every guard only ever cuts generation short, so a guarded output is always a prefix of the unguarded one. |
| `TranscriptionError.audioFileNotFound(URL)` and `.emptyAudio(URL?)` (new cases); `audioUnreadable` now means "exists but is not audio this system reads", with a plain reason ("it is a folder", "not audio, or an audio format this system does not read", ...) instead of a Core Audio code. Plain `errorDescription`s: "No such file: …", "Not readable as audio: … (reason)", "The audio file holds no samples: …". | The three situations need different actions. Empty input (`[]`) used to throw `audioTooShort(0, 320)`; it is now `emptyAudio(nil)`. Adding enum cases breaks exhaustive `switch`es: the demo app's one switch gained two cases (the only app code change). |
| `LiveTranscription` passes 16 kHz audio to its `SegmentTranscriber` (it resamples itself). | Item 5, below. The public signatures are unchanged. |

CLI: `transcribekit-cli` takes `--no-pad-short-audio`, `--no-repetition-stop`, `--no-token-budget`; units not given
follow the model's recommendation; any `TranscriptionError` is printed as one line, `transcribekit-cli: <description>`,
on standard error with exit status 1 (a missing file is reported before the model loads). `ctk-parity --units default`
now means "as the model recommends" and every run prints the units actually used and where they came from;
`--no-guards` runs the end-to-end stage with the guards off.

### 1. Near-tie rule (contract section 7)

`ParityThresholds.tokenDifferences` is `.none` for float32 (no difference allowed, whatever the margin) and
`.belowMeasuredLogitError` for float16. The run records every token difference with the reference's top-two gap and its
margin to our token, runs all cases, then measures the logit error of the build on its units as the largest max-abs
logit difference of the decoder stage over all cases of the same run, and judges: a difference is accepted when the
margin is strictly below that error. Without a decoder stage in the run nothing is measured and nothing is accepted; a
long-form chunk has no reference logits, so its differences are never accepted. Every difference is printed with both
numbers (`DIFFERENCE … reference margin to ours … (top-two gap …), measured logit error …: accepted`).

The margin judged is the reference's logit of its token minus its logit of **our** token. That equals the contract's
"top-two margin" whenever we picked the reference's runner-up (every case seen so far), and is larger otherwise; using
it never accepts more than the top-two gap would, and it is the margin rounding must actually overcome. Contract owners:
please confirm, or say if the top-two gap is meant literally.

Unit tests (no model): float32 rejects even a 1e-9 margin; float16 accepts 0.034 under 0.27, rejects equality, larger
margins, NaN margins and an unmeasured error; the error is the run's largest; a third-ranked token is judged on its own
margin; end to end needs aligned chunks; logits out of tolerance fail regardless.

### 2. Compute units from `config.json`

`VariantConfiguration.runtime` (optional `{platform: {model: unit}}`). Unknown platforms and model keys are ignored (a
later conversion can add them); an unknown unit name makes the folder invalid ("runtime.macos.encoder "npu" (expected cpu,
gpu, ne or all)"). The platform key is `macos` (Mac Catalyst included) or `ios`. Resolution happens in
`TranscriptionEngine.load`, so the library, the CLI and `ctk-parity` share it. Tests: parsing, rejection, resolution
(config, partial entries, explicit override, absent field), `ModelDescription` on temporary variant folders with
hand-written configs (named, absent, other platform only, broken), and a model test that links nano's models into a
temporary folder whose config recommends CPU for all three: loads on CPU by default, honours an explicit encoder unit.

During this round the conversion engineer started writing the field: at 11:52 `nano-fp16` got
`macos: encoder gpu, crosskv ne, decoder ne` and `nano-fp32` `macos: gpu, gpu, cpu`. The runtime picked them up with no
change (runs below). The 2B folders have no `runtime` yet.

### 3. Guards

| Guard | Where | Off switch |
| --- | --- | --- |
| a. pad chunks under 1 s with zeros to 1 s, before features (and so before dither) | `TranscriptionEngine.transcribe` | `padsShortAudio = false` |
| b. stop when the output ends in 8 repeats of one group of 1 to 8 tokens; chunk marked `repetitionDetected` | `GreedyDecoding` + `RepetitionStop` | `stopsRepetitionLoops = false` |
| c. budget `min(506, 16 + ceil(12 × chunk seconds))`, budget counted on the chunk's own samples (before padding) | `TranscriptionEngine.transcribe` | `limitsTokensToAudioLength = false` |

The 320-sample minimum stays an error (`audioTooShort`), as report 14 allowed: under 20 ms is a caller's mistake.

**They change none of the 57 cases.** In every end-to-end run below the guards were on; per run, over 59 chunks: padded
0 (shortest chunk 159,360 samples), repetition stop fired 0, budget reached 0, tokens / budget at most 0.53. With the
guards off (`--no-guards`, end-to-end stage), the outputs (text, token counts, first differences, chunk ranges) are
identical in 57 of 57 cases for `nano-fp32` default, `nano-fp16` default and `nano-fp16` on GPU/GPU/CPU. Offline, the
repetition stop checked after every token of every reference sequence (59 per model, `work.nosync/parity/{nano,2b}`)
fires 0 times; reference tokens (EOS included) / budget at most 0.54.

**They fix what they are for** (release CLI, `--language en`, guards on and off; audio built as in report 14's `e17` and
`e12`, files in the session scratchpad):

| Input | nano-fp32 guards off | nano-fp16 guards off | Both, guards on |
| --- | --- | --- | --- |
| 320 zeros (20 ms) | "And that's it for today's video." | same | "" |
| 480 / 800 / 1600 / 3200 zeros | "And then finally," / "So, yeah." / "MM" / "Thank you." | same, except 800: "So, uh, yeah." | "" |
| 4800 zeros | "" | "" | "" |
| -50 dBFS noise 0.05 / 0.1 / 0.3 s | "I mean, it's a bit of a..." / "Thank you." / "Thank you." | "" / "Thank you." / "Thank you." | "" |
| first 0.05 / 0.1 s of en_us-1671 | "So, uh, yeah, I mean, it's, it's a good idea." / "Okay." | same | "" |
| first 0.3 / 0.5 s of en_us-1671 | "Congress." / "Congress." | same | "Congress?" / "Congressman." |
| "funding" looped 60 times (21.6 s) | 506 tokens "Funny, funny, …", limit | same | 19 tokens, `repetitionDetected`; with the stop off, the budget alone ends it at 276 |

The float32 column equals report 14's reference numbers in every row (texts and token counts, its counts including
end-of-text), including the stop at token 19. As report 14 found, padding changes real short speech either way
("Congress." becomes "Congressman.").

Tests: `RepetitionStop` (groups 1 to 8, 7 repeats not enough, loop must be at the end, groups of 9 ignored, interleaved
words), the greedy loop with a scripted loop (stops at the 8th repeat, output a prefix of the unguarded one), the budget
formula, decoding old stored chunks; with models, `padsShortAudioAgainstInventedSentences` and `stopsTheRepetitionLoop`
(stop, budget only, none; prefixes).

### 4. Errors

`AudioLoader.load(contentsOf:)` checks existence first (`fileNotFound`), then folder, then read permission, then lets
AVFoundation open it and translates its Core Audio codes ('wht?', 'typ?', 'fmt?', 'dta?', 'perm', -43, -54) to plain
words. A file with no frames reads as `[]`, which `Transcriber` reports as `emptyAudio(url)`. The CLI, checked by hand:

```
transcribekit-cli: No such file: …/missing.wav
transcribekit-cli: Not readable as audio: …/notes.wav (not audio, or an audio format this system does not read)
transcribekit-cli: The audio file holds no samples: …/empty.wav
transcribekit-cli: Not readable as audio: …/errs (it is a folder)
transcribekit-cli: Model not found: /nonexistent/model
```

Tests: `tellsMissingUnreadableAndEmptyApart` (loader level, messages) and `tellsAudioFileProblemsApart` (through
`Transcriber`, with models).

### 5. Live transcription: incremental resampling (done)

Measured first (scratch program, then a unit test): an `AVAudioConverter` with the library's settings (mastering
algorithm, maximum quality) fed a recording in pieces of any size (1 sample to the whole) and then ended produces
**bit for bit** the samples of one conversion of the whole recording, at 8, 22.05, 44.1 and 48 kHz; samples it has
returned before the end are final. So `StreamingResampler` (package) keeps one converter per live session, holds back
64 output samples so that the final length can be trimmed or padded to the reference's `ceil(n × 16000 / rate)` exactly
as `AudioLoader.load(samples:sampleRate:)` does, and `LiveTranscription` now resamples only the audio appended since the
last pass (inside the pass, never on the audio thread), keeps the segment at 16 kHz, and cuts it with the chunker's own
1600-sample windows. Consequence: at any input rate the finalized segments are the whole recording's chunks sample for
sample, so equality with whole-recording transcription is now by construction, not just observed (test
`segmentsAreTheChunkersChunks` at 16, 44.1 and 48 kHz compares the samples). Converter latency: 640 samples (40 ms)
held back at 48 kHz.

`transcribekit-cli live <clip>-48k.caf --native-rate` (nano-fp16, 1 s ticks), against the same command before:

| Clip | Final = whole-recording text | Same final text as before | Slowest pass before → now | Median pass over ≥ 30 s before → now |
| --- | --- | --- | --- | --- |
| long_en_90s (84 s) | yes | yes | 0.442 → 0.235 s | 0.368 → 0.200 s |
| en_us-1852 | yes | yes | 0.294 → 0.209 s | - |
| fr_fr-1735 | yes | yes | 0.415 → 0.263 s | - |
| ja_jp-1961 | yes | yes | 0.360 → 0.168 s | - |
| en_us-1671 | yes | yes | 0.150 → 0.084 s | - |

(Machine load similar, 5 to 7; the 48 kHz passes now cost what the 16 kHz ones did, demo-app.md's table.) This
closes demo-app.md open problem 3.

### Parity runs (release build, all 56 cases plus the long clip, guards on)

Scripts and results: `work.nosync/experiments/swift-runtime/round2/run.sh`, `round2/results/<name>.{md,json,log}`. The
first Nano runs (11:41) were on the folders before the 11:52 rebuild; the Nano rows below are the re-runs on the
rebuilt folders (11:54 to 11:56). The 2B folders were unchanged throughout.

| Variant, units (how chosen) | Encoder rel. RMS median / worst | Logits max abs = measured error | Argmax (teacher-forced) | Tokens equal | Verdict |
| --- | --- | --- | --- | --- | --- |
| nano-fp32, gpu/gpu/cpu (config) | 1.6e-6 / 6.9e-5 | 4.2e-5 | 4100/4100 | 57/57 | **PASSED 57/57** |
| nano-fp16, gpu/ne/ne (config, new default) | 2.0e-3 / 0.110 (ko_kr-1679) | 0.0647 | 4099/4100 | 56/57 | **PASSED 57/57** |
| nano-fp16, gpu/gpu/cpu (the old default, by hand) | 2.0e-3 / 0.110 | 0.254 | 4097/4100 | 55/57 | **PASSED 57/57** |
| 2b-fp32, gpu/gpu/cpu (platform default; no runtime field) | 6.2e-6 / 4.0e-4 | 3.6e-5 | 4112/4112 | 57/57 | **PASSED 57/57** |
| 2b-fp16, gpu/ne/ne (by hand) | 6.9e-3 / 0.072 | 0.0974 | 4112/4112 | 57/57 | **PASSED 57/57** |

Every token difference, with what the rule decided:

| Run | Case | Stage | Step | Ref → ours | Margin (= top-two gap) | Measured error | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| nano-fp16 gpu/ne/ne | cmn_hans_cn-1759 verbatim | decoder and e2e | 61 | "。" 13859 → "," 13784 | 0.00059 | 0.0647 | accepted |
| nano-fp16 gpu/gpu/cpu | cmn_hans_cn-1759 verbatim | decoder and e2e | 61 | 13859 → 13784 | 0.00059 | 0.254 | accepted |
| nano-fp16 gpu/gpu/cpu | cmn_hans_cn-1759 clean | decoder only | 61 | 13784 → 13859 | 0.00087 | 0.254 | accepted (e2e equal) |
| nano-fp16 gpu/gpu/cpu | en_us-1852 clean | decoder and e2e | 64 | "2" 13838 → "2." 4604 | 0.034 | 0.254 | accepted |

On the pre-rebuild `nano-fp16` with the then default gpu/gpu/cpu (11:42, error 0.267) the same en_us-1852 and
cmn_hans_cn verbatim differences were accepted, 57/57; before this round's rule the harness failed that build at 56/57.
2b-fp16 and both float32 builds have no difference. The `--no-guards` end-to-end runs "fail" by design: they skip the
decoder stage, so no error is measured and nothing can be accepted; they serve only to compare outputs.

What the rule decides, in words: it accepts the CPU float16 decoder's en_us-1852 flip because that decoder's logits are
off by up to 0.25 and the reference's margin there is 0.034. The rule is only as strict as the build is exact: a float16
decoder on the CPU may flip any step with a margin below 0.25. The recommended `nano-fp16` units (decoder on the Neural
Engine with the weight-scaling rewrite, error 0.065) remove the en_us-1852 flip and are four times stricter.

**Finding for the conversion engineer:** the rebuilt `nano-fp16` encoder (11:52) is worse on ko_kr-1679 clean on the
GPU: relative RMS 0.110 (max abs 0.49, cosine 0.9939) against 0.0275 for the build before, on the same units; median
unchanged (2.0e-3). No token changed. Not investigated here (conversion/ is not mine).

### Tests and builds

- `swift test` with `CTK_SNAPSHOT_DIR`, `CTK_MODEL_DIR`, `CTK_PARITY_DIR`: **106 tests in 21 suites pass** with
  `nano-fp16` (22.7 s) and with `nano-fp32` (35.7 s), on the rebuilt folders. 82 before this round; new: near-tie rule 7,
  compute units 5 (+1 with models), guards 5 (+2 with models), audio errors 1 (+1 with models), streaming resampler 2,
  live cuts now parameterized over three rates. Without the variables the model suite is skipped as before.
- Demo app, macOS: `xcodebuild … test` **14 of 14 pass** (after `prepare-test-data.sh` on the rebuilt nano-fp16); no
  compiler warnings. App changes: two new error cases in `Presentation.message(for:)` and the missing-file test
  expectation ("“clip.wav” does not exist (in /nonexistent).", plus a not-audio file for the old message).
- iOS compile check of TranscribeKit and ParityKit (`--triple arm64-apple-ios18.0`, same scratch path): clean.
- Caches cleaned with `ctk.clean` after each batch (one run reported a folder kept because a job may be using it: the
  other engineer's). Nothing large left by this work besides the refreshed `DemoTestData` (0.85 GB, as before).

### Open problems

1. Contract 7 wording: margin to our token (implemented) versus top-two gap; identical in every case so far.
2. The float16 rule accepts anything under the build's worst logit error; for a CPU float16 decoder that is 0.25. The
   per-variant `runtime` now steers callers to the exacter Neural Engine decoder for nano-fp16; 2B has no `runtime` yet,
   so `2b-fp16` by default still runs gpu/gpu/cpu, the setting that matched 55 of 57 in the rollout. It needs its
   field (gpu/ne/ne) from the conversion.
3. The rebuilt nano-fp16 encoder's ko_kr-1679 error (above).
4. Long-form dumps still hold no per-chunk logits, so a difference in a long clip can never be accepted.
5. `ctk-parity` and the CLI: `default` changed meaning (now the model's recommendation). The release engineer's parity
   of packaged folders (docs/release.md) should note which units its runs used.
6. Padding changes real speech under 1 s for better or worse (report 14); it is on by default as asked.
