# 2B rollout (assignment F)

The Core ML port rolled out from Nano to the 2B model (`CohereLabs/cohere-transcribe-2.0`, revision
`48365bd792a8542f8a833ee468c261106a9dc80d`: encoder 48 blocks of width 1280, decoder 8 layers; weights
stored in bfloat16, cast to float32 for the reference). Machine: M5 Pro, 48 GB, macOS 27.2,
coremltools 9.0. Scratch: `work.nosync/experiments/2b-rollout/` (scripts, `logs/`, `results/`). All
commands run from the repo root with `HF_HUB_OFFLINE=1`; `PY=work.nosync/venv/bin/python`,
`SPM="$HOME/Library/Caches/TranscribeKit/spm"`.

## Status

Done (2026-12-10, 02:15 to 11:20, with an interruption when the disk filled). Variant folders
`work.nosync/coreml/2b-fp32` and `work.nosync/coreml/2b-fp16` are final and checked. The chronological
log is at the end.

## Summary

- **2b-fp32 equals the reference everywhere**: 57/57 cases (56 + the 84 s long clip) token- and
  text-equal in Swift, with the default units, all on the GPU, and all on the CPU; every stage within
  the float32 tolerances. No code change was needed for float32.
- **2b-fp16 equals the reference token for token in 57/57 cases** with the encoder on the GPU and
  CrossKV and the decoder on the Neural Engine (the recommended Mac setting), and with everything on
  the GPU. That needed three things the Nano build did not: the encoder's query/key weights scaled by
  256 (absorbed exactly by the per-head norms), SiLU/sigmoid in an exact `exp` form instead of the
  clipped "precise" form (which alone moves the 2B float32 output by up to 8.8%), and the decoder's
  existing `--ne-rewrite`. With the CPU in the chain it differs in 1 or 2 cases at reference margins
  of 0.0035 to 0.025 ("Token differences").
- **The Neural Engine does not run the 2B encoder**: with the Neural Engine allowed, Core ML places
  every op of the 3.7 GB float16 encoder on the CPU (compute plan), so "NE" encoder numbers are CPU
  numbers.
- **Speed** (two interleaved rounds; other agents' jobs kept the load average at 3.5 to 10): 2b-fp16
  recommended units 54 to 56 times real time on the 28 clips, 2.7 to 2.9 ms per decoder step, encoder
  87 to 93 ms per 35 s window; 2b-fp32 21 times real time. Peak footprint 2.2 GB (fp16) and 0.6 GB
  (fp32).
- **No Swift change**: the runtime reads every size from `config.json`; `Sources/` is untouched.

## What had to change for 2B

Float32: nothing. The exporters ran with `--model 2b` unchanged, and our PyTorch modules match the
reference on all 28 verbatim dumps (encoder rel RMS 1.4e-6 to 2.3e-5, max abs at most 8.8e-5;
teacher-forced logits max abs at most 4.0e-5, argmax equal at all 2,056 steps;
`01_torch_parity.py`, `logs/01_torch_parity_28.log`).

Float16: three named, exact export options in `conversion/ctk/encoder.py` / `export_encoder.py`
(defaults off, so Nano's builds are unchanged):

| Option | What it does | Float32 function (PyTorch, 2B, 28 clips) | Float16 effect | Kept |
| --- | --- | --- | --- | --- |
| `--qk-scale 256` | attention q/k projection weights x256, per-head norm eps x256^2 | bit-equal output and all 49 taps (with `--ffn-scale 32`) | GPU rel RMS median 0.022 to 0.0062 | **yes** |
| `--ffn-scale 32` | up weight and bias /32, down bias /32, down output x32 | bit-equal | none measurable on GPU or CPU | yes, as an overflow guard |
| `--activation exact` | SiLU `x * exp(min(x,0)) / (1 + exp(-abs(x)))`, sigmoid alike | rel RMS at most 1.8e-5 vs the dumps (native: 2.3e-5) | same as native on GPU | **yes**, replaces "precise" |

Tests: `test_exact_activation_formula`, `test_exact_rewrites_are_the_same_function` (Nano: scaled
build `torch.equal` to the plain one on output and every tap; exact activations within 1e-4),
`test_scales_must_be_powers_of_two`; the graph test covers "exact". 2B was verified with
`02_rewrites_fp32.py` (`logs/02_rewrites_fp32.log`, `out/02_rows.json`): bit-equal in 28/28.

Why, measured:

- **q/k scale**: 2B's head vectors before the per-head norm are small (head RMS down to 1.4e-4,
  block 11); their mean square, 2e-8, is below float16's normal range, where the norm loses
  precision on every device (report 11, Finding C). x256 puts the smallest head RMS at 0.037 and the
  largest pre-norm value at 460.
- **exact activations**: "precise" replaces SiLU below x = -11 by x / 59875. That cost at most 4e-3 on
  Nano; on 2B it gives rel RMS median 1.6e-3 and worst **8.8e-2** (max abs 0.64) in float32 alone.
- **ffn scale**: the SwiGLU product reaches 29,364 (block 45, ff1) and the down output 9,708. No
  overflow occurred on the CPU without the scale, and the Neural Engine cannot be measured with this
  encoder, so the guard is unproven but free (exact, no speed cost seen).

Tried and dropped: float32 compute for encoder blocks 45 or 44 to 47 inside a float16 build (selector
on the float16 pass, verified 10 and 40 float32 linear ops in the compiled spec): no change at all (GPU
0.00688/0.0721 against 0.00689/0.0721); the jump at block 45 is the model amplifying error from earlier
blocks (see "Float16 sensitivity"), so the option was removed (code kept in
`work.nosync/experiments/2b-rollout/float32_block_selector.py.txt`). The `maxabs` norm with both scales:
slightly worse on the GPU (0.0080/0.087).

The final `2b-fp16` is: encoder `--norm plain --activation exact --ffn-scale 32 --qk-scale 256`;
CrossKV and TextDecoder `--ne-rewrite` (decoder q/k weights x256 and SiLU from `exp`; float32 logits
3.6e-5 from the dumps, argmax 2056/2056). The encoder package metadata records the options.

Disk hygiene, added at the coordinator's request after the disk filled: see the section below.

## Conversion cost

Each export alone, under `/usr/bin/time -l` (logs `logs/export_*.log`):

| Export | Convert | Wall | Peak footprint | Max RSS | Output |
| --- | --- | --- | --- | --- | --- |
| encoder fp32 | 26 s | 29.5 s | 9.8 GB | 14.2 GB | 7.4 GB |
| CrossKV + TextDecoder fp32 | <1 s + 2 s | 5.0 s | 9.1 GB | 13.5 GB | 69 MB + 513 MB |
| encoder fp16, final options | 51 s | 56.9 s | 17.2 GB | 21.6 GB | 3.7 GB |
| encoder fp16, no scales | 49 s | 52.7 s | 14.5 GB | 18.9 GB | 3.7 GB |
| CrossKV + TextDecoder fp16 | 1 s + 3 s | 6.6 s | 10.0 GB | 14.4 GB | 35 MB + 257 MB |

The scaled weights are float32 copies (2.5 GB), hence the higher peak. Commands:

```
$PY -m ctk.export_encoder --model 2b --precision fp32
$PY -m ctk.export_decoder --model 2b --precision fp32 --kind explicit
$PY -m ctk.export_encoder --model 2b --precision fp16 --activation exact --ffn-scale 32 --qk-scale 256
$PY -m ctk.export_decoder --model 2b --precision fp16 --kind explicit --ne-rewrite --out work.nosync/coreml/2b-fp16
```

Sizes on disk: `2b-fp32` 8.0 GB (encoder 7.4 GB, CrossKV 69 MB, TextDecoder 513 MB); `2b-fp16` 4.0 GB
(3.7 GB, 35 MB, 257 MB); `tokenizer.json` 1.7 MB.

## Parity

Swift commands (release build; the JSON and per-case Markdown are in `results/`):

```
$SPM/release/ctk-parity check --model-dir work.nosync/coreml/2b-fp32 --parity-dir work.nosync/parity/2b [--units gpu --units cpu]
$SPM/release/ctk-parity check --model-dir work.nosync/coreml/2b-fp16 --parity-dir work.nosync/parity/2b \
  --units encoder=gpu,crosskv=ne,decoder=ne --units gpu --units default --units cpu --units ne
```

(equivalently `swift run -c release --scratch-path "$SPM" ctk-parity check ...`). Summaries:
`work.nosync/experiments/2b-rollout/summarize.py results/<file>.json`. Every setting was run at least
once on the final folders; the settings run twice (different rounds, before and after the decoder
swap for CrossKV/decoder-independent stages) gave identical numbers.

### 2b-fp32 (`results/2b-fp32-default-r1.*`, `results/2b-fp32-units-r1.*`)

| Stage | default (enc GPU, CrossKV GPU, dec CPU) | all GPU | all CPU |
| --- | --- | --- | --- |
| a. features, max abs, median / worst | 3.0e-5 / 2.4e-4 | same | same |
| b. encoder rel RMS, median / worst | 6.2e-6 / 4.0e-4 (ko_kr-1670); max abs 2.8e-3 | same | 8.3e-6 / 3.1e-4 |
| c. logits max abs, median / worst; argmax | 2.1e-5 / 3.6e-5; 4112/4112 | 2.1e-5 / 4.0e-5; 4112/4112 | 2.1e-5 / 3.6e-5; 4112/4112 |
| d. end to end tokens equal | **57/57** (text 57/57) | **57/57** | **57/57** |

All stages pass the float32 thresholds (encoder rel RMS 1e-3, logits 1e-3). "NE" for float32 runs on
the CPU (compute plan), so it is the CPU row. The long clip: chunk boundaries and per-chunk tokens equal
(92, 91, 48 tokens) in every setting.

Python checks: `$PY -m ctk.export_encoder --check work.nosync/coreml/2b-fp32 --model 2b`: rel RMS
median / worst CPU 8.3e-6 / 3.1e-4, GPU 6.2e-6 / 4.0e-4, NE (= CPU) same as CPU; its old max-abs
1e-4 verdict prints FAIL (max abs 2.1e-3 / 2.8e-3 on ko_kr-1670) as it does for Nano; the contract now
judges float32 by rel RMS 1e-3, which passes. `$PY -m ctk.export_decoder --model 2b --precision fp32
--kind explicit --check-only`: logits max abs 3.4e-5 (CPU, NE) and 4.0e-5 (GPU), argmax 363/363,
greedy texts 28/28 on every unit.

### 2b-fp16 (`results/2b-fp16-final-r1.*`)

| Stage | enc GPU, CrossKV NE, dec NE | all GPU | default (enc GPU, CrossKV GPU, dec CPU) | all CPU | all "NE" (encoder on CPU) |
| --- | --- | --- | --- | --- | --- |
| b. encoder rel RMS, median / worst | 0.0069 / 0.072 (ja_jp-1961) | same | same | 0.046 / 0.26 (ja_jp-1744) | as CPU |
| b. lowest cosine | 0.99740 | same | same | 0.96732 | as CPU |
| c. logits max abs, median / worst | 0.061 / 0.097 | 0.018 / 0.025 | 0.17 / 0.27 | 0.18 / 0.23 | 0.061 / 0.097 |
| c. argmax along reference | 4112/4112 | 4112/4112 | 4111/4112 | 4112/4112 | 4112/4112 |
| d. tokens equal | **57/57** | **57/57** | 55/57 | 55/57 | 55/57 |
| harness verdict (near-tie gap 0.01) | PASS 57/57 | PASS 57/57 | PASS 57/57 | FAIL 55/57 | FAIL 55/57 |
| decoder step (parity process) | 2.96 ms | 13.5 ms | 2.99 ms | 2.88 ms | 3.04 ms |

Features are the Swift front end and do not depend on precision (same as fp32).

Python checks: encoder (`$PY -m ctk.export_encoder --check work.nosync/coreml/2b-fp16 --model 2b`,
run on the identical build before it was moved in; `logs/check_plain-exact-ffn32-qk256.log`): CPU
0.046 / 0.26, GPU 0.0069 / 0.072, no non-finite output; compute plan all ops on CPU / GPU. Decoder
(`$PY -m ctk.export_decoder --model 2b --precision fp16 --kind explicit --check-only --out
work.nosync/coreml/2b-fp16`, `logs/check_decoder_2b_fp16_final.log`): logits max abs CPU 0.206, GPU
0.023, NE 0.097; argmax 363/363 and greedy texts 28/28 on all three; the NE plan puts 1,155 ops on the
Neural Engine and 11 integer ops on the CPU.

### Token differences (every one, with the reference's top-two margin)

All are the first difference of their case; all runs are deterministic (repeated settings gave the
same tokens).

| Case | Step | Reference -> ours | Reference margin | Where (settings) | Cause | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| ja_jp-1744__row_000641__clean | 10 | 13895 -> 486 | 0.0036 | default units (decoder CPU), also decoder-stage on NE with the plain decoder | float16 decoder near-tie | accepted (below 0.01) |
| ja_jp-1744__row_000641__verbatim | 10 | 13895 -> 486 | 0.0035 | default units with the plain decoder on NE (earlier run) | near-tie | accepted |
| ar_eg-1795__row_000336__verbatim | 7 | 1761 -> 16206 | 0.0254 | all CPU (final), and default units with the plain decoder (earlier run) | CPU float16 decoder (logit error up to 0.27) | **harness FAIL** (above 0.01); contract section 7 rule: margin below the measured CPU logit error 0.27, so within float16's expected behaviour |
| es_419-1729__row_000047__clean | 49 | 13784 -> 5258 | 0.0177 | all CPU, all "NE" | CPU float16 encoder (rel RMS 4.6% median) | **harness FAIL**; contract rule: below the CPU-path logit error |
| es_419-1729__row_000047__verbatim | 49 | 13784 -> 5258 | 0.0174 | all "NE" | same | same |

No difference occurs in the recommended setting or all-GPU. Under the harness's fixed 0.01 near-tie
threshold the CPU-encoder and CPU-decoder settings fail; under contract section 7's rule (margin below
the build's measured logit error on that unit) all differences are within float16's expected
behaviour. The threshold was not changed.

Earlier builds, for the record (`results/2b-fp16-default-r1.*`, `2b-fp16-units-r1.*`,
`2b-fp16-nerewrite-r1.*`): with the plain (non-rewrite) decoder, CrossKV/decoder on the NE had logit
error 0.25 / 0.41 and 55/57 tokens (ja_jp-1744 near-tie, both modes); on the CPU, default units 55/57
(ar_eg-1795 0.025, ja_jp-1744 0.0036); all GPU 57/57. The rewrite cut NE logit error 4x and gave 57/57.

### Float16 encoder variants (Python check, 28 clips, rel RMS median / worst)

| Build | CPU | GPU |
| --- | --- | --- |
| plain + precise (Nano's recipe) | 0.042 / 0.21 | 0.020 / 0.13 |
| plain + native | 0.043 / 0.22 | 0.023 / 0.14 |
| plain + exact | 0.045 / 0.21 | 0.022 / 0.15 |
| plain + exact + ffn32 | 0.046 / 0.24 | 0.022 / 0.14 |
| plain + exact + qk256 | 0.050 / 0.25 | 0.0062 / 0.083 |
| **plain + exact + ffn32 + qk256 (final)** | 0.046 / 0.26 | **0.0069 / 0.072** |
| maxabs + exact + ffn32 + qk256 | 0.055 / 0.21 | 0.0080 / 0.087 |
| final + blocks 45 (or 44 to 47) in float32 | 0.046 / 0.26 | 0.0069 / 0.072 |

qk256 alone has the lowest median, the final build the lowest worst clip; the difference is within
clip-to-clip noise and the final build is the one parity-checked end to end. Taps of the final build
(GPU median rel RMS of the residual stream): 0.03% after the subsampler, 0.04 to 0.13% through block 44,
0.56% from block 45 on; CPU 0.13 to 0.32%, then 2.9%.

### Float16 sensitivity of the model itself

`04_sensitivity.py` (PyTorch, one kind of tensor rounded to float16, the rest float32;
`logs/04_sensitivity.log`), output rel RMS median / worst: residual stream rounded after each block
0.32% / 7.5% (ko_kr-1670; ja_jp-1961 6.1%); every linear/conv output rounded 0.19% / 10%; input features
rounded 0.09% / 2.2%; weights rounded 5e-6 / 4.5e-5 (bf16 weights are exact in float16 except the 1.4%
that fall in float16's subnormal range; 27,462 of 1.97 billion flush to zero). The residual-rounding
error stays near 3e-4 per block and jumps 4 to 10 times in blocks 45 to 47. So 2B, like Nano, has a few
ill-conditioned clips; the GPU build's worst clip sits at that floor, and its median is twice it.

## Speed and memory

Two rounds (`06_bench.sh 1`, `06_bench.sh 2`), settings interleaved; `ctk.clean` ran before each
round, so model loads include rebuilding Core ML's cache. The machine was **not idle**: other agents'
Python jobs kept the 1-minute load average at 3.5 to 10 (logged per step in `logs/06_bench_r*.log`).
The spread between rounds is given; treat absolute numbers as indicative.

`ctk-parity bench --model-dir <variant> --snapshot-dir <2B snapshot> --repeats 3 [--units ...]`:
public API on the 28 bundled clips (488.4 s of audio), warm-up clip first; fastest pass of each round
(round 1 / round 2), seconds summed over the 28 clips:

| Variant, units | Load (s) | Encoder | CrossKV | Decoding | Total | ms/step | Tokens/s | x real time | Peak footprint | Texts = samples.json |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2b-fp16, enc GPU / CrossKV NE / dec NE | 11.0 / 17.7 | 2.60 / 2.50 | 0.06 / 0.06 | 6.06 / 6.03 | 8.89 / 8.75 | 2.76 / 2.74 | 339 / 341 | 54.9 / 55.8 | 2.31 GB | 28/28 |
| 2b-fp16, default (dec CPU) | 11.7 / 7.3 | 2.58 / 2.48 | 0.04 / 0.05 | 5.47 / 5.18 | 8.25 / 7.87 | 2.49 / 2.36 | 375 / 397 | 59.2 / 62.1 | 2.24 GB | 27/28 |
| 2b-fp16, all GPU | 9.4 / 7.8 | 2.54 / 2.42 | 0.05 / 0.04 | 24.35 / 25.18 | 27.14 / 27.79 | 11.1 / 11.5 | 84 / 82 | 18.0 / 17.6 | 2.26 GB | 28/28 |
| 2b-fp32, default | 26.3 / 28.3 | 8.38 / 8.41 | 0.11 / 0.10 | 14.04 / 14.01 | 22.71 / 22.68 | 6.39 / 6.38 | 146 / 147 | 21.5 / 21.5 | 0.68 GB | 28/28 |

Per clip: encoder 87 to 93 ms (fp16, GPU) and 299 to 300 ms (fp32, GPU) per 35 s window; features 5 ms;
CrossKV 1.5 to 2 ms (GPU / NE, fp16), 3.7 ms (fp32). Pass-to-pass spread within a round: at most 7%
(fp16 default), 3% (recommended), 4% (all GPU), 4% (fp32). The 27/28 of the default setting is the
ja_jp-1744 near-tie.

Single transcription in a fresh process, `/usr/bin/time -l $SPM/release/transcribekit-cli
<snapshot>/tests/audio/en_us-1852__row_000300.wav --model-dir <variant> --language en --json [unit
flags]` (25.68 s of audio, 68 tokens, 73 decoder steps); 6 runs per setting (3 per round), median
(min to max):

| Variant, units | Load + warm-up (s) | Encoder (ms) | Decoding (ms) | ms/step | Total (ms) | RTF | Tokens/s | Peak footprint | Process wall (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fp16, enc GPU / CrossKV NE / dec NE | 6.6 (4.2 to 14.7) | 86.9 (86.5 to 87.8) | 206 (199 to 213) | 2.82 (2.73 to 2.91) | 311 (302 to 317) | 0.0121 | 330 | 2.18 GB (2.18 to 2.31) | 7.2 (4.7 to 15.3) |
| fp16, default | 6.0 (4.9 to 6.9) | 96 (89 to 100) | 176 (167 to 211) | 2.41 (2.29 to 2.89) | 286 (273 to 319) | 0.0111 | 387 | 2.16 GB | 6.6 (5.4 to 7.4) |
| fp16, all GPU | 5.6 (5.1 to 5.8) | 91 (89 to 95) | 829 (815 to 834) | 11.4 (11.2 to 11.4) | 931 (915 to 938) | 0.0363 | 82 | 2.20 GB | 6.7 (6.3 to 7.0) |
| fp32, default | 23.7 (22.4 to 27.7) | 408 (376 to 490) | 453 (434 to 690) | 6.2 (5.9 to 9.5) | 926 (856 to 1,220) | 0.0361 | 150 | 0.62 GB (0.61 to 0.65) | 25.1 (23.7 to 29.6) |

Peak footprint is the kernel's `ledger_phys_footprint_peak` (the CLI's `peakPhysicalFootprintBytes`,
equal to `time -l`'s "peak memory footprint"). The float16 GPU encoder costs about 2 GB of footprint
(GPU buffers of the 3.7 GB model that Core ML allocates rather than maps); the float32 build stays at
0.6 GB because its GPU encoder's weights are mapped from the file. Load time is dominated by the
encoder (Core ML compile cache rebuilt after `ctk.clean`; the first NE load of the decoder adds up to
10 s). Python's encoder check measured the same steady encoder times (fp16: GPU 89 ms, CPU 620 ms;
fp32: GPU 289 ms, CPU 1,116 ms) and a first GPU prediction of 4.5 s (fp16) and 19 s (fp32), which the
runtime's warm-up absorbs at load.

## Default compute units for 2B on a Mac

**Encoder GPU, CrossKV Neural Engine, decoder Neural Engine, with the `--ne-rewrite` decoder**
(what `2b-fp16` now holds). Reasons, all measured above:

1. It is the only fast setting with 57/57 tokens: decoder logit error 0.061 / 0.097 against 0.17 / 0.27 on
   the CPU, so the 0.0036 and 0.025 near-ties do not flip. All-GPU is equally exact (0.025) but its
   decoder is 4 times slower (11.4 ms per step, 18 times real time).
2. Speed: 2.7 to 2.9 ms per step against 2.4 to 2.5 ms on the CPU, i.e. 55 instead of 60 times real time
   on the bundled clips; it leaves the CPU free.
3. The encoder must be the GPU: the Neural Engine refuses the 3.7 GB encoder (CPU fallback, 0.6 to 1.1 s
   per window and 4.6% median error), and the CPU's float16 matmuls are 7 times less exact than the GPU's.

The Swift runtime's platform default is still decoder CPU (`Transcriber.Configuration.default`); it is
shared with Nano, so I did not change it. Recommendation for the runtime owner: per-variant defaults (for
example a `default_units` entry in `config.json`), with 2B fp16 set as above. For exactness at any cost,
`2b-fp32` with the default units is 21 times real time and equals the reference everywhere.

## Disk hygiene

- `conversion/ctk/clean.py`, `python -m ctk.clean [--dry-run]`: deletes with `shutil.rmtree` (a)
  `~/Library/Caches/<name>/com.apple.e5rt.e5bundlecache` for the names in `PROCESS_NAMES` (`python`,
  `python3`, `python3.12`, `ctk-parity`, `transcribekit-cli`, `bench_decoder`, `swiftpm-testing-helper`,
  `xctest`, `local.transcribekit.TranscribeDemo`, `local.transcribekit.TranscribeDemoTests`;
  the names present on this machine were python, python3.12, transcribekit-cli, ctk-parity,
  swiftpm-testing-helper, bench_decoder and the demo app); (b) in `getconf DARWIN_USER_TEMP_DIR`,
  top-level `*.mlmodelc` / `*.mlpackage` and top-level `tmp*` folders containing one. Symlinks are never
  followed. It prints each removal and free space before and after. Note: the Python names are shared
  with other Python programs of this user (another agent's project also loads Core ML from
  `python3.12`); their entries are caches and are rebuilt on load.
- `ctk.common.free_disk_gb()`, `require_free_disk()` (refuses under 100 GB and names the cleanup
  command), called by both exporters' export and check commands.
- `ctk.common.compiled_model(package)`: compiles a package once to
  `work.nosync/compiled/<path>.mlmodelc`, keyed on the size and modification time of the files under
  `Data/` (coremltools rewrites `Manifest.json` whenever it opens a package, so a plain mtime key
  recompiled every run). Not beside the package, because the Swift runtime prefers a `.mlmodelc` in a
  variant folder and a stale one would shadow a re-export. Both Python checks now load that with
  `CompiledMLModel`.
- Tests: `conversion/tests/test_clean.py` (6, on a fake tree in pytest's tmp_path; nothing real is
  touched).
- Proof (`05_cache_growth.sh`, `logs/05_cache_growth.log`; run under a copy of the interpreter named
  `ctkmeasure`, so its cache folder holds only these runs): the same check run twice, cache entries and
  size after each run:

  | Check (Nano fp16) | committed code | new code |
  | --- | --- | --- |
  | decoder check, CPU + GPU | 8 then 16 entries, 1,296 then 2,592 MB | 2 then 2, 972 then 972 MB |
  | encoder check, CPU + GPU, 3 clips | 1 then 2 entries, 4,101 then 8,202 MB | 1 then 1, 4,101 then 4,101 MB |

- Space freed: first `ctk.clean` 5.48 GB; pruning the experiment builds 37.4 GB (all ten under
  `work.nosync/experiments/2b-rollout/builds/`: maxabs-exact-ffn32-qk256, pe-ffn32-qk256-f32b44-47,
  pe-ffn32-qk256-f32b45, plain-exact, plain-exact-ffn32, plain-exact-ffn32-qk256 (identical to the
  `2b-fp16` encoder), plain-exact-ffn32-qk256-taps, plain-exact-qk256, plain-native,
  plain-precise-AudioEncoder.mlpackage); later `ctk.clean` runs after each batch of loads removed 4.3,
  8.2, 13.3, 17.9, 27.8, 28.7 and 2.1 GB. Also removed: `work.nosync/coreml/2b-fp16-nerewrite` (its
  packages moved into `2b-fp16`) and the Nano rebuild scratch.
- Left behind, for the owner to know: `work.nosync/compiled/` (stable compiled copies, 2.1 GB now; grows by
  one copy per checked package, delete freely); `~/Library/Caches/TranscribeKit/CompiledModels/`
  (the Swift runtime's own compiled-model cache, 15 GB, includes entries of superseded 2B builds; not in
  the cleanup's mandate, runtime open problem 5); `work.nosync/measure-venv/` (an interpreter copy for
  the measurement, 50 KB plus a symlink).

## Nano unchanged

- `pytest conversion/tests`: 96 passed (3 min 51 s), including the new encoder and clean tests.
- Nano fp32 and fp16 encoders rebuilt with the new code (fp16 with `--activation precise`, as built
  before): same op sequence (4,957 and 5,604 ops) and bit-identical outputs to the existing `nano-fp32`
  / `nano-fp16` on 4 clips (CPU). Only the package metadata gained `ffn_scale` and `qk_scale` ("1").
  `decoder.py` is untouched.

## Open problems

1. **The Neural Engine and the iPhone.** The 3.7 GB float16 encoder does not run on the Neural Engine
   (whole-graph CPU fallback) and is too large for an iPhone's memory budget. What others do (report 15):
   BuilderHelm ships 8-bit per-channel weights (1.98 GB) and reports the encoder on the Neural Engine at
   172 ms per window on an M5; FluidVoice uses an 8-bit LUT (groups of 16) for 2B on the GPU with
   982/990 token-identical; FluidInference found plain 8-bit destroys 2B's output (layers 3 to 7) and
   ships float16 only; Nano ports split the encoder into 4 pieces of 6 blocks. For us this means: (a)
   split the 48 blocks into pieces of a size the Neural Engine compiler accepts (probably 6 to 12 blocks,
   300 to 900 MB each in float16, to be measured), passing the residual stream between them in float16
   (it reaches 7,131, fine); (b) 8-bit weights (LUT or per-channel, excluding the rotary tables) to fit a
   phone, judged by word error rate; (c) on the Neural Engine, the ffn scale (partial sums of the
   29k-product block) and q/k scale are expected to matter (report 11, Findings D and E), plus the exact
   activations; none of that can be measured until (a) exists. Not built here, per the assignment.
2. **Float16 on the CPU**: encoder rel RMS 4.6% median (CPU float16 matmul accumulation); two cases
   differ (margins 0.018, 0.025). The CPU is not a good float16 path for 2B; on a Mac it does not need to
   be.
3. **The harness's float16 rule** (fixed gap 0.01) and contract section 7 (gap below the measured logit
   error) disagree on the 0.0177 and 0.0254 differences; the owners of section 7 should pick one.
4. **Runtime defaults are per platform, not per variant**: the 2B fp16 recommendation (decoder on the NE)
   differs from what was measured best for Nano on a busy machine (decoder CPU). Needs a per-variant
   default or a Nano re-measurement on a quiet machine with the `--ne-rewrite` decoder.
5. **The float16 GPU encoder's footprint (2.2 GB) is 3.5 times the float32 one's (0.6 GB)**: Core ML
   allocates GPU copies for the float16 weights but maps the float32 ones. Worth understanding before an
   iPhone budget is set (an 8-bit build would change it again).
6. **Timings are from a loaded machine** (other agents' jobs, load 3.5 to 10). The rankings are stable
   across rounds; absolute numbers should be repeated when the machine is idle.
7. The long-form dumps have no per-chunk logits, so a difference in the long clip could not be judged
   by margin (none occurred).

## Log

- 2026-12-10 02:15: started; read the briefs and reports.
- PyTorch float32 parity of our modules on 2B: as above (`01_torch_parity.py`).
- `2b-fp32` exported unchanged and checked (Python and Swift): passes.
- float16 baseline (Nano's recipe): GPU 0.020 / 0.13, CPU 0.042 / 0.21; NE falls back to the CPU.
- `02_rewrites_fp32.py`: scales bit-equal; "precise" unusable on 2B; decoder ranges safe (residual
  1,256, MLP product 2,566).
- Encoder variants (table above); sensitivity study; taps localise the jump to block 45.
- Swift: plain decoder 55/57 (default), 57/57 (all GPU); mixed-precision blocks tried and dropped.
- Interrupted: the disk filled with Core ML caches from all agents' work. Resumed with the disk
  hygiene work above, Nano re-verification, then `--ne-rewrite` decoder: 57/57 with CrossKV/decoder on
  the NE; `2b-fp16` finalised; final parity rounds; fp32 on all-GPU and all-CPU; two benchmark rounds;
  the Python decoder check of the final fp16 build.
- 11:20: report complete.
