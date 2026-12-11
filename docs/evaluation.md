# Evaluation harness and accuracy numbers

The harness specified in [`research/17-evaluation-plan.md`](research/17-evaluation-plan.md) (the
specification; formats in its section 6): one manifest format and one result format, written by
the PyTorch reference (`python -m ctk.reference --manifest`) and by the Swift runtime
(`ctk-parity transcribe`), scored once in Python (`python -m ctk.eval.score`) with the Open ASR
Leaderboard's own normalizers, with bootstrap intervals and paired tests.

## Contract changes needed

None.

## Status

2026-12-10, evening (round 4, assignment K).

- **Phase 1 (harness, no dataset download): done.** The scorer reproduces the leaderboard's saved
  scores exactly (8 of 8 pairs). On the 28 bundled clips, the reference and all four variants were
  run through the new pipeline in both modes, and the token identity against the reference agrees
  case for case with `ctk-parity check` (`docs/benchmarks.md`), every flip at the same step with the
  same reference margin.
- **Phase 2 (quick tier on public test sets): not started.** It waits for the owner's go-ahead for
  the downloads. No word error rate on a public test set exists yet.
- One accidental network read happened during phase 1 (a bug in a unit test, now fixed): see
  "Incident" below.

## What was built

| Piece | File | What it does |
| --- | --- | --- |
| Registry | `conversion/ctk/eval/datasets.py` | The sets of plan section 1.2 at their pinned revisions, license, text field, group rule, quick-tier size; the subset rule of section 1.3 (`sha256("ctk-eval-v1|<set>|<id>")` rank, per stratum). GigaSpeech, URGENT2024, SPGISpeech and TED-LIUM are described with `fetch_allowed=False`. |
| Prepare | `conversion/ctk/eval/prepare.py` | `python -m ctk.eval.prepare --set KEY --tier quick|release [--allow-download]`. Readers for the leaderboard's parquet sets (LibriSpeech, AMI, VoxPopuli, Monsoon), Earnings-22 chunks with the session transcripts, FLEURS (TSV and audio tar), HushBench, and the local bundled clips. 16 kHz mono audio is stored byte for byte; anything else is resampled once with `transformers.audio_utils.load_audio` (soundfile and soxr, the reference's loader) to 16 kHz float32 WAV; SHA-256 of every stored file in the manifest. Network reads need `--allow-download`. |
| Formats | `conversion/ctk/eval/formats.py` | Manifest and result readers and writers (sections 6.3, 6.4); append-only results, resume that refuses a different `system`, `decoding` or `manifest.sha256` and drops a partial last line. |
| Host | `conversion/ctk/eval/host.py` | Machine conditions for the result header (sysctl, sw_vers, pmset, load average). |
| Normalizers | `conversion/ctk/eval/normalizers/` | Vendored from the Open ASR Leaderboard at `5c801ba` (list and licenses below). |
| Scorer | `conversion/ctk/eval/score.py` | `--selftest`; error rates against ground truth or a reference result file; token identity; flips binned by the reference's margin. |
| Statistics | `conversion/ctk/eval/stats.py` | Group bootstrap (10,000 replications, seed 20261209), stratified macro and pooled aggregates, paired bootstrap of the difference, sign-flip permutation test, Wilson, exact McNemar, Holm. |
| Compare | `conversion/ctk/eval/compare.py` | B against A per set and aggregate: delta with 95% interval, p, groups better and worse, verdict (worse / non-inferior / inconclusive at a margin). |
| Report | `conversion/ctk/eval/report.py` | Markdown tables from a folder of score and comparison files. |
| Reference, manifest mode | `conversion/ctk/reference.py` | `--manifest M --out R [--resume] [--mode] [--detect-language] [--threads]`. Same stage-by-stage run as the parity dumps (`transcribe()`, batch size 1), with the top-two logit gap and runner-up token at every generated step. |
| Dumps, manifest mode | `conversion/ctk/dump_reference.py` | `--manifest M --ids ID[,ID] [--mode] [--out-dir]`: parity dumps of chosen utterances, for `ctk-parity check`. |
| Swift formats | `Sources/ParityKit/EvalManifest.swift`, `EvalResults.swift`, `SystemSnapshot.swift` | Manifest reader, result writer with resume, host snapshot, model-folder digest. |
| Swift runner | `Sources/ctk-parity/Transcribe.swift` (+ one line in `CTKParity.swift`) | `ctk-parity transcribe --model-dir D --manifest M --out R [--mode] [--language given|auto] [--units] [--resume] [--no-guards]`, through the public `Transcriber.transcribe(contentsOf:options:)`. |

### Scoring conventions (as implemented)

- System outputs (hypotheses, and the reference's transcript when it is the target) first get `(`
  and `)` replaced by spaces: the leaderboard's `remove_brackets`, which it applies to Cohere's
  models in English (`transformers/run_eval.py` line 410 area) **and in its multilingual runner**
  (`run_eval_ml.py` line 410). The plan said English only; the harness follows the leaderboard.
  Ground truth is left as published.
- Normalization: `EnglishTextNormalizer()` for English, `MultilingualNormalizer(remove_diacritics=False)(text, lang=...)`
  otherwise, built as the leaderboard builds them.
- zh, ja, ko: character error rate (whitespace removed, one token per grapheme). Other languages:
  word error rate with kaldialign `merge_compounds=True`, and `normalize_compound_pairs` first for
  languages other than English (the leaderboard's multilingual mode).
- A unit whose normalized ground truth is empty is left out and listed in `excluded` (the
  leaderboard drops such rows when it prepares a set).
- Earnings-22 chunks: against ground truth one unit per session (chunk texts joined in
  `chunk_index` order with one space); against the reference each chunk is a unit.
- HushBench: share of clips whose output still contains a word after caption tags (`[...]`,
  `(...)`, `*...*`, `<...>`) and music symbols are removed, with a Wilson interval. This is my
  reading of the dataset card's rule; its own scorer (`scoring/` in the dataset) was not fetched.
- Flips: the first step at which the token sequences (end-of-text included) differ, and the
  reference's top-two gap there. A flip with a gap of at least `--flip-threshold` (default 0.5;
  the plan's per-variant threshold is twice the variant's measured logit error), a chunk that
  stopped early (a guard), or different chunk bounds count as "unexplained". Each flip also says
  whether our token was the reference's runner-up: only then is the gap equal to the contract's
  margin (section 7); otherwise the margin is larger.
- Paired comparisons use system A's reference-token counts for both systems. With compound merging
  (languages other than English) B's own count can differ by a token or two, so B's rate there can
  differ in the last digit from its own score file.

### Differences from the plan's formats

- Reference results always carry `margins` (no `--keep-margins` flag; the reference runs once and
  the cost is small) and also `runner_up_ids`.
- `decoding.guards` is new: the Swift runtime's guards (`pad short audio`, `repetition stop`,
  `token budget`, all on by default) are not part of the reference (`"guards": "none"`).
  `--no-guards` turns them off.
- Swift chunks also carry `reached_token_limit` and `repetition_detected`; `ended_with_eos` is
  true when neither stopped the chunk.
- `language_detected` is null on both sides: the library does not expose the language the model
  detects, and the reference runner does not parse it either.
- `model_dir_digest` (Swift): SHA-256 over every file of the variant folder in path order, each
  contributing its path and size, and its bytes when at most 1 MB (configs, tokenizer, model specs
  and manifests). Weights are identified by size only.
- `host.thermal_state` from Python is `pmset -g therm`'s CPU speed limit ("nominal" at 100%); from
  Swift it is `ProcessInfo.thermalState`.
- Tiers: `quick` and `release` (the plan also named `full`, which would equal `release` here).

## How to run

```sh
PY=work.nosync/venv/bin/python; E=work.nosync/eval
SP="$HOME/Library/Caches/TranscribeKit/spm"        # any scratch path; this round used spm-eval
swift build -c release --scratch-path "$SP" --product ctk-parity

$PY -m ctk.eval.score --selftest
HF_HUB_OFFLINE=1 $PY -m ctk.eval.prepare --set bundled28
HF_HUB_OFFLINE=1 $PY -m ctk.reference --model nano --manifest $E/manifests/bundled28.jsonl --mode verbatim \
    --out $E/results/nano-reference-fp32/bundled28.verbatim.given.jsonl --resume
"$SP/release/ctk-parity" transcribe --model-dir work.nosync/coreml/nano-fp16 --manifest $E/manifests/bundled28.jsonl \
    --mode verbatim --out $E/results/nano-fp16/default/bundled28.verbatim.given.jsonl --resume
$PY -m ctk.eval.score --manifest $E/manifests/bundled28.jsonl \
    --results $E/results/nano-fp16/default/bundled28.verbatim.given.jsonl \
    --target $E/results/nano-reference-fp32/bundled28.verbatim.given.jsonl --json $E/scores/x.json
$PY -m ctk.eval.compare --manifest $E/manifests/bundled28.jsonl \
    --a $E/results/nano-reference-fp32/bundled28.verbatim.given.jsonl \
    --b $E/results/nano-fp16/default/bundled28.verbatim.given.jsonl --target truth --margin 0.15
$PY -m ctk.eval.report --scores $E/scores --out $E/report.md
# A flip: dumps for its utterance, then the stage-by-stage check
HF_HUB_OFFLINE=1 $PY -m ctk.dump_reference --model nano --manifest $E/manifests/bundled28.jsonl \
    --ids cmn_hans_cn-1759__row_000709 --mode verbatim
"$SP/release/ctk-parity" check --model-dir work.nosync/coreml/nano-fp16 --parity-dir work.nosync/parity/nano-eval
```

The whole bundled-clip run is scripted in `work.nosync/experiments/evaluation-run/`
(`run_bundled_swift.sh`, `score_bundled.sh`, `check_against_dumps.py`).

## Results

### Scorer self-test

`work.nosync/venv/bin/python -m ctk.eval.score --selftest` (offline, 4 s): the leaderboard's own
per-utterance predictions and score files saved in
`work.nosync/experiments/evaluation/leaderboard_manifests/`, paired by the score file's
`manifest_sha256`. Insertions, deletions and substitutions reproduced exactly on all 8 pairs:

| Predictions | Utterances | ins / del / sub, leaderboard = ours | WER |
| --- | ---: | --- | ---: |
| Cohere 03-2026, Earnings-22 chunked (6 sessions) | 341 | 343 / 303 / 567 | 7.88 |
| Cohere 03-2026, LibriSpeech test-clean | 2,620 | 50 / 38 / 424 | 0.97 |
| Parakeet TDT 0.6B v3 (fast-gpu-asr), LibriSpeech test-clean | 2,620 | 76 / 55 / 640 | 1.45 |
| same, LibriSpeech test-other | 2,939 | 158 / 105 / 1363 | 3.08 |
| same, VoxPopuli-Cleaned-AA | 628 | 139 / 204 / 198 | 3.04 |
| Parakeet TDT 0.6B v3, LibriSpeech test-clean | 2,620 | 87 / 60 / 659 | 1.52 |
| same, LibriSpeech test-other | 2,939 | 170 / 107 / 1375 | 3.13 |
| same, VoxPopuli-Cleaned-AA | 628 | 135 / 230 / 203 | 3.19 |

Not covered yet: the URGENT and Monsoon pairs and a multilingual (zh) pair the plan asks for. They
need a download from the leaderboard's bucket, which carries dataset texts; left for phase 2.

### Bundled clips, end to end

Manifest: `work.nosync/eval/manifests/bundled28.jsonl` (28 clips, 488.4 s; audio read in place
from the Nano snapshot's `tests/`). Each system ran both modes with the language given.

**Reference against the parity dumps.** `check_against_dumps.py` on the four reference result
files (`nano` and `2b`, `verbatim` and `clean`): 28 of 28 equal to `work.nosync/parity/<model>/` in
token ids and text, every time; the stored margins equal the gaps computed from `logits.npy` to
within the 1e-4 rounding (largest difference 1.0e-4, a rounding boundary).

**Variants against the reference** (`score_bundled.sh`; `work.nosync/eval/report-bundled28.md`).
Identity is over the 56 cases (28 clips x 2 modes), the parity check's 57 minus the long clip:

| Variant | Compute units | Tokens equal, verbatim + clean | `ctk-parity check` (`docs/benchmarks.md`) | Flips: case, step, reference gap |
| --- | --- | --- | --- | --- |
| `nano-fp32` | GPU, GPU, CPU | 28 + 28 = 56 of 56 | 57 of 57 | none |
| `nano-fp16` | GPU, NE, NE | 27 + 28 = 55 of 56 | 56 of 57 | `cmn_hans_cn-1759` verbatim, 61, 0.0006 |
| `nano-fp16` | GPU, GPU, CPU | 27 + 27 = 54 of 56 | 55 of 57 | `cmn_hans_cn-1759` verbatim, 61, 0.0006; `en_us-1852` clean, 64, 0.034 |
| `2b-fp32` | GPU, GPU, CPU | 56 of 56 | 57 of 57 | none |
| `2b-fp16` | GPU, NE, NE | 56 of 56 | 57 of 57 | none |
| `2b-fp16` | GPU, GPU, CPU | 27 + 27 = 54 of 56 | 55 of 57 | `ja_jp-1744` verbatim and clean, 10, 0.0035 and 0.0036 |

Every case agrees with the parity check: the same cases differ, at the same step, with the same
reference margin as the table in `docs/benchmarks.md`, and in every flip our token is the
reference's runner-up. No flip is unexplained. The flips change punctuation only: the error rate
against the reference's transcript is 0.00 in every case (normalized texts equal in 28 of 28, except
`2b-fp16` on the CPU decoder, 27 of 28, whose Japanese difference disappears once whitespace is
removed for the character error rate). Against ground truth every variant equals its reference
(paired delta 0.00, interval 0.00 to 0.00, "non-inferior" at 0.15 pp).

**Ground truth on the bundled clips**, for illustration only: these clips are not a ground-truth set
(plan section 1.2: the reference texts are FLEURS's normalized column, and the 25 s Portuguese clip
reads its sentence twice). Macro over the 14 languages, 95% interval:

| System | verbatim | clean |
| --- | --- | --- |
| Nano reference and all Nano variants | 11.22 (5.68 to 15.17) | 11.22 (5.68 to 15.17) |
| 2B reference and all 2B variants | 10.68 (4.57 to 14.43) | 10.56 (4.46 to 14.25) |

With two clips per language the per-language intervals mean little (Portuguese 52.4%, interval
0 to 91.7%). The plan's prototype gave 12.2% for the Nano reference with transformers' Whisper
normalizer; the leaderboard normalizers give 11.22%.

**Resume.** A reference and a Swift result file were cut after 10 results with a partial 11th
line, then resumed (`--resume`): both continued with "10 already done, 18 to run", and the 28
results equal the uninterrupted runs in tokens and text. Resuming with another mode is refused by
both (`cannot resume, the existing run differs in ['decoding']`).

**Flip investigation path.** `ctk.dump_reference --manifest ... --ids cmn_hans_cn-1759__row_000709,en_us-1852__row_000300`
wrote dumps whose `logits.npy` is byte-identical to the original parity dump, and `ctk-parity check`
on them (nano-fp16, recommended units) reproduced the known near-tie: step 61, reference margin
5.92e-4 against a measured logit error of 5.23e-2, accepted; 2 of 2 cases pass.

## Checks run

| Check | Command | Outcome |
| --- | --- | --- |
| Scorer self-test | `work.nosync/venv/bin/python -m ctk.eval.score --selftest` | 8 of 8 pairs exact |
| New Python tests | `cd conversion && ../work.nosync/venv/bin/python -m pytest tests/test_eval_*.py -q` | 39 passed (formats 9, subset 6, score 9, stats 8, prepare 7) |
| All Python tests | `cd conversion && ../work.nosync/venv/bin/python -m pytest tests -q` | 166 passed (the 127 earlier ones and the 39 new ones) |
| New Swift tests | `swift test --scratch-path "$HOME/Library/Caches/TranscribeKit/spm-eval" --filter EvalFormat` | 7 of 7 pass |
| All Swift tests | `swift test --scratch-path "$HOME/Library/Caches/TranscribeKit/spm-eval"` | 142 tests in 25 suites pass (106 before this round, 7 of them mine, the rest the other engineer's) |
| Reference vs dumps | `check_against_dumps.py RESULTS work.nosync/parity/<model> <mode>`, 4 files | 28 of 28 each |
| Identity vs `ctk-parity check` | `run_bundled_swift.sh`, `score_bundled.sh` | agrees case for case (table above) |
| Resume | see "Resume" above | as expected |

## Not done, not verified

- **Phase 2**: no public test set has been downloaded or scored; no word error rate exists yet for
  any variant on LibriSpeech, FLEURS, the leaderboard sets or HushBench. The prepare readers are
  tested only on small synthetic sources shaped like the real files (`test_eval_prepare.py`); the
  first real run may find a difference in layout (for example the member paths inside the FLEURS
  audio tars, assumed to end in the TSV's file name).
- Self-test pairs for URGENT, Monsoon and a multilingual (zh) score: not fetched (network).
- FLEURS text-column calibration (plan section 3.1): needs the FLEURS run. `raw_transcription` is
  the default.
- HushBench's own scorer was not read; the rule above follows the dataset card.
- `ctk-parity bench --manifest/--json/--cold` (plan section 6.1, `BenchRunner.swift`) and the
  iPhone app: not part of this assignment.
- The library does not report the language the model detected, so `language_detected` is null and
  a detection error on FLEURS can only be seen in the text. Proposal for the library's owner: expose
  the generated language token in `Transcription`.

## Incident: one accidental network read

While I wrote the unit test of the Earnings-22 reader, the reader built its own `Source` for the
session transcripts instead of asking the test's fake source, and the test ran it with downloads
allowed. It made one real HTTPS GET, before the owner's go-ahead:
`https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA/resolve/5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276/earnings22_cleaned_aa_v1.jsonl`
(about 0.09 MB of transcripts, Apache 2.0 per its card), read into memory and discarded; nothing was
written to disk. Fixed: readers now get other repositories through `Source.other()`, and the
prepare tests replace `urllib.request.urlopen` with a function that fails, so a test can no longer
reach the network.

## Third-party files and packages

Files added to the repository (all under `conversion/ctk/eval/normalizers/`, from
`huggingface/open_asr_leaderboard` at `5c801ba1ea3a71e8fd10cab6d623f44ead7ee95f`; NOTICE paragraph
"Vendored code" added at the root):

| File | Source | License |
| --- | --- | --- |
| `normalizer.py` | `normalizer/normalizer.py`, unchanged (derived from openai/whisper) | Apache-2.0; Whisper part MIT |
| `english_abbreviations.py` | `normalizer/english_abbreviations.py`, unchanged | Apache-2.0 |
| `chinese_normalizer.py` | `normalizer/chinese_normalizer.py`, unchanged | Apache-2.0 |
| `armenian_normalizer.py` | `normalizer/armenian_normalizer.py`, unchanged (the multilingual class imports it) | Apache-2.0 |
| `multilingual.py` | `normalizer/data_utils.py` lines 20-141, unchanged, imports added | Apache-2.0 |
| `scoring_utils.py` | `normalizer/eval_utils.py` lines 73-75, 112-142; `transformers/run_eval.py` lines 36-46; unchanged, imports added | Apache-2.0 |
| `LICENSE` | the leaderboard's `LICENSE`, copied | Apache-2.0 text |
| `LICENSE-whisper` | Whisper's MIT notice (Copyright (c) 2022 OpenAI) | MIT text |
| `NOTICE` | written for this folder: what was copied, from where | — |

Python packages installed into `work.nosync/venv` (pinned in `conversion/requirements-eval.txt`;
licenses from PyPI metadata): kaldialign 0.12.0 (Apache-2.0), num2words 0.5.14 (LGPL, imported, not
vendored), opencc 1.4.2 (Apache-2.0), wetext 0.2.1 (Apache-2.0; its FSTs ship in the wheel and its
code makes no network call, checked by reading the wheel), pyarrow 26.0.1 (Apache-2.0), and as
their dependencies docopt 0.6.2 (MIT), kaldifst 1.9.2 (Apache-2.0), contractions 0.1.73 (MIT),
textsearch 0.0.24 (MIT), anyascii 0.3.3 (ISC), pyahocorasick 2.3.1 (BSD-3-Clause and public domain).

## Files on disk (not in git)

- `work.nosync/eval/` (1 MB): the bundled manifest, 16 result files, 48 score and comparison files,
  `report-bundled28.md`.
- `work.nosync/experiments/evaluation-run/` (18 MB): scripts, logs, the resume test, and two parity
  dumps in `parity-nano-eval/`.
- Core ML caches cleaned with `python -m ctk.clean` after the runs.
