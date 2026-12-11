# 17. Evaluation and benchmark plan

How to measure every variant of the port (float32, float16, quantized; Nano and 2B; Mac and
iPhone) for accuracy against ground truth, accuracy against the PyTorch reference, speed and
memory, so that the README numbers line up with Cohere's model card, the Open ASR Leaderboard and
the other ports, and so that a small quantization loss can be told apart from noise. The harness is
an extension of the existing `python -m ctk.reference`, `python -m ctk.dump_reference`,
`ctk-parity check` and `ctk-parity bench`, not a new system.

Scratch: `work.nosync/experiments/evaluation/` (prototypes in `proto/`, power analysis in
`stats/`, reachability and format probes in `reach/` and `samples/`, tool help in `tooling/`,
leaderboard per-utterance predictions in `leaderboard_manifests/`, Hub metadata in `hub/`).

## Status

Done (2026-12-10). Started 2026-12-09 19:30 by a first researcher (cut off after the
leaderboard survey and the prototypes), finished 2026-12-10 by a second one, who verified the
prototypes and everything below. The work log at the end lists what was run. Nothing large was
left on disk: the scratch folder is 40 MB (mostly saved leaderboard predictions).

## Summary of recommendations

1. **Datasets, default plan 17.3 GB at rest** (table in section 1): LibriSpeech test-clean and
   test-other, six of the Open ASR Leaderboard's seven public sets, FLEURS test for the 14
   languages, TED-LIUM long-form, HushBench (non-speech). SPGISpeech (11.4 GB) and Earnings-21
   (4.4 GB) run in a streaming mode that stores nothing, only for releases. Every source was
   reached from this machine without a token; revisions are pinned.
2. **Two tiers with fixed, seeded subsets**: *quick* (about 2,110 utterances, 5.9 h of audio;
   reference outputs computed once, about 35 min for Nano) and *release* (47,075 utterances,
   106 h; about 11 h of Nano reference, once, resumable). Subsets are chosen by hashing the
   utterance id with a fixed salt, so they are stable, nested (quick is a prefix of release) and
   independent of any random-number library.
3. **Scoring** is done once, in Python, with the Open ASR Leaderboard's own normalizers and
   kaldialign alignment, vendored at a pinned commit (Apache 2.0), plus CER for zh, ja and ko as
   Cohere scores FLEURS. Every result is reported against ground truth **and** against the
   reference's transcript, with bootstrap confidence intervals and a paired test for "B is worse
   than A". A variant ships only if it is non-inferior to the reference on ground truth within a
   stated margin (0.10 pp English, 0.15 pp FLEURS macro) and shows no unexplained token flips.
4. **Speed and memory**: single-stream RTFx (audio seconds per processing second) end to end and
   per stage from `TranscriptionTimings`, cold (compile), warm-process and steady state, on a
   quiet Mac with recorded conditions; peak physical footprint plus a system-level sample for
   memory outside the process; energy with `powermetrics` (owner runs it with sudo).
5. **iPhone**: a small benchmark app (`Apps/CTKBench`) that links the same ParityKit code,
   driven from the command line with `xcodebuild`, `devicectl device install/copy/process launch`,
   with thermal gating per pass.
6. **Harness**: one manifest format and one result format (JSON Lines), written by both runners
   (`python -m ctk.reference --manifest` and a new `ctk-parity transcribe`), scored by a new
   `python -m ctk.eval.score`. Exact commands and fields in section 6.
7. **Regression gates**: G0 on every change (the 57 bundled cases, scorer self-test), G1 on any
   numerics change (quick tier), G2 per release variant (release tier, speed, iPhone).

The most useful empirical result of this work: on the Open ASR Leaderboard, the same Parakeet
weights run by two runtimes give different text on **4.4 to 8.9%** of utterances, and an FP8
quantization of Nemotron-30B on **7.2 to 18.1%**, yet neither is worse on ground truth
(section 3.6). So a rate of differing utterances is a diagnostic, not a gate; the gate is
non-inferiority on ground truth, and the bug detector is flips at steps where the reference was
*not* nearly tied.

## 1. Datasets

### 1.1 What the comparisons need

- **Cohere's card** (`work.nosync/hf/hub/models--CohereLabs--cohere-transcribe-2.0-nano/snapshots/5c711e69…/README.md`
  lines 303-414): Open ASR Leaderboard v1.18.0, "7 public sets" average (AMI-Cleaned,
  Earnings22-Cleaned-AA-chunked, GigaSpeech-Cleaned, SPGISpeech, URGENT2024, Voice Arena Monsoon,
  VoxPopuli-Cleaned-AA) and per-set numbers; FLEURS 14 languages with CER for zh, ja and ko;
  English long-form (6 sets; TED-LIUM is the only small one); HushBench. Its own runs use
  `language=auto` and verbatim mode (technical report, `work.nosync/experiments/license/fetched_techreport/report.txt`
  lines 419-423; SPGISpeech in clean mode, line 1667).
- **The leaderboard** (`huggingface/open_asr_leaderboard` cloned at `5c801ba1ea3a71e8fd10cab6d623f44ead7ee95f`,
  2026-12-09, in `work.nosync/src/open_asr_leaderboard`): its "public" block is exactly those seven
  sets (`normalizer/eval_utils.py` lines 722-760); LibriSpeech test.clean/test.other are "extra"
  columns, not averaged (lines 762-775). The leaderboard's long-form block is Earnings-21,
  Earnings-22 and CORAAL.
- **Other ports** (report 15, "numbers to beat"): simicvm scored all seven public sets
  (69,985 clips = 7,805 + 341 + 18,768 + 39,341 + 1,000 + 2,102 + 628, the sum of the sets below);
  BuilderHelm FLEURS (280 clips, and 9,911 = the full 14-language test); Glimpse LibriSpeech
  clean/other; FluidVoice 990 clips; coder543 an 18-minute speech; WhisperKit
  `librispeech-10mins`/`earnings22-10mins`.

### 1.2 The sets

All reachable from this machine without a token on 2026-12-10 (HTTP 200 on `HEAD` of a data
file at the pinned revision, `reach/`); audio formats read from the first 2 MB of a data file
(`samples/head_*.bin`, `reach/probe_head.py`); columns from the datasets-server `first-rows`
endpoint (`reach/fr_*.json`). Hours and counts from the leaderboard's own score files
(`audio_length`) or the dataset cards.

| Key | Source (Hub dataset @ revision) | Config / split | License | Utterances | Hours | Download | Audio as shipped | Tier |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `ls-clean` | `hf-audio/open-asr-leaderboard` @ `de79e57adf9983993bcc72586d7313460825f5eb` | `librispeech` / `test.clean` | CC BY 4.0 | 2,620 | 5.40 | 0.68 GB (both) | FLAC 16 kHz 16-bit | Q, R |
| `ls-other` | same | `librispeech` / `test.other` | CC BY 4.0 | 2,939 | 5.34 | (above) | FLAC 16 kHz 16-bit | Q, R |
| `oasr-ami` | same | `ami_cleaned` / `test` | CC BY 4.0 | 7,805 | 7.98 | 1.85 GB | WAV float32 16 kHz (headset mics: ids `…_H03_…`) | Q, R |
| `oasr-e22` | `ArtificialAnalysis/Earnings22-Cleaned-AA-chunked` @ `27f7d0056d593231974a752ce03c1e965da69b3f`; texts from `ArtificialAnalysis/Earnings22-Cleaned-AA` @ `5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276` (`earnings22_cleaned_aa_v1.jsonl`, 0.9 MB; the mp3s are not needed) | `test` | Apache 2.0 (card) | 341 chunks of 6 sessions | 1.92 | 0.22 GB | WAV PCM16 16 kHz | Q, R |
| `oasr-giga` | `hf-audio/open-asr-leaderboard` @ `de79e57a…` | `gigaspeech_cleaned` / `test` | Apache 2.0 per ESB table; GigaSpeech terms of use apply | 18,768 | 35.14 | 4.05 GB | WAV PCM16 16 kHz | Q, R |
| `oasr-urgent` | same | `urgent2024` / `test` | not stated in the card (UNVERIFIED) | 1,000 | 1.92 | 0.37 GB | WAV PCM16 **22.05 kHz**; column `snr_db` | Q, R |
| `oasr-monsoon` | `VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN` @ `bc1da7b42ef6e2853123c97bf6d22067e4802d11` (the leaderboard's `VoiceArena/Monsoon_en_IN_test` redirects here) | `test` | CC BY 4.0 | 2,102 | 5.62 | 1.57 GB | WAV PCM16 **44.1 kHz**; `speaker_id` column | Q, R |
| `oasr-voxpopuli` | `hf-audio/open-asr-leaderboard` @ `de79e57a…` | `voxpopuli_cleaned_aa` / `test` | CC0 | 628 | 1.98 | 0.38 GB | WAV float32 16 kHz | Q, R |
| `oasr-spgi` | same | `spgispeech` / `test` | SPGISpeech user agreement (non-commercial) | 39,341 | 100.0 | 11.38 GB (38 shards of about 300 MB) | WAV PCM16 16 kHz | R, **stream only** |
| `fleurs14` | `google/fleurs` @ `70bb2e84b976b7e960aa89f1c648e09c59f894dd`, `data/<cfg>/test.tsv` + `data/<cfg>/audio/test.tar.gz` | 14 configs: `ar_eg de_de el_gr en_us es_419 fr_fr it_it ja_jp ko_kr nl_nl pl_pl pt_br vi_vn cmn_hans_cn` | CC BY 4.0 | 9,911 | 32.73 | 5.91 GB (tars, 0.16 to 0.66 GB each) | WAV **float32** 16 kHz (first members of `en_us` read) | Q, R |
| `ted-lf` | `distil-whisper/tedlium-long-form` @ `ea3a78479fb5337761f359abcd4e883d2d6e3c5b`, `data/test-00000-of-00001-7a1bb92f62e929b8.parquet` | `test` | CC BY-NC-ND 3.0 (TED-LIUM) | 11 talks | about 2.5 | 0.28 GB | WAV PCM16 16 kHz | R (speed: Q) |
| `hush` | `udgamlabs/hush-bench` @ `f8785d3ecf6171def7f113dba555b8a963f6226f` (`clips.csv`, `holdout.csv`, `clips/*.wav`) | the 950 scored clips; headline 659 with no voice | CC0 | 950 scored (1,000 shipped) | 5.1 | 0.63 GB | WAV PCM16 16 kHz | Q (100), R |
| `e21-lf` | `hf-audio/asr-leaderboard-longform` @ `d6797370d3189c618e722721ab5b6c9be78c022c` | `earnings21` / `test` | CC BY-SA 4.0 | 44 recordings | 35 | 4.38 GB | not probed | R, optional, **stream only** |
| `ami-sdm` | `edinburghcstr/ami` @ `46f28f2503e2ec48f8867a84eef356c70476beab` | `sdm` / `test` (4 shards) | CC BY 4.0 | 12,643 | about 9 (UNVERIFIED) | 1.24 GB | WAV float32 16 kHz | optional far-field |

Not recommended, with the reason:

- `hf-audio/asr-leaderboard-longform` `tedlium`: the card declares it but the repository has no
  `tedlium/` files at `d6797370` (tree listing, `hub/tree_hf-audio_asr-leaderboard-longform.json`);
  use the distil-whisper copy above (same 285 MB, 11 talks).
- Earnings-22 long-form (13.3 GB) and CORAAL (`bezzam/coraal`, CC BY-NC-SA 4.0, 2.4 to 12 GB per
  region): too large for the value; Earnings-22 is covered short-form.
- Common Voice: gated terms and splits change between releases (Cohere does not report it
  either, report line 1668).
- `treble-technologies/Treble10-Speech` (CC BY 4.0, LibriSpeech convolved with simulated rooms;
  `speech_mono` 3,085 clips, 3.1 GB, float64 WAV): a good public stand-in for the hidden
  Far-field leaderboard, but above the budget; keep as a later option. The leaderboard's own
  far-field data (`treble-technologies/ffasr-public`) answers 401.
- CHiME-6, EdAcc, VITW, AppTek, Rev16 (`distil-whisper/rev16`, no license stated): not in the
  default plan (registration, unclear licenses, or size).
- The 28 bundled clips are **not** a ground-truth set: their reference texts are FLEURS's
  normalized `transcription` column, and the audio sometimes holds more than the text (the
  25 s Portuguese clip reads the sentence twice; the Korean text holds English glosses in place of
  the parentheses of `raw_transcription`). On them the reference scores 12.2% macro (Portuguese
  52%) against ground truth (`proto/results/exp1_bundled28.txt`). They stay the parity gate.

Two facts the preparation step must handle (both verified):

- **The E22 chunks have no per-chunk text.** The leaderboard attaches each session's whole
  transcript to every chunk (`normalizer/data_utils.py` `load_chunked_data`, lines 189-224),
  joins the chunk predictions by `chunk_index`, and scores one row per session
  (`eval_utils.py` `merge_chunked_manifest`, lines 451-498). So ground-truth WER on E22 has 6
  units; comparisons against the reference use the 341 chunks.
- **Two sets are not at 16 kHz** (URGENT 22.05 kHz, Monsoon 44.1 kHz) and several are float32.
  The Swift loader resamples with `AVAudioConverter`, the reference with soxr through librosa, and
  these differ (`Sources/TranscribeKit/AudioLoader.swift` lines 5-9). For reference-vs-port
  comparisons both sides must read the same samples, so `prepare` resamples once with the
  reference's own loader (`transformers.audio_utils.load_audio`) and stores 16 kHz float32 WAV. A
  separate, optional "as shipped" run of the Swift CLI on the original files measures what the
  Swift resampler costs.

Decoding check, same samples on both sides (`reach/dec.swift` single read, `reach/dec2.swift` read loop, run with `swift` on
`AVAudioFile` against `soundfile` float32): FLAC 16-bit, float32 WAV (with and without `fact`/
`PEAK` chunks), float64 WAV, and the float32 WAVs embedded in the AMI parquet all decode
**sample-identically**, provided the file is read in a loop: a single `read(into:)` of a float32
WAV returned 267 to 276 frames short. `AudioLoader` already loops (lines 27-40), so no change is
needed; the note is for whoever writes the iOS app's own audio code.

### 1.3 Subsets and seeds

Rule (no random-number generator involved): for a set with key `S`, rank its utterances by
`sha256("ctk-eval-v1|" + S + "|" + id)` (hex string order) and take the first N, per stratum
where one is named. Stable across machines and library versions, and nested: the quick subset is
a prefix of the release order. Ids are the source's own: LibriSpeech `4507-16021-0047`, OASR
`id` column, E22 `parent_id` for session selection, FLEURS `<config>/<numeric id>/<file name>`
(the TSV's first two columns; several speakers read the same sentence id), HushBench `id`.

| Set | Quick (Q) | Release (R) | Stratum / bootstrap group |
| --- | --- | --- | --- |
| `ls-clean`, `ls-other` | 250 each | all (2,620, 2,939) | speaker (id prefix) |
| `fleurs14` | 50 per language (700) | all 9,911 | language; group = sentence id |
| `oasr-ami` | 150 | all 7,805 | meeting (`AMI_<meeting>_…`) |
| `oasr-e22` | 2 of 6 sessions, all their chunks (about 110) | all 341 | session |
| `oasr-giga` | 150 | all 18,768 | source recording (`POD…`, `YOU…`, `AUD…` prefix) |
| `oasr-urgent` | 150 | all 1,000 | utterance |
| `oasr-monsoon` | 150 | all 2,102 | `speaker_id` |
| `oasr-voxpopuli` | 100 | all 628 | session (id up to the second `_`) |
| `hush` | 100 of the 659 headline clips | all 950 scored | category |
| `ted-lf` | (speed only: 2 talks) | 11 talks | talk; chunks for reference comparisons |
| `oasr-spgi` (stream) | — | all 39,341 | recording hash (id before `/`) |
| `e21-lf` (stream, optional) | — | 44 | recording |
| 2B reference subset `R2B` | Q | Q + FLEURS 150 per language + LS 1,000 + 1,000 | as above |

Quick: about 2,110 utterances, 5.9 h. Release: 47,075 utterances, 105.6 h (without the
streamed sets; SPGISpeech adds 100 h).

### 1.4 Disk and time budget

Disk at rest (16 kHz audio as stored by `prepare`; lossless formats kept as shipped, the two
resampled sets as float32 WAV):

| Set | At rest |
| --- | ---: |
| LibriSpeech (FLAC as shipped) | 0.68 GB |
| AMI-Cleaned (float32) | 1.85 GB |
| E22 chunks | 0.22 GB |
| GigaSpeech-Cleaned | 4.05 GB |
| URGENT2024 resampled (1.92 h float32) | 0.44 GB |
| Monsoon resampled (5.62 h float32) | 1.29 GB |
| VoxPopuli-AA | 0.38 GB |
| FLEURS 14 (32.7 h float32) | 7.53 GB |
| TED-LIUM long-form | 0.28 GB |
| HushBench | 0.63 GB |
| **Default plan total** | **17.3 GB** (quick tier alone: about 1 GB) |
| AMI SDM (optional) | +1.24 GB |
| SPGISpeech, Earnings-21 (streamed) | 0 (11.4 GB and 4.4 GB of network per pass) |

`prepare` never writes the downloaded shard to disk: it reads each parquet file or tar into
memory over HTTPS (the largest single file is 0.98 GB) and writes only the selected utterances,
so there is no cache to clean and no deletion to approve. (In this shell `rm` only moves to the
Trash, AGENTS.md.)

Time, from measured speeds on this busy M5 Pro (indicative; quiet-machine numbers will be
better):

- PyTorch reference, Nano, CPU, 6 threads, batch 1: **10.2 to 15.0 times real time** on the
  bundled clips (`proto/results/*.jsonl`: 488.4 s of audio in 32.6 to 47.9 s, three runs);
  3.2 to 3.7 times with three other heavy jobs running (docs/reference-results.md).
- Reference, 2B: about 3 times real time (docs/reference-results.md, contended).
- Swift, `nano-fp16`: 71 to 79 times; `nano-fp32`: 34 to 35 times (docs/swift-runtime.md). 2B:
  not measured yet.

| Tier | Audio | Nano reference (once per model revision) | 2B reference | Swift nano-fp16 per variant | Swift nano-fp32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q | 5.9 h | about 35 min | about 2 h | about 5 min | about 10 min |
| R (default) | 105.6 h | about 10.6 h (one night; resumable) | not run; `R2B` (about 14 h audio) about 4.7 h | about 1.5 h | about 3 h |
| SPGISpeech stream | 100 h | about 10 h | not run | about 1.4 h | about 3 h |
| Earnings-21 stream | 35 h | about 3.5 h | not run | about 0.5 h | about 1 h |

Worth it: Q always; R once per model revision for the reference and once per shipped variant;
SPGISpeech only to publish a "7 public sets" average comparable with Cohere and simicvm (each
new variant re-streams 11.4 GB, the reference outputs are reused); Earnings-21 only if long-form
quality becomes a headline. For 2B, ground-truth numbers on the whole R tier come from the Swift
variants; the 2B reference runs only on `R2B`, which is enough for the identity and
WER-against-reference statistics (section 3.6).

## 2. Run configurations

- **Primary** (all tiers): verbatim mode, language given, default dither (1e-5, the reference's;
  the port reproduces it exactly, docs/reference-results.md), greedy, the processor's own 35 s
  chunking. Deterministic, what the parity harness covers, and what users of a known language get.
- **Card-comparable** (R only, FLEURS and the OASR sets): verbatim, `language=auto`. Cohere's
  Table 12 shows auto and given within 0.02 pp on FLEURS and the OASR average (report lines
  1653-1662), so this is a check of the detection path more than a different number.
- SPGISpeech in clean mode (as Cohere ran it).
- Clean mode on the quick tier, to keep both modes covered beyond the 28 clips.
- Compute units: the platform defaults; on G2 also every setting that a default decision depends
  on (for example decoder on GPU, encoder on the Neural Engine).

## 3. Scoring

### 3.1 Normalization

Vendor, unchanged except imports, from `open_asr_leaderboard` at `5c801ba` (Apache 2.0, LICENSE
checked) into `conversion/ctk/eval/normalizers/` with a NOTICE line naming the commit:
`normalizer/normalizer.py` (Whisper `EnglishTextNormalizer` with the leaderboard's additions,
822 lines; imports only `re`, `unicodedata`, `fractions`, `regex`), `english_abbreviations.py`,
`chinese_normalizer.py`, and the `MultilingualNormalizer` class from `data_utils.py` lines 35-141
(not the rest of that file, which imports `datasets`). Instances as the leaderboard builds them:
`EnglishTextNormalizer()` and `MultilingualNormalizer(remove_diacritics=False)` (`data_utils.py`
lines 161-163).

- English sets: `EnglishTextNormalizer` on both sides, after replacing `(` and `)` by spaces in
  the hypothesis (`run_eval.py` `remove_brackets`, lines 34-45: the leaderboard does this for
  Cohere output because the Whisper normalizer deletes bracketed text, and the 2B model writes
  "(RockTiv, 2002)" on a bundled clip). Apply it to every system, reference included.
- Other languages: `MultilingualNormalizer(text, lang=<code>)` (per-language fillers, numbers to
  words with num2words, Vietnamese conventions; Chinese through its own normalizer with OpenCC and
  wetext).
- FLEURS target text: `raw_transcription` (column 3 of the TSV), normalized like the hypothesis.
  Cohere does not say which column it used, and its multilingual normalizer is not public
  (report Appendix D, lines 1761-1771). Calibrate once: score the reference's R-tier FLEURS run
  with both `raw_transcription` and `transcription` and keep the one whose per-language Nano WER
  is closer to the card's (en 3.95, es 2.68, fr 4.31, de 3.68, it 1.73, pt 3.55, nl 4.80, pl 5.44,
  el 7.38, ar 4.35, ja 4.17, ko 2.67, vi 5.54, zh 8.83). Report the remaining gap as the
  normalizer offset; it applies equally to all our variants.

### 3.2 Alignment and units

- English and the other space-separated languages: `kaldialign.edit_distance(ref_words,
  hyp_words, merge_compounds=True)` per utterance, summed, exactly as `eval_utils._align_pair`
  (lines 335-349); for non-English, `normalize_compound_pairs` first (lines 112-142).
- CER languages: zh, ja and ko (Cohere's convention; the leaderboard's `CER_LANGUAGES` is only
  `{"zh"}`, line 22): whitespace removed, one token per grapheme (`regex` `\X`), no compound
  merging (`split_characters`, lines 73-75).
- Long-form: one row per recording, standard WER without compound merging (Cohere's long-form
  convention, report lines 1767-1768); the leaderboard convention as a second column.
- E22 chunks: join the chunk texts of a session in `chunk_index` order with one space, score per
  session.
- jiwer stays for quick looks; the scorer uses kaldialign so that numbers match the leaderboard.
  New Python packages for `conversion/requirements.txt`: `kaldialign`, `num2words`, `opencc`,
  `wetext`, `pyarrow` (licenses: kaldialign and the leaderboard Apache 2.0, checked; the others
  UNVERIFIED, all are evaluation-only and never shipped).

**Scorer self-test (required before any number is published):** the bucket
`hf-audio/asr_leaderboard_h200` holds per-utterance predictions and the leaderboard's own score
files (`audio_length`, `ins`, `del`, `sub`), fetched with a plain GET of
`https://huggingface.co/buckets/hf-audio/asr_leaderboard_h200/resolve/<path>`. Eight
prediction/score pairs are already saved in
`work.nosync/experiments/evaluation/leaderboard_manifests/` (Parakeet and its fast-gpu-asr runtime
on LibriSpeech clean and other and VoxPopuli-AA; Cohere 03-2026 on LibriSpeech clean and E22);
add the URGENT and Monsoon pairs and one multilingual zh pair the same way, into
`work.nosync/eval/selftest/` (a few MB; not committed, since they carry the datasets' texts). `ctk.eval.score --selftest` must reproduce `ins`, `del` and
`sub` exactly on all of them. (The prototype scorer with transformers' Whisper normalizer does
not: it gives Parakeet 1.92% on test-clean where the leaderboard has 1.45%, which is why the
leaderboard normalizer is vendored rather than approximated.)

### 3.3 Metrics against ground truth

Per set: corpus error rate = (S + D + I) / reference tokens, with S, D, I listed. Aggregates as
the publishers do: OASR "Avg (6)" and, with SPGISpeech, "Avg (7)" = unweighted mean of the set
rates; FLEURS = unweighted mean of the 14 language rates; LibriSpeech clean and other separately.
HushBench: share of the 659 headline clips (and of the 950) whose output, after removing caption
tags, still contains a word (the dataset's own rule; Cohere reports 0.61% for Nano).

### 3.4 Metrics against the reference

The reference system is `ctk.reference` (PyTorch float32, eager attention, CPU) on the same
manifest, mode and language setting.

- **Token identity**: share of utterances whose token ids are equal in every chunk; also
  normalized-text identity. Wilson 95% interval.
- **WER against the reference** ("WERR"): the scorer of 3.2 with the reference's transcript as
  the target text. Bootstrap interval.
- **Where the flips are**: for each differing utterance, the first differing chunk and step, and
  the reference's top-1 minus top-2 logit gap at that step (both runs share the prefix up to it,
  so the reference's gap is the right one). Bins `<0.01`, `0.01-0.1`, `0.1-0.3`, `0.3-0.5`,
  `>=0.5`. The float16 decoder on the CPU has a logit error of up to 0.27 (docs/swift-runtime.md),
  so a flip at a gap of 0.5 or more cannot come from that rounding: it is an **unexplained flip**
  and goes to `ctk.dump_reference --manifest … --ids …` and `ctk-parity check` stage by stage.
  The threshold is per variant: twice that variant's measured maximum logit error on the bundled
  cases (`ctk-parity check` reports it).
- **Paired ground-truth difference** of the variant against the reference (3.5), which is the
  number a reader cares about.

### 3.5 Confidence intervals and paired tests

Implemented and run in the prototype (`proto/evalproto.py`, functions `bootstrap_ci` and
`paired_comparison`):

- Interval of a rate: percentile bootstrap, 10,000 replications, seed 20261209, resampling the
  group named in 1.3 (speaker, meeting, session, sentence id), not single utterances, because
  errors within a group are correlated.
- Aggregates over sets or languages: stratified bootstrap (resample within each set, keep its
  size, recompute the unweighted mean).
- "Is B worse than A" on the same utterances and targets: paired bootstrap of
  delta = rate(B) - rate(A) (Bisani and Ney 2004), reported as the delta with its 95% interval;
  plus a sign-flip permutation test on the per-group error differences (two-sided p), and the
  counts of groups made better and worse.
- Decisions: **worse** if the lower 95% bound of delta is above 0; **non-inferior** if the upper
  95% bound is below the margin m. Margins for a release variant against the reference (or a
  quantized variant against the float16 one): m = 0.10 pp absolute on the English OASR average
  plus LibriSpeech (pooled, stratified), m = 0.15 pp on the FLEURS macro average, m = one clip
  (exact McNemar on the 659 clips) on HushBench. Per set and per language: report the interval;
  a single set only fails the release if it is "worse" after Holm correction over the sets.
- Identity rates: Wilson interval; between two variants on the same utterances, exact McNemar on
  "differs from the reference".

### 3.6 How many utterances: evidence

Power analysis on real pairs of "same model, other runtime or precision", from the leaderboard's
per-utterance predictions (`stats/power_leaderboard.py`, output `stats/power_leaderboard.txt`;
prototype normalizer, so the absolute WERs are not the leaderboard's, the differences are
meaningful). MDE = minimum detectable difference of WER on ground truth at alpha 0.05 two-sided
and power 0.8, from the per-utterance standard deviation of the paired difference.

| Pair | Set | n | Utterances that differ | WER of B with A as target | WER A / B | Delta (95% CI) | MDE at n / 500 / 1,000 / 2,000 |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| Parakeet NeMo vs fast-gpu-asr runtime | LS test-clean | 2,620 | 4.4% | 0.29% | 1.92 / 1.84 | -0.08 (-0.13, -0.03) | 0.07 / 0.16 / 0.11 / 0.08 |
| same | LS test-other | 2,939 | 7.4% | 0.55% | 3.58 / 3.52 | -0.06 (-0.12, +0.00) | 0.09 / 0.21 / 0.15 / 0.11 |
| same | VoxPopuli-AA | 628 | 8.9% | 0.53% | 3.35 / 3.21 | -0.14 (-0.52, +0.09) | 0.47 / 0.53 / 0.38 / 0.27 |
| Nemotron-30B vs its FP8 | URGENT2024 | 1,000 | 18.1% | 2.94% | 11.22 / 11.08 | -0.13 (-0.37, +0.10) | 0.35 / 0.49 / 0.35 / 0.25 |
| same | VoxPopuli-AA | 628 | 7.2% | 0.35% | 2.05 / 1.91 | -0.15 (-0.25, -0.04) | 0.15 / 0.16 / 0.12 / 0.08 |

What follows from it:

- A port of the same weights changes the text of 4 to 9% of clean English utterances and 18% of
  noisy ones without being worse; our float16 rate on FLEURS (1 to 2 of 56, docs/swift-runtime.md)
  is consistent with that. Identity is therefore a diagnostic and a regression signal (a jump
  between builds means something changed), not a pass/fail target.
- To estimate a differing rate near 3% to within about +-0.75 pp needs about 2,000 utterances
  (Wilson): the quick tier. To within +-0.2 pp: the release tier.
- A per-set ground-truth difference of 0.1 pp needs about 2,000 to 3,000 clean utterances; noisy
  sets need several thousand. The pooled English release set (about 36,000 utterances) detects
  about 0.03 to 0.05 pp, so the 0.10 pp margin is testable; the quick tier (about 1,300 English
  utterances) detects about 0.15 to 0.35 pp, enough to catch a broken build, not a subtle loss.

### 3.7 Prototype results on the bundled clips

`proto/exp1_bundled28.py` on the three reference runs (`proto/results/`, Nano, PyTorch):
verbatim with language given vs auto: 27/28 token-identical, WER against the reference 0.00% on
the 11 word languages and CER 0.85% on zh/ja/ko (the Chinese digits clip); clean vs verbatim:
27/28 token-identical, 28/28 equal after normalization. Ground truth (macro 12.2%) is not
meaningful on these clips (1.2).

## 4. Speed and memory protocol (Mac)

### 4.1 Conditions, recorded in every result header

Chip and model identifier (`sysctl hw.model`), macOS build, power source and Low Power Mode
(`pmset -g`, `pmset -g therm`), 1-minute load average before and after (`getloadavg`), thermal
state (`ProcessInfo.thermalState`), build configuration and git commit, compute units. A run is
**quiet** if the load average is below 1.5 at the start and no other heavy job runs (AGENTS.md);
results from a busy machine are labelled "indicative". Run under `caffeinate -dimsu`, on AC power.
Variants are interleaved (A, B, A, B) and every number is from two rounds.

### 4.2 Sets

- `bundled28` (488.4 s, 28 clips of 10 to 26 s): per-clip latency and continuity with the
  numbers in docs/swift-runtime.md.
- `ls-clean` quick (250 utterances, mean 7.4 s): dictation-length clips; p50/p90/p99 latency.
- `ted-lf` (11 talks, about 2.5 h; 2 talks on the quick tier): long-form throughput, the analogue
  of coder543's 18-minute speech, FluidAudio's 147 s file and DreamFoundries' 27 minutes.
- The 84.22 s long clip (`work.nosync/reference/long/long_en_90s.wav`): chunking path.

### 4.3 Phases

1. **Cold compile**: run `python -m ctk.clean` and remove this variant's entry from the Swift
   compiled-model cache (`CompiledModelCache.defaultDirectory`), then one fresh process
   (`transcribekit-cli` on one clip, `/usr/bin/time -l`): compile time, load time (includes
   Neural Engine compilation), first transcription. Three repetitions, each from cold.
2. **Warm process start**: cached compiled model, new process, one clip: load + warm-up and first
   transcription. Five repetitions. This is what an app pays at launch.
3. **Steady state**: one process, warm-up clip, then five passes over the set; report the median
   pass and the fastest, per stage (audio loading, features, encoder, CrossKV, decoding,
   detokenization), ms per decoder step, encoder ms per 35 s window, tokens per second.

Primary number: **RTFx = audio seconds / total processing seconds**, single stream, model load
excluded, audio decoding included (as `TranscriptionTimings.total`); also without audio decoding,
and RTF = 1/RTFx for continuity with earlier reports. Batched throughput (several chunks in
flight) is a separate column if and when the runtime supports it (coder543 reports both).

### 4.4 Memory

- Peak physical footprint of the process (`ledger_phys_footprint_peak` via `task_info`, already in
  `ProcessMemory.physicalFootprint()`; equals `/usr/bin/time -l`'s "peak memory footprint"):
  after load and after the passes. This is what Xcode's gauge and the iOS jetsam limit count.
- Memory outside the process footprint (Neural Engine and GPU buffers, compiler daemons): sample
  system-wide wired plus compressed pages (`host_statistics64`, `vm_statistics64`) at 2 Hz on a
  background thread, as WhisperKit's regression tests do at 1 Hz
  (`work.nosync/src/argmax-oss-swift/Tests/WhisperKitTests/RegressionTests.swift` lines 244-260),
  and report the maximum rise over a 10 s baseline taken before loading. Whether Neural Engine
  weights show up there is UNVERIFIED (report 16 left it open); cross-check once with
  `footprint -p <pid>` and `footprint -p aned` (both tools present) before and after load.
- Model size on disk (compiled `.mlmodelc` folders), and resident size of mapped weights from
  `footprint -v` once per variant.

### 4.5 Energy

`sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 500 -o <file>` around a steady
pass (the owner runs it; the tools cannot use sudo), minus a 60 s idle baseline: joules per hour
of audio, split by CPU, GPU and Neural Engine. On iPhone see 5.5. Energy is not published by any
port (report 15, "what none of them does well"), so this is a differentiator, labelled as
measured on one machine.

### 4.6 What lines up with whom

| Publisher | Their metric | Ours to compare |
| --- | --- | --- |
| Open ASR Leaderboard | WER with their normalizer and kaldialign; RTFx = total audio / total inference time, batched on an H200 | WER: identical method (self-tested). RTFx: not comparable (batched datacenter GPU); do not put in one column |
| Cohere card | WER verbatim, language auto, own normalizer; FLEURS macro with CER for zh/ja/ko | OASR sets: identical; FLEURS: same convention plus the calibrated normalizer offset |
| simicvm | Avg of the 7 sets over 69,985 clips; pooled RTFx over 164 h | needs SPGISpeech (stream); pooled RTFx over R |
| coder543 | medians of 3 warm runs on an 18 min speech, single lane and 16 lanes; 20 s clip latency | TED-LF steady state; `bundled28` 20 to 26 s clips |
| FluidAudio | per-window encoder ms, ms per token, whole-file RTFx; footprint | stage timings; peak footprint |
| DreamFoundries (iPhone) | 27 min of real recordings, on charge, ms per window and token | iPhone protocol, 2 TED talks |
| WhisperKit | XCTest on device, `librispeech-10mins` and `earnings22-10mins`, memory, battery and thermal sampled each second, tokens-per-second floor | iPhone protocol; same 1 Hz sampling |

## 5. iPhone protocol

### 5.1 The app

`Apps/CTKBench`: an iOS app target with no UI beyond a progress label, linking
`TranscribeKit` and `ParityKit` (the manifest and result code and the bench loop live in
ParityKit, shared with `ctk-parity`, so the Mac and the phone run the same code). It reads its
command-line arguments (`CommandLine.arguments`, passed by `devicectl device process launch`),
works in its own Documents folder, sets `UIApplication.shared.isIdleTimerDisabled = true` (the
Neural Engine does not run while an app is in the background: PageEcho, report 15), writes the
result JSON Lines file, and exits. The existing demo app (`Apps/TranscribeDemo`) stays a demo.

### 5.2 Commands

```sh
UDID=$(xcrun devicectl list devices --json-output - | …)   # the paired iPhone 16 Pro Max (iPhone17,2)
DD="$HOME/Library/Caches/TranscribeKit/DerivedData"
xcodebuild -project Apps/CTKBench/CTKBench.xcodeproj -scheme CTKBench -configuration Release \
  -destination "platform=iOS,id=$UDID" -derivedDataPath "$DD" -allowProvisioningUpdates build
xcrun devicectl device install app --device "$UDID" "$DD/Build/Products/Release-iphoneos/CTKBench.app"
BID=<bundle id of CTKBench>
# models (compiled .mlmodelc folders), manifests and audio into the app's container
xcrun devicectl device copy to --device "$UDID" --domain-type appDataContainer --domain-identifier "$BID" \
  --source work.nosync/eval/device/nano-fp16 --destination Documents/models/nano-fp16
xcrun devicectl device copy to --device "$UDID" --domain-type appDataContainer --domain-identifier "$BID" \
  --source work.nosync/eval/device/speed-ios --destination Documents/sets/speed-ios
# run (blocks until the app exits; stdout bridged to this terminal)
xcrun devicectl device process launch --device "$UDID" --terminate-existing --console "$BID" -- \
  bench --manifest Documents/sets/speed-ios/manifest.jsonl --model-dir Documents/models/nano-fp16 \
  --repeats 5 --out Documents/results/nano-fp16.speed-ios.jsonl
xcrun devicectl device copy from --device "$UDID" --domain-type appDataContainer --domain-identifier "$BID" \
  --source Documents/results/nano-fp16.speed-ios.jsonl --destination work.nosync/eval/results/iphone16pm/
```

The `devicectl` subcommands and flags above are from the installed Xcode 27.2's own help
(`tooling/devicectl_*.txt`: `copy to/from` take `--domain-type appDataContainer` and
`--domain-identifier`; `process launch` takes `--terminate-existing`, `--console` and the app's
arguments after the bundle id). Not yet run end to end: the phone showed as "unavailable" in
`devicectl list devices` today, and signing needs the owner's team (UNVERIFIED until then).

### 5.3 Thermal and power control

- Before each pass, wait until `ProcessInfo.thermalState == .nominal` (poll every 10 s, up to
  10 min, else record and continue); record the state with every utterance and every 1 s (as
  WhisperKit); a pass that reaches `.serious` is marked and repeated after a 5 min cool-down.
- On charge, battery above 50%, Low Power Mode off (record `isLowPowerModeEnabled`, battery level
  and state), screen on, app in front, case off, room temperature noted. Five minutes idle
  between variants.
- A sustained run (2 TED talks, about 25 min) per variant to show throttling over time: RTFx per
  minute.

### 5.4 What is measured, and what is comparable with the Mac

- The same three phases as 4.3 (cold first load after install, which includes Neural Engine
  compilation; warm launch; steady state), the same stage timings, RTFx, ms per token, encoder ms
  per window, peak physical footprint, plus `os_proc_available_memory()` at its minimum (how close
  to the jetsam limit).
- Comparable with the Mac: per-stage ms and RTFx for the **same compute-unit setting**; footprint.
  Not directly comparable: the defaults differ (iOS encoder on the Neural Engine, macOS on the
  GPU), and energy methods differ.
- Accuracy on the device: run the quick FLEURS and LibriSpeech subsets on the phone and compare
  token ids with the Mac run of the same variant and units ("device-identical rate"; coder543
  claims identical tokens across devices). Any difference is listed with its reference gap.

### 5.5 Energy on iPhone

Instruments' Power Profiler (`xcrun xctrace record --template "Power Profiler" --device "$UDID"
--attach CTKBench --time-limit 120s --output <file>.trace`; the template exists in this Xcode,
`tooling/xctrace_templates.txt`; recording from a device is UNVERIFIED). Fallback: battery level
drop over a 30 min loop off charge (1% resolution; coarse, label it so).

## 6. Harness: commands and file formats to add

### 6.1 Layout

```
conversion/ctk/eval/              new package (Python)
  __init__.py
  datasets.py                     the registry of section 1.2: key -> repo, revision, files, config/split,
                                  text field, id field, group rule, language(s), license, tier sizes
  prepare.py                      python -m ctk.eval.prepare
  formats.py                      manifest and result readers/writers, resume, header checks
  normalizers/                    vendored from open_asr_leaderboard @ 5c801ba (+ NOTICE)
  score.py                        python -m ctk.eval.score  (also --selftest)
  compare.py                      python -m ctk.eval.compare
  stats.py                        bootstrap, paired tests, Wilson (from proto/evalproto.py)
  report.py                       python -m ctk.eval.report -> Markdown tables for the README
conversion/ctk/reference.py       + --manifest/--out/--resume (a third mode beside the clips and --audio)
conversion/ctk/dump_reference.py  + --manifest/--ids (parity dumps for chosen eval utterances)
Sources/ParityKit/                + EvalManifest.swift, EvalResults.swift, SystemSnapshot.swift, BenchRunner.swift
Sources/ctk-parity/CTKParity.swift + subcommand `transcribe`; `bench` gains --manifest/--json/--cold
Apps/CTKBench/                    the iOS app of section 5
work.nosync/eval/                 manifests/, audio/<set>/, results/<variant>/, scores/ (not in git)
```

### 6.2 Commands

```sh
PY=work.nosync/venv/bin/python; SPM="$HOME/Library/Caches/TranscribeKit/spm"

# 1. Manifests and audio (idempotent; checks sha256 of what exists)
$PY -m ctk.eval.prepare --set fleurs14 --tier quick            # also: release | full
$PY -m ctk.eval.prepare --set oasr-spgi --tier release --stream --run "<command template>"   # streamed sets

# 2. Reference, once per model revision (resumable; --keep-margins stores the top-two gap per step)
HF_HUB_OFFLINE=1 $PY -m ctk.reference --model nano --manifest work.nosync/eval/manifests/fleurs14-q.jsonl \
  --mode verbatim --out work.nosync/eval/results/nano-reference-fp32/fleurs14-q.verbatim.given.jsonl --resume
#    (--detect-language for the "auto" setting; --threads N)

# 3. A Swift variant on the same manifest (same result format)
"$SPM/release/ctk-parity" transcribe --model-dir work.nosync/coreml/nano-fp16 \
  --manifest work.nosync/eval/manifests/fleurs14-q.jsonl --mode verbatim --language given \
  --out work.nosync/eval/results/nano-fp16/default/fleurs14-q.verbatim.given.jsonl --resume [--units ...]

# 4. Scores (once, in Python)
$PY -m ctk.eval.score --selftest
$PY -m ctk.eval.score --manifest M --results R --target truth --json S.json [--markdown S.md]
$PY -m ctk.eval.score --manifest M --results R --target work.nosync/eval/results/nano-reference-fp32/<same name>
$PY -m ctk.eval.compare --manifest M --a RA --b RB --target truth --margin 0.10
$PY -m ctk.eval.report --scores work.nosync/eval/scores --out work.nosync/eval/report.md

# 5. A flip to investigate: make parity dumps for it and check stage by stage
HF_HUB_OFFLINE=1 $PY -m ctk.dump_reference --model nano --manifest M --ids <id>[,<id>] --mode verbatim
"$SPM/release/ctk-parity" check --model-dir work.nosync/coreml/nano-fp16 --parity-dir work.nosync/parity/nano-eval

# 6. Speed (section 4)
"$SPM/release/ctk-parity" bench --model-dir D --manifest work.nosync/eval/manifests/ted-lf-q.jsonl \
  --repeats 5 --json work.nosync/eval/results/<variant>/<units>/ted-lf-q.speed.jsonl [--cold]
```

`python -m ctk.clean` after every batch of Python Core ML loads, as AGENTS.md requires. No Python
Core ML runner is proposed: every Core ML variant is evaluated through the Swift runtime (the
product), which also avoids a third implementation of the decoding loop and the per-load cache
growth that `.mlpackage` loads from Python cause (AGENTS.md "Disk space").

### 6.3 Manifest format (JSON Lines, UTF-8, `work.nosync/eval/manifests/<set>-<tier>.jsonl`)

Line 1, the header:

```json
{"type": "manifest", "format_version": 1, "name": "fleurs14-q", "set": "fleurs14",
 "source": {"repo": "google/fleurs", "revision": "70bb2e84b976b7e960aa89f1c648e09c59f894dd",
            "configs": ["ar_eg", "..."], "split": "test", "text_field": "raw_transcription"},
 "license": "CC-BY-4.0",
 "subset": {"tier": "quick", "rule": "sha256-rank", "salt": "ctk-eval-v1", "per_stratum": 50, "stratum": "language"},
 "audio_root": "../audio/fleurs14", "sample_rate": 16000,
 "scoring": {"normalizer": "oasr-ml@5c801ba", "unit": "word", "cer_languages": ["zh", "ja", "ko"],
             "group": "sentence", "merge": null},
 "num_utterances": 700, "total_duration_s": 8312.4, "created_by": "ctk.eval.prepare 1"}
```

Then one line per utterance:

```json
{"type": "utterance", "id": "en_us/1671/12784232275162817860.wav", "audio": "en_us/12784232275162817860.wav",
 "sha256": "…", "num_samples": 160320, "duration_s": 10.02, "language": "en",
 "text": "<ground truth, raw, as published>", "group": "en_us/1671",
 "parent_id": null, "chunk_index": null, "tags": {"gender": "MALE"}}
```

Rules: `audio` is relative to `audio_root`, 16 kHz mono (FLAC or WAV); `sha256` of the file;
`num_samples` as decoded (the dither is seeded with it); `text` is never normalized in the
manifest; for E22 chunks `parent_id` and `chunk_index` are set and `text` is the session's text;
HushBench rows have `text: ""` and `tags.category`. The bundled-clip manifest
(`proto/make_bundled_manifest.py`) keeps its extra `expected` field (Cohere's transcripts per mode)
and renames its `reference` field to `text`.

### 6.4 Result format (JSON Lines, append-only, one file per variant x manifest x mode x language)

Header:

```json
{"type": "run", "format_version": 1,
 "system": {"kind": "reference|swift", "variant": "nano-fp16", "model": "nano", "precision": "fp16",
            "source_revision": "5c711e69…", "model_dir_digest": "<sha256 over config.json and package manifests>",
            "units": "encoder=gpu,crosskv=gpu,decoder=cpu", "runtime": "TranscribeKit <git commit>",
            "torch_threads": null},
 "decoding": {"mode": "verbatim", "language": "given", "dither": 1e-05, "max_tokens_per_chunk": null},
 "manifest": {"name": "fleurs14-q", "sha256": "<of the manifest file>"},
 "host": {"model": "<sysctl hw.model>", "chip": "Apple M5 Pro", "os": "macOS 27.2.1 (…)", "power": "AC",
          "low_power_mode": false, "thermal_state": "nominal", "load_avg_1m": 0.8, "quiet": true},
 "timing": {"compile_s": 0.0, "load_s": 1.13, "warmup_s": 0.21},
 "started_at": "2026-12-10T10:00:00-06:00"}
```

One line per utterance:

```json
{"type": "result", "id": "…", "language": "en", "language_detected": null,
 "text": "<joined text as returned>",
 "chunks": [{"start": 0, "end": 160320, "token_ids": [4267, …], "ended_with_eos": true,
             "margins": [3.21, 0.034, …]}],
 "timing": {"audio_loading_s": 0.001, "features_s": 0.005, "encoder_s": 0.051, "crosskv_s": 0.003,
            "decoding_s": 0.152, "detokenization_s": 0.0001, "total_s": 0.213,
            "decoder_steps": 59, "generated_tokens": 58},
 "memory": {"footprint_bytes": 311000000, "footprint_peak_bytes": 323000000},
 "thermal_state": "nominal", "error": null}
```

`token_ids` exclude the prompt and the end-of-text token (as `ChunkTranscription.tokenIDs`;
the prototype included EOS and is to be changed); `margins` (reference only, with
`--keep-margins`) holds the top-1 minus top-2 logit gap of every generated step including the
end-of-text step, rounded to 1e-4, computed from `run_chunk(..., keep_logits=True)` and then
dropped (logits are not stored). Last line: `{"type": "summary", "utterances": …, "errors": …,
"audio_s": …, "wall_s": …, "footprint_peak_bytes": …, "finished_at": …}`. Speed runs (`bench
--json`) write the same result lines per pass with `"pass": k` and a summary per pass.

`--resume` reads the existing file, refuses if the header's `system`, `decoding` or
`manifest.sha256` differ, and skips ids already present. Interrupted reference runs over thousands
of utterances therefore lose at most one utterance.

### 6.5 Score format (`work.nosync/eval/scores/*.json`)

```json
{"type": "score", "manifest": "fleurs14-q", "results": "<path>", "target": "truth|reference:<path>",
 "normalizer": "oasr-ml@5c801ba", "text_field": "raw_transcription",
 "sets": {"fleurs14/en": {"unit": "word", "n": 50, "ref_tokens": 1102, "sub": 21, "del": 9, "ins": 6,
                          "rate": 0.0327, "ci95": [0.022, 0.045]}, "…": {}},
 "aggregate": {"macro": 0.0451, "ci95": [0.041, 0.049]},
 "identity": {"n": 700, "tokens_equal": 683, "text_equal": 684, "normalized_equal": 690, "rate_ci95": [0.962, 0.985]},
 "flips": {"bins": {"<0.01": 7, "0.01-0.1": 6, "0.1-0.3": 4, "0.3-0.5": 0, ">=0.5": 0},
           "unexplained": []}}
```

`compare` writes `{"type": "comparison", "a": …, "b": …, "target": …, "delta": …, "delta_ci95":
[…], "p_permutation": …, "groups_better": …, "groups_worse": …, "margin": 0.001, "verdict":
"non-inferior|inconclusive|worse"}` per set and for each aggregate.

## 7. Regression gates

| Gate | When | What | Pass |
| --- | --- | --- | --- |
| G0 | every change | `swift test`; `pytest conversion/tests`; `ctk-parity check` on `nano-fp32` and `nano-fp16` (57 cases: 28 clips x 2 modes + the long clip); `ctk.eval.score --selftest` (offline, saved leaderboard files) | fp32: 57/57 tokens equal; fp16: token differences only where the reference gap is below the contract's threshold (contract section 7, pending its decision on 0.01 vs the measured logit error); selftest exact |
| G1 | any change to conversion, numerics, quantization or the decoding loop; each new variant | quick tier (Q), primary configuration, plus clean mode on Q; reference outputs cached | no unexplained flips; identity rate not lower than the previous build's beyond its Wilson interval; ground truth not "worse" (3.5) on the pooled English and FLEURS aggregates; HushBench Q no new clip with words |
| G2 | before a release, per shipped variant (Nano and 2B; fp16 and each quantized) | release tier R (2B reference on `R2B`), card-comparable configuration, SPGISpeech stream if the 7-set average is published; speed protocol on a quiet Mac; iPhone protocol; long-form | non-inferior at the margins of 3.5; no unexplained flips; numbers written to the README tables with their intervals and conditions |

The same gates run for 2B against `work.nosync/parity/2b` (its smallest reference gaps, 0.0035 and
0.0036 on the Japanese clip, docs/reference-results.md, are the expected near-tie flips).

## 8. What could not be verified

- How the leaderboard ran Cohere Transcribe 2 (mode, prompt): `run_eval.py` at `5c801ba` only
  shows the 03-2026 call (`punctuation=False`, `language="en"`), and the bucket holds no 2.0
  predictions. The card's OASR numbers are "the leaderboards' published results".
- Cohere's multilingual normalizer and which FLEURS text column it scored: not public; handled by
  the calibration in 3.1.
- The URGENT2024 license (the dataset card states none); GigaSpeech and SPGISpeech terms
  (non-commercial research) were not re-read; Rev16's license.
- The licenses of `num2words`, `opencc` and `wetext`.
- AMI SDM test duration (about 9 h assumed); the audio formats of Earnings-21 (not probed).
- That parquet row groups are small enough to fetch only the quick subset; the plan assumes whole
  shards are read (network cost, not disk).
- Whether Neural Engine and GPU memory appear in system wired memory; energy on the iPhone through
  `xctrace`; the whole iPhone command sequence (phone unavailable today; signing needs the owner).
- 2B Swift speed (not measured yet), so the 2B time budget for Swift runs is an estimate.
- Quiet-machine reference speed: all speeds above were measured with other jobs running.

## Work log

- 2026-12-09 19:30 to 19:40 (first researcher): read the project documents, the Nano card and
  the technical report; cloned `open_asr_leaderboard` at `5c801ba`; saved Hub metadata
  (`hub/`), FLEURS statistics (`stats/fleurs_stats.txt`: 9,911 clips, 32.73 h), leaderboard
  per-utterance predictions and score files (`leaderboard_manifests/`); wrote the manifest and
  result prototypes and ran the reference on the bundled clips (`proto/`).
- 2026-12-10 10:00 (second researcher): verified the prototypes and their outputs; HEAD checks
  of every proposed data file at its pinned revision; 2 MB range reads to identify audio formats;
  datasets-server first rows for columns; downloaded samples (E22 manifest, one chunk, the parent
  transcripts, HushBench `clips.csv`, `holdout.csv`, one clip: `samples/`); found the missing
  TED-LIUM files in the leaderboard's long-form repo, the E22 per-session scoring, the non-16 kHz
  sets; checked AVAudioFile against soundfile on FLAC, float32 and float64 WAV (identical with a
  read loop; a single read of float32 WAV is short); ran the power analysis
  (`stats/power_leaderboard.py`); read WhisperKit's regression tests and the installed Xcode's
  `devicectl` and `xctrace` help.
