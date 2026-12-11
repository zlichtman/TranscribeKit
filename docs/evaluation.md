# Evaluation harness and accuracy numbers

The harness specified in [`research/17-evaluation-plan.md`](research/17-evaluation-plan.md) (the
specification; formats in its section 6): one manifest format and one result format, written by
the PyTorch reference (`python -m ctk.reference --manifest`) and by the Swift runtime
(`ctk-parity transcribe`), scored once in Python (`python -m ctk.eval.score`) with the Open ASR
Leaderboard's own normalizers, with bootstrap intervals and paired tests. Phase 2 ran it on the
quick tier of public test sets.

## Result

Quick tier, 2026-12-10/11, M5 Pro: 1,817 utterances, 5.3 h of audio (LibriSpeech test-clean and
test-other 250 each, AMI-Cleaned 150, Earnings-22 2 sessions = 117 chunks, Monsoon en-IN 150,
VoxPopuli-Cleaned-AA 100, FLEURS 14 languages x 50, HushBench 100 no-voice clips). Verbatim mode,
language given, unless stated.

- **No variant is worse than its reference.** Every variant is non-inferior to its PyTorch
  reference on ground truth at the plan's margins (0.10 pp on the six English sets pooled and
  macro, 0.15 pp on the FLEURS macro), for both models, all four builds and both decoder
  settings. No set is worse after Holm correction.
- **No unexplained flip.** The float32 builds give the reference's tokens on every utterance
  except where a runtime guard acted (2 of 1,817 for Nano, 0 for 2B). Every float16 token
  difference is at a step where the reference's own top two tokens were within 0.0001 to 0.04 of
  each other, far below the variant's threshold (twice its measured logit error), and in every
  case our token is the reference's runner-up. So no flip needed a parity-dump investigation;
  the dump path itself was exercised on the bundled clips in phase 1.
- **The runtime's guards matter on real speech.** On one AMI utterance the Nano reference loops
  ("Bad Bad Bad ..." for 306 tokens) and on one HushBench music clip ("again, again, ...") for
  506; the Swift repetition stop ends both. That alone moves the Nano AMI word error rate from
  16.87% (reference) to 8.34% (every Nano build). With the guards off, `nano-fp32` reproduces the
  reference on all 1,117 English and HushBench utterances, the loops included.
- **Word error rates** (each variant within 0.05 pp of its reference on every set but Nano's AMI
  above; 95% intervals in the tables below): Nano 1.09% LibriSpeech clean, 2.55% other, 4.6% on the four
  public Open ASR Leaderboard sets we may fetch (macro), 4.25% FLEURS macro; 2B 0.99%, 2.13%,
  3.6% and 2.96%. HushBench: Nano writes words on 1 of 100 no-voice clips, 2B on 0.
- **Against Cohere's card** (settings differ: language given vs detected, 50 to 250 utterances per
  set vs whole sets): every card value for AMI, Earnings-22, Monsoon, VoxPopuli and the FLEURS
  macro lies inside our 95% interval (Earnings-22 Nano 5.05-5.07 vs 5.05; FLEURS Nano 4.25 vs 4.51,
  2B 2.96 vs 2.99, and 2.99 exactly with language detection, as Cohere runs it). Arabic
  and Korean on FLEURS are far above the card (Nano 10.7 vs 4.4, 6.8 vs 2.7) because of the
  ground-truth text, not the models: the Arabic references carry diacritics the models do not
  write, and the Korean references carry English glosses in parentheses. Removing those gives
  5.5 and 3.5 (Nano), 4.4 and 2.6 (2B).

## Contract changes needed

None.

## Status

2026-12-11.

- Phase 1 (the harness): done on 2026-12-10, committed as `082b826`. Its record is kept below.
- Phase 2 (quick tier): done. The repository owner approved the list of downloads first. Every
  set on it was fetched at its pinned revision without a token; nothing else was fetched.
  The runs that finished: the Nano and 2B references and all four variants on the whole quick tier
  in verbatim mode with the language given; `nano-fp16` and `2b-fp16` with the decoder on the CPU;
  `nano-fp32` and `nano-fp16` with the guards off (English sets and HushBench); Nano reference and
  both Nano variants in clean mode on the whole tier; the references and the recommended-units
  variants of both models with language detection on FLEURS.

## Phase 2: the quick tier

### What was downloaded and kept

`python -m ctk.eval.prepare --set <key> --tier quick --allow-download`, one set at a time, the
small VoxPopuli set first, checked before the rest (formats, counts, sample counts against the
decoded files, SHA-256, and texts and durations against the leaderboard's own saved prediction
files for the same ids, which match exactly for LibriSpeech, Earnings-22 and VoxPopuli). Bytes read
are what `prepare` reported; nothing but the selected utterances was written.

| Set | Source @ revision | Read over HTTPS | Kept | Utterances, audio | Stored as |
| --- | --- | ---: | ---: | --- | --- |
| `ls-clean` | `hf-audio/open-asr-leaderboard` @ `de79e57a` | 0.35 GB | 35 MB | 250, 0.52 h, 40 speakers | FLAC 16 kHz as shipped |
| `ls-other` | same | 0.33 GB | 31 MB | 250, 0.46 h, 33 speakers | FLAC 16 kHz as shipped |
| `oasr-ami` | same, `ami_cleaned` (3 shards) | 1.85 GB | 37 MB | 150, 0.16 h, 16 meetings | WAV float32 16 kHz as shipped |
| `oasr-voxpopuli` | same, `voxpopuli_cleaned_aa` | 0.38 GB | 70 MB | 100, 0.30 h, 84 plenary sessions | WAV float32 16 kHz as shipped |
| `oasr-e22` | `ArtificialAnalysis/Earnings22-Cleaned-AA-chunked` @ `27f7d005` + transcripts from `ArtificialAnalysis/Earnings22-Cleaned-AA` @ `5999936e` | 0.07 GB | 75 MB | 2 sessions, 117 chunks, 0.65 h | WAV PCM16 16 kHz as shipped |
| `oasr-monsoon` | `VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN` @ `bc1da7b4` (4 shards) | 1.57 GB | 90 MB | 150, 0.39 h, 146 speakers | resampled 44.1 to 16 kHz with the reference's loader, float32 WAV |
| `fleurs14` | `google/fleurs` @ `70bb2e84` (14 TSVs, 14 audio tars) | 5.91 GB | 533 MB | 14 x 50, 2.31 h | WAV float32 16 kHz as shipped |
| `hush` | `udgamlabs/hush-bench` @ `f8785d3e` (2 CSVs, 100 clips) | 0.06 GB | 57 MB | 100 of the 659 no-voice clips, 0.49 h | WAV PCM16 16 kHz as shipped |
| **Total** | | **10.52 GB** | **0.93 GB** | 1,817, 5.28 h | |

No source asked for a login, an agreement or a token. Not fetched: GigaSpeech, URGENT2024,
SPGISpeech, TED-LIUM, and the leaderboard's prediction files for more self-test pairs (not covered
by the approval). One change after looking at the data: the VoxPopuli bootstrap group is the
plenary session (id up to the first `_`); the plan's rule (up to the second `_`) names a single
speech, 87 groups for 100 utterances. The manifest was rewritten with the new groups before any
run (no new download).

### Ground truth, verbatim, language given

WER % (CER % for zh, ja, ko) with 95% bootstrap intervals over the groups (speaker, meeting,
session, sentence). "OASR 4 sets" is the unweighted mean of AMI, Earnings-22, Monsoon and
VoxPopuli: the four of the leaderboard's seven public sets this round may fetch, so it is not the
card's "Avg (7)". Earnings-22 is scored per session (2 units), as the leaderboard does.

#### Headline (quick tier, quick.verbatim.given)

| System | LibriSpeech clean | LibriSpeech other | OASR 4 sets, macro | FLEURS 14, macro | HushBench, clips with words |
|---|---|---|---|---|---|
| Nano, PyTorch reference (fp32, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 6.75 (3.99-11.88) | 4.25 (3.73-4.77) | 1 of 100 |
| nano-fp32 (GPU, GPU, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 4.62 (3.96-5.21) | 4.25 (3.73-4.77) | 1 of 100 |
| nano-fp16 (GPU, NE, NE) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 4.61 (3.96-5.21) | 4.26 (3.74-4.78) | 1 of 100 |
| nano-fp16 (GPU, GPU, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 4.61 (3.94-5.20) | 4.26 (3.74-4.78) | 1 of 100 |
| nano-fp32, guards off | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 6.75 (3.99-11.88) | - | 1 of 100 |
| nano-fp16 (GPU, NE, NE), guards off | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 6.75 (3.99-11.88) | - | 1 of 100 |
| 2B, PyTorch reference (fp32, CPU) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 3.63 (3.07-4.11) | 2.96 (2.49-3.43) | 0 of 100 |
| 2b-fp32 (GPU, GPU, CPU) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 3.63 (3.07-4.11) | 2.96 (2.49-3.43) | 0 of 100 |
| 2b-fp16 (GPU, NE, NE) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 3.62 (3.07-4.09) | 2.96 (2.49-3.43) | 0 of 100 |
| 2b-fp16 (GPU, GPU, CPU) | 0.99 (0.66-1.36) | 2.15 (1.54-3.02) | 3.64 (3.08-4.12) | 2.96 (2.49-3.43) | 0 of 100 |

#### Per set, against ground truth (WER %, 95% interval)

| System | ls-clean | ls-other | oasr-ami | oasr-e22 | oasr-monsoon | oasr-voxpopuli | English 6, pooled |
|---|---|---|---|---|---|---|---|
| Nano, PyTorch reference (fp32, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 16.87 (6.37-37.71) | 5.07 (3.95-5.79) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 3.88 (2.79-5.42) |
| nano-fp32 (GPU, GPU, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.33-10.35) | 5.07 (3.95-5.79) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 3.26 (2.73-3.74) |
| nano-fp16 (GPU, NE, NE) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.33-10.35) | 5.05 (3.95-5.76) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 3.26 (2.73-3.73) |
| nano-fp16 (GPU, GPU, CPU) | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 8.34 (6.33-10.35) | 5.02 (3.85-5.76) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 3.25 (2.71-3.73) |
| nano-fp32, guards off | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 16.87 (6.37-37.71) | 5.07 (3.95-5.79) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 3.88 (2.79-5.42) |
| nano-fp16 (GPU, NE, NE), guards off | 1.09 (0.74-1.52) | 2.55 (1.91-3.37) | 16.87 (6.37-37.71) | 5.05 (3.95-5.76) | 3.21 (2.59-3.86) | 1.85 (1.36-2.39) | 3.88 (2.79-5.42) |
| 2B, PyTorch reference (fp32, CPU) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.88 (3.10-4.38) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 2.62 (2.21-3.01) |
| 2b-fp32 (GPU, GPU, CPU) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.88 (3.10-4.38) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 2.62 (2.21-3.01) |
| 2b-fp16 (GPU, NE, NE) | 0.99 (0.66-1.36) | 2.13 (1.52-3.01) | 6.35 (4.55-8.02) | 3.83 (3.10-4.29) | 2.70 (2.14-3.27) | 1.60 (1.14-2.12) | 2.61 (2.21-2.98) |
| 2b-fp16 (GPU, GPU, CPU) | 0.99 (0.66-1.36) | 2.15 (1.54-3.02) | 6.35 (4.55-8.02) | 3.88 (3.10-4.38) | 2.73 (2.16-3.30) | 1.60 (1.14-2.12) | 2.63 (2.22-3.01) |

#### FLEURS, per language (WER %, CER % for ja, ko, zh; 50 utterances each)

| System | Macro | en | es | fr | de | it | pt | nl | pl | el | ar | ja | ko | vi | zh |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Nano, PyTorch reference (fp32, CPU) | 4.25 (3.73-4.77) | 2.89 | 2.02 | 4.50 | 2.18 | 0.50 | 3.15 | 3.32 | 5.18 | 6.88 | 10.65 | 2.97 | 6.78 | 3.14 | 5.30 |
| nano-fp32 (GPU, GPU, CPU) | 4.25 (3.73-4.77) | 2.89 | 2.02 | 4.50 | 2.18 | 0.50 | 3.15 | 3.32 | 5.18 | 6.88 | 10.65 | 2.97 | 6.78 | 3.14 | 5.30 |
| nano-fp16 (GPU, NE, NE) | 4.26 (3.74-4.78) | 2.89 | 2.02 | 4.50 | 2.18 | 0.50 | 3.15 | 3.32 | 5.18 | 6.88 | 10.65 | 2.97 | 6.78 | 3.27 | 5.30 |
| nano-fp16 (GPU, GPU, CPU) | 4.26 (3.74-4.78) | 2.89 | 2.02 | 4.50 | 2.18 | 0.50 | 3.15 | 3.32 | 5.18 | 6.88 | 10.65 | 2.97 | 6.78 | 3.27 | 5.30 |
| 2B, PyTorch reference (fp32, CPU) | 2.96 (2.49-3.43) | 2.21 | 1.18 | 2.75 | 1.04 | 0.34 | 3.08 | 2.24 | 2.53 | 4.01 | 9.23 | 1.73 | 5.96 | 1.73 | 3.34 |
| 2b-fp32 (GPU, GPU, CPU) | 2.96 (2.49-3.43) | 2.21 | 1.18 | 2.75 | 1.04 | 0.34 | 3.08 | 2.24 | 2.53 | 4.01 | 9.23 | 1.73 | 5.96 | 1.73 | 3.34 |
| 2b-fp16 (GPU, NE, NE) | 2.96 (2.49-3.43) | 2.21 | 1.18 | 2.75 | 1.04 | 0.34 | 3.08 | 2.24 | 2.53 | 4.01 | 9.23 | 1.73 | 5.96 | 1.73 | 3.34 |
| 2b-fp16 (GPU, GPU, CPU) | 2.96 (2.49-3.43) | 2.21 | 1.18 | 2.75 | 1.04 | 0.34 | 3.08 | 2.24 | 2.53 | 4.01 | 9.23 | 1.73 | 5.96 | 1.73 | 3.34 |

#### Agreement with the reference (all quick-tier sets with a result)

| Variant | Utterances | Tokens equal | Flips <0.01 / 0.01-0.1 / 0.1-0.3 / 0.3-0.5 / >=0.5 | Guard differences | Unexplained |
|---|---|---|---|---|---|
| nano-fp32 (GPU, GPU, CPU) | 1817 | 1815 (99.9%, 99.6-100.0) | 0 / 0 / 0 / 0 / 0 | 2 | 0 |
| nano-fp16 (GPU, NE, NE) | 1817 | 1806 (99.4%, 98.9-99.7) | 8 / 1 / 0 / 0 / 0 | 2 | 0 |
| nano-fp16 (GPU, GPU, CPU) | 1817 | 1799 (99.0%, 98.4-99.4) | 10 / 6 / 0 / 0 / 0 | 2 | 0 |
| nano-fp32, guards off | 1117 | 1117 (100.0%, 99.7-100.0) | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| nano-fp16 (GPU, NE, NE), guards off | 1117 | 1111 (99.5%, 98.8-99.8) | 6 / 0 / 0 / 0 / 0 | 0 | 0 |
| 2b-fp32 (GPU, GPU, CPU) | 1817 | 1817 (100.0%, 99.8-100.0) | 0 / 0 / 0 / 0 / 0 | 0 | 0 |
| 2b-fp16 (GPU, NE, NE) | 1817 | 1813 (99.8%, 99.4-99.9) | 3 / 1 / 0 / 0 / 0 | 0 | 0 |
| 2b-fp16 (GPU, GPU, CPU) | 1817 | 1808 (99.5%, 99.1-99.7) | 2 / 7 / 0 / 0 / 0 | 0 | 0 |

#### Each variant against its reference, ground truth, paired

| Variant | Aggregate | Reference % | Variant % | Delta pp (95% interval) | p | Verdict (margin) |
|---|---|---|---|---|---|---|
| nano-fp32 (GPU, GPU, CPU) | English 6 sets, pooled | 3.88 | 3.26 | -0.62 (-1.94 to +0.00) | 1.000 | non-inferior (0.10) |
| nano-fp32 (GPU, GPU, CPU) | English 6 sets, macro | 5.11 | 3.69 | -1.42 (-4.72 to +0.00) | 1.000 | non-inferior (0.10) |
| nano-fp32 (GPU, GPU, CPU) | FLEURS 14, pooled | 4.23 | 4.23 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| nano-fp32 (GPU, GPU, CPU) | FLEURS 14, macro | 4.25 | 4.25 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| nano-fp16 (GPU, NE, NE) | English 6 sets, pooled | 3.88 | 3.26 | -0.62 (-1.94 to +0.00) | 0.500 | non-inferior (0.10) |
| nano-fp16 (GPU, NE, NE) | English 6 sets, macro | 5.11 | 3.68 | -1.42 (-4.73 to +0.00) | 0.500 | non-inferior (0.10) |
| nano-fp16 (GPU, NE, NE) | FLEURS 14, pooled | 4.23 | 4.24 | +0.01 (+0.00 to +0.03) | 1.000 | non-inferior (0.15) |
| nano-fp16 (GPU, NE, NE) | FLEURS 14, macro | 4.25 | 4.26 | +0.01 (+0.00 to +0.03) | 1.000 | non-inferior (0.15) |
| nano-fp16 (GPU, GPU, CPU) | English 6 sets, pooled | 3.88 | 3.25 | -0.63 (-1.95 to -0.01) | 0.252 | non-inferior (0.10) |
| nano-fp16 (GPU, GPU, CPU) | English 6 sets, macro | 5.11 | 3.68 | -1.43 (-4.73 to -0.01) | 0.252 | non-inferior (0.10) |
| nano-fp16 (GPU, GPU, CPU) | FLEURS 14, pooled | 4.23 | 4.24 | +0.01 (+0.00 to +0.03) | 1.000 | non-inferior (0.15) |
| nano-fp16 (GPU, GPU, CPU) | FLEURS 14, macro | 4.25 | 4.26 | +0.01 (+0.00 to +0.03) | 1.000 | non-inferior (0.15) |
| nano-fp32, guards off | English 6 sets, pooled | 3.88 | 3.88 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.10) |
| nano-fp32, guards off | English 6 sets, macro | 5.11 | 5.11 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.10) |
| nano-fp16 (GPU, NE, NE), guards off | English 6 sets, pooled | 3.88 | 3.88 | -0.00 (-0.01 to +0.00) | 1.000 | non-inferior (0.10) |
| nano-fp16 (GPU, NE, NE), guards off | English 6 sets, macro | 5.11 | 5.10 | -0.00 (-0.01 to +0.00) | 1.000 | non-inferior (0.10) |
| 2b-fp32 (GPU, GPU, CPU) | English 6 sets, pooled | 2.62 | 2.62 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.10) |
| 2b-fp32 (GPU, GPU, CPU) | English 6 sets, macro | 2.94 | 2.94 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.10) |
| 2b-fp32 (GPU, GPU, CPU) | FLEURS 14, pooled | 2.97 | 2.97 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| 2b-fp32 (GPU, GPU, CPU) | FLEURS 14, macro | 2.96 | 2.96 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| 2b-fp16 (GPU, NE, NE) | English 6 sets, pooled | 2.62 | 2.61 | -0.01 (-0.03 to +0.00) | 1.000 | non-inferior (0.10) |
| 2b-fp16 (GPU, NE, NE) | English 6 sets, macro | 2.94 | 2.93 | -0.01 (-0.02 to +0.00) | 1.000 | non-inferior (0.10) |
| 2b-fp16 (GPU, NE, NE) | FLEURS 14, pooled | 2.97 | 2.97 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| 2b-fp16 (GPU, NE, NE) | FLEURS 14, macro | 2.96 | 2.96 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| 2b-fp16 (GPU, GPU, CPU) | English 6 sets, pooled | 2.62 | 2.63 | +0.01 (+0.00 to +0.02) | 0.500 | non-inferior (0.10) |
| 2b-fp16 (GPU, GPU, CPU) | English 6 sets, macro | 2.94 | 2.95 | +0.01 (+0.00 to +0.02) | 0.500 | non-inferior (0.10) |
| 2b-fp16 (GPU, GPU, CPU) | FLEURS 14, pooled | 2.97 | 2.97 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |
| 2b-fp16 (GPU, GPU, CPU) | FLEURS 14, macro | 2.96 | 2.96 | +0.00 (+0.00 to +0.00) | 1.000 | non-inferior (0.15) |

#### HushBench (100 of the 659 no-voice clips)

- Nano, PyTorch reference (fp32, CPU): 1 of 100 clips with words (1.0 (0.2-5.4)%): ['mus-g016']; McNemar p against the reference 1.000
- nano-fp32 (GPU, GPU, CPU): 1 of 100 clips with words (1.0 (0.2-5.4)%): ['mus-g016']; McNemar p against the reference 1.000
- nano-fp16 (GPU, NE, NE): 1 of 100 clips with words (1.0 (0.2-5.4)%): ['mus-g016']; McNemar p against the reference 1.000
- nano-fp16 (GPU, GPU, CPU): 1 of 100 clips with words (1.0 (0.2-5.4)%): ['mus-g016']; McNemar p against the reference 1.000
- nano-fp32, guards off: 1 of 100 clips with words (1.0 (0.2-5.4)%): ['mus-g016']; McNemar p against the reference 1.000
- nano-fp16 (GPU, NE, NE), guards off: 1 of 100 clips with words (1.0 (0.2-5.4)%): ['mus-g016']; McNemar p against the reference 1.000
- 2B, PyTorch reference (fp32, CPU): 0 of 100 clips with words (0.0 (0.0-3.7)%): []; McNemar p against the reference 1.000
- 2b-fp32 (GPU, GPU, CPU): 0 of 100 clips with words (0.0 (0.0-3.7)%): []; McNemar p against the reference 1.000
- 2b-fp16 (GPU, NE, NE): 0 of 100 clips with words (0.0 (0.0-3.7)%): []; McNemar p against the reference 1.000
- 2b-fp16 (GPU, GPU, CPU): 0 of 100 clips with words (0.0 (0.0-3.7)%): []; McNemar p against the reference 1.000

### Against the reference: identity, flips, guards

Every token difference is listed in the score files (`flips.all`): utterance, chunk, step, our
token, the reference's token and its top-two gap there. In every flip our token is the
reference's runner-up, so the gap is the contract's margin. The largest gap at any flip is 0.040
(`2b-fp16`, decoder on the CPU), against thresholds of 0.13 to 0.54 (twice the variant's logit
error measured by `ctk-parity check`, `docs/benchmarks.md`; 8.4e-5 and 7.2e-5 for the float32
builds, which have no flip at all). No difference is unexplained, so no parity-dump investigation
was needed.

The only differences of the float32 builds are the two guard stops, both on Nano:

- `AMI_TS3003d_H01_MTD011UID_0068738_0069393` (6.6 s): the reference writes "You got, uh, not,
  not a Bad Bad Bad ..." for 306 tokens; the repetition stop ends ours at step 25. This one
  utterance is the whole difference between 16.87% and 8.34% on AMI.
- `mus-g016` (HushBench music, 28 s): the reference writes "Again, again, ..." until the token
  limit (506 tokens); ours stops after 17 tokens. Both still count as a clip with words.

With the guards off (`ctk-parity transcribe --no-guards`), `nano-fp32` gives the reference's
tokens on all 1,117 English and HushBench utterances, loops included, and `nano-fp16` on 1,111
(6 near-ties). The 2B reference did not loop on any quick-tier utterance.

### Each variant against its reference

Paired bootstrap of the difference on the same utterances and ground truth; a verdict of
non-inferior means the upper 95% bound is below the margin. All variants are non-inferior at the
plan's margins; the Nano builds are better than the reference on English only because of the AMI
loop the guards stop (with the guards off the difference is 0.00). Per set, no difference is
"worse", with or without Holm correction (score files `*.compare.json`, field `sets`).

### Other settings

- **Language detection on FLEURS** (Nano): reference 4.26% macro (3.75 to 4.78) against 4.25% with
  the language given (paired delta +0.01, -0.03 to +0.05); `nano-fp32` 700 of 700 tokens equal to
  the reference, `nano-fp16` 696 (4 flips, gaps below 0.009).
  2B: reference 2.99% macro (2.52 to 3.47) against 2.96% given (delta +0.03, -0.01 to +0.08), the
  card's own setting and the card's number exactly; `2b-fp32` 700 of 700 equal, `2b-fp16` (GPU, NE,
  NE) 696 (4 flips, gaps below 0.006). The decoder-on-CPU builds were not run with detection.
- **Clean mode** (Nano, whole tier, scored against the same verbatim ground truth, which clean mode
  is not written for): reference 1.13 / 2.60 / 5.44 / 4.24 (LibriSpeech clean, other, OASR 4,
  FLEURS); `nano-fp32` equal on every utterance but one HushBench guard stop; `nano-fp16` 1,808 of
  1,817 tokens equal, 8 flips with gaps up to 0.019, non-inferior everywhere.

### Comparison with Cohere's published numbers

From the Nano model card (`work.nosync/hf/.../cohere-transcribe-2.0-nano/.../README.md`, Open ASR
Leaderboard v1.18.0 and Cohere's own FLEURS and HushBench runs). Ours: `nano-fp32` and `2b-fp32`
(equal to their references except Nano's AMI loop); the float16 builds differ from them by at most
0.05.

| Set | Nano, card | Nano, ours (95% interval) | 2B, card | 2B, ours (95% interval) |
| --- | ---: | --- | ---: | --- |
| AMI | 7.70 | 8.34 (6.33-10.35); reference 16.87, see the loop above | 6.52 | 6.35 (4.55-8.02) |
| Earnings-22 | 5.05 | 5.07 (3.95-5.79) | 4.27 | 3.88 (3.10-4.38) |
| Monsoon | 2.85 | 3.21 (2.59-3.86) | 2.75 | 2.70 (2.14-3.27) |
| VoxPopuli | 1.60 | 1.85 (1.36-2.39) | 1.34 | 1.60 (1.14-2.12) |
| FLEURS 14, macro | 4.51 | 4.25 (3.73-4.77) | 2.99 | 2.96 (2.49-3.43) |
| HushBench | 0.61% of clips with any output | 1 of 100 clips with words (0.2-5.4%) | 0.00% | 0 of 100 (0.0-3.7%) |

Where the settings match and where they do not:

- Every card value lies inside our 95% interval (Nano AMI against the variant; the reference's
  interval is wider still). Our subsets are small (100 to 250 utterances per English set,
  2 Earnings-22 sessions), so these intervals are wide; they are a check of the method, not a
  replacement for the card.
- The OASR sets: the leaderboard's own normalizer and alignment, self-tested to reproduce its scores
  exactly (phase 1). The leaderboard ran Cohere's models with its own runner, whose prompt
  settings for Transcribe 2 are not public (plan section 8); we ran verbatim with the language
  given, and the guards on.
- FLEURS: Cohere scores with its own normalizer (not public) and detects the language; we use the
  leaderboard's multilingual normalizer on `raw_transcription` and give the language (detection
  changes the Nano macro by 0.01). Scoring against the `transcription` column instead changes the
  macro by 0.02 (Nano 4.23, 2B 2.94), so the plan's calibration keeps `raw_transcription`. Per
  language our Nano numbers are below the card for 11 of 14 languages, slightly above for French
  (4.50 against 4.31), and far above for two, which is a property of the ground truth: Arabic references carry diacritics the models do not write
  (Nano 10.65, card 4.35; 5.48 with diacritics removed on both sides; 2B 9.23, 4.36, card 3.23), and
  Korean references carry English glosses in parentheses (Nano 6.78, card 2.67; 3.45 without the
  glosses; 2B 5.96, 2.58, card 2.28). Those two diagnostics are
  `work.nosync/experiments/evaluation-run/arabic_ko_check.py`; the harness itself keeps the
  leaderboard's normalizer unchanged.
- HushBench: the card counts clips "with any output" over the 659 no-voice clips; we count clips
  with a word after removing caption tags (the dataset card's rule), over 100 of them.
- LibriSpeech: not on the card. For reference, the leaderboard's Cohere 03-2026 scores 0.97 / 2.05
  on the full test sets (its saved score files).

### Ready-to-paste tables

For the README (accuracy section):

```markdown
| Variant | LibriSpeech clean | LibriSpeech other | AMI, Earnings-22, Monsoon, VoxPopuli (mean) | FLEURS, 14 languages | No-voice clips with words (HushBench) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nano-fp32` | 1.09 | 2.55 | 4.62 | 4.25 | 1 of 100 |
| `nano-fp16` | 1.09 | 2.55 | 4.61 | 4.26 | 1 of 100 |
| `2b-fp32` | 0.99 | 2.13 | 3.63 | 2.96 | 0 of 100 |
| `2b-fp16` | 0.99 | 2.13 | 3.62 | 2.96 | 0 of 100 |

Word error rate in percent (character error rate for Chinese, Japanese and Korean), on a fixed
subset of each public test set (250, 250, 150 + 2 sessions + 150 + 100, and 50 per language),
1,817 utterances in all, verbatim mode with the language given, the compute units each variant
recommends, scored with the Open ASR Leaderboard's normalizers. Every variant is within 0.05
points of the original PyTorch model on the same audio, except that the original Nano model loops
on one AMI utterance, which the runtime's repetition guard stops. Measured on an M5 Pro Mac, December 2026;
intervals and method in `docs/evaluation.md`.
```

For the model card (accuracy against the original model):

```markdown
| | Nano, original (PyTorch) | `nano-fp32` | `nano-fp16` | 2B, original (PyTorch) | `2b-fp32` | `2b-fp16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LibriSpeech test-clean (250) | 1.09 | 1.09 | 1.09 | 0.99 | 0.99 | 0.99 |
| LibriSpeech test-other (250) | 2.55 | 2.55 | 2.55 | 2.13 | 2.13 | 2.13 |
| AMI, Earnings-22, Monsoon, VoxPopuli (mean) | 6.75* | 4.62 | 4.61 | 3.63 | 3.63 | 3.62 |
| FLEURS, 14 languages (50 each) | 4.25 | 4.25 | 4.26 | 2.96 | 2.96 | 2.96 |
| Same tokens as the original | | 99.9% | 99.4% | | 100% | 99.8% |

Word error rate in percent (character error rate for zh, ja, ko); verbatim mode, language given,
recommended compute units; scored with the Open ASR Leaderboard's normalizers. Token differences
are all at steps where the original model's own two best tokens are within 0.04 logits of each
other. *The original model falls into a repetition loop on one AMI utterance; the Core ML
variants stop it with the runtime's repetition guard (with the guard off they match the original
exactly).
```

### What was not run, and caveats

- 2B in clean mode, and the decoder-on-CPU builds in clean mode or with language detection: not
  run (time; the Nano clean-mode run covers the mode).
- The release tier, GigaSpeech, URGENT2024, SPGISpeech, TED-LIUM, long-form, the 2B reference on
  more than the quick tier: not run (not approved or out of scope).
- Speed: the result files hold per-utterance timings, but other jobs ran at the same time (the
  Nano and 2B references on the CPU beside the Swift runs), so they are not reported.
- The `runtime` field of the Swift result headers records the repository's HEAD when the run
  started, not the commit the binary was built from. HEAD moved four times during the night
  (other commits; the binary was built once, at the start of phase 2, and the model folders'
  digests are the same in every file). So the `system` headers differ only in that string, and
  one queued re-invocation of `nano-fp16` on `ls-clean` was refused by the resume check
  (`swift-all.log` line 2); the complete file from the earlier invocation was kept. Cosmetic, but a
  better design records the build's commit.
- The quick tier detects differences of about 0.15 to 0.35 points (plan section 3.6), not subtle
  ones; the margins above are met because the variants are nearly identical to the references,
  not because the subsets are large.

### Commands

```sh
X=work.nosync/experiments/evaluation-run
for s in oasr-voxpopuli oasr-e22 hush ls-clean ls-other oasr-monsoon oasr-ami fleurs14; do
  HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.eval.prepare --set $s --tier quick --allow-download; done
$X/run_reference.sh nano verbatim given ls-clean ls-other oasr-ami oasr-e22 oasr-monsoon oasr-voxpopuli hush fleurs14
$X/run_swift.sh nano-fp16 default default verbatim given <sets>       # likewise nano-fp32, 2b-fp16, 2b-fp32
$X/run_swift.sh nano-fp16 dec-cpu encoder=gpu,crosskv=gpu,decoder=cpu verbatim given <sets>   # and 2b-fp16
$X/run_swift_noguards.sh nano-fp32 noguards default verbatim given <English sets and hush>
$X/run_reference.sh 2b verbatim given <sets>
$X/run_reference.sh nano verbatim auto fleurs14; $X/run_reference.sh nano clean given <sets>
$X/score_quick.sh verbatim given      # every score, comparison and the report; also: clean given, verbatim auto
work.nosync/venv/bin/python $X/make_tables.py work.nosync/eval/scores/quick.verbatim.given
```

`run_reference.sh` and `run_swift.sh` wrap `python -m ctk.reference --manifest ... --resume` and
`ctk-parity transcribe ... --resume`; `score_quick.sh` runs `ctk.eval.score` per set and on the
English and OASR groups (several manifests as one aggregate), against ground truth and against the
reference with each variant's flip threshold, and `ctk.eval.compare` on the six English sets
(margin 0.10 pp) and FLEURS (0.15 pp).

Code changes in phase 2 (Python only): `score` and `compare` take several manifests as one
aggregate; differences caused by the runtime's guards are classified (`guard: repetition stop`,
`guard: token budget`, `guard: short chunk padded`) instead of counted as unexplained;
`--truth-tag` scores against another ground-truth field (FLEURS `transcription`); HushBench against
the reference reports identity only; the VoxPopuli group rule. Tests: 41 in `test_eval_*.py`.

Checks after phase 2: `cd conversion && ../work.nosync/venv/bin/python -m pytest tests -q`: 168 passed
(127 earlier, 41 evaluation). No Swift file changed in phase 2, so the Swift tests were not re-run
(142 passed at the end of phase 1). Every result file was read back with `ctk.eval.formats`: 108
files, no duplicate ids, no utterance with an `error`. Every log was searched for `error` in any
case: the one refused resume above is the only hit.

---

## Phase 1 record (2026-12-10): the harness

Kept as written at the end of phase 1. Where it says phase 2 has not started or that no public
test set was fetched, the phase 2 sections above supersede it.

### What was built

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

#### Scoring conventions (as implemented)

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

#### Differences from the plan's formats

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

### How to run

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

### Results

#### Scorer self-test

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

#### Bundled clips, end to end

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

### Checks run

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

### Not done, not verified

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
  iPhone app: not part of this work.
- The library does not report the language the model detected, so `language_detected` is null and
  a detection error on FLEURS can only be seen in the text. Proposal for the library's owner: expose
  the generated language token in `Transcription`.

### Incident: one accidental network read

While I wrote the unit test of the Earnings-22 reader, the reader built its own `Source` for the
session transcripts instead of asking the test's fake source, and the test ran it with downloads
allowed. It made one real HTTPS GET, before the downloads had been approved:
`https://huggingface.co/datasets/ArtificialAnalysis/Earnings22-Cleaned-AA/resolve/5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276/earnings22_cleaned_aa_v1.jsonl`
(about 0.09 MB of transcripts, Apache 2.0 per its card), read into memory and discarded; nothing was
written to disk. Fixed: readers now get other repositories through `Source.other()`, and the
prepare tests replace `urllib.request.urlopen` with a function that fails, so a test can no longer
reach the network.

### Third-party files and packages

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

- `work.nosync/eval/` (0.9 GB): `audio/` (the 1,817 selected utterances, 0.93 GB in all), `manifests/`
  (8 quick-tier manifests and the bundled one), `results/` (25 MB, every result file), `scores/`
  (score and comparison files per setting), `report-quick.*.md` (full per-manifest reports).
  The audio is the datasets' (CC BY 4.0, CC0, Apache 2.0 per their cards); it is not to be committed.
- `work.nosync/experiments/evaluation-run/` (about 20 MB): the run, scoring and table scripts, all
  logs, the tables in `tables.*.md`, the phase-1 parity dumps and resume test.
- Core ML caches: `python -m ctk.clean` removed 31.07 GB (the `ctk-parity` cache, grown over the night) at the end.
