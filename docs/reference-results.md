# Reference results (PyTorch) and parity dumps

Assignment A of the build round: the PyTorch reference runner (`python -m ctk.reference`),
the parity dumps (`python -m ctk.dump_reference`), and the measured behaviour of the
reference on the clips bundled with each model snapshot.

## Contract changes needed

None required: the dumps follow section 5 as written. One point for the owners of section 7
(tolerances), measured below under "Greedy margins": on Nano, clip `cmn_hans_cn-1759__row_000709`
has a top-1/top-2 logit margin of 5.9e-4 (verbatim) and 8.7e-4 (clean) at step 61, smaller than
the float32 logits tolerance of 1e-3. A float32 build within tolerance can therefore still change
that token, so "text equal on all 28 clips" is a stricter target than the logits tolerance
implies, and the float16 target "argmax equal at every step" is unlikely to hold on that clip.

## Status

Taken over on 2026-12-10 from a draft cut off after about 15 minutes. The draft's saved results
were not trusted; everything below was re-run with the current code.

| Step | State |
| --- | --- |
| `conversion/ctk/reference.py` | reviewed and fixed, done |
| `conversion/ctk/dump_reference.py` | done |
| `conversion/tests/test_dump_format.py` | done, 4 passed (both models) |
| `conversion/requirements.txt`, `conversion/README.md` | done |
| Long English clip: build, transcribe, dump (Nano) | done |
| Nano: default dither / `--dither 0` / `--detect-language` | done |
| Parity dumps, 56 cases, Nano | done (405 MB) |
| 2B: default dither / `--dither 0` / `--detect-language`, long clip | done |
| Parity dumps, 56 cases, 2B | done (430 MB) |

Everything in the assignment is done.

## Setup

All runs: `transformers` 5.27.0, torch 2.7.1, tokenizers 0.23.3, numpy 2.3.5, Python 3.12.16;
`CohereAsrV2ForConditionalGeneration` loaded by `ctk.common.load_reference` in float32 with
eager attention, on the CPU (torch used 6 threads), greedy, batch size 1, generation config of the
snapshot (`max_length` 512, no logits processors). Snapshots: Nano
`5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`, 2B `48365bd792a8542f8a833ee468c261106a9dc80d`.
Logs of every run are in `work.nosync/logs/reference/`.

The bundled clips are the same 28 WAV files in both snapshots (identical bytes), 10 to 25.8 s
each, 976.8 s in total over 56 cases; each is one chunk.

## What the code does, and what was changed in the draft

`ctk.reference.transcribe` loads audio as the processor does (`transformers.audio_utils.load_audio`
at 16 kHz: the processor calls the same function on a path), calls
`processor.apply_transcription_request` once on the whole waveform (features, masks, prompts; one
row per chunk), takes the chunk bounds from the extractor's own splitter
(`_split_audio_chunks_energy`) and checks them against the rows' valid frame counts, then runs each
row at batch size 1: `model.model.encoder(features, attention_mask)` and
`model.generate(encoder_outputs=..., attention_mask=..., decoder_input_ids=prompt)`. That split is
the one the model's own `generate(return_alignment_logits=True)` uses. The chunk texts are joined
by `processor.decode(..., audio_chunk_index=...)`.

Checked:
- Split run vs one `generate` call: identical ids on the 4 clips checked at the start of every
  `ctk.reference` run (all runs below printed "same ids").
- Long audio: for `long_en_90s.wav` on Nano, the ids of every chunk are the same three ways: per row
  as above, each chunk given to the processor alone (as the port does it), and one padded batched
  `generate` over all chunks as the model card runs it; the joined texts are equal
  (`work.nosync/experiments/reference-results/long_variants.py`). The features of a padded row
  differ from those of the chunk alone by at most 7.6e-6 (0 for the longest, unpadded, chunk;
  `chunk_features.py`).

Fixes to the draft:
- The splitter is now given float32 samples, as the extractor converts them before splitting (the
  RMS energies, and so the cut points, depend on the precision; a float64 array would have been
  split by float64 energies).
- With `--detect-language` the prompt is now checked too (the published prompt with `<|unklang|>`,
  id 21, as the last token); before it was not checked at all.

New: `ctk.dump_reference` (section 5 of the contract), `--long`, the test, README, requirements.

## Nano

### Exact match against Cohere's expected transcripts

| Run | = `transcript` | = `nemo_transcript` | Command |
| --- | --- | --- | --- |
| default dither (1e-5) | **56 / 56** | 55 / 56 | `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model nano` |
| `--dither 0` | 55 / 56 | **56 / 56** | `... -m ctk.reference --model nano --dither 0` |
| `--detect-language` (default dither) | 54 / 56 | 54 / 56 | `... -m ctk.reference --model nano --detect-language` |

Every mismatch:

- Default dither vs `nemo_transcript`: `cmn_hans_cn-1759__row_000709 [clean]`:
  `…被发现[-。-]{+,+}他被找…` (`[-expected-]{+ours+}`).
- `--dither 0` vs `transcript`: the same clip and mode, the other way round:
  `…被发现[-,-]{+。+}他被找…`.
- `--detect-language`: `cmn_hans_cn-1759__row_000709` in both modes writes the number as digits,
  `[-二十九-]{+29+}岁的M…`; in clean mode it also ends the sentence with `。` as without dither.
  Against `nemo_transcript` only the digits differ.

Cause: none of these is a defect. Cohere's `transcript` was made by transformers with the
extractor's deterministic dither, `nemo_transcript` by NeMo without dither; `samples.json`
(`differences`) lists exactly this clip and mode as the one transcript where the two disagree. Our
default-dither run reproduces `transcript` and our dither-0 run reproduces `nemo_transcript`, so the
port must implement the dither exactly (contract section 4, step 1) to match the published
transcripts, and the clip is a sensitive test of it. The detect-language differences come from the
different prompt (`<|unklang|>`), for which no expected output is published.

Note that the expected outputs were produced with `attn_implementation="sdpa"` (`samples.json`,
`decoding`), while the reference here, by contract, uses eager attention. On Nano this makes no
difference to any of the 56 texts.

### Speed (CPU, 6 torch threads, shared machine: indicative only)

976.8 s of audio, stages timed separately after a warm-up (the split-run check):

| Run | features | encoder | decoding | total |
| --- | --- | --- | --- | --- |
| default dither | 921 (1.06 s) | 4.6 (211.1 s) | 10.1 (97.0 s) | 3.2 (309.2 s) |
| `--dither 0` | 1518 (0.64 s) | 4.9 (197.4 s) | 11.0 (88.5 s) | 3.4 (286.6 s) |
| `--detect-language` | 955 (1.02 s) | 5.5 (177.2 s) | 11.6 (83.9 s) | 3.7 (262.1 s) |

Numbers are audio seconds per wall-clock second (seconds spent). Three other heavy Python jobs
(encoder export, Neural Engine probes) ran at the same time; the long clip below ran its encoder
at 26 audio s/s, so the encoder figures above are dominated by contention.

### Long-form clip

`work.nosync/reference/long/long_en_90s.wav`: the two bundled English clips alternated five times
(`en_us-1671`, `en_us-1852`, `en_us-1671`, `en_us-1852`, `en_us-1671`) with 0.7 s of digital
silence between them, 16 kHz mono PCM_16: 1,347,520 samples, 84.22 s (a little short of 90 s: the
two clips are 10.02 s and 25.68 s), sha256 `2c90c7ac…5118ef89`. Built by
`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python work.nosync/experiments/reference-results/build_long_en.py`.

`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model nano --audio work.nosync/reference/long/long_en_90s.wav --language en`:

| Chunk | Samples | Seconds | Tokens |
| --- | --- | --- | --- |
| 0 | [0, 497600) | 0.00 to 31.10 | 95 |
| 1 | [497600, 1028800) | 31.10 to 64.30 | 93 |
| 2 | [1028800, 1347520) | 64.30 to 84.22 | 49 |

Both cuts fall in the middle of the 25.68 s clip, i.e. inside speech (the quietest 100 ms window
of the last 5 s of each 35 s span, as the contract says), not in the inserted silences. Joined text:

> Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must
> devote 10 agents to adult pornography. Appropriate use of blogs can empower students to become
> more analytical and critical. Through actively responding to internet materials, students can
> define their positions in the context of others. Writing as well outline with their perspectives
> on particular issues. Proactive 2002. Congress began funding the Obscenity Initiative in fiscal
> 2005 and specified that the FBI must devote 10 agents to adult pornography. Appropriate use of
> blogs can empower students to become more analytical and critical. Through actively responding
> to internet materials, students can define their positions in the context of others. Writing as
> well outline. With their perspectives on particular issues. Proactive 2002. Congress began
> funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must devote 10 agents
> to adult pornography.

The cut at 64.30 s splits "outline with" into "outline. With": the model ends chunk 1 with a
period. Time: features 0.047 s, encoder 3.17 s, decoding 1.34 s (84.2 s of audio).

Dumped with `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.dump_reference --model nano --long work.nosync/reference/long/long_en_90s.wav --language en`
to `work.nosync/parity/nano/longform/long_en_90s/` (same bounds and text).

### Parity dumps

`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.dump_reference --model nano`: 56 folders in
`work.nosync/parity/nano/`, 405 MB with the long-form one; "56 of 56 texts equal to the expected
transcripts". The argmax of every logits row equals the generated token (checked before writing).
The dumped token ids and texts equal those of `results.json` on all 56 cases (the runs are
deterministic). `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest -q conversion/tests/test_dump_format.py`:
2 passed for Nano before the 2B dumps existed; after them, 4 passed (both models).

## 2B

Same code, `--model 2b` (float32, CPU, about 9 GB), run alone as one chained job.

### Exact match against Cohere's expected transcripts

| Run | = `transcript` | = `nemo_transcript` | Command |
| --- | --- | --- | --- |
| default dither (1e-5) | **56 / 56** | 54 / 56 | `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model 2b` |
| `--dither 0` | 54 / 56 | **56 / 56** | `... -m ctk.reference --model 2b --dither 0` |
| `--detect-language` (default dither) | 51 / 56 | 49 / 56 | `... -m ctk.reference --model 2b --detect-language` |

Every mismatch:

- Default dither vs `nemo_transcript`, and `--dither 0` vs `transcript` (mirror images):
  `en_us-1852__row_000300` in both modes, the last words: `transcript` has `(RockTiv, 2002)`,
  `nemo_transcript` has `Eroctive 2002.` (verbatim) / `Eroctive 2002` (clean). Again exactly the
  difference `samples.json` lists between transformers (with dither) and NeMo (without) for this
  model. Cause: the dither, as for Nano.
- `--detect-language` vs `transcript` (5):
  - `ar_eg-1795__row_000336`, both modes: commas added, `عام [-1988-] {+1988،+}` and
    `[-شفافة-] {+شفافة،+}`.
  - `ja_jp-1744__row_000641`, both modes: `ロス[-ビー-]{+B+}数` and a dropped `、`.
  - `pl_pl-1769__row_000040 [clean]`: `w III wieku [-p.n.e.-] {+p.n. erą+}`.
  Against `nemo_transcript` the same 5 plus the two `en_us-1852` dither differences (49 / 56).
  Cause: the `<|unklang|>` prompt; no expected output exists for it. Every detected text is in the
  right language and script.

Eager attention (ours) vs sdpa (Cohere's) makes no difference to any text on either model, since
all 56 match. On two Nano cases the logits along the greedy path differ by at most 4.0e-5 between
the two, and the encoder output by at most 9.2e-6
(`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python work.nosync/experiments/reference-results/compare_attention.py --model nano cmn_hans_cn-1759__row_000709__clean en_us-1852__row_000300__verbatim`).

### Speed (CPU, 6 torch threads, shared machine: indicative only)

| Run | features | encoder | decoding | total |
| --- | --- | --- | --- | --- |
| default dither | 2243 (0.44 s) | 3.6 (274.1 s) | 17.3 (56.4 s) | 3.0 (330.9 s) |
| `--dither 0` | 1792 (0.55 s) | 2.7 (361.0 s) | 11.5 (85.2 s) | 2.2 (446.8 s) |
| `--detect-language` | 2201 (0.44 s) | 3.7 (266.5 s) | 16.5 (59.2 s) | 3.0 (326.1 s) |

Audio seconds per wall-clock second (seconds spent), 976.8 s of audio. 2B decoding coming out
faster than Nano's shows how much the shared load varies between runs; compare models only
under controlled conditions.

### Long-form clip

`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model 2b --audio work.nosync/reference/long/long_en_90s.wav --language en`:
the same chunk bounds as Nano ([0, 497600), [497600, 1028800), [1028800, 1347520): the cuts
depend only on the audio), with 93, 92 and 49 tokens. Joined text:

> Congress began funding the Obscenity Initiative in fiscal 2005 and specified that the FBI must
> devote 10 agents to adult pornography. Appropriate use of blogs can empower students to become
> more analytical and critical. Through actively responding to Internet materials, students can
> define their positions in the context of others, writing as well outline with their
> perspectives on particular issues. Proactive 2002. Congress began funding the Obscenity
> Initiative in fiscal 2005 and specified that the FBI must devote 10 agents to adult
> pornography. Appropriate use of blogs can empower students to become more analytical and
> critical. Through actively responding to internet materials, students can define their
> positions in the context of others. Writing as well outline With their perspectives on
> particular issues. Proactive 2002. Congress began funding the Obscenity Initiative in fiscal
> 2005 and specified that the FBI must devote 10 agents to adult pornography.

Here the model leaves chunk 1 without a final period, so the join gives "outline With". Time:
features 0.088 s, encoder 21.6 s, decoding 4.2 s. Dumped with
`... -m ctk.dump_reference --model 2b --long work.nosync/reference/long/long_en_90s.wav --language en`
to `work.nosync/parity/2b/longform/long_en_90s/` (same bounds, same text as the run above).

### Parity dumps

`HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.dump_reference --model 2b`: 56 folders in
`work.nosync/parity/2b/`, 430 MB with the long-form one; "56 of 56 texts equal to the expected
transcripts"; argmax property checked on every row; token ids and texts equal to
`work.nosync/reference/2b/results.json` on all 56. `pytest conversion/tests/test_dump_format.py`:
4 passed.

## Greedy margins

The smallest top-1 minus top-2 logit gap along the greedy path of each dump (read from
`logits.npy`; scratch one-liner, numbers from the dumps of both models):

| Model | Cases with a gap < 0.01 | Smallest gaps |
| --- | --- | --- |
| Nano | 2 | 0.00059 `cmn_hans_cn-1759__row_000709__verbatim` step 61; 0.00087 same clip `__clean` step 61; next 0.029 `el_gr-1716__row_000235__clean` step 93 |
| 2B | 2 | 0.0035 `ja_jp-1744__row_000641__verbatim` step 10; 0.0036 same clip `__clean`; next 0.017 `es_419-1729__row_000047__verbatim` step 49 |

These are the steps where a correct port can still flip a token through rounding alone; the
Nano Chinese clip is also the one where the dither decides between `,` and `。`. Expect parity
failures there first, and check them against the logits before suspecting a bug.

## Open problems

- None blocking. Timings were taken under heavy shared load (three to four other jobs) and vary
  by up to 1.6x between runs of the same model; they need a quiet machine to be comparable.
- The long clip is 84.22 s, not 90 s: five whole bundled English clips; a sixth would make it
  110 s. The file name keeps the assignment's `long_en_90s`.
- The long-form dump holds only `meta.json` and `audio.npy`, as specified; per-chunk features,
  encoder outputs and logits for it are not dumped.

## Files

- `conversion/ctk/reference.py`, `conversion/ctk/dump_reference.py`,
  `conversion/tests/test_dump_format.py`, `conversion/requirements.txt`, `conversion/README.md`.
- Results: `work.nosync/reference/{nano,2b}/results.json`, `results.dither-0.json`,
  `results.detect-language.json`; logs in `work.nosync/logs/reference/`.
- Dumps: `work.nosync/parity/{nano,2b}/<sample_id>__<mode>/` (56 each) and `.../longform/long_en_90s/`.
- Scratch (not project code): `work.nosync/experiments/reference-results/` (`build_long_en.py`,
  `chunk_features.py`, `long_variants.py`, `compare_attention.py`, and the draft's two probes).
