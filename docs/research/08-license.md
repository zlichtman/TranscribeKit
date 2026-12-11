# 08. License and compliance check for the release

What the converted models, the bundled test audio and the code we depend on are licensed
under, and what a release of converted weights on Hugging Face and of the Swift library on
GitHub must do to comply. Written for assignment I (release preparation).

**This is not legal advice.** It is an engineer's reading of public documents. Points marked
"unsettled" can only be settled by Cohere or by a lawyer.

## Status

- 2026-12-10 11:25: started. Read the local snapshots, the prior (cut-off) license scratch in
  `work.nosync/experiments/license/`, and fetched the pages below.
- 11:45: every source below read; report written. Evidence saved (text and API JSON, no
  binaries other than the report PDF's hash) in
  `work.nosync/experiments/license/fetched-2026-12-10/`.

Method: plain HTTPS GETs with `curl`, no login, no personal data sent, everything treated as
data. Pages were converted to text and searched for license, terms, policy, trademark,
commercial and redistribution wording, then the hits were read in context. Fetched on
2026-12-10.

## Summary

| Question | Answer | Confidence |
| --- | --- | --- |
| License of the weights (both models) | Apache License 2.0 | **Confirmed**: stated by Cohere in seven independent places, contradicted nowhere |
| Does anything restrict or qualify it? | Nothing in the license grant. Cohere's general Usage Policy claims to cover "Cohere models"; the model cards do not reference it | Usage Policy's reach: **unsettled** |
| Upstream LICENSE / NOTICE files | None in any of the four Cohere repos | Confirmed |
| Bundled test audio | FLEURS test split, CC BY 4.0 (audio); its sentences come from FLoRes-101, CC BY-SA 4.0 | Confirmed (licenses); matching of the 28 clips to FLEURS: confirmed by sentence id, text and length |
| May we redistribute a few clips? | Yes under CC BY 4.0 with attribution, a license link and a note of changes. We do not need to: the release ships no audio | Inferred |
| Our MIT code with these dependencies | Compatible | Inferred (standard reading) |
| Using "Cohere" in repository and package names | Apache 2.0 grants no trademark rights beyond describing origin; descriptive use is common and tolerated by Cohere; a product named "Cohere..." reads as official | **Unsettled**: only Cohere can grant permission |

## (a) License of the weights

### Evidence

| # | Source | URL | What it says |
| --- | --- | --- | --- |
| 1 | Hub API, 2B | https://huggingface.co/api/models/CohereLabs/cohere-transcribe-2.0 | `cardData.license: apache-2.0`, tag `license:apache-2.0`, `gated: false`, `sha 48365bd792a8542f8a833ee468c261106a9dc80d` (the revision we converted) |
| 2 | Hub API, Nano | https://huggingface.co/api/models/CohereLabs/cohere-transcribe-2.0-nano | same; `sha 5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` (the revision we converted) |
| 3 | Model cards (local snapshots of exactly those revisions, `README.md`) | https://huggingface.co/CohereLabs/cohere-transcribe-2.0 and `-nano` | front matter `license: apache-2.0`; table row "License: Apache 2.0"; last section "Terms of Use: We hope that the release of these models will make community-based research efforts more accessible ... This model is governed by an Apache 2.0 license."; "Developed by: Cohere and Cohere Labs" |
| 4 | vLLM sibling repos | https://huggingface.co/CohereLabs/cohere-transcribe-2.0-vllm, https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano-vllm | front matter `apache-2.0`; section "License: The model is released under the Apache 2.0 license." (revisions `faabecd...`, `afd6933...`) |
| 5 | Blog post, 2026-12-07 | https://cohere.com/blog/transcribe-2 | "released under Apache 2.0, with weights on Hugging Face"; "Both models are released under Apache 2.0, with the flexibility to run them on-device, in your own cloud environment ..."; spec table "License Apache 2.0" |
| 6 | Technical report (page and PDF) | https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07, PDF at https://github.com/Cohere-Labs/cohere-transcribe-2.0-tech-report/blob/main/cohere_transcribe_2_0_report.pdf | abstract and introduction: "released under the Apache 2.0 license"; data section: corpora with non-commercial or research-only terms were not used for training *because* the models are released under Apache 2.0 |
| 7 | Cohere documentation | https://docs.cohere.com/docs/transcribe | "released as open weights under the Apache 2.0 license"; table "License: Apache 2.0" for both models |
| 8 | Repo file listings (Hub API `tree/main`) | `.../api/models/CohereLabs/<repo>/tree/main` for all four | no `LICENSE`, no `NOTICE` file in any of them |
| 9 | Repo discussions (all threads: 10 on 2B, 2 on Nano, 1 each on the vLLM repos) | `.../api/models/CohereLabs/<repo>/discussions/<n>` | none questions the license; one third-party post thanks Cohere "for releasing Transcribe 2 under Apache-2.0" (not evidence, only consistent) |
| 10 | Predecessor `cohere-transcribe-03-2026` (fetched by the earlier researcher) | https://huggingface.co/CohereLabs/cohere-transcribe-03-2026 | also `apache-2.0` (gated with automatic approval; the 2.0 models are not gated at all) |

### Things that could qualify it, and what they amount to

1. **No LICENSE or NOTICE file upstream** (confirmed, row 8). The license is declared in the
   card metadata and text only. That does not weaken the grant (the Apache 2.0 appendix
   describes attaching a notice, it is not a condition), but it means there is no upstream
   copyright line and no upstream NOTICE whose text we must carry. Copyright holder, inferred
   from "Developed by: Cohere and Cohere Labs": Cohere Inc.
2. **"Terms of Use" paragraph speaks of "researchers"** (row 3). It states a hope, then
   "This model is governed by an Apache 2.0 license". Apache 2.0 has no field-of-use limit,
   and the blog (row 5) and docs (row 7) present the models for commercial and on-device
   use. Inferred: not a restriction.
3. **Cohere's Usage Policy** (https://docs.cohere.com/docs/usage-policy, updated 2024-11-21)
   says it "applies to all Cohere products and services, including Cohere models, software,
   applications, and application programming interface". It prohibits illegal and harmful
   uses (child safety, weapons, privacy violations and so on). The Transcribe cards, blog and
   report do not mention it, and Apache 2.0 neither incorporates nor permits extra
   conditions on the licensed work. Whether Cohere could hold users of the Apache weights to
   it is **unsettled** (a question for a lawyer). Practical consequence: none for us beyond
   courtesy; the model card points to it without claiming it binds anyone.
4. **Cohere Labs Acceptable Use Policy** (https://docs.cohere.com/docs/cohere-labs-acceptable-use-policy)
   is the addendum of Cohere Labs' CC BY-NC 4.0 license
   (https://cohere.com/cohere-labs-cc-by-nc-license, used for models such as Aya and Command R).
   The Transcribe models are not under that license and their cards do not reference it.
   Inferred: does not apply.
5. **Cohere's Terms of Use** (https://cohere.com/terms-of-use) govern the "Cohere Solution"
   (their hosted platform). They state that "Cohere" is the trade name and mark of Cohere
   Inc. and that its marks "may not be used in any manner without our express written
   consent". Not a term of the weights' license, but it shows Cohere's position on its name
   (see (c), naming).
6. **Training data rights.** The license is Cohere's grant of its own rights. The report
   (row 6) says Cohere excluded non-commercial corpora for this reason. Whether any training
   data carries rights into the weights is **unsettled** and only Cohere could answer; it is
   the same for every user of the weights, not specific to a conversion.

**Verdict:** the weights are Apache License 2.0. Confirmed.

## (b) The bundled test audio

- `tests/audio/*.wav` in both snapshots: 28 clips, two per language, described in
  `tests/samples.json` as "Two FLEURS test clips per language". The earlier researcher matched
  all 28 to rows of the FLEURS test split by sentence id, normalized transcription and exact
  sample count (`work.nosync/experiments/license/match_fleurs_output.txt`: "matched 28 of 28
  clips"). Confirmed.
- FLEURS (`google/fleurs`, https://huggingface.co/datasets/google/fleurs, revision `70bb2e8`):
  metadata `license: cc-by-4.0`; the card says "All datasets are licensed under the Creative
  Commons license (CC-BY)". Paper: Conneau et al., "FLEURS: Few-shot Learning Evaluation of
  Universal Representations of Speech", SLT 2023, arXiv:2205.12446.
- FLEURS speakers read sentences of FLoRes-101, whose text is CC BY-SA 4.0 (`gsarti/flores_101`,
  `facebook/flores`, `openlanguagedata/flores_plus` metadata: `cc-by-sa-4.0`).
- Cohere's Apache 2.0 repository does not relicense them: the clips stay CC BY 4.0 and their
  transcripts CC BY-SA 4.0 (inferred: a licensor can only license what it holds).

**May a few clips be redistributed?** Yes (inferred from the CC BY 4.0 terms): with credit to
the FLEURS authors, a link to the license, and a statement of any changes (for example
resampling or trimming). The sentence text, if shipped, falls under CC BY-SA 4.0, whose
share-alike applies to adaptations of the text.

**What we actually ship:**

- The Hugging Face release: no audio and no transcripts. Nothing to do.
- The GitHub repository: no audio (tests and tools read the clips from the user's own
  snapshot), but two test fixtures hold transcripts of the FLEURS clips, which reproduce
  FLoRes-101 sentences: `Tests/TranscribeKitTests/Fixtures/transcripts.json` (56 texts)
  and `join_cases.json` (21). Several reports under `docs/` quote transcripts too (for example
  `docs/reference-results.md`). The root `NOTICE` names FLEURS and FLoRes-101 with their
  licenses and marks those files as containing CC BY-SA 4.0 text. That is the attribution the
  licenses ask for; it is also the reason not to describe the repository as "MIT, all of it".
- The demo app (`Apps/`, not released) copies one clip at test time from the local snapshot;
  if the owner ever releases it with a clip, add the CC BY 4.0 credit for that clip.

## (c) What Apache 2.0 requires of this release

Section numbers refer to the license text (`release/LICENSE-2.0.txt`, SHA-256
`cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`, byte-identical to
https://www.apache.org/licenses/LICENSE-2.0.txt and to the copy fetched on 2026-12-09).

The converted models (`.mlmodelc`) are a Derivative Work of the weights: a format conversion,
with float16 rounding in the fp16 builds and, in some builds, exactly-compensated weight
scaling. `tokenizer.json` is copied unchanged. `config.json`, the manifests and the card are
our own files.

| Requirement | Section | How the release meets it |
| --- | --- | --- |
| Give recipients a copy of the license | 4(a) | `LICENSE` (the full Apache 2.0 text) at the root of the Hugging Face repository; `ctk.package` refuses a license file whose hash differs |
| Modified files carry prominent notices that they were changed | 4(b) | `NOTICE` and the model card's "Changes from the original" section say what was changed and that the `.mlmodelc` files are converted; `tokenizer.json` is marked unchanged |
| Keep the source's copyright, patent, trademark and attribution notices | 4(c) | Upstream has no notice file; we keep its attribution ("Developed by Cohere and Cohere Labs", the citation) in `NOTICE` and the card |
| Carry the upstream NOTICE file | 4(d) | Not applicable: there is none. We add our own `NOTICE` (allowed: "You may add Your own attribution notices") |
| Our own terms for our modifications | 4, last paragraph | Not used: the converted weights are released under Apache 2.0 as well, which is the simplest and what every other port does |
| Trademarks | 6 | No right to use "Cohere" except "reasonable and customary use in describing the origin of the Work". See naming below |
| No warranty, no liability | 7, 8 | Restated in the card's disclaimer |
| Patent grant ends for anyone who sues over the Work | 3 | Nothing to do |

**Statement of changes** (used in `release/NOTICE-models.txt` and the card): converted from
PyTorch (`safetensors`, bfloat16) to Core ML with coremltools 9.0; split into three models
(audio encoder, cross-attention keys and values, one-token text decoder); float32 or float16
weights and compute; in some float16 builds, query/key weights multiplied by a power of two
with the following norms adjusted to give the same function, and SiLU/sigmoid computed from
`exp` (exactly, or with a clip that changes them by at most 6e-5), as recorded per model in
`manifest.json` where the export recorded it; fixed input sizes (35 s window, 512 tokens);
compiled to `.mlmodelc`. Not retrained, not fine-tuned; the alignment heads (word
timestamps) are not included.

**Attribution wording** (used in the card and `NOTICE`): "Cohere Transcribe 2 and Cohere
Transcribe 2 Nano were developed by Cohere and Cohere Labs and released under the Apache
License 2.0 (https://huggingface.co/CohereLabs/cohere-transcribe-2.0,
https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)." plus Cohere's BibTeX entry.

**Disclaimer of affiliation** (used in the card, `NOTICE` and the GitHub README): "This is an
unofficial, community conversion. It is not made, endorsed, reviewed or supported by Cohere or
Cohere Labs. 'Cohere' is a trademark of Cohere Inc. and is used here only to identify the
original models."

**Naming** (section 6; the package name was the owner's decision, made on 2026-12-10):

- Descriptive use of the model's name to say what a conversion is made from is the customary
  case section 6 allows. It is what the community does (FluidInference, FluidVoice-Labs,
  BuilderHelm, KitKatL and others name their repositories `cohere-transcribe-...`; report 15),
  and Cohere's own model card links to such third-party repositories (`cstr/cohere-transcribe-2.0-GGUF`)
  in its ecosystem list. Inferred: a Hugging Face repository named like
  `<owner>/cohere-transcribe-2.0-coreml` is low risk, with the disclaimer.
- The project was first called **`CohereTranscribeKit`** (the Swift package, its module and
  the planned GitHub repository). A product name that puts the mark first, as a vendor SDK
  would be named, is the case most likely to be read as official, and Cohere's Terms of Use
  reserve the mark. The options were: (1) keep the name with the disclaimer in the README
  and package description (common practice, small risk); (2) rename the package to a neutral
  name and say "for Cohere Transcribe" in the description; (3) ask Cohere (labs@cohere.com,
  the card's contact) for a brief OK.
  **Decided by the owner on 2026-12-10: option 2.** The package, its module and the project
  are now `TranscribeKit`, and the command-line tool is `transcribekit-cli`.
- Never use Cohere's logo, and do not put the organization name `CohereLabs` in our
  repository names.

## (d) Licenses of what we depend on or studied

| Component | Role | License | Source checked | Consequence |
| --- | --- | --- | --- | --- |
| `transformers` 5.27.0 | PyTorch reference (not shipped; our forward passes are written out, `conversion/ctk/encoder.py` and `decoder.py`, no transformers code on the forward path) | Apache-2.0 | GitHub license API; wheel `LICENSE` | None for shipping; if code is ever copied from it, keep its header |
| `coremltools` 9.0 | conversion (not shipped) | BSD-3-Clause | GitHub API; wheel `LICENSE.txt` | None; the license covers the tool, not the models it writes |
| `torch` 2.7.1 | conversion (not shipped) | BSD-3-Clause style (wheel metadata; GitHub shows "NOASSERTION" for its custom text) | wheel `LICENSE`, `NOTICE` | None |
| `swift-argument-parser` 1.8.2 | dependency of the two command-line tools only, fetched by SwiftPM, not vendored | Apache-2.0 with the Swift Runtime Library Exception | GitHub API; `LICENSE.txt` in the clone | The exception waives the attribution requirement for compiled binaries; nothing to bundle in source |
| `open_asr_leaderboard` normalizers (planned to vendor at `5c801ba`, report 17) | evaluation | Apache-2.0 (repo `LICENSE`); `normalizer.py` header: "Copyright 2022 The OpenAI team and The HuggingFace Team ... Licensed under the Apache License 2.0", and "Most of the code is copy pasted from the original whisper repository" | clone, GitHub API | When vendoring: keep the file headers, add the Apache 2.0 text and a NOTICE line naming the commit; also add Whisper's MIT notice (`openai/whisper` is MIT), since the code originates there (inferred, prudent) |
| `kaldialign`, `opencc`, `wetext`, `regex` (evaluation) | imported, not vendored | Apache-2.0 (`regex`: Apache-2.0 AND CNRI-Python) | PyPI JSON | None |
| `num2words` (evaluation, imported by the normalizer) | imported, not vendored | LGPL | PyPI JSON | Fine when imported as an installed package; do not vendor its code into the MIT tree |
| `soxr` (Python, conversion) | imported | LGPL-2.1-or-later | wheel metadata | Same |

**MIT for our own code:** compatible. MIT code may depend on and sit beside Apache 2.0 and
BSD code; each part keeps its own license, and Apache 2.0's conditions apply only when we
distribute Apache-licensed material (the converted weights, or vendored files). The converted
weights cannot be relicensed to MIT and are not: they are published under Apache 2.0. Two
things to keep straight: the repository's `LICENSE` (MIT) covers our code; the root `NOTICE`
says which files are not ours or carry other terms (the FLEURS-derived fixtures, any vendored
normalizers).

## What only Cohere or a lawyer could settle

1. Whether Cohere's general Usage Policy binds users of the Apache-licensed weights.
2. Whether a Hugging Face repository named like `<owner>/cohere-transcribe-2.0-coreml` is
   acceptable to Cohere as descriptive use. (The question about the package's first name,
   CohereTranscribeKit, no longer arises: it was renamed to TranscribeKit.)
3. Whether any training-data rights travel with the weights (Cohere states it excluded
   non-commercial corpora).
4. Whether float16 rounding and weight scaling make the converted files a "Derivative Work" or
   the same Work in another form. It does not change what we do: we treat them as a
   Derivative Work and meet the stricter duties.

## Files of this assignment that implement the findings

- `release/LICENSE-2.0.txt`: the license text, hash checked by `ctk.package`.
- `release/NOTICE-models.txt`: the Hugging Face repository's `NOTICE`.
- `release/model-card.md`: attribution, statement of changes, disclaimer.
- `NOTICE` (repository root): the GitHub repository's notice.
