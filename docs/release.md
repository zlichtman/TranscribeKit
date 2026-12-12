# Release: what is ready, and how to publish it

Assignment I: prepare the release of the converted models (Hugging Face) and of the Swift
library with its conversion scripts (GitHub), without publishing anything. This page has two
parts: **for the owner** (decisions, commands, checklist) and **the engineering report**
(what `ctk.package` does, the proof that packaged models work, sizes and timings).

**Published on 2026-12-11**, with the owner's go-ahead for each step: the code at
`https://github.com/zlichtman/TranscribeKit`, and the models at
`https://huggingface.co/Pentode/cohere-transcribe-2.0-coreml` (commit `e45ea5e8`, all four
variants, 15.43 GB, compared file by file with the local release folder and then downloaded
again through the library). What follows is the guide as it was written before, kept for the
next release. The license findings are in `docs/research/08-license.md` (not legal advice).

**Added on 2026-12-12**, with the owner's go-ahead: the two 8-bit variants `nano-8bit` and
`2b-8bit` (docs/compression.md), with the model card and the notice brought up to date. The
repository is at commit `e6e3650a` (six variants, 18.07 GB), compared file by file with the
local release folder; both new variants were then downloaded through the library and
transcribed a test clip to the reference text. How it was done, for the next addition: package
and stamp only the new variants (`python -m ctk.package nano-8bit 2b-8bit --repo-id ...
--package-url ... --published-checkout work.nosync/public/TranscribeKit --restamp`), so that the
manifests of the published variants stay as they are; upload the new folders, then `NOTICE` and
`README.md`; run `work.nosync/experiments/hf-publish/verify_remote.py`.

## Status

- 2026-12-10 11:25: started.
- 11:45: license report written (`docs/research/08-license.md`).
- 11:36 to 11:50: `ctk.package` written and tested; all four variants packaged; Swift parity
  of packaged against unpackaged folders for all four; load times measured.
- 12:00: this page written. Done; open problems at the end.

---

# Part 1: for the owner

## What will be published

| Where | What | Size |
| --- | --- | --- |
| Hugging Face, one **model** repository | the folder `work.nosync/release/huggingface/`: `README.md` (the model card), `LICENSE`, `NOTICE`, and one folder per variant | 15.4 GB for all four variants |
| GitHub, one repository | the Swift package (`Package.swift`, `Sources/`, `Tests/`), `conversion/`, `docs/`, `LICENSE`, `NOTICE`, `AGENTS.md`; **not** `Apps/` (the demo app), **not** `work.nosync/` | about 5 MB |

Variant sizes (what each folder uploads):

| Variant | Size | Notes |
| --- | --- | --- |
| `nano-fp16` | 0.89 GB | smallest, fastest; the one to try first |
| `nano-fp32` | 1.77 GB | equals the PyTorch original exactly on every test case |
| `2b-fp16` | 4.26 GB | the large model, fast; Mac only |
| `2b-fp32` | 8.51 GB | the large model, exact; slow to load (about 25 s) |

You can publish fewer variants: build a release folder with only those, so that the model
card lists only what you upload, for example
`work.nosync/venv/bin/python -m ctk.package nano-fp16 2b-fp16 --out work.nosync/release/huggingface-subset --repo-id ... --package-url ...`,
and upload from that folder instead (seconds; it does not touch the full one).

## Decisions only you can make

1. **The Hugging Face repository name** (for example `your-name/cohere-transcribe-2.0-coreml`).
   It goes into the model card's download command. Using "cohere-transcribe" to say what the
   models are converted from is what other converters do; the card carries a clear
   "unofficial" notice.
2. **The name of the Swift package.** Decided on 2026-12-10: `TranscribeKit`. The project
   was first called CohereTranscribeKit. A name that starts with "Cohere" can read as an
   official Cohere product, and Cohere's terms reserve its name, so it was renamed. The
   GitHub repository has the same name, decided on 2026-12-11:
   `https://github.com/zlichtman/TranscribeKit`. (It was created as `Cohere` and renamed
   before the first push, for the same reason and because SwiftPM takes a package's
   identity from the last part of its URL; GitHub redirects the old address.) Details:
   `docs/research/08-license.md`, section (c), "Naming".
3. **Which variants to publish** (all four are ready).
4. **Whether to publish `docs/`** as is. The reports are the evidence behind the numbers on
   the model card, but they also contain internal working notes (agent assignments, usage
   limits). Your call.
5. **Public or private first.** The commands below create the Hugging Face repository as
   private, so that you can look at it before anyone else can; you then switch it to public on
   the website.

## Before you publish: checklist

- [ ] The variants are final. Other engineers may still rebuild them today (the precision
      work, compute-unit recommendations). After any rebuild, re-run the two commands in
      "Prepare the files" and the parity check below; both are quick.
- [ ] Each variant's `config.json` has a `runtime` entry (recommended compute units). None
      has one yet; `ctk.package` warns. It matters most for `2b-fp16`, which only matches the
      original exactly with the decoder on the Neural Engine. Until then the model card tells
      users to set the units themselves.
- [ ] The numbers in `release/variants.json` describe the builds you upload (they come from
      the reports in `docs/`; update them if a variant was rebuilt and re-measured).
- [ ] `python -m ctk.package --verify` prints "all intact".
- [ ] The model card (`work.nosync/release/huggingface/README.md`) has your repository name
      and package URL in it, not `OWNER/REPOSITORY-NAME`.
- [ ] The release files are committed to git (`git status` shows nothing under `release/`,
      `conversion/ctk/package.py`, `NOTICE`, `docs/`): the GitHub export below takes the last
      commit.
- [ ] You have read the "unofficial" notice, `NOTICE` and the license report, and you are
      comfortable with the naming decision.

## Prepare the files (no network)

From the repository folder (quote the path if it has spaces):

```sh
cd /path/to/the/repository

# Build the release folder from the current variants, with your names in the model card.
work.nosync/venv/bin/python -m ctk.package --repo-id YOUR-HF-NAME/YOUR-REPO-NAME \
    --package-url https://github.com/zlichtman/TranscribeKit \
    --published-checkout work.nosync/public/TranscribeKit --restamp

# Check every file against its manifest (sizes and SHA-256).
work.nosync/venv/bin/python -m ctk.package --verify
```

`--published-checkout` records in every manifest the public commit that holds the conversion
code (`published_code`), after checking that the public checkout is clean, pushed, and has the
same `conversion/` folder as this one. `--restamp` writes the manifests anew with that record;
it recompiles nothing and changes no model file. Use both once, just before the first upload.
After that, do not restamp or force a variant you have published unless you mean to publish
it again: its manifest names its version, and a re-run that changes nothing leaves the
manifest alone for that reason.

It prints what it compiled or reused and the size of each variant; it takes seconds when
nothing changed. Open `work.nosync/release/huggingface/README.md` to read the model card.

## Hugging Face: account, repository, upload

1. Create an account at https://huggingface.co/join (if you do not have one).
2. Create an access token: https://huggingface.co/settings/tokens, "Create new token", type
   **Write** (or a fine-grained token with write access to your new repository only). Copy
   it; you paste it in the next step. Do not put it in any file or message.
3. Log in from the terminal (it asks for the token; paste it, nothing is shown as you paste):

   ```sh
   work.nosync/venv/bin/hf auth login
   ```

4. Create the repository, private at first:

   ```sh
   work.nosync/venv/bin/hf repos create YOUR-HF-NAME/YOUR-REPO-NAME --type model --private
   ```

5. Upload, one variant at a time (each command can be re-run to resume if it is
   interrupted), then the three files at the top:

   ```sh
   R=YOUR-HF-NAME/YOUR-REPO-NAME
   D=work.nosync/release/huggingface
   work.nosync/venv/bin/hf upload $R $D/nano-fp16 nano-fp16 --commit-message "Add nano-fp16"
   work.nosync/venv/bin/hf upload $R $D/nano-fp32 nano-fp32 --commit-message "Add nano-fp32"
   work.nosync/venv/bin/hf upload $R $D/2b-fp16   2b-fp16   --commit-message "Add 2b-fp16"
   work.nosync/venv/bin/hf upload $R $D/2b-fp32   2b-fp32   --commit-message "Add 2b-fp32"
   work.nosync/venv/bin/hf upload $R $D/LICENSE   LICENSE   --commit-message "License"
   work.nosync/venv/bin/hf upload $R $D/NOTICE    NOTICE    --commit-message "Notice"
   work.nosync/venv/bin/hf upload $R $D/README.md README.md --commit-message "Model card"
   ```

   Expect 15.4 GB in total. Large files are handled automatically. Check Hugging Face's
   current storage limits for your account type on their pricing page before uploading
   the 2B float32 variant.

6. Look at the repository page: the card renders, the "Files" tab shows the four folders, and
   the license shows as apache-2.0. Then make it public: repository page, Settings, "Change
   repository visibility".

To test the download as a user would (after it is public, or while logged in):

```sh
work.nosync/venv/bin/hf download YOUR-HF-NAME/YOUR-REPO-NAME --include "nano-fp16/*" --local-dir /tmp/ctk-download-test
```

## GitHub: repository without the demo app

Done on 2026-12-11 with the owner's go-ahead: steps 1 to 3 below, into the existing private
repository `zlichtman/TranscribeKit`. It stays private until the owner switches it. Later
releases are step 4.

The simplest way to publish without `Apps/` and without the project's private history
(old commits contain `Apps/` and internal working notes) is to export the last commit to a
new folder and make that a fresh repository, the public checkout:

1. Create an account at https://github.com/signup if needed, and install the GitHub command
   line tool: `brew install gh`.
2. Log in (it opens the browser; you approve there):

   ```sh
   gh auth login
   ```

3. Replace the placeholders in the full repository (the Hugging Face and GitHub names in
   `README.md` and `docs/model-download.md`) and commit. Then export the public tree, start
   a new history and push it to a private repository:

   ```sh
   cd /path/to/the/repository
   release/export_public.sh work.nosync/public/TranscribeKit --test
   cd work.nosync/public/TranscribeKit
   git init -b main
   git add .
   git commit -m "Initial public release"
   gh repo create YOUR-GITHUB-REPO --private --source . --push
   # or, into a repository that already exists and is empty:
   # git remote add origin https://github.com/YOUR-GITHUB-NAME/YOUR-GITHUB-REPO.git
   # git push -u origin main
   ```

   `release/export_public.sh` copies the last commit into a new folder and leaves out the
   demo app, its report and the internal status log; `work.nosync/` is not in git, so it is
   never in the export. The script fails if it finds a local path in the export, lists the
   placeholders still to replace, and with `--test` builds the exported package and runs its
   tests. Make the repository public on its GitHub page (Settings, "Change visibility")
   when you have looked at it.

4. Every later release: commit in the full repository, then bring the public checkout up to
   date and commit there:

   ```sh
   release/export_public.sh work.nosync/public/TranscribeKit --update --test
   cd work.nosync/public/TranscribeKit
   git status                      # exactly what this release changes
   git add -A
   git commit -m "What changed"
   git push
   ```

   `--update` replaces the files git tracks in the public checkout by the new export. It
   refuses a checkout with uncommitted changes and refuses the full repository, so nothing
   is lost; the public history is kept.

5. To keep your e-mail address private in the public commits, use GitHub's no-reply address
   (GitHub, Settings, Emails, "Keep my email addresses private"; then
   `git config user.email <the noreply address shown there>`). Every commit of this project
   so far already uses a no-reply address.

Must not be published: anything under `work.nosync/` (weights, caches, the Python
environment, parity dumps, research scratch), the `.mlpackage`/`.mlmodelc` files on GitHub,
any access token, and `Apps/` if you leave the demo app out.

---

# Part 2: engineering report

## `python -m ctk.package`

`conversion/ctk/package.py`, tests `conversion/tests/test_package.py` (10 tests, 4 s;
synthetic one-op models, no model is loaded, the network is blocked in the tests).

What it does, per variant folder `work.nosync/coreml/<variant>`:

1. Reads `config.json` (refuses a folder without `source_repo`, `source_revision`,
   `precision`, `tokenizer.json`, or one of the three models) and picks the three models
   by `decoder.kind` (`TextDecoder`, or `TextDecoder-stateful`).
2. Compiles each `.mlpackage` with `xcrun coremlcompiler compile` (Core ML compiler
   3600.25.1) into a scratch folder, then moves it into place, so an interruption never
   leaves half a model. If the package's files change during the compile (a re-export in
   progress), it discards the result and stops with a message. A variant folder that already
   holds `.mlmodelc` models is copied instead.
3. Copies `config.json` and `tokenizer.json` unchanged; removes anything else from the
   release folder (for example a model of an older decoder kind).
4. Writes `manifest.json`: every file with size and SHA-256, total size, source repository,
   revision and license, precision, decoder kind, per model the package's description and the
   export options it recorded (separately from coremltools' own keys), the compiler version,
   the repository commit at packaging time (with a flag for uncommitted conversion code), and,
   with `--published-checkout`, the public repository and commit that hold the conversion code.
5. Writes `README.md` (front matter: `license: apache-2.0`, `base_model` = the source
   repositories present, `base_model_relation: quantized`, the 14 languages from the
   configs, `pipeline_tag: automatic-speech-recognition`, `library_name: coreml`, tags),
   `LICENSE` (refused unless its SHA-256 is the Apache 2.0 text's) and `NOTICE`, from
   `release/model-card.md`, `release/variants.json` (measured facts, each with its source
   report) and `release/NOTICE-models.txt`. Unfilled placeholders are an error; variants
   without measured facts get a visible "not measured yet".

Cheap re-runs: a model is recompiled only when the size or modification time of a file under
its package's `Data/` changed (not `Manifest.json`, which coremltools rewrites on every open),
and a file is re-hashed only when its size or modification time changed. Bookkeeping lives in
`work.nosync/release/state/`, outside the uploaded folder. Measured: first run of all four
variants 11 s (compiling 15.4 GB and hashing it); re-run with nothing changed 2 s;
`--verify` of everything (re-hashing 15.4 GB) 5.6 s.

Options: `--repo-id`, `--package-url` (placeholders until given, with a warning),
`--card-only`, `--force`, `--verify`, `--source`, `--out`, `--base-model-relation`. No
network access anywhere.

Compile times (`xcrun coremlcompiler`, per model, this machine, busy):

| Variant | AudioEncoder | CrossKV | TextDecoder |
| --- | --- | --- | --- |
| nano-fp16 | 0.3 s | 0.1 s | 0.1 s |
| nano-fp32 | 0.3 s | 0.1 s | 0.1 s |
| 2b-fp16 | 0.6 s | 0.1 s | 0.2 s |
| 2b-fp32 | 0.6 s | 0.1 s | 0.2 s |

Compiling is fast because the compiler clones the weight file (APFS copy-on-write) rather
than rewriting it; for the same reason the 15.4 GB release folder took only about 3 GB of
free disk space while the source packages are unchanged (it takes its full size once they are
rebuilt).

## Proof that packaged variants work

`swift run -c release --scratch-path "$HOME/Library/Caches/TranscribeKit/spm" ctk-parity
check --model-dir DIR --parity-dir work.nosync/parity/<model> --json ...`, once on the
packaged folder (`work.nosync/release/huggingface/<variant>`, compiled models) and once on the
original folder (`work.nosync/coreml/<variant>`, packages compiled by the runtime), then the
two JSON results compared field by field, ignoring only timings
(`work.nosync/experiments/release/compare_parity.py`; results in
`work.nosync/experiments/release/results/`):

| Variant | Cases | Units | Packaged folder | Original folder | Fields that differ (encoder errors, logit errors, argmax, tokens, texts, chunk bounds) |
| --- | --- | --- | --- | --- | --- |
| nano-fp16 | all 57 | default (encoder, CrossKV GPU; decoder CPU) | PASSED 57/57; tokens equal 55/57 | PASSED 57/57; tokens equal 55/57 | **0** |
| nano-fp32 | 7 (en_us-1852, cmn_hans_cn-1759, ja_jp-1744, both modes; long clip) | default | PASSED 7/7; tokens equal 7/7 | same | **0** |
| 2b-fp16 | 7 (ja_jp-1744, ar_eg-1795, es_419-1729, both modes; long clip) | encoder GPU, CrossKV NE, decoder NE | PASSED 7/7; tokens equal 7/7 | same | **0** |
| 2b-fp32 | same 7 | default | PASSED 7/7; tokens equal 7/7 | same | **0** |

The compiled folders give bit-for-bit the same numbers as the packages. (The harness was the
working-tree build of 11:30 to 11:45, with the Swift runtime's round-2 changes uncommitted;
both forms of each variant ran on the same binary. Re-running `ctk.package` afterwards
recompiled all models to byte-identical files: the compiler is deterministic, so the tested
files are the ones in the release folder.) The cases chosen for
the others are the near-ties of each model (reference-results.md, "Greedy margins") and the
long clip, where a difference would show first.

nano-fp16 on the current build: the two token differences are the known ones,
`cmn_hans_cn-1759` verbatim (step 61, reference gap 0.00059) and `en_us-1852` clean (step 64,
gap 0.034; "2002" without the final period), both below the build's measured logit error
0.267, so the harness (now judging by contract section 7's rule) passes them. This matches the
runtime report's 55/57 and the model card.

One run of the original 2b-fp16 folder crashed in Core ML (MPSGraph: "Error creating
temporary URL ... e5bundlecache ... doesn't exist") and passed on retry: the Core ML cache
folder was deleted under it, most likely by a `ctk.clean` run in another session. See open
problem 3.

## Is loading a compiled folder faster?

Fresh process per run, `transcribekit-cli <en_us-1852 clip> --model-dir DIR --language en
--json` (its `loadSeconds`: load plus warm-up; `compileSeconds`), compiled and original
folders alternated (`work.nosync/experiments/release/load_times.sh`, results
`results/load-<variant>.jsonl`), machine busy (load average 4 to 8):

| Variant | Compiled folder, load (s) | Original folder, load (s) | Original folder, compile (s) |
| --- | --- | --- | --- |
| nano-fp16, 7 rounds (one compiled run lost: no output) | 1.31 to 3.35, median 1.80 (6 runs) | 1.31 to 8.82 (first), median 1.46 | 0.0005 to 0.0012 (runtime cache hit) |
| 2b-fp16 (recommended units), 3 rounds | 29.8 (first), 8.4, 7.9 | 20.4 (first), 8.0, 8.9 | 0.0005 to 0.0010 |

Answer: **no measurable difference once the runtime has compiled a package once.** The
library compiles a package on first use and caches the result
(`~/Library/Caches/TranscribeKit/CompiledModels`), and later loads use that cache; the
first-ever load of a package adds the compile (0.1 to 0.6 s per model, table above). What
dominates loading is Core ML's own device-specific preparation (the e5rt cache): 20 to 30 s for
2b-fp16 and up to 9 s for nano-fp16 on the first load after the cache was cleared, about 8 s and
1.5 s afterwards; it applies to both forms equally.

The real benefits of shipping compiled models are elsewhere: no compile step on the user's
device; no second full copy of the model in the user's Caches folder (the runtime's compiled
cache on this machine is 27 GB now, 42 entries, from superseded builds); and a folder that an
iOS app can bundle or download and load directly.

## Disk use

- `work.nosync/release/`: 15.4 GB of files (14 GB by `du`), currently sharing most blocks with
  `work.nosync/coreml/` (APFS clones). Rebuild-safe; delete with `shutil.rmtree` or re-create
  any time.
- `python -m ctk.clean` ran after the parity batch (removed 32.6 GB of caches and temporary
  models of all sessions). Free space during the work: 621 to 695 GB.
- Left behind, not mine to delete: `~/Library/Caches/TranscribeKit/CompiledModels`
  (27 GB, the runtime's compile cache; not covered by `ctk.clean`, runtime open problem 5).

## Open problems

1. **The decoder packages record no export options.** `CrossKV` and `TextDecoder` carry only
   coremltools' keys, so the manifest cannot show, for example, that `2b-fp16`'s decoder is the
   `--ne-rewrite` build. Fix belongs to `ctk.export_decoder` (write its options into
   `user_defined_metadata`, as `export_encoder` does); `ctk.package` picks them up
   automatically.
2. **No `runtime` entry in any `config.json` yet.** For `2b-fp16` this means users get the
   decoder on the CPU (55/57) unless they set units; the card says how. Expected from the
   precision round.
3. **`ctk.clean` running in one session breaks Core ML loads in another** (seen once here, a
   crash, passed on retry; and my own cleanup removed other sessions' temporary models). Worth
   a lock file or a "jobs running" check in `ctk.clean`.
4. **The nano-fp16 encoder in `work.nosync/coreml` is the "precise" build** with no `qk_scale`
   / `ffn_scale` keys, i.e. not rebuilt with the 2B rollout's code; if it is rebuilt with the
   precision round's recipe, re-run `ctk.package` and the full nano-fp16 parity, then update
   `release/variants.json`.
5. **Model packages carry no author or license metadata.** The card, `LICENSE` and `NOTICE`
   cover it legally; setting `author` and `license` in the exports would make a model file
   self-describing when separated from the repository.
6. (Done later the same day: the repository now has a root `README.md`. Its Hugging Face
   and GitHub names are placeholders until the owner chooses them.)
7. The library has no Hugging Face download yet (`ModelStore` has only the local store); the
   card tells users to download with the `hf` command. Adding it needs the final repository
   name.
8. Speed numbers on the card are from a busy machine and one Mac; no idle-machine, iPhone or
   word-error-rate figures exist yet (marked as gaps on the card).
