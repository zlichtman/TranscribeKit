# ctk: conversion toolkit

Python side of the port: the PyTorch reference (`transformers` 5.27.0,
`CohereAsrV2ForConditionalGeneration`, float32, CPU, eager attention, greedy, batch size 1),
the parity dumps the Core ML and Swift code are checked against, the Core ML export, and the
release packaging.
The interface it produces is fixed in [`docs/model-contract.md`](../docs/model-contract.md).

Run every command from the repository root. The path contains spaces: quote it.

## Environment

```sh
uv venv --python 3.12 work.nosync/venv
uv pip install --python work.nosync/venv/bin/python -r conversion/requirements.txt
uv pip install --python work.nosync/venv/bin/python -e conversion
```

`requirements.txt` pins the direct dependencies to the tested versions; `pyproject.toml` lists the
same packages. `import ctk.common` (which every module does first) points `HF_HOME` at
`work.nosync/hf`. The first run downloads the snapshots (`model.safetensors`: Nano 0.9 GB, 2B 4.0 GB); after
that, set `HF_HUB_OFFLINE=1`. Use the CPU: PyTorch on MPS crashed inside `generate`.

## Standalone word aligner

```sh
work.nosync/venv/bin/python -m ctk.export_aligner --out work.nosync/nano-aligner
```

This optional export uses a pinned Nano revision. It writes a new directory with the
two-head Core ML package, both tokenizers, a license and a notice. It leaves the ASR
variants and their manifests unchanged. See [timing and caption examples](../docs/word-timestamps.md)
for the recording fixtures and Swift verification.

## Reference runner

```sh
# Bundled clips (tests/samples.json of the snapshot, 28 clips x 2 modes), compared with
# Cohere's expected transcripts; writes work.nosync/reference/<model>/results*.json
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model nano
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model nano --dither 0
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model nano --detect-language

# Any file, any length, through the processor's loading, resampling and chunking
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.reference --model nano \
    --audio work.nosync/reference/long/long_en_90s.wav --language en --mode verbatim
```

`--model 2b` runs the 2B model (about 9 GB of RAM in float32; run one model at a time).

## Parity dumps

```sh
# All 28 clips in both modes -> work.nosync/parity/<model>/<sample_id>__<mode>/
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.dump_reference --model nano
# Some cases only
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.dump_reference --model nano \
    --cases en_us-1671__row_000110__verbatim
# Long audio -> work.nosync/parity/<model>/longform/<file stem>/
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m ctk.dump_reference --model nano \
    --long work.nosync/reference/long/long_en_90s.wav --language en
# Format check of the dumps
HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest conversion/tests/test_dump_format.py
```

The files and their fields are specified in `docs/model-contract.md`, section 5. Measured results:
[`docs/reference-results.md`](../docs/reference-results.md).

## Core ML export

A variant is one model at one precision: `nano-fp32`, `nano-fp16`, `2b-fp32`, `2b-fp16`. Each is
a folder under `work.nosync/coreml/` with three Core ML packages (`AudioEncoder`, `CrossKV`,
`TextDecoder`), `tokenizer.json` and `config.json`.

```sh
# All four variants with the default recipes, each followed by the Swift parity check
conversion/build_all.sh
# Some variants only, or without the check
conversion/build_all.sh nano-fp16
CHECK=0 conversion/build_all.sh 2b-fp32

# The two steps by hand
work.nosync/venv/bin/python -m ctk.export_encoder --model nano --precision fp16
work.nosync/venv/bin/python -m ctk.export_decoder --model nano --precision fp16 --kind explicit
```

With no further options each export uses the recipe for that model and precision in
`ctk/recipes.py`, which also holds the compute units written to `config.json` (`runtime`). float32
builds are the plain reference function. float16 builds use exact rewrites that lower the float16
error on Core ML (query/key weights scaled by 256, SiLU and sigmoid computed from `exp`, and for 2B
a feed-forward scale that guards against overflow). A flag overrides one setting:
`--activation`, `--qk-scale`, `--ffn-scale`, `--sub-scale`, `--ne-rewrite` / `--no-ne-rewrite`.
Why each setting was chosen: [`docs/encoder-export.md`](../docs/encoder-export.md), [`docs/decoder-export.md`](../docs/decoder-export.md)
and [`docs/compression.md`](../docs/compression.md).

Python-side checks of a built variant against the dumps (the Swift harness, `ctk-parity check`, is
the one that decides):

```sh
work.nosync/venv/bin/python -m ctk.export_encoder --model nano --check work.nosync/coreml/nano-fp16
work.nosync/venv/bin/python -m ctk.export_decoder --model nano --precision fp16 --kind explicit --check-only
```

A 2B export needs up to 17 GB of memory and about a minute. Exports and checks refuse to start with
less than 100 GB of free disk space.

### A float16 recipe for the Neural Engine

The Neural Engine computes a matrix product with an absolute error that does not depend on the size
of the values, so a layer whose outputs are small loses a visible share of them there. The default
2B recipe makes this worse: its feed-forward scale shrinks every feed-forward's output 32 times, and
the 2B encoder is wrong on the Neural Engine with it. A second, named recipe (`ne`,
`NAMED_ENCODER_RECIPES` in `ctk/recipes.py`) keeps that guard for the one block that needs it and
runs the layers with small outputs at larger scales, one power of two per layer
(`AudioEncoder(layer_scales=...)`; like every scale, an exact rewrite):

```sh
# The float16 variant 2b-fp16-ne (CrossKV and decoder as for 2b-fp16), then its 8-bit variant
conversion/build_all.sh 2b-fp16-ne 2b-8bit-ne
# By hand
work.nosync/venv/bin/python -m ctk.export_encoder --model 2b --precision fp16 --recipe ne
work.nosync/venv/bin/python -m ctk.export_decoder --model 2b --precision fp16 --kind explicit --out work.nosync/coreml/2b-fp16-ne

# Where the per-layer scales come from: the value ranges of the encoder on the bundled clips
work.nosync/venv/bin/python -m ctk.layer_scales --model 2b                 # measure, print the scales
work.nosync/venv/bin/python -m ctk.layer_scales --model 2b --check 2b-ne   # compare with the table in ctk/recipes.py
# ... and fail if, with that table, a SwiGLU product or an attention output projection could overflow float16 on any input
work.nosync/venv/bin/python -m ctk.layer_scales --model 2b --check 2b-ne --certain
# Any other set of scales, for experiments: a JSON file, layer name -> power of two
work.nosync/venv/bin/python -m ctk.export_encoder --model 2b --precision fp16 --layer-scales FILE --out DIR
```

The float16 encoder is as large with this recipe as without (3.7 GB) and still does not load on the
Neural Engine; the variant that does is its 8-bit form, `2b-8bit-ne`. The cause, the measurements and
what each scale contributes: [`docs/compression.md`](../docs/compression.md), "2B on the Neural Engine".

## Weight compression

A compressed variant is made from the packages of a built float16 variant, so that the float16
rewrites stay in the graph: only the storage of the weights changes (8-bit or 6-bit lookup tables,
or 8-bit linear), not the operations, the compute precision or the interface. What was measured,
what is recommended and what is not: [`docs/compression.md`](../docs/compression.md).

```sh
# A named variant: source, settings per model and compute units come from ctk/recipes.py (COMPRESSED_VARIANTS)
work.nosync/venv/bin/python -m ctk.compress --variant nano-8bit
work.nosync/venv/bin/python -m ctk.compress --variant 2b-8bit-ne         # from work.nosync/coreml/2b-fp16-ne
work.nosync/venv/bin/python -m ctk.compress --variant nano-8bit --plan   # what would be compressed; writes nothing
# Any other setting, for experiments
work.nosync/venv/bin/python -m ctk.compress --source work.nosync/coreml/nano-fp16 --out DIR --name NAME \
    --method palettize --bits 6 --group-size 16 --keep-category depthwise --models AudioEncoder
```

It writes the three packages, `config.json` (the float16 variant's, renamed, with its own `runtime` and
a `weights` entry), `tokenizer.json` and `compression.json` (every constant, what was done with it,
and the error of each compressed weight). It loads no model, and it does not modify the source
packages. The parity check and the evaluation are the same as for any variant (`ctk-parity check`,
`ctk-parity transcribe`); a compressed variant is judged on word error rate, not on tokens.

## Release packaging

```sh
# Compiled models, manifest, model card, license and notice -> work.nosync/release/huggingface/
work.nosync/venv/bin/python -m ctk.package --repo-id OWNER/REPOSITORY --package-url https://github.com/OWNER/REPOSITORY
work.nosync/venv/bin/python -m ctk.package --verify
```

Nothing is uploaded. The templates are in `release/`.

## Evaluation

Word error rates against ground truth and against the reference, with bootstrap intervals
(`ctk.eval`; how to run it and the results in [`docs/evaluation.md`](../docs/evaluation.md)). Extra packages:
`uv pip install --python work.nosync/venv/bin/python -r conversion/requirements-eval.txt`.

```sh
PY=work.nosync/venv/bin/python; E=work.nosync/eval
$PY -m ctk.eval.score --selftest                       # reproduces the leaderboard's saved scores, offline
$PY -m ctk.eval.prepare --set bundled28                # manifest of the 28 bundled clips (no download)
HF_HUB_OFFLINE=1 $PY -m ctk.reference --model nano --manifest $E/manifests/bundled28.jsonl --mode verbatim \
    --out $E/results/nano-reference-fp32/bundled28.verbatim.given.jsonl --resume
"$HOME/Library/Caches/TranscribeKit/spm/release/ctk-parity" transcribe --model-dir work.nosync/coreml/nano-fp16 \
    --manifest $E/manifests/bundled28.jsonl --mode verbatim --out $E/results/nano-fp16/default/bundled28.verbatim.given.jsonl
$PY -m ctk.eval.score --manifest $E/manifests/bundled28.jsonl --results $E/results/nano-fp16/default/bundled28.verbatim.given.jsonl \
    --target $E/results/nano-reference-fp32/bundled28.verbatim.given.jsonl --json $E/scores/nano-fp16.json
$PY -m ctk.eval.compare --manifest M --a REFERENCE_RESULTS --b VARIANT_RESULTS --target truth --margin 0.10
$PY -m ctk.eval.report --scores $E/scores --out $E/report.md
# A flip to examine: parity dumps for chosen utterances, then the stage-by-stage check
HF_HUB_OFFLINE=1 $PY -m ctk.dump_reference --model nano --manifest M --ids ID1,ID2 --mode verbatim
```

`ctk.eval.prepare --set <key> --allow-download` reads the public test sets at pinned revisions; it
refuses without that flag, and refuses sets whose terms are not clearly permissive.

## Disk space

Core ML keeps a compiled copy of every model a process loads. Run the cleanup after a batch of
model loads; it removes only this project's Core ML caches and leftover temporary models, and keeps
what a running job may be using:

```sh
work.nosync/venv/bin/python -m ctk.clean            # --dry-run lists what would go
```
