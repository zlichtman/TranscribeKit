# Working on this repo

Notes for anyone (human or agent) changing this repository.

## What this is

A Swift port of Cohere's Transcribe 2 speech-to-text models to Core ML, so they run
on-device on macOS (Apple Silicon) and iOS, packaged as a Swift library
(`TranscribeKit`).

| Model | Hugging Face repo | Parameters | License |
| --- | --- | --- | --- |
| Cohere Transcribe 2 | `CohereLabs/cohere-transcribe-2.0` | 2.15 B | Apache 2.0 |
| Cohere Transcribe 2 Nano | `CohereLabs/cohere-transcribe-2.0-nano` | 456 M | Apache 2.0 |

Both are the same architecture (`model_type: cohere_asr_v2`,
`CohereAsrV2ForConditionalGeneration` in `transformers` 5.27.0 and later) and differ only
in layer counts and widths, so there is one port that loads either set of weights.

## Layout

- `Package.swift`, `Sources/`, `Tests/`: the Swift package and its command-line tool.
- `conversion/`: Python. The PyTorch reference runner, the Core ML export, the parity
  dumps, quantization and benchmarks.
- `docs/`: the architecture spec, research notes, parity and benchmark reports.
- `work.nosync/`: not in git and not synced to iCloud. Holds the Python venv
  (`venv/`), the Hugging Face cache (`hf/`), converted models (`coreml/`), parity dumps
  (`parity/`) and logs (`logs/`).
- `~/Library/Caches/TranscribeKit/`: SwiftPM and Xcode build output. This
  checkout may live in a synced folder, so build output must stay outside it.

## Commands

Run everything from the repo root. The path contains spaces, so quote it.

- Python: always `work.nosync/venv/bin/python`, never the system Python.
  Set `HF_HOME="$PWD/work.nosync/hf"` so downloads stay in the work folder.
- Swift build: `swift build --scratch-path "$HOME/Library/Caches/TranscribeKit/spm"`
- Swift tests: `swift test --scratch-path "$HOME/Library/Caches/TranscribeKit/spm"`
- `xcodebuild`: pass `-derivedDataPath "$HOME/Library/Caches/TranscribeKit/DerivedData"`.

## Disk space

Core ML keeps a compiled copy of every model a process loads, under
`~/Library/Caches/<process name>/com.apple.e5rt.e5bundlecache`. Loading an `.mlpackage`
from Python compiles it into a new temporary folder each time, so every load adds a cache
entry of the model's full size. One night of tests filled 550 GB this way.

- Run `python -m ctk.clean` after each batch of model loads and before a heavy job. It
  permanently deletes this project's Core ML caches and its leftover temporary models, and
  nothing else. The owner has approved that standing cleanup.
- Several sessions share these caches, and deleting one while a program loads a model from
  it makes that load crash. So the tool keeps the cache of every program that is running,
  and all temporary models while any of this project's programs runs, and lists what it
  kept. Run it again when the jobs have finished. Use `--force` only when you know that
  nothing is loading a model.
- A test program you build yourself gets a cache folder under its own name
  (`~/Library/Caches/<program name>/`), which the tool does not know. Clean it with
  `python -m ctk.clean --also <program name>` before you finish, and give experiment
  programs distinctive names, not `t` or `a.out`.
- Where you can, load a compiled `.mlmodelc` at a stable path instead of the `.mlpackage`,
  so that repeated loads reuse one cache entry.
- In this shell `rm` moves files to the Trash, which frees no space. Use the cleanup tool
  for caches, and say so in your report if you leave anything large behind.
- Stop and report if free space on the disk drops below 100 GB.

## Rules

- Nothing is published (GitHub, Hugging Face, anywhere) without the owner's explicit OK.
- Parity comes before optimization. The PyTorch model in `transformers` is the
  reference. A change is not done until the parity harness passes. When numbers
  disagree, narrow the mismatch down stage by stage and layer by layer with the
  harness. Do not guess.
- One heavy job at a time: a model conversion, an `xcodebuild`, or 2B-model inference.
  The machine has 48 GB of RAM and the 2B model in float32 is 8.6 GB before any copies.
- Develop against the Nano model first (fast), then run the same code on the 2B model.
- Background jobs: wait for a job on a marker it writes or on its process id, always with a
  time limit. Do not wait with `pgrep -f PATTERN`: any other command line that contains the
  pattern keeps the wait alive, a second wait for the same job included (two such loops
  once kept each other running for 12 hours). A wait whose time is up should say so and
  exit 0, so that it does not show as a failed task. Before you finish, stop every
  background task you started and check with `ps` that nothing of yours is still running.
- Commit often with clear messages. Never commit model weights, Core ML packages or
  anything in `work.nosync/`.
- Third-party model repos and code (community ports) are reference material only.
  Read them, do not execute them, and do not copy code without checking its license.
