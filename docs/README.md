# Documentation

These pages are the engineering record of the port: what was built, how each stage was
checked against the original PyTorch models, and what was measured. They were written while
the work was done, so they are detailed and dated, and they say plainly what failed or was
not verified.

Start here:

- [model-contract.md](model-contract.md): the binding interface between the conversion and
  the Swift runtime. Model inputs and outputs, the prompt and decoding loop, the audio front
  end, the parity dump format, the tolerances, and the published manifest.
- [benchmarks.md](benchmarks.md): agreement with the reference, speed and memory of the
  released variants, with the method.
- [evaluation.md](evaluation.md): the evaluation harness and the accuracy results on public
  test sets.
- [model-download.md](model-download.md): how models are downloaded on first use, the
  on-disk layout, and what was verified.
- [polish.md](polish.md): the clean-up pass for dictation on the system's language model,
  the check that keeps it from changing what was said, and what was measured.

How each part was built and checked:

- [reference-results.md](reference-results.md): the PyTorch reference on the bundled clips.
- [encoder-export.md](encoder-export.md), [decoder-export.md](decoder-export.md): the Core ML
  conversions.
- [swift-frontend.md](swift-frontend.md): audio loading, feature extraction, chunking and
  the tokenizer in Swift.
- [swift-runtime.md](swift-runtime.md): the runtime, the command-line tool and the parity
  harness.
- [2b-rollout.md](2b-rollout.md): what the 2B model needed beyond Nano.
- [compression.md](compression.md): variants with 8-bit weights, half the size: what was
  measured, what holds and what does not (6 bits, the 2B encoder on the Neural Engine).
- [release.md](release.md): how the release files are packaged and published.

Research notes, in `research/`:

- [08-license.md](research/08-license.md): licenses of the models, the test data and the
  dependencies. Not legal advice.
- [11-precision-float16-ane.md](research/11-precision-float16-ane.md): float16 and the
  Neural Engine, and why the float16 exports are built the way they are.
- [14-decoding-and-features.md](research/14-decoding-and-features.md): decoding behaviour,
  the guards, and a specification for word timestamps.
- [15-existing-ports.md](research/15-existing-ports.md): other ports of these models.
- [16-apple-platform-2026.md](research/16-apple-platform-2026.md): Core ML and Core AI on
  the current systems.
- [17-evaluation-plan.md](research/17-evaluation-plan.md): the evaluation plan the harness
  follows.

Some pages mention files that are not published: working files under `work.nosync/` (model
weights, parity dumps, experiment logs), a demo app, and an internal status log. The
commands and results they refer to are reproduced in the pages themselves.
