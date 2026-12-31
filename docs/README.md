# Documentation

These pages are the engineering record of the port: what was built, how each stage was
checked against the original PyTorch models, and what was measured. They were written while
the work was done, so they are detailed and dated, and they say plainly what failed or was
not verified.

Start here:

- [guide.md](guide.md): using the library in an app: downloads, and what each feature does and costs.
- [How to time words and export subtitles](word-timestamps.md) covers the optional aligner,
  the Swift and CLI interfaces, and the comparison with Cohere's reference timings.
- [models.md](models.md): every variant with its size, speed, accuracy and limits.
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
- [compression.md](compression.md): variants with 8-bit weights, half the size: what was
  measured, what holds and what does not (6 bits, the 2B encoder on the Neural Engine).

Use [Caption Studio](../Examples/CaptionStudio/) for file captions or
[live dictation](../Examples/TranscribeDemo/) on iPhone, iPad or Mac.
The reports refer to working files under `work.nosync/`, the default working folder of the
conversion scripts (see [conversion/README.md](../conversion/README.md)). They are not in this repository.
