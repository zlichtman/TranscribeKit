# Word timestamps and subtitles

Use `WordAligner` to put words on the timeline of a finished recording. A second
Core ML model reads the sound and the supplied words, finds a path through Cohere's
CTC scores and refines the starts and ends with the boundary head. No network or
second speech decoder is involved at runtime.

The aligner is optional. The released transcription variants still work on their own.
For an editor with a waveform, playback and corrections, use
[Caption Studio](../Examples/CaptionStudio/).

## Get the aligner

It is a download of its own (606 MB), beside the transcription models:

```swift
let store = HuggingFaceModelStore(repository: "Pentode/cohere-transcribe-2.0-coreml")
let aligner = try await WordAligner(store: store)  // downloaded and checked the first time
```

An app that pins the store's `revision` needs a commit that has the `word-aligner` folder: one of
version 0.6.0 or later. On the command line, `transcribekit-cli download --model word-aligner --repo
Pentode/cohere-transcribe-2.0-coreml` prints the folder to pass as `--aligner-dir`.

## Build the aligner yourself

You need this only to change the conversion or to check it.

Use an Apple silicon Mac with Xcode 26 or later. Run these commands from this checkout.
The conversion tooling uses Python 3.12 and checks for 100 GB free on the working volume,
as described in [the conversion guide](../conversion/README.md). The exported aligner
itself occupies about 600 MB. The first download needs internet access.

```sh
uv venv --python 3.12 work.nosync/venv
py=work.nosync/venv/bin/python
uv pip install --python "$py" -r conversion/requirements.txt
uv pip install --python "$py" -e conversion
"$py" -m ctk.export_aligner --out work.nosync/nano-aligner
```

The destination must be new. It contains `WordAligner.mlpackage`, `tokenizer.json`,
`alignment_tokenizer.json`, `LICENSE` and `NOTICE`. Keep the two tokenizers with the
model. Swift compiles and caches the package on first use. You can also ship a compiled
`WordAligner.mlmodelc` alongside the tokenizers in place of the package.

The aligner defaults to `.cpuAndNeuralEngine` on both Mac and iOS. The speech
recognizer still follows its own configuration. To compare another execution path,
pass `computeUnits:` to `WordAligner`. Prefer the default for captioning. The test
below records the effect of choosing other processors on the same machine.

## Swift

Load the models once and reuse them. `modelDirectory` is any TranscribeKit speech
variant and `store` the one above. For a folder you built or bundled, use
`WordAligner(modelDirectory:)`.

```swift
import TranscribeKit

let transcriber = try await Transcriber(modelDirectory: modelDirectory)
let aligner = try await WordAligner(store: store)
let source = try await CaptionAudio(contentsOf: fileURL)
let transcript = try await transcriber.transcribe(samples: source.samples)
let alignment = try await aligner.align(transcript, samples: source.samples)

for word in alignment.words {
    print(word.start, word.end, word.text)
}
let srt = SubtitleFormat.srt.render(alignment.subtitles)
try srt.write(to: outputURL, atomically: true, encoding: .utf8)
```

`CaptionAudio` decodes local audio or the first audio track in a recognized movie to
16 kHz mono. Use the same samples for both models. With a file you can also call
`transcriber.transcribe(contentsOf:)` followed by `aligner.align(transcript, contentsOf:)`.
That convenience form decodes the file twice. The original chunk ranges must cover
the recording exactly. Sample counts alone cannot identify a different recording of
equal length. For movies use these single-file APIs or `CaptionAudio` to preserve
presentation offsets. The audio-only batch loader reads tracks directly.

- For a known transcript of **one clip up to 35 seconds**, use
  `try await aligner.align(text: words, contentsOf: fileURL, language: .english)`.
  This requires only the aligner. It places the given words in order and cannot
  establish whether someone actually said them. Gross mismatches can fail or give
  misleading times.
- For **long recordings**, pass the complete `Transcription`. The aligner uses each
  final chunk's unprocessed text and exact starting sample, including after retries.
  A trailing closure receives the completed and total chunk counts. Cancellation is
  checked between chunks and during the alignment search. In-flight Core ML calls finish.
- Times are seconds from the start of the file. Japanese and Chinese entries can be
  word pieces. `text` names the timed item. `caption` also carries leading spaces and
  nearby punctuation. Whitespace is normalized, as are Unicode compatibility forms.
  Silence without a transcript produces no cues.
- `ctcOnlyChunks` lists zero-based indices where there was no feasible fine-grained
  placement for all the words. These chunks fall back to the coarser CTC path.
  A chunk that cannot fit even that path reports an error.
- Subtitle generation looks for sentence ends and pauses of 700 ms or more. It aims for
  up to six seconds and two balanced lines of up to 42 columns each. CJK characters
  count as two columns. A single long word stays intact. Edit `cue.text`, or call
  `try cue.retimed(start:end:)` to move the caption while preserving the word times.
  When retiming manually, keep neighboring cues in order. Rendering treats text as
  plain text and omits empty cues. WebVTT escapes markup; SubRip has no escapes, so its
  text is written as it is.

## Command line

Build the executable from this checkout. The download command prints the path to the
installed speech model. If you already have that path, set `nano` directly.

```sh
build="$TMPDIR/TranscribeKit-spm"
swift build -c release --scratch-path "$build" --product transcribekit-cli
cli="$(swift build -c release --scratch-path "$build" --show-bin-path)/transcribekit-cli"
nano="$("$cli" download --model nano-8bit --repo Pentode/cohere-transcribe-2.0-coreml)"
aligner="$("$cli" download --model word-aligner --repo Pentode/cohere-transcribe-2.0-coreml)"
"$cli" talk.mov --model-dir "$nano" --aligner-dir "$aligner" --subtitles srt > talk.srt
"$cli" talk.mov --model-dir "$nano" --aligner-dir "$aligner" --json > talk.json
"$cli" align short.wav --aligner-dir "$aligner" --language en --subtitles vtt < words.txt > short.vtt
```

The `align` command takes UTF-8 on standard input or `--text`, and returns the alignment
as JSON unless you select `--subtitles srt` or `--subtitles vtt`. It does not load a
transcriber. The `transcribe` command keeps its regular text output unless you request
a format. With `--json --aligner-dir` it adds `alignment.words`, `alignment.ctcOnlyChunks`,
`alignmentLoadSeconds` and `alignmentSeconds`. The existing `timings.total` measures
transcription alone. With `--polish --json` the times follow `unprocessedText`. Subtitle
output excludes polishing because removing or rewriting words would invalidate times.

For an automatic language prompt, the CLI includes `inferredLanguage` when the on-device
recognizer can identify the original transcript. This is an estimate from text, restricted
to the 14 supported languages with a 0.8 confidence threshold and a minimum of six word
units. It is independent of the speech decoder. Live partial transcripts do not carry times.

## Repeat the comparison

The conversion pins [Cohere Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/tree/bb5db01cc62986c11ea68c7e141ca95a262cc35b).
Use the [published transcripts and times](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano/blob/bb5db01cc62986c11ea68c7e141ca95a262cc35b/tests/samples.json)
and the matching audio from the same revision.

```sh
export CTK_SNAPSHOT_DIR="$("$py" -c 'from ctk.export_aligner import REPO, REVISION
from huggingface_hub import snapshot_download
print(snapshot_download(REPO, revision=REVISION, allow_patterns=["tests/*", "*.json", "alignment_tokenizer/*"]))')"
export CTK_ALIGNER_DIR="$PWD/work.nosync/nano-aligner"
export CTK_MODEL_DIR="$nano"
swift test -c release --scratch-path "$build" --no-parallel \
  --filter 'WordAlignerTests|SubtitleTests|CaptionAudioTests|LaneFeedTests'
"$py" -m pytest -q conversion/tests/test_export_aligner.py
```

The timing comparison force-aligns **supplied reference text** for 28 clips in 14
languages, in both verbatim and clean modes. It checks all timed items and their starts
and ends. The table shows results on the development Mac. No phone measurements are
included. The same reference clips informed the choice of export settings, so these
are regression checks. They measure agreement with the published model outputs.

| Alignment model | Allowed processors | Package bytes | Exact out of 3,812 | Largest difference |
| --- | --- | ---: | ---: | ---: |
| Included mixed precision | CPU + Neural Engine | 602,048,066 | 3,808 | 10 ms |
| Included mixed precision | CPU + GPU | 602,048,066 | 3,806 | 80 ms |
| Included mixed precision | CPU only | 602,048,066 | 3,700 | 370 ms |
| Earlier float16 baseline | CPU + Neural Engine | 595,735,699 | 3,784 | 90 ms |
| Earlier float16 baseline | CPU + GPU | 595,735,699 | 3,806 | 10 ms |
| Experimental 8-bit encoder blocks | CPU + GPU | 325,422,506 | 3,780 | 240 ms |
| Experimental 8-bit blocks 9–18 only | CPU + GPU | 453,465,897 | 3,796 | 80 ms |

The default kept every difference within one 10 ms feature frame. Set
`CTK_ALIGNER_UNITS=ne`, `gpu`, `cpu` or `all` before running
`WordAlignerTests.matchesReferenceWordTimes` to override the processor preference.
The 40 ms limit is the same for every run. The GPU and CPU-only overrides exceeded
it here. Core ML can assign individual operations to different processors, and
hardware, OS and available accelerators can affect the results. Verify on a physical
device before drawing conclusions about iPhone performance or timing quality.
The separate end-to-end test transcribes the recordings before checking cue coverage,
order and serialization. See [the model contract](model-contract.md#9-optional-word-aligner)
for the two heads and time grids.
