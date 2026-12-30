# Using TranscribeKit in an app

Start with the [README](../README.md): adding the package, transcribing a file, live dictation.
This page has the rest: downloads, and what each feature does and costs.

## Downloading models

- The first use of a variant downloads it (0.5 GB for `nano-8bit`). Every file is checked
  against the size and SHA-256 in the variant's manifest, and an interrupted download resumes
  where it stopped. Later launches use the copy in `Application Support/TranscribeKit/Models`
  and make no network request.
- To show progress, pass a `progress` closure to `Transcriber(model:store:progress:)`, or
  download ahead of time with `try await store.directory(for: "nano-8bit") { progress in ... }`.
- For an app you ship, pin the files you tested: pass a full commit hash as `revision`.
  The store then gives exactly that commit's files and needs no network once they are on
  disk. A branch such as `"main"`, or a tag, keeps the version it resolved to at first use
  until the app calls `store.update(_:)`, which downloads only the files that changed.
- Each downloaded version is a folder of its own whose files never change, so a model being
  loaded is never modified underneath. A version that only a branch used is deleted after
  the branch has moved on, once no running program uses it. A version a pinned app was
  given stays until the app calls `store.removeOtherVersions(of:)`; do that after a
  successful load, to reclaim what earlier releases of the app pinned.
- `store.downloadedModels()` lists what is on disk, `store.remove(_:)` deletes a variant,
  and `store.removeUnusedFiles()` reclaims what interrupted downloads left.
- The files are as trustworthy as the repository and the TLS connection to it. To fix the
  exact files at build time, also pin each variant's manifest SHA-256
  (`manifestSHA256: ["nano-8bit": "..."]`).
- Failures throw `ModelDownloadError` (no network, model not found, not enough space, and
  so on), each with a message that says what to do.
- You can also fetch a variant folder yourself and load it from there:

  ```sh
  hf download Pentode/cohere-transcribe-2.0-coreml --include "nano-8bit/*" --local-dir ./models
  ```

  ```swift
  let transcriber = try await Transcriber(modelDirectory: URL(filePath: "models/nano-8bit"))
  ```

The design, what is verified and what is not: [model-download.md](model-download.md).

## Features

- **Words and captions.** [Load the optional Nano aligner](word-timestamps.md) for word
  times, SRT and WebVTT. `CaptionAudio` can decode a file once for both models, including
  the first audio track of a local movie on its presentation timeline.
- **Language.** `Transcription.language` stays `nil` when you omit the prompt language.
  `inferredLanguage` runs Apple's on-device language recognizer on the original text.
  It considers the 14 supported languages and returns `nil` for short or uncertain text.
- **Audio.** Any format AVFoundation reads, of any length. It is resampled to 16 kHz mono
  and cut into windows of at most 35 s, as the original model's processor does.
- **Live dictation.** `LiveTranscription` marks words as confirmed when two passes agree.
  Stop the microphone and append its last samples before you call `finish()`. It ignores
  later samples and processes all queued audio in segments of at most 35 seconds, even
  if the timer never ran. Concurrent calls to `finish()` return the same result or error.
  To discard a recording, call `cancel()`. The update stream ends without a final update
  and pending calls to `finish()` throw `CancellationError`.
- **Dictation in turns** (from version 0.5). An app that ends a turn at every short pause cuts sentences
  in half, and the model hears the second half without the first. Give the next turn the one
  before it, and the model hears both but writes only what is new. The one before may still be
  finishing:

  ```swift
  let next = LiveTranscription(transcriber: transcriber, sampleRate: 48_000,
                               options: options, after: previous)
  ```

  With turns that end after 0.8 s of silence, the word error rate over 902 English test
  recordings went from 4.24 to 3.89% with `nano-8bit` and from 3.58 to 3.23% with `2b-8bit-ne`
  (3.68 and 3.08% without any splitting). Each pass then covers up to 15 s of earlier speech
  too. Not measured on an iPhone. After "It tells you
  the amounts they participated." the next turn is "in percentages and in time as well." instead
  of "In percentages and in time as well,", and `LiveTranscriptionUpdate.continuesSentence` says
  that the full stop before it came too early.
- **Several files at once.** `transcriber.transcribe(contentsOf: [url1, url2, ...])` returns
  one result per file and is faster than a call per file: while one file is decoded, the
  next is read and run through the audio encoder on another thread. A file that fails (a
  missing file, unreadable audio) does not stop the others. From version 0.3 such a batch,
  and one recording longer than 35 s, is decoded in lanes: one decoder call advances up to
  16 chunks at once, in two to three times the time of a call for one chunk (over all test
  sets, 555 against 142 times real time for `nano-8bit`; 3 of 1,817 texts differ). The lane functions load in
  the background after everything else; `Configuration.decodesInLanes = false` turns them off.
- **Ready at once.** A model is usable as soon as the part of it that runs any audio is
  loaded; the parts that make short audio faster are loaded in the background and used as
  they arrive. `await transcriber.waitUntilFullyLoaded()` waits for them, and
  `Transcriber.Configuration(loading: .complete)` makes `init` wait, for measurements and
  for tests that compare outputs.
- **Compute units and memory.** Each variant's `config.json` names where each of its models
  runs best (GPU, Neural Engine or CPU), and the library follows it. Pass a
  `Transcriber.Configuration` to choose yourself. `Transcriber.Configuration.lowMemory`
  runs everything on the Neural Engine, which keeps the app's memory lowest: for an app
  that sits in the menu bar and hears short dictation, that costs no speed.
- **Guards.** Three protections against known failures of the model are on by default and
  can each be switched off in `TranscriptionOptions`: audio under 1 s is padded (the model
  invents sentences on very short audio), a repetition loop is stopped, and the number of
  tokens is limited by the length of the audio. They change none of the 57 test cases. From
  version 0.5 a loop of whole sentences is seen too, and the chunk that looped is transcribed
  again in two halves, so that what was said there is not lost.
- **Names and terms** (from version 0.4). `TranscriptionOptions(vocabulary: ["Faifman", "EBITDA"])`
  listens for words the model may not know, in live dictation too. On six English test sets
  (1,017 recordings, the lists made from their own names plus 200 others each), 87% of the
  names and terms came out right with `nano-8bit` instead of 79%, and 89% instead of 83%
  with `2b-8bit-ne`; the word error rate went from 3.24 to 3.07% and from 2.62 to 2.52%. It
  also helps in the other languages tried (Arabic and Chinese were not). A listed word is now
  and then written where another was said (15 and 9 times in two and a half hours), so list
  the words you use, not everyday ones, and the forms you use: "Warszawa" does not cover
  "Warszawie". Files are then transcribed one chunk at a time, `nano-8bit` at about 50 times
  real time and `2b-8bit-ne` at about 28 on the M5 Pro. The part of the model that uses the
  list is loaded last: `await transcriber.waitUntilFullyLoaded()` before the first audio that
  needs it. Without a list nothing changes. Not measured on an iPhone.
- **Clean-up of dictation.** `TranscriptPolisher` takes out what dictation leaves in:
  filler words, repeated words, false starts, and what the speaker took back ("on Monday,
  no, sorry, Tuesday" becomes "on Tuesday"). It uses the language model that ships with the
  system (Apple Intelligence, iOS 26 and macOS 26 or later), so nothing leaves the device.

  ```swift
  let options = TranscriptionOptions(mode: .clean, postProcessor: TranscriptPolisher())
  let result = try await transcriber.transcribe(contentsOf: url, options: options)
  result.text             // polished
  result.unprocessedText  // as the speech model wrote it
  ```

  A language model can change more than it should, so every rewrite is checked and used
  only if it adds no word and leaves out only fillers, repeats and taken-back words.
  Otherwise the text stays as dictated. On 47 test texts with the model of macOS 27.2, 39
  came out as they should, none lost or changed anything the speaker said, and the rest
  stayed as dictated in whole or in part; one or two sentences take 0.2 to 0.6 s. Where the
  system has no language model, the pass changes nothing (`TranscriptPolisher.availability`
  says why). The method and its limits: [polish.md](polish.md).
- **Your own pass.** `TranscriptionOptions.postProcessor` takes any
  `TranscriptPostProcessor`, a pass over the finished text.
