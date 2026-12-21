# Format 2: encoder windows and a decoder that starts a chunk in one call

Format 2 is the second layout of a variant folder (`format_version: 2` in `config.json`).
It computes the same functions as format 1 (docs/model-contract.md) with the same weights,
and runs faster. The Swift runtime reads both formats. Everything here was measured on a
MacBook Pro with an M5 Pro on macOS 27.3, mostly with the 8-bit Nano; the scripts and raw
results are not part of the repository.

## 1. Why

Version 0.1.0 measured 130 times real time on the quick evaluation sets where another
Core ML port of the same model reports 185 on its model card. Three things cost the time:

| Cause in format 1 | Measured | What format 2 does |
| --- | --- | --- |
| The encoder always runs its 35 s window. | A 5 s window takes 6.6 ms on the Neural Engine, the 35 s one 57 ms; on the GPU 11 ms against 28 ms. | One encoder function per window length; a chunk runs in the shortest that holds it. |
| The six prompt tokens are six decoder calls, and CrossKV is a seventh. | A decoder call costs one pass over its weights whether it is given one token or six: 0.8 ms. Seven calls: about 7 ms a chunk. | `prefill`: CrossKV's work and the whole prompt in one call, 0.8 to 0.9 ms. |
| Every array handed to a model is copied to where the model runs. | A decoder step on the Neural Engine: 1.10 to 1.15 ms with ordinary arrays, 0.92 to 0.95 ms with IOSurface-backed ones. | The cache and the tensors between models live in IOSurface-backed float16 arrays, and outputs are written into them (`outputBackings`). This also speeds up format 1. |

A step also reads its cross-attention inputs and its cache at every call, so the decoder
comes in sizes: 0.94 ms a step with 438 frames and 512 slots, 0.81 ms with 128 and 128.

## 2. The variant folder

```
<variant>/                  e.g. nano-fp16, nano-8bit
  AudioEncoder.mlpackage    functions window_512 … window_3500
  TextDecoder.mlpackage     functions prefill_128, step_128, prefill_256, step_256,
                            prefill_438, step_438
  tokenizer.json
  config.json               format_version 2
```

Each model is a Core ML multifunction package (iOS 18, macOS 15): its functions share one
set of weights, so seven windows take the disk space of one encoder (Nano 8-bit: 381 MB
for the encoder, 89 MB for the decoder). There is no CrossKV model.

### AudioEncoder, `window_<T>`

`T` is the window in feature frames (10 ms each): 512, 1024, 1536, 2048, 2560, 3072, 3500.

| | Name | Shape | Meaning |
| --- | --- | --- | --- |
| in | `input_features` | `[1, T, 128]` float32 | As in format 1, for a window of `T` frames. |
| in | `feature_mask` | `[1, T]` float32 | 1 for valid frames, else 0. |
| out | `encoder_output` | `[1, S(T), D]` | `S(T) = ceil(ceil(ceil(T / 2) / 2) / 2)`: 64, 128, 192, 256, 320, 384, 438. |

The encoder uses rotary positions and masks padding, so its output on a chunk's valid
frames does not depend on the window: `window_512` and `window_3500` compute the same
function on a 4 s chunk. They are separate conversions, so their float16 results differ in
rounding (section 6).

### TextDecoder, `prefill_<S>` and `step_<S>`

`S` is the cross-attention length in encoder frames: 128, 256, 438. `N(S)` is the cache of
that size: 128, 256, 512 slots.

`prefill_<S>` starts a chunk:

| | Name | Shape | Meaning |
| --- | --- | --- | --- |
| in | `input_ids` | `[6]` int32 | The prompt (contract section 3). |
| in | `encoder_output` | `[1, S, D]` | The chunk's valid encoder frames first, zeros after. |
| in | `encoder_mask` | `[1, S]` float32 | 1 for valid encoder frames. |
| out | `logits` | `[1, 16384]` float32 | For the first token after the prompt. |
| out | `new_keys`, `new_values` | `[L, 4, 6, 128]` | Cache slots 0 to 5. |
| out | `cross_keys`, `cross_values` | `[L, 8, S, 128]` | What CrossKV returns in format 1, for `step_<S>`. |

It equals CrossKV followed by six steps (PyTorch: logits within 1.1e-5, cross-attention
tensors identical; `conversion/tests/test_decoder.py`).

`step_<S>` is format 1's explicit-cache step with `cross_keys`, `cross_values` and
`encoder_mask` of length `S` and a cache of `N(S)` slots.

A chunk starts in the smallest size that holds its valid encoder frames. If its text
outgrows the cache, the runtime copies the cache and the cross-attention tensors into the
next size and goes on (`WindowedDecoderSession`); 128 slots hold the text of 10 s of audio
in all but rare cases.

## 3. `config.json`

Format 1's keys, with these changes:

```json
{
  "format_version": 2,
  "encoder": {"...": "...", "windows": [512, 1024, 1536, 2048, 2560, 3072, 3500]},
  "decoder": {"kind": "prefill", "prompt_tokens": 6, "cross_frames": [128, 256, 438],
              "cache_slots": [128, 256, 512], "...": "..."},
  "runtime": {"macos": {"encoder": "gpu", "decoder": "ne", "encoder_512": "ne",
                        "encoder_1024": "ne", "windows": "512,1024,2048,3500"},
              "ios": {"encoder": "ne", "decoder": "ne"}}
}
```

- `encoder.windows` and `decoder.cross_frames` are ascending and end in the full sizes
  (3500 and 438); `decoder.cache_slots` has one entry per cross-attention length and ends
  in `max_tokens`.
- `runtime.<platform>.encoder_<T>` names compute units for one window where it runs best
  elsewhere than the other windows.
- `runtime.<platform>.windows` lists the windows that platform loads (the full window is
  always loaded). The list belongs to the recommended placement: a caller who chooses the
  encoder's compute units gets every window.
- `runtime.<platform>.decoder_sizes` lists the decoder sizes that platform loads, by
  cross-attention length (the largest is always loaded).
- There is no `crosskv` entry.

The example above is the 8-bit Nano. For iOS every variant names the full sizes alone
(`"windows": "3500", "decoder_sizes": "438"`): section 5, "On an iPhone".

## 4. Where the windows run

On the Neural Engine the encoder's time grows with the window; on the GPU it starts
higher and grows slowly. Median time of one window inside the runtime, 8-bit Nano, over
the clips of three evaluation sets (a call per file):

| Window | 512 | 1024 | 1536 | 2048 | 2560 | 3072 | 3500 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Neural Engine, ms | 6.6 | 13.5 | 22.6 | 29.6 | 39.1 | 47.9 | 57 |
| GPU, ms | 11.2 | 12.3 | 17.3 | 19.0 | 23.7 | 24.9 | 28 |

(The GPU's 512 and 1024 are from a run with every window on the GPU. The GPU is slower when
it has idled: after the decoding of a long text the next window takes up to twice its
usual time, which these medians include; right after another GPU call the 1536-frame
window takes 14.6 ms and the 3072-frame one 20.8 ms.)

A window on the GPU costs memory in the app; one on the Neural Engine costs almost none.
Three evaluation sets, a call per file, two runs each:

| Windows loaded on a Mac | Earnings-22 | Monsoon | FLEURS (14 languages) | Memory in the app |
| --- | --- | --- | --- | --- |
| 512 and 1024 on the Neural Engine, five on the GPU | 207 to 213 | 201 to 207 | 174 to 175 | 647 MB |
| 512 and 1024 on the Neural Engine, 2048 and 3500 on the GPU (**the default**) | 202 to 207 | 201 to 209 | 172 to 174 | 411 MB |
| 512 and 1024 on the Neural Engine, 3500 on the GPU | 197 to 203 | 176 to 187 | 158 to 161 | 304 MB |
| All seven on the Neural Engine (`Transcriber.Configuration.lowMemory`) | 180 to 184 | 191 to 194 | 168 to 169 | 69 MB |

(Times real time. Version 0.1.0 uses 325 MB.) So a Mac loads four windows of Nano by
default. An app that mostly hears short audio, such as dictation, loses nothing with
`lowMemory`: audio up to 10 s runs on the Neural Engine in every row.

2B is different: its windows run on the GPU alone (only `2b-8bit-ne` computes correctly on
the Neural Engine), its time there grows faster with the window (48, 55, 67, 86, 96, 104
and 120 ms from 512 to 3500 frames, 8-bit), and further windows cost no memory that shows
beside its 2.2 to 2.4 GB. A Mac loads all seven: 95 to 96 times real time on Earnings-22
and 85 to 87 on Monsoon, against 88 to 92 and 82 with four.

## 5. Loading

A format-2 variant runs any audio with its full window and its largest decoder size. The
other windows and sizes only make shorter audio faster, and each costs time to load,
most of all the first time an app loads the model, when Core ML prepares each function
for its hardware:

| Load of one function | First time in an app | Later |
| --- | --- | --- |
| A window on the Neural Engine | 10 to 12 s | 0.5 s |
| A window on the GPU | 2.2 s | 0.1 s, and 0.3 s for its first prediction |
| `prefill_<S>` / `step_<S>` on the Neural Engine | 2.4 s / 3.2 s | 0.1 s each |

So the runtime loads in two parts (`WindowedLoader`, `WindowedBackend.Remainder`): first
what runs any audio, then the rest, shortest audio first. `Transcriber.Configuration.loading`
says what `init` waits for:

| | Usable after, later launches | Usable after, first launch | Everything loaded after |
| --- | --- | --- | --- |
| `.progressive` (the default) | 0.6 s | 8.4 s | the same as `.complete`, in the background |
| `.complete` | 2.5 s | about 50 s | |
| Version 0.1.0 | 0.5 s | 4.5 s | |

With `.progressive` a piece loaded in the background is run once on arrays of its own and
then handed to the pipeline, which takes it into use when its next chunk starts. Until
then a chunk runs in a longer window or a larger decoder size: the same computation,
slower. `Transcriber.isFullyLoaded` and `waitUntilFullyLoaded()` tell when it is over. The
tools of this repository load completely, so that their measurements do not depend on
timing.

### On an iPhone

Nothing of format 2 is measured on a phone yet, and one thing there differs from a Mac in
a way that matters: an app's memory includes the models the Neural Engine runs (version
0.1: 0.8 GB for the 8-bit Nano and 2.6 GB for the 8-bit 2B on an iPhone 16 Pro Max, which
gives an app about 3.5 GB), and the system ends an app that takes too much. Whether two
functions of one package share their weights on the Neural Engine is not known. If they do
not, the seven windows of the 8-bit Nano are 2.6 GB. So:

- For iOS every variant's `config.json` names the full window and the largest decoder size
  alone, which is what version 0.1 loads (`recipes.IOS_LOADS_THE_FULL_SIZES_ONLY`). A phone
  then gains the prompt in one call and the shared arrays, not yet the shorter windows.
- Before any further piece is loaded, on any platform that sets an app a memory limit, the
  runtime asks how much the app may still take and leaves the piece out if its files and
  a reserve of 0.6 GB do not fit (`MemoryRoom`). So a config that names more windows is safe
  to try on a device, which is the next measurement to make.

### Findings

Two findings that shaped the loading:

- Loads do not run faster side by side. The Neural Engine prepares one function at a time:
  two functions of a decoder size loaded together took 4.7 and 7.8 s where they take 2.4
  and 3.2 s in turn.
- A function of a multifunction package takes longer to load on the GPU for the first time
  than the same function in a package of its own (2.2 s against 0.7 to 0.8 s for the
  encoder). Later loads are the same (0.1 s). Packages of their own would store the weights
  once per function, so this is accepted.

## 6. Batches and long audio

`Transcriber.transcribe(contentsOf: [URL])` and a single transcription of audio longer than
one chunk run as a pipeline of two stages: while a chunk is decoded, the next one is read,
turned into features and encoded on another thread
(`TranscriptionEngine.transcribe(batch:completed:)`). The encoder on the GPU and the
decoder on the Neural Engine then work at the same time. Two models on the Neural Engine
take turns instead, so beside the decoder a chunk is encoded in the shortest window that is
not on the decoder's compute units (on a Mac: a GPU window, also for short audio).

## 6b. Lanes (version 0.3)

A batch of two or more files, or one recording longer than 35 s, is decoded in lanes: the decoder function
`lanes16_<S>` steps up to 16 chunks in one call, each chunk with its own token, position, cache and audio
(`ctk.decoder.LaneStep`; every array lane first, so one lane's part is one block). A call's time is mostly the
reading of the weights, which the lanes share. Neural Engine of an M5 Pro, Nano float16, ms per call:

| Lanes | 128 frames, 128 slots | per token and lane | 438 frames, 512 slots | per token and lane |
| --- | --- | --- | --- | --- |
| 1 | 1.84 | 1.84 | 2.03 | 2.03 |
| 4 | 1.79 | 0.45 | | |
| 8 | 2.36 | 0.30 | 4.24 | 0.53 |
| 16 | 3.34 | 0.21 | 6.99 | 0.44 |

The lane function of the 438-frame size keeps 256 cache slots (5.75 ms a call against 7.08 with 512; the
35 s chunks of seven recordings joined from LibriSpeech clips made at most 158 tokens). A text that outgrows its lane is decoded again on its own.

The runtime (`TranscriptionEngine.transcribeInLanes`, `LaneSet`) loads the lane functions in the background after
everything else. A thread loads audio and computes features, two encoder threads (one preferring the GPU's windows,
one the Neural Engine's) encode each chunk in the shortest window that holds it, and each chunk takes a free lane
of the smallest decoder size that holds it, where `prefill_<S>` starts it. One call then steps every busy lane of a
size, and a lane whose text ends takes the next chunk at once. Results come back in order and per file.
`Transcriber.Configuration.decodesInLanes` turns it off; models without lane functions (0.2) decode one chunk at a
time, and the 0.2 library ignores the lane functions of a 0.3 model (checked: version 0.2.0 transcribes a
recording with the 0.3 `nano-8bit`).

Results, times real time, quick sets, `nano-8bit`, M5 Pro, one run each at background priority (`taskpolicy -b`,
so the Mac stayed in use). The first column was run a day earlier with a development build whose path for one chunk
at a time is the released one, so read the gain as approximate:

| Set | one chunk at a time | lanes |
| --- | --- | --- |
| AMI | 84 | 305 |
| Earnings-22 | 130 | 509 |
| Monsoon | 158 | 519 |
| VoxPopuli | 166 | 466 |
| LibriSpeech clean / other | 127 / 117 | 488 / 417 |
| FLEURS, 14 languages | 137 | 637 |
| Silence and noise | 435 | 941 |
| All 1,817 utterances | 142 | 555 |
| The first four pooled | 134 | 469 |

One run of the lanes at normal priority gave 576 over the first four sets and 642 over all eight; one chunk at a
time was not run again at normal priority.

Accuracy in lanes, `nano-8bit`: word error rate 3.71% over the quick sets, as one chunk at a time; AMI 8.34, Earnings-22
4.98, Monsoon 3.21, VoxPopuli 1.85, LibriSpeech clean 1.09 and other 2.55, FLEURS 4.23 (mean of 14), words on 1 of 100
clips without speech. 1,785 of 1,817 utterances get exactly the original's tokens (1,786 one chunk at a time); two
differ where the repetition guard acts, the others at tokens whose two best candidates the original separates by at
most 0.14 logits. The texts equal those of one chunk at a time in 1,814 of 1,817.

Seven recordings of 42 s to 5 min, one at a time: 134 -> 221 (measured with one encoder thread). `2b-8bit-ne` on the
first four sets: 83 one chunk at a time, 125 and 118 in lanes with one encoder thread, 116 with the two of the
release; the 2B encoder is the limit there. Every variant with lane functions passes the 57-case check with the
original's tokens in as many cases as in 0.2 (that check decodes one chunk at a time).

## 7. Results

Speed, times real time, quick evaluation sets (1,817 utterances, 5.3 h), median of three
rounds in which every configuration ran each set one right after the other. Another
program was using the machine's CPU during these rounds (load average about 3), which
both sides share.

| Set | Version 0.1.0 | Format 2, a call per file | Format 2, one batch call | Batch, every window on the GPU |
| --- | --- | --- | --- | --- |
| AMI | 70.8 | 155.9 | 171.5 | 195.6 |
| Earnings-22 | 163.8 | 212.3 | 267.1 | 266.8 |
| Monsoon | 126.6 | 205.3 | 261.0 | 284.7 |
| VoxPopuli | 134.9 | 198.6 | 256.6 | 299.2 |
| LibriSpeech clean | 104.0 | 172.9 | 206.9 | 235.9 |
| LibriSpeech other | 99.7 | 174.1 | 196.7 | 233.4 |
| FLEURS, 14 languages | 123.2 | 177.9 | 232.4 | 252.7 |
| Silence and noise | 448.0 | 704.2 | 768.5 | 784.6 |
| The first four pooled | 130.2 | 200.1 | 248.9 | 266.7 |
| All eight pooled | 128.9 | 196.9 | 246.1 | 270.0 |

Both sides are the 8-bit Nano with its recommended compute units; these rounds ran before
the Mac's list of windows was cut to four (section 4: 0 to 3% slower) and before the rule
of section 6, which brings the batch call on the recommended units to 182 to 317 per set
(AMI 182 to 188, Earnings-22 269 to 273, Monsoon 296 to 309, VoxPopuli 308 to 317,
LibriSpeech clean 240 to 245, other 226 to 228; two runs on a quieter machine).

Median time of one clip, a call per file: AMI 20 ms (0.1.0: 50), Earnings-22 108 ms
(136), Monsoon 47 ms (73), VoxPopuli 45 ms (73).

Accuracy is unchanged. Word error rate over the quick sets, 8-bit Nano: 3.70% for format 2
and 3.71% for version 0.1.0; no set differs by more than 0.02 points. 98.1% of utterances
get exactly the tokens of the PyTorch original (0.1.0: 98.5%), and every difference is at a
token whose two best candidates the original separates by a small margin. The parity
harness passes 57 of 57 cases. Texts differ between two placements of the same variant in
about 3 of 1,000 utterances (18 of 5,451 between the short windows on the Neural Engine and
on the GPU), again at near-ties.

The 2B model, quick sets, word error rate (0.1.0 in brackets): LibriSpeech clean 1.03%
(0.99%), other 2.13% (2.13%), the four Open ASR sets 3.6% macro (3.6%), FLEURS 14 languages
2.95% (2.96%), 0 of 100 silence and noise clips with words (0). The same for `2b-8bit`,
`2b-8bit-ne` on the recommended units and `2b-8bit-ne` with everything on the Neural Engine
(2.78% over all tokens for each). 99.0% to 99.1% of utterances get exactly the original's
tokens, every difference again at a near-tie. `nano-fp16`: 3.72%, 99.1%. `2b-fp16` was not
scored on the quick sets; it passes the 57-case check with the original's tokens in 56.

2B speed, times real time, a call per file (one batch call in brackets), median of three
rounds against 0.1.0 on the same files: `2b-8bit` over the first four sets 83.1 (126.0),
0.1.0 52.0; `2b-8bit-ne` on Monsoon 90.5 (131.4), 0.1.0 48.3, and on Earnings-22 94.9
(139.3), 0.1.0 70.4; `2b-8bit-ne` with everything on the Neural Engine 79.6 and 81.3, in
0.25 GB of app memory. A 2B decoder step takes 1.4 to 1.6 ms (0.1.0: 1.9).

## 8. Building a variant

```
cd conversion
python -m ctk.windows --model nano                        # float16: the parts, then the two packages
python -m ctk.windows --model nano --compress nano-8bit   # 8-bit lookup tables from the float16 parts
python -m ctk.windows --model nano --only TextDecoder     # rebuild one model's functions
```

Variants are built in `work.nosync/coreml/v2/<variant>/`. Each function is first a package
of its own under `parts/` (not part of a release); `coremltools`' `save_multifunction`
merges them and stores constants with equal bytes once. For that the lookup tables of two
functions must be the same arrays, so `ctk.compress.palette_cache` computes each weight's
table once and reuses it (which also makes the seven windows compress in the time of one).

One trap, found by a test that loads the models on the CPU: `prefill` first stacked
CrossKV's per-layer results and then sliced each layer out again. That is the same
function, but Core ML's CPU backend took more than 90 s to load it (0.2 s without the
stack). Each layer now reads its keys and values directly.

## 9. Tried and dropped

- Several tokens in one decoder call (the argmax fed back inside the graph). K steps in
  one call cost K times one step, so nothing is gained; and an argmax in the graph moves
  the whole call to the CPU unless it is written as a one-hot product.
- A decoder step that takes each layer's cache as its own input, and one with split
  attention: both slower than the stacked step (1.06 ms against 0.95).
- Float16 logits, and a position computed by the caller: no measurable difference.
- 8-bit weights on the GPU are slower than float16 there (11.2 ms against 8.0 for the 5 s
  window) and faster on the Neural Engine (6.4 against 8.3). A variant with a float16
  encoder for the GPU would gain 2 to 3% on long audio for twice the download.

## 10. Open

- An iPhone: nothing of format 2 is measured on a phone yet (section 5). The shorter
  windows should matter most there: on the phone's Neural Engine the 35 s window of the
  8-bit Nano takes 81 ms.
- Decoding several chunks in one decoder call (lanes). Rows in a call are nearly free, so
  a batch or a long recording could be decoded several times faster; the decoder is what
  limits the batch call now (93% of its time).
