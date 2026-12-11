# 16. The Apple platform in December 2026: what it offers for running Transcribe 2

Researcher report. Scratch files: `work.nosync/experiments/platform/`. Machine: M5 Pro, macOS
27.2.1, Xcode 27.2 (SDK 27.2), other jobs running (all timings indicative).

## Status

- 2026-12-09 19:3x (first researcher): report created; SDK interfaces copied to
  `work.nosync/experiments/platform/sdk-coreai/`, Apple docs to `.../web/appledoc/`,
  coreai-torch and coreai-opt docs to `.../web/coreai-torch/`, `.../web/coreai-opt/`; three
  Core ML toy experiments (`.../exp/e01..e03`). Cut off after ~15 minutes.
- 2026-12-10 (second researcher): verified and extended the Core AI section from the SDK,
  the system libraries, Apple's documentation and Apple's three repositories; installed
  Apple's Core AI Python tools in a separate venv and ran C01-C06 (toy, placement, Nano
  encoder natural and BC1S, Instruments proof, dual-backend Swift package); found the
  stateful-model CPU load failure (E04) and the QK-norm fp16 floor problem; wrote sections
  2-6, recommendations and the unverified list. **Report complete for this pass.**

(Sections are filled in as findings arrive. Anything not yet written is not done.)

---

## 1. Core AI: what it is (the most important topic)

### 1.1 Identity, availability, relation to Core ML

| Question | Answer | Evidence |
| --- | --- | --- |
| What is it? | A new public Apple framework, `import CoreAI`, "Run AI models in your app on Apple silicon", with its own model format (`.aimodel`), runtime, compiler, cache, Python tools and Instruments support. | `documentation/coreai` (saved: `web/appledoc/documentation__coreai.txt`); SDK `System/Library/Frameworks/CoreAI.framework` plus six subframeworks `CoreAIAsset/Cache/Common/Compiler/Delegates/Runtime` in `System/Library/SubFrameworks/` |
| OS versions | macOS, iOS, iPadOS, Mac Catalyst, tvOS, visionOS, watchOS **27.0** and later. Every public symbol is `@available(macOS 27.0, iOS 27.0, ...)`. Nothing back-deploys. | `sdk-coreai/CoreAIRuntime.readable.swift` (every declaration); docs page header "PLATFORMS: iOS 27.0, ..." |
| Devices | Runtime: any device that runs OS 27 (CPU, GPU, Neural Engine delegates; `ComputeUnitKind.availableKinds` reports what exists). Ahead-of-time compilation (`coreai-build`) only targets "devices that support Apple Intelligence": A17 Pro or later, M1 or later, Vision Pro M2; not tvOS or watchOS. | `ComputeUnitKind` in `CoreAIDelegates.readable.swift`; `documentation__coreai__compiling-core-ai-models-ahead-of-time.txt` (Note). Which iPhones run iOS 27 at all: UNVERIFIED here. |
| Separate runtime or layer on Core ML? | **Separate runtime.** On this Mac, `CoreML.framework` links `MIL.framework` and `Espresso.framework` (Core ML's classic stack); `CoreAI.framework` links none of them. CoreAIRuntime links Metal, MPS, Accelerate, IOSurface, CoreVideo and a private `ODIE` framework; CoreAIDelegates links `BNNSCoreAIDelegate` (CPU) and `MetalPerformanceShadersGraph` (GPU); CoreAICompiler lazy-loads `libODIECompiler.dylib`. | `dyld_info -dependents` on `/System/Library/Frameworks/CoreML.framework/CoreML`, `/System/Library/Frameworks/CoreAI.framework/CoreAI` and `/System/Library/SubFrameworks/CoreAI*.framework/*` (run 2026-12-10) |
| `.mlpackage` / `.mlmodelc` | Not loadable by Core AI: `AIModel(contentsOf:)` takes `.aimodel` (portable, MLIR-based) or `.aimodelc` (AOT-compiled per device architecture). There is no Core ML importer in the SDK or in Apple's tools; the path is PyTorch -> `coreai-torch` -> `.aimodel`. | `AIModel.init(contentsOf:options:)` in `CoreAIDelegates.readable.swift`; compile article; `coreai-torch` README |
| Is Core ML deprecated? | **No deprecation markers.** Core ML in SDK 27.2 has no `API_DEPRECATED` on `MLModel`, `MLState`, `MLComputePlan` etc. (only the old `MLModelCollection` sunset and the synchronous compile call). But Core ML received **no new API in OS 27** and only two small additions in OS 26 (`MLMultiArrayDataTypeInt8`; `pointwiseMin/Max` of `MLTensor` with a scalar). Apple's Core AI overview sends only non-neural models to Core ML: "If your app uses model types other than neural networks, such as decision trees or tabular feature engineering, see Core ML." Reading: Core ML continues and is supported, but new neural-network work at Apple goes to Core AI. | `grep` of `CoreML.framework/Headers` and `CoreML.swiftmodule/arm64e-apple-macos.swiftinterface`: availability counts show 136 symbols at macOS 15.0, 5 at 26.0, **0 at 27.0**; Core AI overview text |

### 1.2 Model format and toolchain

- **`.aimodel`**: a portable package (a directory) holding the program as MLIR bytecode with
  the weights (`main.mlirb`, `main.hash`, `metadata.json`, verified on our exports in 1.6) plus
  and metadata (`AIModelAsset.Metadata`: author, license, description, creation date,
  creator-defined key-value pairs). One package holds several named functions
  (`AIModel.functionNames`, `loadFunction(named:)`), with weight sharing between functions
  (Apple's NE LLM exports expose `extend_{ctx}_{len}`, `prompt_opt_*`, `gather_embeddings_*`
  entry points "from one dynamic `torch.export` via Core AI shape specialization",
  `coreai-models/skills/skills/model-authoring/references/neural_engine_rules.md`, section
  "Neural Engine functions").
- **`.aimodelc`**: output of `xcrun coreai-build compile X.aimodel --platform iOS
  --min-deployment-version 27.0 [--preferred-compute neural-engine|gpu]`, one file per device
  architecture (`X.<arch>.aimodelc`, arch = `AIModel.deviceArchitectureName`, e.g. `h16c`
  for a Mac and `h18p` for an iPhone per Apple's skill notes). Apple recommends hosting the
  per-arch files and downloading only the matching one (Background Assets). Needs the Metal
  Toolchain component (`xcodebuild -downloadComponent MetalToolchain`), not installed on
  this machine. An `.aimodelc` can be *larger* than the `.aimodel` (GPU compile stores shared
  weights once per function; static shapes expand per-block int8 to float)
  (`common_issues.md`, "`.aimodelc` can be larger").
- **Converter: `coreai-torch`** (repo `apple/coreai-torch`, BSD-3-Clause, PyPI
  `coreai-torch` 0.4.4 of 2026-11-18, HEAD `5a36d12` 2026-12-07). Takes a
  `torch.export.ExportedProgram` (decomposed with `get_decomp_table()`), not TorchScript.
  Requires Python >= 3.11 and **torch >= 2.8** (our venv has torch 2.7.1, so it cannot be
  installed there); tests pin torch 2.13.0 and transformers 4.57.3. Depends on
  `coreai-core==1.0.0` (PyPI, binary wheels for macOS 26 arm64 and Linux x86_64, uploaded
  2026-11-18, no project URL in its metadata; documented by Apple at
  `apple.github.io/coreai-torch/main/coreai-core` as the Python authoring and runtime package
  `coreai.authoring` / `coreai.runtime`). Version 0.4.x: young (5 releases).
  Features: composite ops (`rms_norm`, `rope`, `sdpa`, `layer_norm`, `group_norm`, ...),
  custom lowerings, inline Metal kernels (`TorchMetalKernel`), externalization of
  submodules, mutable state via `state_names` and the custom op
  `coreai::mutable_slice_update`, `set_static_shape_config()` for iOS static shapes.
- **Optimizer: `coreai-opt`** (repo `apple/coreai-optimization`, BSD-3-Clause, PyPI 0.5.0 of
  2026-11-20, "Development Status :: 3 - Alpha", torch >= 2.8, torchao >= 0.15). Quantization
  (W8, W4 per-block, activation quantization), palettization (k-means LUT, per-tensor or
  per-group-channel, 2/4/6/8 bit, vector LUT on newer NE), pruning, FP4/FP8 types. It has
  **three export backends: `Torch`, `CoreML` ("Core ML format with compression metadata
  buffers") and `CoreAI`** (`web/coreai-opt/api__generated__coreai_opt.ExportBackend.html.txt`),
  so it is also a candidate compression tool for our Core ML path (to be checked against
  coremltools.optimize).
- **Apple's recipes: `apple/coreai-models`** (BSD-3-Clause, HEAD `08deb37` 2026-12-09):
  export recipes for ~40 model families including **`whisper`** (encoder-decoder ASR) and
  **`parakeet`** (FastConformer encoder + TDT decoder, i.e. the same encoder family as ours),
  a Swift package with `CoreAISpeech` (`SpeechRecognitionModel`, offline and streaming
  transcription), LLM engines with KV-cache handling, and "skills" files with Apple's
  empirical authoring rules for the Neural Engine and the GPU.

### 1.3 Swift API surface (complete public surface, SDK 27.2)

Load and run (from `CoreAIDelegates` / `CoreAIRuntime` interfaces):

```swift
import CoreAI
let model = try await AIModel(contentsOf: url, options: .default)        // specializes + caches
// or: try await AIModel.specialize(contentsOf:options:cache:cachePolicy:)  // ahead of first use
guard let fn = try model.loadFunction(named: "decode_step") else { ... }
var x = NDArray(shape: [1, 1], scalarType: .int32)
var outputs = try await fn.run(inputs: ["input_ids": x], states: views, outputViews: outViews)
let logits = outputs.remove("logits")?.ndArray
```

- `SpecializationOptions`: `.default` (system picks CPU/GPU/NE combination for lowest
  latency), `.cpuOnly`, `init(preferredComputeUnitKind: .cpu | .gpu | .neuralEngine)`,
  `allowedComputeUnitKinds`, `expectFrequentReshapes` (skip per-shape re-optimization for
  dynamic shapes). No precision knob at load time (precision is fixed at export).
- `AIModelCache` (`.default`, or `init?(appGroup:)` shared between apps), `Policy.default` /
  `.persistent`, purge on storage pressure / source change, always invalidated on OS update;
  `bookmarkData` + `AIModel(resolvingBookmark:)` to load without the source file.
- `InferenceFunction.run(inputs:states:outputViews:) async throws`: **states and outputs
  can be caller-owned buffers** (`MutableViews`), so a KV cache can live in an `NDArray`
  (or an `MTLBuffer` / `IOSurface` via `NDArray.MutableRawView(metalBuffer:)`) that the app
  owns and passes to every call; outputs can be written in place into preallocated views.
  This is the zero-copy path Core ML lacks (Core ML has `MLState`, opaque, plus
  `outputBackings`).
- `InferenceFunction.encode(inputs:states:outputViews:to: ComputeStream)`: asynchronous
  encoding onto a `ComputeStream`, optionally wrapping the app's own `MTLCommandQueue`;
  work on one stream is serialized by data dependencies; `currentWorkCompleted()` awaits.
  This is what lets a port keep two decode steps in flight and interleave custom Metal
  kernels (mweinbach's `argmax_fp16_step` on the same queue, report 15).
- "If your app processes multiple inputs simultaneously, you can safely call the same
  inference function from different tasks" (integration article): concurrent calls are
  supported; coder543's 16-lane batching is built on that plus batch dimensions.
- `NDArray.ScalarType` includes int2..int8, uint1..uint8, float8 e5m2/e4m3fn/e8m0,
  float4 e2m1, float16, bfloat16, float32, complex.
- `AIModelAsset`: read metadata, `summary(includingStatistics:)` gives compute types,
  storage types and per-op counts (useful for a test that a shipped model has the expected
  precision).

### 1.4 What Core AI offers for an encoder-decoder speech model that Core ML does not

| Need | Core ML (iOS 18+/macOS 15+) | Core AI (OS 27) | Matters for us? |
| --- | --- | --- | --- |
| KV cache state | `MLState`: opaque, created by `model.makeState()`, read/write only through `withMultiArray(for:)`; fp16 only; **on macOS 27.2 a stateful model fails to load whenever its state ops are planned on the CPU** (E04 below). | States are **caller-owned `NDArray`s / `MTLBuffer`s / `IOSurface`s** passed per call (`run(inputs:states:outputViews:)`); the app keeps the cache, can resize, copy, share it between functions, or hand it to a Metal kernel. Apple's own encoder-decoder speech loop does exactly this (`coreai-models/swift/Sources/CoreAISpeech/SpeechDecoder.swift` lines 120-160: `keyCache`/`valueCache` NDArrays resolved to 448 positions, inserted as `states` each step, logits written into a preallocated `outputViews` array). Apple's authoring notes: on the NE, use read-only KV inputs plus new-K/V outputs; on the GPU, a stateful wrapper with `coreai::mutable_slice_update` (`model-authoring/SKILL.md`, "KV cache conventions"). | Yes: simpler, zero-copy decoder loop; no opaque-state failure mode. |
| Dynamic shapes / buckets | Enumerated shapes (NE-compatible) or range shapes (GPU/CPU); multifunction packages for buckets. | Dynamic dimensions are first class on GPU/CPU (`NDArrayDescriptor.hasDynamicShape`, `expectFrequentReshapes`); for the NE, one export is specialized into several static entry points (`set_static_shape_config()`, "All functions compile from one dynamic torch.export via Core AI shape specialization"). | Equivalent in capability; Core AI is easier to author (one export, many shapes). |
| Batching | Batch dimension in the model, or `MLBatchProvider` (sequential). | Batch dimension, plus "you can safely call the same inference function from different tasks" (integration article) and `ComputeStream` pipelining. coder543's 16-lane slot-refill batching gave 2x throughput on the M5 Max (report 15). | Throughput mode for long files; possible on Core ML too with a batch dimension. |
| Placement / precision control | `MLComputeUnits` (.all/.cpuOnly/.cpuAndGPU/.cpuAndNeuralEngine), `MLComputePlan` shows per-op device and cost before running; `allowLowPrecisionAccumulationOnGPU`; precision fixed at conversion (fp16/fp32). | `SpecializationOptions` (.default/.cpuOnly/preferred .gpu or .neuralEngine); placement visible only in Instruments / the Core AI Debugger app (no `MLComputePlan` equivalent in the public API); precision fixed at export; wide type set (int4, fp8, bf16). | Core ML's `MLComputePlan` is a real advantage for our CI checks. |
| Custom kernels | None (no custom ops on the GPU for ML programs). | Inline Metal kernels in the graph (`TorchMetalKernel`), Metal command-queue interop (`ComputeStream(commandQueue:)`, `MTLBuffer` inputs). | Lets argmax / cross-KV compaction run on the GPU without a round trip (mweinbach). |
| Memory | Weights mmapped; NE memory not in the process footprint; output backings. | Caller-owned in/out buffers; **each cached specialization stores a full copy of the weights** (~690 MB per Nano-encoder x options pair on disk, C04); app-group shared cache; `AIModelCache.Policy.persistent` and bookmarks so the source `.aimodel` can be deleted. | Disk: plan for one specialization per device, not several. |
| Compile / load time | Nano encoder fp16, NE: 23 s cold load (C03b, busy machine); cached afterwards by the OS. | Nano encoder BC1S, NE preference: 148-166 s cold, 0.02 s cached (C04); GPU 5-12 s cold. AOT `.aimodelc` per device architecture moves most of it to the build Mac (A17 Pro+/M1+ only). | Core AI cold specialization is long; needs a "preparing model" step or AOT assets. |
| Background NE | iOS 27 entitlement `com.apple.developer.background-tasks.continued-processing.inference` covers Core AI, **Core ML** and MPSGraph alike ("You can perform inference with Core AI, Core ML, or Metal Performance Shaders Graph"); the system requires it for any NE access in the background. | Same entitlement. | Not a Core AI advantage. |
| Measured speed, same graph | GPU 20.9 ms / NE 51.8 ms (C03b) | GPU 21.1 ms; NE not used for the natural layout; 86.7 ms on the NE for our first BC1S rewrite (C03/C04) | No free speed-up. |

### 1.5 One Swift package for Core ML (iOS 18-26) and Core AI (OS 27)

Yes, verified by building (C05 in 1.6): one target, `platforms: [.macOS(.v14), .iOS(.v17)]`,
Core AI code inside `#if canImport(CoreAI)` and `@available(macOS 27.0, iOS 27.0, *)`,
selected at run time with `if #available`. The linker weak-links `CoreAI.framework`
automatically, so the binary still launches on older systems. Costs:
- Two model formats to build, test, host and version (`.mlpackage`/`.mlmodelc` and
  `.aimodel` or per-arch `.aimodelc`), so two parity runs per release and two download
  manifests.
- The Core AI side needs a separate Python environment (torch >= 2.8, while coremltools 9.0
  is tested only up to torch 2.7) and, for good Neural Engine use, a re-authored model (BC1S)
  that differs from the Core ML export code; Apple's NE rules and ours partly overlap
  (fp16-safe norms, precise activations, per-head attention).
- Building requires Xcode 27 for everyone who builds the package (because of
  `canImport(CoreAI)` against the 27 SDK); users on Xcode 26 could only build with the Core AI
  code compiled out (the `#if canImport` does that automatically).
- The public API of the library must not leak either backend's types (`MLMultiArray`,
  `NDArray`): keep a backend-neutral `EncoderBackend`/`DecoderBackend` protocol over
  `[Float16]`/`UnsafeBufferPointer`, as in C05.

### 1.6 Hands-on test on this machine

**What was installed, from where.** The tools are Apple's own: the install instructions
are in `apple/coreai-torch` README ("`pip install coreai-torch`") and in Apple's hosted docs
(`apple.github.io/coreai-torch`, "`pip install coreai-core`"); `coreai-opt` in
`apple/coreai-optimization` README. Installed 2026-12-10 with `uv pip` from PyPI into a
separate venv `work.nosync/experiments/platform/venv` (Python 3.12.16, the same uv
interpreter as the main venv; the main venv was not touched):
`coreai-torch==0.4.4`, `coreai-core==1.0.0`, `coreai-opt==0.5.0`, `transformers==5.27.0`,
`soundfile`, `numpy`; this pulled `torch==2.15.0`, `torchao==0.18.0` and their dependencies.
Scripts: `work.nosync/experiments/platform/coreai/c01..c04*.py`; results in the same folder
(`c03.jsonl`, `c04.jsonl`).

**Gotcha 1 (packaging bug, cost us a false result):** with the PyPI wheels,
`coreai.runtime` prints "Dev installation detected. Using local Core AI Framework." and runs a
bundled CPU reference runtime instead of the OS framework, because it looks for a
distribution named `apple-coreai` that the `coreai-core` wheel does not provide
(`venv/lib/python3.12/site-packages/coreai/runtime/__init__.py`, lines 22-95). Symptom: a
4-block toy took 1,995 ms per call on every "compute unit" with identical bits. Fix:
`USE_OS_COREAI=1`, after which the same toy took 11.8 ms (CPU) / 2.4 ms (GPU). Every Python
measurement must set this variable.

**C01, toy transformer** (4 blocks, D 768, 438 tokens, `nn.Linear` + `nn.RMSNorm` + SDPA,
fp16; `c01_toy.py`): export + convert + save 2.4 s; package = `main.mlirb` +
`main.hash` + `metadata.json` (confirms the MLIR-bytecode format). CPU 11.8 ms (68 dB PSNR),
GPU 2.39 ms (77 dB), Neural Engine preference 2.18 ms with **bits identical to the GPU run**
(so it did not run on the Neural Engine), default 3.4 ms.

**C02, placement probe** (fp16 1x1 conv -> ReLU -> 1x1 conv in BC1S `[1, 768, 1, 512]`, Apple's
own Neural Engine example; `c02_placement.py`): with the Neural Engine preference the output
bits **differ** from the GPU run (`0.1605, 0.01727, 0.341` vs `0.1606, 0.01707, 0.3413`) and
the profiler shows synchronous "Function Execute" events instead of GPU "Function Encode" +
"Compute Stream Wait"; 0.48 ms vs 0.94 ms on the GPU. The default options chose the GPU.
Conclusions: (a) runtime specialization on macOS *can* place work on the Neural Engine
without `coreai-build`, but only when asked (`preferredComputeUnitKind: .neuralEngine`) and
only for graphs written in the Neural Engine style; (b) Core AI's GPU path and its Neural
Engine path both go through MPSGraph (`call.MPSGraph` events in both runs; CoreAIDelegates
links MetalPerformanceShadersGraph). Evidence of placement is indirect (bit difference +
event types); a direct check needs the Core AI instrument or `powermetrics` (sudo), not
done. The specialized model is cached under `~/Library/Caches/coreai-cache/<build>/python/<modelHash>/<optionsHash>/model.aimodelx/`
(profiler event metadata).

**C03, our Nano encoder probe, natural layout** (the probe forward pass of
`work.nosync/experiments/probe/probe_ne_fix.py`, `x*x` squares, plain RMSNorm, native
SiLU/sigmoid, T = 3500 mel frames, en_us clip with 322 valid encoder frames, fp16 weights
and activations; `c03_probe_encoder.py`), same session, against transformers fp32:

| Runtime | Unit | Load (cold) | Median per 35 s window | rel. RMS error | cosine |
| --- | --- | --- | --- | --- | --- |
| Core AI | CPU | 2.3 s | 234 ms | **NaN** (fp16 overflow, see below) | - |
| Core AI | GPU | 5.4 s | **21.1 ms** | 1.9e-3 | 1.000000 |
| Core AI | NE preference | 5.2 s | 21.1 ms | identical bits to GPU: **not on the NE** | |
| Core AI | default | 4.8 s | 20.7 ms | (GPU) | |
| Core ML (`nano_enc_plain_fp16_3500.mlpackage`, `c03b_coreml_same_clip.py`) | GPU | 1.5 s | **20.9 ms** | 1.6e-3 | |
| Core ML, same package | CPU_AND_NE | 23.0 s | 51.8 ms | 6.6e-2 | |

Export + convert + save of the Nano encoder: 8.7 + 2.2 + 1.0 s; `.aimodel` 717 MB (fp16).
Core AI's CPU path computes in true fp16, so `x*x` of the residual's massive channels (up to
~800, 800^2 > 65,504) overflows to inf and the output is NaN; Core ML's CPU fp16 path did not
(STATUS: rel. RMS 1.5e-2). **On the same graph, Core AI's GPU is no faster than Core ML's
GPU** (21.1 vs 20.9 ms) and equally accurate; Core AI does not move a natural-layout encoder
onto the Neural Engine at all, whereas Core ML does (slowly and inaccurately).

**C04, the encoder re-authored in Apple's Neural Engine style** (BC1S `[1, C, 1, T]`, 1x1
Conv2d for every projection, per-head einsum attention with softmax over the key axis held in
the channel dimension, BatchNorm folded into the depthwise conv, every constant an fp16
buffer, "precise" sigmoid/SiLU from `exp`; `c04_bc1s_encoder.py`), en_us clip, T = 3500:

| Variant | Unit | Cold load | Median | rel. RMS | cosine |
| --- | --- | --- | --- | --- | --- |
| plain RMSNorm with Apple's fp16 floor `clamp(var, min=2^-14)` | GPU | 8.9 s | 56.9 ms | 7.5e-2 | 0.9973 |
| same | NE preference | **147.8 s** | 70.6 ms | 1.0e-1 | 0.9950 |
| max-abs-scaled RMSNorm | GPU | 12.0 s | 89.5 ms | **1.8e-3** | 1.000000 |
| same | NE preference | **165.6 s** | 86.7 ms | 6.5e-2 | 0.9979 |

(Timings taken while other jobs used the GPU and the Neural Engine; the GPU numbers of this
table are 3-4x slower than C03 for the same work because the BC1S graph suits the GPU badly.)
A cached reload of the specialized NE model takes 0.02 s. Each cached specialization takes
~690 MB of disk under `~/Library/Caches/coreai-cache/` (a full weight copy per
model x options pair); the NE and GPU specializations are both stored as MPSGraph packages
(`main-this-delegates/MPSGraph/mpsExecutable.mpsgraphpackage`), CPU as `BNNS/bnns.ir`.

Findings from C04:
1. **First-attempt Core AI Neural Engine port: not faster and less accurate than Core ML's.**
   It does run entirely on the Neural Engine (C06: one 57 ms NE interval per inference), but
   57 ms of NE time (86.7 ms wall from Python) and rel. RMS 6.5e-2, against Core ML CPU_AND_NE 51.8 ms (6.6e-2, natural layout,
   native ops) in the same session and 40 ms / 1.5e-2 in STATUS (precise activations). The
   fastest Core AI ports (coder543: W8A16, every entry point on the NE, 227x real time on an
   M5 Max) got there with far more work than one afternoon's re-authoring, plus AOT
   compilation (`coreai-build --preferred-compute neural-engine`), which we could not run
   (Metal Toolchain not installed; installing it is a system change this researcher did not
   make). So Core AI's Neural Engine speed is *achievable* (report 15's numbers) but not
   *free*.
2. **Precision bug class found on the way (applies to Core ML too):** the per-head QK
   RMSNorm inputs (`q_norm`, `k_norm`, 96 channels in Nano) are tiny: in fp32, **8,945 of
   123,264 per-head vectors (7.3 %) have a mean square below 2^-14** (the smallest normal
   fp16), minimum 1.25e-6 (`work.nosync/experiments/platform/coreai/c04_varprobe.py`, run from the repo root with the platform venv; also shown by
   `TINY=2.44e-10` vs default in `c04_bc1s_encoder.py`: fp32 max abs error vs HF 3e-6 with the
   reference epsilon, 8.2e-2 with Apple's recommended floor `clamp(min=2^-14)`). The 768-wide
   norms never go below 3.4e-3. So: an fp16 RMSNorm must **pre-scale** (max-abs, or multiply
   q/k by a power of two such as 2^6 before squaring; the norm is scale-invariant at this
   epsilon), not floor; Apple's generic advice in `common_issues.md` ("Neural Engine wrong
   for tiny divisors ... Floor with `clamp(min=tiny)`") is wrong for this model's QK norms.
   With max-abs scaling the fp16 torch CPU result is rel. RMS 2.3e-3 (vs 0.22 with the floor).
   This should go to the precision researcher (report on float16 / Neural Engine precision).
3. Cold Neural Engine specialization of the Nano encoder: 148-166 s on this (busy) M5 Pro,
   against 23 s for Core ML's CPU_AND_NE load of the natural-layout package. coder543
   reports 35-165 s cold, 0.04-0.5 s cached (report 15), consistent.

**C06, proof of placement with Instruments.** `xcrun xctrace record --template "Core AI"
--all-processes --time-limit 45s` while `c06_trace_target.py` ran the cached C04 max-abs model
30 times with the NE preference (trace: `work.nosync/experiments/platform/traces/c06_all.trace`,
151 MB). The trace has an `ane-hw-intervals` table (plus `CoreAIProfile`, `mps-hw-intervals`,
Metal GPU tables). Exported with `xctrace export --xpath '.../table[@schema="ane-hw-intervals"]'`:
"Neural Engine Load: cached" (25 ms), then exactly 30 "Neural Engine Prediction" intervals of
**56.9-57.0 ms** each, one interval per inference, so the whole encoder ran as one Neural
Engine program. The wall time per call measured from Python (86.7 ms in C04) therefore
includes ~30 ms of host-side copies (NDArray from numpy, 1x3500x128 in, 768x438 out) and
contention. A second process on the machine (label `AudioEncoder_main__Op0_AneInference`,
another team member's Core ML encoder) ran 27 predictions of 78.4 ms in the same window,
which is how busy the Neural Engine is. (`xctrace record --launch -- python ...` stalled with
the child at 0 CPU; `--all-processes` works.)

**C05, one Swift package, two backends** (`work.nosync/experiments/platform/swiftdual/`,
built with `swift build -c release --scratch-path ~/Library/Caches/TranscribeKit/platform-swiftdual`):
a `protocol EncoderBackend` with a `CoreMLEncoder` (any OS) and a
`@available(macOS 27.0, iOS 27.0, *) struct CoreAIEncoder` inside `#if canImport(CoreAI)`,
chosen at run time with `if #available(macOS 27.0, iOS 27.0, *)`. Package platforms
`.macOS(.v14), .iOS(.v17)`. Result: it **builds with Xcode 27.2 and the binary has
`minos 14.0` and loads CoreAI with `LC_LOAD_WEAK_DYLIB`** (`otool -l`), i.e. the same binary
runs on macOS 14 (Core ML only) and uses Core AI on 27. On this Mac: Core AI GPU 27.1-27.6 ms,
Core ML GPU 26.7-28.2 ms per 35 s window including input fill (same encoder, natural layout,
busy machine). Two caveats: building needs the 27 SDK (Xcode 27) because of
`canImport(CoreAI)`; and Swift 6 strictness: `NDArray.mutableView(as:)` traps at run time
if the element type is not the array's scalar type (`Fatal error: Type UInt16 does not match
scalar type Optional(Swift.Float16)`), so use `Float16`.

### 1.7 Recommendation: Core AI as a second backend, later, behind an interface we design now

**Not now as the main path; yes as a planned second backend once the Core ML port is at
parity; design the Swift API for it today.** Evidence for each part:

1. *Core ML stays the right primary target.* The owner asked for Core ML; Core AI exists only
   on OS 27 (every symbol `@available(... 27.0)`), so Core ML is the only way to serve iOS
   18-26 and macOS 15-26. Core ML is not deprecated in the 27.2 SDK (1.1).
2. *Core AI gives no free speed on the same graph.* Same Nano encoder, same machine and
   session: GPU 21.1 ms (Core AI) vs 20.9 ms (Core ML), same accuracy (C03/C03b); Swift
   27 ms vs 27 ms (C05). Our first Neural Engine rewrite ran fully on the NE under Core AI but
   took 57 ms of NE time against 40-52 ms for Core ML's NE build (C04/C06, STATUS).
3. *The speed of the fastest Core AI ports comes from engineering, much of which Core ML can
   also do.* coder543's 227x (M5 Max, Nano) uses W8A16, NE-placed static entry points, a
   3-stage 2B encoder, 16-lane batching and host-side head tricks (report 15); k41ch3n reached
   156x with Core ML on the NE for the 2B encoder. What only Core AI offers is listed in 1.4:
   caller-owned KV-cache buffers and in-place outputs, `ComputeStream` pipelining with Metal
   interop and inline Metal kernels, one export specialized into many static shapes, and
   Apple's active investment.
4. *But Core ML is frozen and Core AI is where Apple is going.* No new Core ML API in OS 27 and
   two tiny additions in OS 26 (1.1); coremltools has had no release since 9.0 (2025-11-10)
   and no commit since 2026-09-30 (GitHub API, section 3), while coreai-torch, coreai-opt and
   coreai-models commit daily (HEADs 2026-12-07..09) and coreai-opt publishes nightly wheels;
   Apple's Core ML overview says "If your app integrates AI models using the latest
   architectures and inference techniques, see Core AI". Risk: Core ML bugs we hit (E04,
   below) may not get fixed.
5. *The tools are young.* coreai-torch 0.4.4, coreai-opt 0.5.0 "Alpha", coreai-core 1.0.0 with
   the packaging bug of 1.6; whisper recipe pins different versions than coreai-torch's own
   pyproject (`coreai-core==1.0.0b3`/`coreai-torch==0.4.3` vs `coreai-core==1.0.0`); cold NE
   specialization 148-166 s for Nano on this Mac.

**What it would cost** (estimates from this session's work, not measured on a full port):
- Export: a second Python environment (torch >= 2.8; done in 1.6, 2 minutes); encoder export
  works on the first try in the natural layout (C03: 12 s); a fast NE build needs the BC1S
  rewrite (C04 took about an hour to write and still needs tuning) plus the same precision
  fixes as the Core ML NE path (max-abs norms, precise activations). The decoder in Core AI
  form (cross-attention, KV states as caller buffers, per-step entry point) is new work;
  Apple's `CoreAISpeech/SpeechDecoder.swift` (BSD-3) is a reference for the loop.
  Estimate: 1-2 engineer-weeks to a parity-passing Nano Core AI backend, then tuning.
- Swift: one more backend behind the `EncoderBackend`/`DecoderBackend` protocols
  (C05 shows the pattern; the Core AI side was ~40 lines for the encoder call).
- Ongoing: two model formats per release (Core AI ideally per-arch `.aimodelc`, which needs
  the Metal Toolchain on the build Mac), two parity runs, two download manifests, and the
  disk cost of a cached specialization per device (~690 MB for the Nano encoder alone, C04).

**Decision rule.** Keep the public Swift API backend-neutral now (no `MLMultiArray` or
`NDArray` in public signatures; backend chosen at load time). After the Core ML Nano port
passes parity and has iPhone and Mac benchmarks, run a time-boxed Core AI spike on the
decoder loop (where caller-owned KV buffers, `ComputeStream` and batching matter most) and
adopt Core AI as the OS 27 backend only if it beats the Core ML path end to end by at least
~1.3x (or cuts iPhone memory materially) at identical tokens on the 28 test clips.

---

## 2. Core ML in the SDK 27.2: what has been added since iOS 17

All availability below read from `CoreML.framework/Headers/*.h` and
`CoreML.swiftmodule/arm64e-apple-macos.swiftinterface` in Xcode 27.2's SDK.

| Feature | Availability | What it is | For our encoder-decoder |
| --- | --- | --- | --- |
| Async prediction `prediction(from:options:) async` | macOS 14 / iOS 17 | concurrent predictions on one model | yes: overlap encoder windows / decoder steps |
| `MLComputeDevice`, `MLModel.availableComputeDevices`, `MLNeuralEngineComputeDevice.totalCoreCount` | macOS 14 / iOS 17 | query hardware | runtime choice of units per device |
| `MLComputePlan` (+ `MLComputePlanCost.weight`, `MLComputePlanDeviceUsage.preferred/supported`), `MLModelStructure` | macOS 14.4 / iOS 17.4 | per-op planned device and relative cost **before** running | yes: CI check that the encoder is fully on the NE; used by `exp/common.py` |
| `MLOptimizationHints.reshapeFrequency` (`.frequent` default / `.infrequent`) | macOS 14.4 / iOS 17.4 | re-optimize per input shape | `.infrequent` for fixed buckets |
| `MLOptimizationHints.specializationStrategy` (`.default` / `.fastPrediction`) | macOS 15 / iOS 18 | trade load time, memory and disk for latency | try `.fastPrediction` for the encoder; measure load |
| Stateful models: `MLState`, `makeState()`, `prediction(from:using:options:)`, `withMultiArray(for:)` | macOS 15 / iOS 18 | in-place KV cache | decoder KV cache; **see E04 for a load failure on CPU** |
| Multifunction models: `MLModelConfiguration.functionName`, `MLModelAsset.functionNames` | macOS 15 / iOS 18 | several functions sharing weights in one package | encoder buckets (10/20/35 s) and decoder prefill/step in one package without duplicate weights |
| `MLTensor` | macOS 15 / iOS 18 (scalar `pointwiseMin/Max` macOS 26 / iOS 26) | lazy tensor ops on the host | argmax / log-softmax on logits without copies; MLX-free host math |
| `MLMultiArrayDataType.int8` | macOS 26 / iOS 26 | int8 inputs/outputs (coremltools 9 `iOS26` target) | not needed |
| `allowLowPrecisionAccumulationOnGPU` | old property; exposed as an optimization hint in coremltools 9 | fp16 accumulation on the GPU | risky with our massive channels; measure before use |
| `outputBackings` | macOS 11 / iOS 16 | caller-provided output buffers | avoid copies of encoder output |
| OS 27 | **nothing new** | 0 symbols at 27.0 | - |

**E04 (new, verified on this Mac): stateful Core ML models fail to load whenever the state
ops would run on the CPU.** A minimal accumulator (the coremltools documentation example,
state `[1, 64]` fp16) and slice-update KV toys of rank 3 and 4, converted with coremltools
9.0 for `iOS18` and `iOS26`, all fail at load on every compute unit with "Failed to build the
model execution plan using a model architecture file '.../model.mil' with error code: -14";
the larger e02 decoder (4 layers, KV state `[4, 4, 512, 128]`) loads and runs with
`.cpuAndGPU`, `.cpuAndNeuralEngine` and `.all` but fails with `.cpuOnly`. Reproduced from
Swift (`MLModel(contentsOf:configuration:)` + `makeState()` on `xcrun coremlcompiler`
output), so it is not a Python artefact. (`exp/e04_state_minimal.py`, `exp/out/e04.jsonl`,
`exp/out/e02.jsonl`, `exp/out/e03.jsonl`.) Consequences: (a) a stateful decoder must never be
loaded with `.cpuOnly` on macOS 27.2, and the library needs a non-stateful fallback (KV cache
as inputs/outputs, which e02 shows loads everywhere) for CPU-only mode; (b) a tiny stateful
model may be planned entirely on the CPU and then fails even with `.all`. Whether this is a
regression from macOS 26: UNVERIFIED (no older Mac here); test on the iPhone.

e02 (first researcher, re-read): toy decoder step (4 layers, D 1024, GQA 8/4, cross-attention
over 438 frames, vocabulary 16384): stateful KV is faster than explicit KV I/O on the NE (2.51
vs 3.31 ms per step) and slower on the GPU (7.5 vs 6.0 ms); in both forms 10-12 small ops
(position gather, casts, compares, select) are planned on the CPU under `.cpuAndNeuralEngine`
(`exp/out/e02.jsonl`).

## 3. coremltools 9.0 / 9.1.dev1

- Installed 9.0 (main venv); source HEAD `a207b1a` (2026-09-30) reports `9.1.dev1`.
- **Release cadence has stopped**: releases 8.0 (2024-09), 8.1, 8.2, 8.3 (2025-04), 9.0b1
  (2025-07), 9.0 (2025-11-10), nothing since; the last commit is 2026-09-30 (GitHub API
  `repos/apple/coremltools/releases` and `/commits`, fetched 2026-12-10).
- 9.0 release notes: Python 3.13; int8 model I/O (iOS26 target); read/write model state
  from Python; `iOS26`/`macOS26` deployment targets; `AllowLowPrecisionAccumulationOnGPU`
  hint; PyTorch 2.7 and ExecuTorch 0.5; extra metadata.
- After 9.0 on `main` (unreleased): `enable_gqa` in `scaled_dot_product_attention` (#2855),
  `torch.tensordot` (#2846), `ct.convert` no longer rewrites the traced TorchScript graph
  (#2859), var/std correction fix (#2718), RangeDim bound checks; `_TORCH_MAX_VERSION`
  raised to 2.8.0 (`coremltools/_deps/__init__.py` line 166).
- No `iOS27` target exists, and the newest MIL opset directory is still `iOS18`
  (`coremltools/converters/mil/mil/ops/defs/`): there are no new ops since iOS 18; `iOS26`
  only changes I/O types.
- With torch 2.7.1 (our venv) 9.0 warns "Torch 2.7.0 is the most recent version that has been
  tested"; the known gap for our model is the missing `new_ones` converter (STATUS).
  coreai-torch requires torch >= 2.8, so the two toolchains cannot share one venv on the
  tested versions.

## 4. The Neural Engine (what we could verify here)

- **Apple's own published rules** (coreai-models `skills/.../neural_engine_rules.md` and
  `common_issues.md`, BSD-3, written for Core AI but describing the hardware): max tensor
  rank 5; dtypes fp16, int8, int16 only (fp32 falls back); fully static shapes; last axis
  contiguous and 64-byte aligned (a singleton last axis costs 32x memory at fp16); BC1S
  layout with 1x1 Conv2d instead of Linear; per-head attention, "there is no fused SDPA
  path"; masks with -1e4/-4e4, "Neural Engine hardware does not handle IEEE -inf correctly
  in softmax"; Python float literals create fp32 constants that break NE placement;
  `x / v` with |v| < 2^-16 returns `x * 65536`, `clamp(min=c)` with c < 2^-14 returns 0,
  `rsqrt(v + 1e-6)` returns inf at 0; NE `silu` reaches 47 dB vs 83 dB on the GPU (our STATUS
  finding that native SiLU/sigmoid are inexact on the NE is the same effect); 4-bit weights
  for the NE: palettize, do not INT4-quantize; "newer hardware generations support
  vector-valued lookup table entries"; fp16 drift in sequential q=1 decode for long
  prefixes; iOS: "Keep models under 2 GB".
- **Our measurements** (`exp/out/e01.jsonl`, toy 4-block Conformer-like stack, D 768, 438
  frames, Core ML, `MLComputePlan` under `.cpuAndNeuralEngine`): all three layouts are planned
  100 % on the NE (3-D `[1,S,D]`: 203 ops; BC1S: 182; BC1S with per-head attention: 352).
  NE latency 3.75 / 3.70 / **2.70 ms**, GPU 2.88 / 2.82 / 4.26 ms. So 3-D layouts are not
  rejected by the NE on M5 Pro/macOS 27.2, but per-head BC1S is 1.4x faster on the NE (and
  1.5x slower on the GPU): the layout choice is per compute unit.
- Real Nano encoder on the NE: Core ML 40-52 ms per 35 s window (STATUS; C03b) vs 19-21 ms on
  the GPU; Core AI BC1S 57 ms NE time (C06). On this M5 Pro the GPU is faster than the NE for
  the encoder; the NE matters for energy and for iPhones (report 15: DreamFoundries iPhone
  decoder 5.4 ms/token NE vs 8.5 ms CPU).
- Compile/caching: Core ML CPU_AND_NE first load of the Nano encoder 23 s (busy machine);
  Core AI NE specialization 148-166 s, Instruments shows a single "Neural Engine Compile"
  interval of 20.4 s for a model being specialized (C06); cached loads 0.02-0.03 s.
- Per-model weight-size limit (~2 GB claimed by a port): not tested (needs the 2B model;
  forbidden here). Apple's guidance "Keep [iOS] models under 2 GB" is consistent with it but is
  phrased as advice. UNVERIFIED as a hard limit.
- Memory accounting of NE weights outside the process footprint: not measured (UNVERIFIED).

## 5. iOS constraints

- **Background Neural Engine (new in iOS 27):** entitlement
  `com.apple.developer.background-tasks.continued-processing.inference` (iOS/macOS 27.0+):
  "lets a background task run inference on the Neural Engine"; works with
  `BGContinuedProcessingTask` (iOS 26+, progress shown in a Live Activity, user-cancellable,
  can be terminated under resource pressure, low-progress tasks killed first); "The system
  also requires the entitlement for any Neural Engine access while your app is in the
  background ... You can perform inference with Core AI, Core ML, or Metal Performance
  Shaders Graph." (`web/appledoc/documentation__bundleresources__entitlements__com.apple.developer.background-tasks.continued-processing.inference.txt`).
  This explains PageEcho's "the Neural Engine does not run in the background" and resolves
  contradiction 8 of report 15: without the entitlement, background NE work stops; with it
  and a continued-processing task, it is allowed on iOS 27. On iOS 18-26 there is no such
  entitlement: fall back to the GPU/CPU (whose background use is itself limited) or finish in
  the foreground.
- **Memory:** `com.apple.developer.kernel.increased-memory-limit` (iOS 15+) "only available on
  some device models"; query `os_proc_available_memory()` at run time
  (Apple doc saved under `web/appledoc/`). Apple's Core AI guidance: iOS models under 2 GB;
  macOS leave >= 6 GB headroom. Per-device ceilings (8 GB vs 12 GB iPhones): UNVERIFIED here
  (needs a device test with `os_proc_available_memory()`).
- **Downloads:** Apple recommends hosting per-architecture `.aimodelc` files and fetching the
  matching one with Background Assets (Core AI AOT article). The same applies to Core ML
  packages (download, then `MLModel.compileModel(at:)`). App size, On-Demand Resources
  limits: UNVERIFIED in this pass.
- **Thermal:** not measured (needs the iPhone; UNVERIFIED).
- Implication: Nano (fp16 encoder ~0.7 GB, 8-bit ~0.35-0.5 GB) fits every supported iPhone;
  the 2B model needs 8-bit or lower and probably encoder splitting into stages to stay under
  the 2 GB guidance (report 15: coder543 3 x 16 layers, k41ch3n 6 stages).

## 6. Measurement tools (verified present in Xcode 27.2)

- `xcrun xctrace list templates`: **Core AI**, **Core ML**, Power Profiler, Metal System Trace,
  CPU Counters, Foundation Models, Time Profiler, System Trace, etc.
- The Core AI template records an `ane-hw-intervals` table (Neural Engine compile, load and
  per-prediction intervals with durations), `mps-hw-intervals`, Metal GPU intervals and a
  `CoreAIProfile` table. `xctrace record --template "Core AI" --all-processes --time-limit
  45s` then `xctrace export --input X.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="ane-hw-intervals"]'`
  gives a scriptable proof of NE placement and NE time per inference (C06). It also shows
  other processes' NE work (Core ML models included: the other team's `AudioEncoder` was
  visible), so the same recipe proves where a Core ML model runs.
- For Core ML before running: `MLComputePlan` (per-op device and cost; `exp/common.py`
  `plan()` wraps it through coremltools).
- Core AI from Python: `Profiler` callbacks on `load_function(..., profiler=)` give per-call
  events (`Function Encode` + `Compute Stream Wait` on the GPU, `Function Execute` otherwise;
  `call.MPSGraph`), and `_debug_infos` maps compiled ops back to aten source nodes (C02).
- `powermetrics` (needs sudo): not run. Signposts: not tested.
- Core AI Debugger app and the Xcode Core AI debug gauge are documented
  (`documentation/coreai/inspecting-debugging-and-profiling-core-ai-models`); the Debugger app
  is not in `Xcode.app/Contents/Applications` here (UNVERIFIED where it ships).

## Recommendations (each tied to evidence above)

1. Keep Core ML as the primary backend; design the Swift API backend-neutral now; plan Core
   AI as an OS 27 backend after Core ML parity, gated by a measured >= 1.3x gain (1.7).
2. Never load a stateful Core ML decoder with `.cpuOnly` on macOS 27; ship a non-stateful
   (KV in/out) decoder variant for CPU-only mode and add a load test per compute unit to CI
   (E04).
3. fp16 RMSNorm: pre-scale (max-abs or a power-of-two multiplier) instead of flooring the
   mean square, especially for the per-head QK norms whose inputs sit below 2^-14 in 7 % of
   vectors (C04 finding 2). Hand to the precision researcher.
4. Use `MLComputePlan` in tests to assert placement before running, and the Instruments
   `ane-hw-intervals` recipe to confirm it on device (section 6).
5. Use per-head BC1S only for the NE build; keep the natural layout for the GPU build (e01:
   1.4x faster on NE, 1.5x slower on GPU; C03/C04 same pattern in Core AI).
6. Use multifunction packages for encoder buckets and decoder entry points (shared weights),
   and `reshapeFrequency = .infrequent` with fixed buckets (section 2).
7. iOS 27: request the background-inference entitlement and run long transcriptions in a
   `BGContinuedProcessingTask`; on iOS 18-26 finish in the foreground (section 5).
8. Size every iOS model part under 2 GB (Apple's guidance), so the 2B encoder needs 8-bit
   and/or stage splitting.
9. Do not put coremltools and coreai-torch in one venv (torch 2.7 vs >= 2.8); keep
   `work.nosync/experiments/platform/venv` for Core AI work and always set `USE_OS_COREAI=1`.

## Not verified

- Which iPhone models run iOS 27 (Core AI runtime device list); only the AOT list (A17 Pro+,
  M1+) is documented.
- Core AI with AOT `coreai-build --preferred-compute neural-engine`: Metal Toolchain not
  installed (`xcodebuild -showComponent MetalToolchain`: "Status: uninstalled"); not
  installed by this researcher because it is a system change.
- Whether a better-authored Core AI NE encoder beats Core ML's NE build on this M5 Pro (ours
  did not; coder543's numbers suggest it can, but their code is not available to run).
- Core AI decoder loop speed vs Core ML (not built).
- Whether the E04 stateful-on-CPU load failure is new in macOS 27 or exists on iOS 27.
- The ~2 GB per-model NE limit; NE memory accounting; per-device iOS memory ceilings;
  thermal behaviour; ODR/download size limits; `powermetrics`.
- The `.aimodel` format beyond the file listing (`main.mlirb`, `main.hash`,
  `metadata.json`).
- License of the `coreai-core` binary wheel (its PyPI metadata has no license or project
  URL; the source repos are BSD-3-Clause).

## Housekeeping

Disk left by this pass (all regenerable, nothing deleted): `~/Library/Caches/coreai-cache/`
7.2 GB (Core AI specializations from C01-C06; delete with `AIModelCache.deleteAll()` or by
removing the folder), `work.nosync/experiments/platform/venv` 0.9 GB,
`work.nosync/experiments/platform/coreai/models` 2.1 GB (`.aimodel` exports),
`work.nosync/experiments/platform/traces` 151 MB, SwiftPM build output in
`~/Library/Caches/TranscribeKit/platform-swiftdual`.
