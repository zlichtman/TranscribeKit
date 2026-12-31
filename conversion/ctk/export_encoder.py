"""Core ML export of the audio encoder, and its parity check: `python -m ctk.export_encoder`.

Export (docs/model-contract.md, sections 2.1 and 6):

    python -m ctk.export_encoder --model nano --precision fp16 [--recipe NAME] [--norm maxabs]
        [--activation native|precise|exact] [--ffn-scale 32] [--qk-scale 256] [--sub-scale 128]
        [--layer-scales FILE] [--taps] [--out DIR]

Without the option flags the build uses the recommended recipe for the model and precision
(`ctk.recipes.ENCODER_RECIPES`; float32 is always the plain reference function), or with
`--recipe NAME` the named one (`ctk.recipes.NAMED_ENCODER_RECIPES`, e.g. `--model 2b --precision
fp16 --recipe ne`, the variant `2b-fp16-ne`); each flag overrides one setting. `config.json`
gets the measured compute units (`ctk.recipes.RUNTIME`).

writes `AudioEncoder.mlpackage`, `config.json` and `tokenizer.json` into the variant folder
(default `work.nosync/coreml/<model>-<precision>/`, with `-<NAME>` for a named recipe). The
norm and activation variants (`ctk.encoder.RMS_NORMS`, `ctk.encoder.ACTIVATIONS`), the uniform
weight scalings of `ctk.encoder.AudioEncoder` (`ffn_scale`, `qk_scale`, `sub_scale`; 1 means
none), its per-layer scales (`layer_scales`, as exponents of two; `--layer-scales FILE` takes a
JSON mapping of layer name to power of two), the recipe's name and the presence of taps are
recorded in the package's user-defined metadata.

Check:

    python -m ctk.export_encoder --check DIR --model nano [--units cpu,gpu,ne]

runs the build in `DIR` on the 28 clips bundled with the model, once per compute-unit
setting, each in its own process, and prints Markdown tables: error against the reference
encoder on valid frames, timings, process memory, and where the compute plan places the
ops. The reference output comes from the parity dumps (`work.nosync/parity/<model>/`) when
they exist, otherwise from the reference model, which is also used for the taps of a build
exported with `--taps`.

Units: times in milliseconds unless the name ends in `_s`; memory in MiB.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import json
import multiprocessing
import os
import shutil
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ctk import common  # before transformers: importing it points HF_HOME at the local cache
from ctk import recipes

PACKAGE_NAME = "AudioEncoder.mlpackage"
OUTPUT_NAME = "encoder_output"
INPUT_NAMES = ("input_features", "feature_mask")

#: Compute-unit settings of the check, by the names `--units` takes.
UNITS = {"cpu": "CPU_ONLY", "gpu": "CPU_AND_GPU", "ne": "CPU_AND_NE"}

#: Contract section 7, `encoder_output` on valid frames.
FP32_MAX_ABS = 1e-4
FP16_REL_RMS = 1e-2
FP16_COSINE = 0.9999

#: The parity-dump case whose features and encoder output the check reads (the transcript
#: mode does not change either).
DUMP_MODE = "verbatim"


# ---------------------------------------------------------------------------------------
# Export.


def convert(
    reference_encoder,
    precision: str,
    norm: str,
    activation: str,
    taps: bool,
    ffn_scale: float = 1.0,
    qk_scale: float = 1.0,
    sub_scale: float = 1.0,
    layer_scales: dict[str, float] | None = None,
    frames: int = common.MAX_FEATURE_FRAMES,
):
    """Traces `ctk.encoder.AudioEncoder` over `reference_encoder` and converts it.

    Returns an unsaved `coremltools.models.MLModel` (ML program, iOS 18 / macOS 15) with
    float32 inputs and outputs in the build's precision. `frames` is the fixed input length
    (the contract's 3500 unless given: a shorter window for short audio).
    """
    import coremltools as ct
    import torch

    from ctk.encoder import AudioEncoder, tap_names

    encoder = AudioEncoder(
        reference_encoder,
        norm=norm,
        activation=activation,
        taps=taps,
        ffn_scale=ffn_scale,
        qk_scale=qk_scale,
        sub_scale=sub_scale,
        layer_scales=layer_scales,
        feature_frames=frames,
    ).eval()
    mel_bins = reference_encoder.config.num_mel_bins
    example = (torch.zeros(1, frames, mel_bins), (torch.arange(frames) < frames // 2).float()[None])
    with torch.no_grad():
        traced = torch.jit.trace(encoder, example)
    names = [OUTPUT_NAME] + (tap_names(len(encoder.blocks)) if taps else [])
    output_dtype = np.float16 if precision == "fp16" else np.float32
    return ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(name=INPUT_NAMES[0], shape=(1, frames, mel_bins), dtype=np.float32),
            ct.TensorType(name=INPUT_NAMES[1], shape=(1, frames), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name=name, dtype=output_dtype) for name in names],
        compute_precision=ct.precision.FLOAT16 if precision == "fp16" else ct.precision.FLOAT32,
        minimum_deployment_target=ct.target.iOS18,
        skip_model_load=True,
    )


def describe(mlmodel, model: str, snapshot: Path, args: argparse.Namespace) -> None:
    """Sets the package's descriptions and the metadata the check and readers rely on."""
    import coremltools as ct

    mlmodel.input_description[INPUT_NAMES[0]] = "[1, 3500, 128] log-mel features; rows at and after n are 0"
    mlmodel.input_description[INPUT_NAMES[1]] = "[1, 3500] 1 for the n valid frames, else 0"
    mlmodel.output_description[OUTPUT_NAME] = "[1, 438, D] last_hidden_state; rows at and after s are unspecified"
    options = {
        "source_repo": common.repo_id(model),
        "source_revision": snapshot.name,
        "precision": args.precision,
        "norm": args.norm,
        "activation": args.activation,
        "ffn_scale": float(args.ffn_scale),
        "qk_scale": float(args.qk_scale),
        "sub_scale": float(args.sub_scale),
        "taps": args.taps,
        "coremltools": ct.__version__,
    }
    if args.layer_scales:
        options["layer_scales"] = layer_scales_text(args.layer_scales)
    if getattr(args, "recipe", None):
        options["recipe"] = args.recipe
    recipes.set_model_properties(mlmodel, "Audio encoder", common.short_name(model), args.precision, options)


def layer_scales_text(layer_scales: dict[str, float]) -> str:
    """Per-layer scales as written to the package metadata: compact JSON, layer name -> exponent of two."""
    return json.dumps({name: int(np.log2(scale)) for name, scale in layer_scales.items()}, separators=(",", ":"))


def read_layer_scales(path: str) -> dict[str, float]:
    """Per-layer scales from a JSON file: a mapping layer name -> power of two, either the whole
    file or its "layer_scales" entry."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    return {name: float(scale) for name, scale in data.get("layer_scales", data).items()}


def variant_config(model: str, precision: str, decoder_kind: str, processor, reference, snapshot: Path,
                   recipe: str | None = None) -> dict:
    """The variant's `config.json` (contract section 6), read from the reference. `recipe` is the
    name of a named encoder recipe: it only changes the variant's name."""
    encoder = reference.config.encoder_config
    decoder = reference.config.decoder_config
    if reference.generation_config.max_length != common.MAX_DECODER_TOKENS:
        raise ValueError(f"max_length {reference.generation_config.max_length}")
    tokenizer = processor.tokenizer
    special = sorted(i for i, token in tokenizer.added_tokens_decoder.items() if token.special)
    if special != list(range(len(special))):
        raise ValueError("special tokens are not the ids 0..k")
    with open(snapshot / "processor_config.json", encoding="utf-8") as file:
        languages = json.load(file)["prompt_slots"]["language"]["values"]

    def token(text: str) -> int:
        index = tokenizer.convert_tokens_to_ids(text)
        if index is None or index == tokenizer.unk_token_id:
            raise ValueError(f"no token {text!r}")
        return index

    decoder_start = reference.config.decoder_start_token_id
    if token("▁") != decoder_start:
        raise ValueError(f"decoder start {decoder_start} is not '▁'")
    extractor = processor.feature_extractor
    return {
        "format_version": 1,
        "variant": recipes.variant_name(common.short_name(model), precision, recipe),
        "source_repo": common.repo_id(model),
        "source_revision": snapshot.name,
        "precision": precision,
        "encoder": {
            "hidden_size": encoder.hidden_size,
            "num_layers": encoder.num_hidden_layers,
            "max_feature_frames": common.MAX_FEATURE_FRAMES,
            "max_encoder_frames": common.encoder_frames(common.MAX_FEATURE_FRAMES),
            "num_mel_bins": encoder.num_mel_bins,
        },
        "decoder": {
            "kind": decoder_kind,
            "num_layers": decoder.num_hidden_layers,
            "hidden_size": decoder.hidden_size,
            "num_heads": decoder.num_attention_heads,
            "num_kv_heads": decoder.num_key_value_heads,
            "head_dim": decoder.head_dim,
            "vocab_size": decoder.vocab_size,
            "max_tokens": common.MAX_DECODER_TOKENS,
        },
        "frontend": {
            "sample_rate": extractor.sampling_rate,
            "n_fft": extractor.n_fft,
            "win_length": extractor.win_length,
            "hop_length": extractor.hop_length,
            "preemphasis": extractor.preemphasis,
            "dither": extractor.dither,
            "max_audio_clip_s": extractor.max_audio_clip_s,
            "overlap_chunk_second": extractor.overlap_chunk_second,
            "min_energy_window_samples": extractor.min_energy_window_samples,
        },
        "tokens": {
            "decoder_start": decoder_start,
            "start_of_context": token("<|startofcontext|>"),
            "start_of_transcript": token("<|startoftranscript|>"),
            "pnc": token("<|pnc|>"),
            "verbatim": token("<|verbatim|>"),
            "clean": token("<|clean|>"),
            "unklang": token("<|unklang|>"),
            "eos": tokenizer.eos_token_id,
            "pad": tokenizer.pad_token_id,
            "last_special_id": special[-1],
            "languages": {language: token(f"<|{language}|>") for language in languages},
        },
        "runtime": recipes.runtime(common.short_name(model), precision),
    }


def export(args: argparse.Namespace) -> None:
    """Converts, saves the package, and writes `config.json` and `tokenizer.json`."""
    name = recipes.variant_name(common.short_name(args.model), args.precision, args.recipe)
    out = Path(args.out) if args.out else common.COREML_DIR / name
    processor, reference, snapshot = common.load_reference(args.model)
    start = time.perf_counter()
    mlmodel = convert(
        reference.model.encoder,
        args.precision,
        args.norm,
        args.activation,
        args.taps,
        args.ffn_scale,
        args.qk_scale,
        args.sub_scale,
        args.layer_scales,
    )
    describe(mlmodel, args.model, snapshot, args)
    convert_s = time.perf_counter() - start

    out.mkdir(parents=True, exist_ok=True)
    package = out / PACKAGE_NAME
    if package.exists():
        shutil.rmtree(package)
    mlmodel.save(str(package))
    config = variant_config(args.model, args.precision, args.decoder_kind, processor, reference, snapshot, args.recipe)
    with open(out / "config.json", "w", encoding="utf-8") as file:
        json.dump(config, file, indent=2, ensure_ascii=False)
        file.write("\n")
    shutil.copyfile(snapshot / "tokenizer.json", out / "tokenizer.json")
    print(f"converted in {convert_s:.0f} s; wrote {package}, config.json, tokenizer.json")
    print("ops:", json.dumps(op_counts(package)))


def op_counts(package: Path) -> dict[str, int]:
    """Number of operations of each type in the package's main function (constants excluded)."""
    import coremltools as ct

    spec = ct.utils.load_spec(str(package))
    counts: dict[str, int] = {}
    for operation in spec.mlProgram.functions["main"].block_specializations.values():
        for op in operation.operations:
            if op.type != "const":
                counts[op.type] = counts.get(op.type, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: -item[1]))


# ---------------------------------------------------------------------------------------
# Check: reference data.


@dataclass
class Clip:
    """One bundled clip: its valid features and the reference outputs on its valid frames."""

    sample_id: str
    #: float32 [n, 128]
    features: np.ndarray
    #: Output name -> float32 [s, D]: `encoder_output`, and the taps when the build has them.
    reference: dict[str, np.ndarray]
    #: "dump" or "model": where `reference["encoder_output"]` came from.
    source: str

    @property
    def encoder_frames(self) -> int:
        return common.encoder_frames(self.features.shape[0])


def load_clips(model: str, output_names: list[str], limit: int | None) -> list[Clip]:
    """The bundled clips with reference outputs, from the parity dumps where they suffice."""
    snapshot = common.snapshot_dir(model)
    with open(snapshot / "tests" / "samples.json", encoding="utf-8") as file:
        samples = json.load(file)["samples"][:limit]
    dump_root = common.PARITY_DIR / common.short_name(model)
    needs_model = output_names != [OUTPUT_NAME]
    clips, missing = [], []
    for sample in samples:
        dump = dump_root / f"{sample['sample_id']}__{DUMP_MODE}"
        if not needs_model and (dump / "features.npy").exists() and (dump / "encoder_output.npy").exists():
            features = np.load(dump / "features.npy")
            output = np.load(dump / "encoder_output.npy")
            if output.shape[0] != common.encoder_frames(features.shape[0]):
                raise ValueError(f"{dump}: {output.shape[0]} encoder frames for {features.shape[0]} feature frames")
            clips.append(Clip(sample["sample_id"], features, {OUTPUT_NAME: output}, "dump"))
        else:
            missing.append(sample)
            clips.append(None)
    if missing:
        computed = iter(reference_clips(model, snapshot, missing, output_names))
        clips = [clip if clip is not None else next(computed) for clip in clips]
    return clips


def reference_clips(model: str, snapshot: Path, samples: list[dict], output_names: list[str]) -> list[Clip]:
    """Features and reference outputs computed with the reference processor and encoder."""
    import soundfile

    from ctk.encoder import run_reference, tap_names

    processor, reference, _ = common.load_reference(model)
    encoder = reference.model.encoder
    names = [OUTPUT_NAME] + tap_names(len(encoder.layers))
    extractor = processor.feature_extractor
    clips = []
    for sample in samples:
        waveform, rate = soundfile.read(snapshot / "tests" / sample["audio"], dtype="float32")
        if rate != extractor.sampling_rate or waveform.ndim != 1:
            raise ValueError(f"{sample['audio']}: expected mono {extractor.sampling_rate} Hz")
        inputs = extractor(waveform, sampling_rate=rate, return_tensors="pt")
        if inputs["input_features"].shape[0] != 1:
            raise ValueError(f"{sample['sample_id']} is longer than one chunk")
        n = int(inputs["attention_mask"].sum())
        s = common.encoder_frames(n)
        output, taps = run_reference(encoder, inputs["input_features"], inputs["attention_mask"])
        values = dict(zip(names, [output, *taps]))
        reference_outputs = {name: values[name][:s].numpy() for name in output_names}
        clips.append(Clip(sample["sample_id"], inputs["input_features"][0, :n].numpy(), reference_outputs, "model"))
    return clips


# ---------------------------------------------------------------------------------------
# Check: running a build.


class _RusageInfoV4(ctypes.Structure):
    """`struct rusage_info_v4` from <sys/resource.h>, up to the fields read here."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "user_time system_time pkg_idle_wkups interrupt_wkups pageins wired_size resident_size "
            "phys_footprint proc_start_abstime proc_exit_abstime child_user_time child_system_time "
            "child_pkg_idle_wkups child_interrupt_wkups child_pageins child_elapsed_abstime "
            "diskio_bytesread diskio_byteswritten cpu_time_qos_default cpu_time_qos_maintenance "
            "cpu_time_qos_background cpu_time_qos_utility cpu_time_qos_legacy "
            "cpu_time_qos_user_initiated cpu_time_qos_user_interactive billed_system_time "
            "serviced_system_time logical_writes lifetime_max_phys_footprint instructions cycles "
            "billed_energy serviced_energy interval_max_phys_footprint runnable_time"
        ).split()
    ]


def memory() -> dict[str, float]:
    """This process's memory in MiB: physical footprint (now and lifetime maximum) and
    resident size.

    The footprint is what macOS charges a process for (Activity Monitor's "Memory", and the
    figure iOS terminates apps by). It leaves out clean file-backed pages, such as weights
    Core ML maps from the compiled model, which the resident size includes once touched.
    """
    info = _RusageInfoV4()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(info)) != 0:
        raise OSError(ctypes.get_errno(), "proc_pid_rusage")
    mib = 1024.0 * 1024.0
    return {
        "footprint": info.phys_footprint / mib,
        "footprint_peak": info.lifetime_max_phys_footprint / mib,
        "resident": info.resident_size / mib,
    }


def run_unit(compiled: str, unit: str, inputs: list[tuple[np.ndarray, np.ndarray]], frames: list[int], names: list[str]) -> dict:
    """Loads a compiled model with one compute-unit setting and predicts every input.

    Runs in a fresh process (see `check`), so that load time and memory are this model's
    alone. Returns the outputs on the valid frames (float32), the times in seconds and
    `memory()` before loading, after loading and after the last prediction.
    """
    import coremltools as ct

    baseline = memory()
    start = time.perf_counter()
    model = ct.models.CompiledMLModel(compiled, compute_units=getattr(ct.ComputeUnit, UNITS[unit]))
    load_s = time.perf_counter() - start
    after_load = memory()
    outputs, times = [], []
    for (features, mask), s in zip(inputs, frames):
        start = time.perf_counter()
        result = model.predict({INPUT_NAMES[0]: features, INPUT_NAMES[1]: mask})
        times.append(time.perf_counter() - start)
        outputs.append({name: np.asarray(result[name][0, :s], dtype=np.float32) for name in names})
    return {
        "load_s": load_s,
        "times_s": times,
        "outputs": outputs,
        "memory": {"baseline": baseline, "after_load": after_load, "after_run": memory()},
    }


def errors(ours: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Max abs difference, relative RMS error and cosine similarity (float64 arithmetic)."""
    ours64, reference64 = ours.astype(np.float64), reference.astype(np.float64)
    difference = ours64 - reference64
    finite = bool(np.isfinite(ours64).all())
    norms = np.linalg.norm(ours64) * np.linalg.norm(reference64)
    return {
        "max_abs": float(np.abs(difference).max()) if finite else float("inf"),
        "rel_rms": float(np.sqrt(np.mean(difference**2) / np.mean(reference64**2))) if finite else float("inf"),
        "cosine": float(np.sum(ours64 * reference64) / norms) if finite and norms > 0 else float("nan"),
        "finite": finite,
    }


_DEVICE_NAMES = {"MLCPUComputeDevice": "CPU", "MLGPUComputeDevice": "GPU", "MLNeuralEngineComputeDevice": "NE"}


def compute_plan(compiled: str, unit: str) -> dict[str, dict]:
    """Where Core ML's compute plan puts the operations (constants excluded).

    Returns, per preferred device, the number of operations, their share of the estimated
    cost, and the count per operation type.
    """
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(compiled, compute_units=getattr(ct.ComputeUnit, UNITS[unit]))
    devices: dict[str, dict] = {}
    for operation in plan.model_structure.program.functions["main"].block.operations:
        if operation.operator_name == "const":
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        device = _DEVICE_NAMES.get(type(usage.preferred_compute_device).__name__, "?") if usage else "unknown"
        cost = plan.get_estimated_cost_for_mlprogram_operation(operation)
        entry = devices.setdefault(device, {"ops": 0, "cost": 0.0, "types": {}})
        entry["ops"] += 1
        entry["cost"] += cost.weight if cost else 0.0
        entry["types"][operation.operator_name] = entry["types"].get(operation.operator_name, 0) + 1
    return devices


def check(args: argparse.Namespace) -> None:
    """Prints the parity, timing, memory and placement tables for the build in `args.check`."""
    import coremltools as ct

    package = Path(args.check) / PACKAGE_NAME
    spec_model = ct.models.MLModel(str(package), skip_model_load=True)
    metadata = dict(spec_model.user_defined_metadata)
    names = [output.name for output in spec_model.get_spec().description.output]
    precision = metadata["precision"]
    units = args.units.split(",")

    clips = load_clips(args.model, names, args.clips)
    sources = {source: sum(clip.source == source for clip in clips) for source in ("dump", "model")}
    inputs = [pad(clip.features) for clip in clips]
    frames = [clip.encoder_frames for clip in clips]

    # One stable compiled copy, so that every load below reuses one Core ML cache entry.
    start = time.perf_counter()
    compiled = str(common.compiled_model(package))
    compile_s = time.perf_counter() - start
    runs, plans = {}, {}
    context = multiprocessing.get_context("spawn")
    for unit in units:
        with concurrent.futures.ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
            runs[unit] = pool.submit(run_unit, compiled, unit, inputs, frames, names).result()
        plans[unit] = compute_plan(compiled, unit)

    print(f"# {package}")
    print(f"metadata: {json.dumps(metadata)}")
    print(f"clips: {len(clips)}; reference from parity dumps: {sources['dump']}, from the model: {sources['model']}")
    print(f"compile (mlpackage to mlmodelc, or reuse of {compiled}): {compile_s:.1f} s\n")
    print_parity(clips, runs, precision)
    print_clips(clips, runs)
    print_taps(clips, runs, names[1:])
    print_timing(runs)
    print_plans(plans)


def pad(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`ctk.encoder.pad_features` without importing torch into this module's processes."""
    n = features.shape[0]
    if not 1 <= n <= common.MAX_FEATURE_FRAMES:
        raise ValueError(f"{n} feature frames: need 1 to {common.MAX_FEATURE_FRAMES}")
    input_features = np.zeros((1, common.MAX_FEATURE_FRAMES, features.shape[1]), dtype=np.float32)
    input_features[0, :n] = features
    feature_mask = np.zeros((1, common.MAX_FEATURE_FRAMES), dtype=np.float32)
    feature_mask[0, :n] = 1.0
    return input_features, feature_mask


def print_parity(clips: list[Clip], runs: dict[str, dict], precision: str) -> None:
    """`encoder_output` against the reference, worst and median over the clips."""
    print("## encoder_output vs reference, valid frames\n")
    print("| compute units | max abs (worst clip) | rel RMS median | rel RMS worst | cosine worst | non-finite clips | contract |")
    print("| --- | --- | --- | --- | --- | --- | --- |")
    for unit, run in runs.items():
        per_clip = [errors(out[OUTPUT_NAME], clip.reference[OUTPUT_NAME]) for out, clip in zip(run["outputs"], clips)]
        worst_abs = max(range(len(clips)), key=lambda i: per_clip[i]["max_abs"])
        rel = [e["rel_rms"] for e in per_clip]
        cosine = min(e["cosine"] for e in per_clip)
        if precision == "fp32":
            passed = all(e["max_abs"] <= FP32_MAX_ABS for e in per_clip)
        else:
            passed = all(e["rel_rms"] <= FP16_REL_RMS and e["cosine"] >= FP16_COSINE for e in per_clip)
        print(
            f"| {UNITS[unit]} | {per_clip[worst_abs]['max_abs']:.3g} ({clips[worst_abs].sample_id}) "
            f"| {statistics.median(rel):.3g} | {max(rel):.3g} | {cosine:.6f} "
            f"| {sum(not e['finite'] for e in per_clip)} | {'pass' if passed else 'FAIL'} |"
        )
    print()


def print_clips(clips: list[Clip], runs: dict[str, dict]) -> None:
    """Relative RMS error of `encoder_output` per clip and compute-unit setting."""
    print("## encoder_output rel RMS per clip\n")
    print("| clip | feature frames | " + " | ".join(UNITS[unit] for unit in runs) + " |")
    print("| --- | --- |" + " --- |" * len(runs))
    for index, clip in enumerate(clips):
        cells = [f"{errors(run['outputs'][index][OUTPUT_NAME], clip.reference[OUTPUT_NAME])['rel_rms']:.3g}" for run in runs.values()]
        print(f"| {clip.sample_id} | {clip.features.shape[0]} | " + " | ".join(cells) + " |")
    print()


def print_taps(clips: list[Clip], runs: dict[str, dict], tap_names: list[str]) -> None:
    """Relative RMS error of the residual stream after each stage, median over the clips."""
    if not tap_names:
        return
    print("## Residual stream (taps) vs reference: rel RMS, median over clips (max abs / reference max abs, worst clip)\n")
    print("| tap | " + " | ".join(UNITS[unit] for unit in runs) + " |")
    print("| --- |" + " --- |" * len(runs))
    for name in tap_names:
        cells = []
        for run in runs.values():
            per_clip = [errors(out[name], clip.reference[name]) for out, clip in zip(run["outputs"], clips)]
            scaled = max(e["max_abs"] / float(np.abs(clip.reference[name]).max()) for e, clip in zip(per_clip, clips))
            cells.append(f"{statistics.median(e['rel_rms'] for e in per_clip):.3g} ({scaled:.2g})")
        print(f"| {name} | " + " | ".join(cells) + " |")
    print()


def print_timing(runs: dict[str, dict]) -> None:
    """Load, first and steady-state prediction times, and the process's memory."""
    print("## Time and memory (one fresh process per row; memory as the change from before loading)\n")
    print(
        "| compute units | load s | first prediction ms | steady median ms | steady min ms "
        "| footprint after load MiB | footprint after run MiB | footprint peak MiB | resident after run MiB |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for unit, run in runs.items():
        times = run["times_s"]
        steady = times[1:] or times
        before, loaded, done = (run["memory"][key] for key in ("baseline", "after_load", "after_run"))
        print(
            f"| {UNITS[unit]} | {run['load_s']:.2f} | {times[0] * 1e3:.0f} | {statistics.median(steady) * 1e3:.1f} "
            f"| {min(steady) * 1e3:.1f} | {loaded['footprint'] - before['footprint']:+.0f} "
            f"| {done['footprint'] - before['footprint']:+.0f} | {done['footprint_peak'] - before['footprint']:+.0f} "
            f"| {done['resident'] - before['resident']:+.0f} |"
        )
    print(f"\n(process before loading: footprint {before['footprint']:.0f} MiB, resident {before['resident']:.0f} MiB)\n")


def print_plans(plans: dict[str, dict]) -> None:
    """Operations per preferred device in the compute plan, with the types off the main one."""
    print("## Compute plan: preferred device per operation (constants excluded)\n")
    print("| compute units | device | ops | share of estimated cost | op types |")
    print("| --- | --- | --- | --- | --- |")
    for unit, devices in plans.items():
        for device, entry in sorted(devices.items(), key=lambda item: -item[1]["ops"]):
            types = ", ".join(f"{name} {count}" for name, count in sorted(entry["types"].items(), key=lambda t: -t[1]))
            print(f"| {UNITS[unit]} | {device} | {entry['ops']} | {entry['cost']:.3f} | {types} |")
    print()


def apply_recipe(args: argparse.Namespace) -> None:
    """Fills every encoder option the command line left unset from `ctk.recipes`."""
    chosen = recipes.resolve(
        recipes.encoder_recipe(common.short_name(args.model), args.precision, getattr(args, "recipe", None)),
        {key: getattr(args, key, None) for key in recipes.PLAIN_ENCODER},
    )
    for key, value in chosen.items():
        setattr(args, key, value)


def main() -> None:
    from ctk.encoder import ACTIVATIONS, RMS_NORMS

    parser = argparse.ArgumentParser(prog="python -m ctk.export_encoder", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(common.MODELS))
    parser.add_argument("--check", metavar="DIR", help="check the build in DIR instead of exporting")
    parser.add_argument("--precision", choices=("fp32", "fp16"))
    parser.add_argument("--recipe", metavar="NAME",
                        help="a named recipe of ctk.recipes.NAMED_ENCODER_RECIPES instead of the default one, e.g. ne")
    parser.add_argument("--norm", choices=sorted(RMS_NORMS), help="default: the recipe (ctk.recipes)")
    parser.add_argument("--activation", choices=sorted(ACTIVATIONS), help="default: the recipe (ctk.recipes)")
    parser.add_argument("--ffn-scale", type=float,
                        help="power of two: feed-forward products computed this many times smaller (exact); "
                        "default: the recipe")
    parser.add_argument("--qk-scale", type=float,
                        help="power of two: attention query/key weights times this, absorbed by the q/k norms "
                        "(exact); default: the recipe")
    parser.add_argument("--sub-scale", type=float,
                        help="power of two: the subsampler's linear layer runs this many times larger and its "
                        "output is scaled back (exact); default: the recipe")
    parser.add_argument("--layer-scales", metavar="FILE",
                        help="JSON file of per-layer scales, layer name -> power of two (exact); default: the recipe")
    parser.add_argument("--taps", action="store_true", help="also output the residual stream after every stage")
    parser.add_argument("--decoder-kind", choices=("explicit", "stateful"), default="explicit",
                        help="decoder.kind written to config.json")
    parser.add_argument("--out", help="variant folder (default work.nosync/coreml/<model>-<precision>)")
    parser.add_argument("--units", default="cpu,gpu,ne", help="check: comma-separated subset of " + ",".join(UNITS))
    parser.add_argument("--clips", type=int, help="check: only the first N bundled clips")
    args = parser.parse_args()
    common.require_free_disk()
    if args.check:
        unknown = set(args.units.split(",")) - set(UNITS)
        if unknown:
            parser.error(f"unknown compute units {sorted(unknown)}")
        check(args)
    elif args.precision:
        if args.layer_scales:
            args.layer_scales = read_layer_scales(args.layer_scales)
        try:
            apply_recipe(args)
        except ValueError as error:
            parser.error(str(error))
        print("recipe:", json.dumps({key: getattr(args, key) for key in recipes.PLAIN_ENCODER if key != "layer_scales"}))
        if args.layer_scales:
            print("layer scales (exponents of two):", layer_scales_text(args.layer_scales))
        export(args)
    else:
        parser.error("give --precision to export, or --check DIR")


if __name__ == "__main__":
    sys.exit(main())
