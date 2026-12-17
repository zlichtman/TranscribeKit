"""Convert the decoder side (CrossKV and TextDecoder) to Core ML, and check the result.

Build (contract section 2.2 and 2.3):

    python -m ctk.export_decoder --model nano --precision fp16 --kind explicit

writes `CrossKV.mlpackage` and the TextDecoder into the variant folder (default
`work.nosync/coreml/<model>-<precision>/`). The explicit decoder is saved as
`TextDecoder.mlpackage`, the stateful one as `TextDecoder-stateful.mlpackage`: the explicit
kind is the measured default (it is as fast or faster on every compute unit, see
docs/decoder-export.md). A float32 stateful build is refused: Core ML states can only be
float16. The stateful kind holds one state, `self_cache [2L, 4, 512, 128]` (keys, then
values), not the contract's two; the report gives the reason.

Check (through coremltools, on each compute unit):

    python -m ctk.export_decoder --model nano --precision fp16 --kind explicit --check-only

compares the saved models with the PyTorch reference (teacher-forced logits on six clips,
greedy text on all 28 clips in verbatim mode), times CrossKV and the per-step decoder, and
reports from the compute plan where the ops run. `--dummy-cross` builds and times a variant
whose cross_keys/cross_values inputs are one frame long, to measure what passing the full
cross-attention tensors costs per step. Results go to the `results/` folder of the experiment folder (`RESULTS_DIR`).

`--ne-rewrite` / `--no-ne-rewrite` choose `ctk.decoder`'s `ne_rewrite` (scaled q/k
projection weights, SiLU from `exp`: the same function, smaller float16 error on the Neural
Engine). Without either flag the recipe decides (`ctk.recipes.DECODER_RECIPES`: on for
float16, off for float32, which stays the plain reference function).
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import time
import warnings
from collections import Counter
from pathlib import Path

import ctk.common as common  # noqa: I001 - must come before transformers
from ctk import recipes

import coremltools as ct
import numpy as np
import torch
from torch import nn

from ctk import decoder as dec

RESULTS_DIR = common.WORK_DIR / "experiments" / "decoder-export" / "results"
REFERENCE_CACHE = common.WORK_DIR / "experiments" / "decoder-export" / "reference-cache"

#: Core ML compute precision and the dtype of the tensors that travel between models.
PRECISIONS = {"fp32": (ct.precision.FLOAT32, np.float32), "fp16": (ct.precision.FLOAT16, np.float16)}
COMPUTE_UNITS = {
    "cpu": ct.ComputeUnit.CPU_ONLY,
    "gpu": ct.ComputeUnit.CPU_AND_GPU,
    "ne": ct.ComputeUnit.CPU_AND_NE,
}
KINDS = ("explicit", "stateful")
DEPLOYMENT_TARGET = ct.target.iOS18  # the same opset as macOS 15

#: Clips for the teacher-forced logits check (the ones tests/test_decoder.py uses).
LOGIT_CLIPS = [
    "ar_eg-1672__row_000408",
    "cmn_hans_cn-1972__row_000562",
    "ja_jp-1961__row_000592",
    "en_us-1671__row_000110",
    "de_de-1919__row_000298",
    "ko_kr-1670__row_000138",
]
#: The encoder frames of the CrossKV and TextDecoder inputs (contract section 1).
ENCODER_FRAMES = common.encoder_frames(common.MAX_FEATURE_FRAMES)
TIMED_STEPS = 100
WARMUP_STEPS = 10


def package_name(kind: str) -> str:
    """File name of a TextDecoder of `kind` inside a variant folder."""
    return "TextDecoder.mlpackage" if kind == "explicit" else "TextDecoder-stateful.mlpackage"


# --- Conversion -------------------------------------------------------------------------


def _convert(module: nn.Module, example: tuple, inputs, outputs, precision: str, states=None) -> ct.models.MLModel:
    traced = torch.jit.trace(module.eval(), example, check_trace=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = ct.convert(
            traced,
            inputs=inputs,
            outputs=outputs,
            states=states,
            minimum_deployment_target=DEPLOYMENT_TARGET,
            compute_precision=PRECISIONS[precision][0],
            compute_units=ct.ComputeUnit.CPU_ONLY,
            convert_to="mlprogram",
            skip_model_load=True,
        )
    for warning in caught:
        if "predict" in str(warning.message):
            print("warning:", warning.message)
    return model


def convert_cross_kv(reference: nn.Module, precision: str, ne_rewrite: bool = False) -> ct.models.MLModel:
    """CrossKV: `encoder_output [1, 438, D]` -> `cross_keys`, `cross_values [L, 8, 438, 128]`."""
    module = dec.CrossKV(reference, ne_rewrite)
    dims = module.dims
    dtype = PRECISIONS[precision][1]
    example = (torch.zeros(1, dims.max_encoder_frames, dims.encoder_hidden_size),)
    inputs = [ct.TensorType(name="encoder_output", shape=example[0].shape, dtype=dtype)]
    outputs = [ct.TensorType(name="cross_keys", dtype=dtype), ct.TensorType(name="cross_values", dtype=dtype)]
    return _convert(module, example, inputs, outputs, precision)


def convert_text_decoder(
    reference: nn.Module, precision: str, kind: str, cross_frames: int | None = None, ne_rewrite: bool = False,
    max_tokens: int | None = None,
) -> ct.models.MLModel:
    """TextDecoder of `kind` ("explicit" or "stateful").

    `cross_frames` overrides the length of the cross_keys/cross_values inputs (438), and `max_tokens`
    the number of cache slots (512): the step functions of a format-2 variant (`ctk.windows`), and the
    timing variant with one-frame dummies.
    """
    if kind == "stateful" and precision != "fp16":
        raise ValueError(
            "a stateful TextDecoder can only be built in float16: Core ML states are float16 only "
            "(coremltools 9.0: 'State only support fp16 dtype')"
        )
    dtype = PRECISIONS[precision][1]
    step_class = dec.TextDecoderStep if kind == "explicit" else dec.StatefulTextDecoderStep
    step = step_class(reference, ne_rewrite, max_tokens)
    dims = step.dims
    frames = cross_frames or dims.max_encoder_frames
    cache_shape = (dims.num_layers, dims.num_kv_heads, dims.max_tokens, dims.head_dim)
    cross_shape = (dims.num_layers, dims.num_heads, frames, dims.head_dim)
    token = torch.zeros(1, 1, dtype=torch.int32)
    position = torch.tensor([3], dtype=torch.int32)
    cross = (torch.zeros(cross_shape), torch.zeros(cross_shape), torch.ones(1, frames))
    shared_inputs = [
        ct.TensorType(name="input_ids", shape=(1, 1), dtype=np.int32),
        ct.TensorType(name="position", shape=(1,), dtype=np.int32),
    ]
    cross_inputs = [
        ct.TensorType(name="cross_keys", shape=cross_shape, dtype=dtype),
        ct.TensorType(name="cross_values", shape=cross_shape, dtype=dtype),
        ct.TensorType(name="encoder_mask", shape=(1, frames), dtype=np.float32),
    ]
    logits = ct.TensorType(name="logits", dtype=np.float32)
    if kind == "explicit":
        example = (token, position, torch.zeros(cache_shape), torch.zeros(cache_shape), *cross)
        cache_inputs = [
            ct.TensorType(name="self_keys", shape=cache_shape, dtype=dtype),
            ct.TensorType(name="self_values", shape=cache_shape, dtype=dtype),
        ]
        outputs = [logits, ct.TensorType(name="new_keys", dtype=dtype), ct.TensorType(name="new_values", dtype=dtype)]
        return _convert(step, example, shared_inputs + cache_inputs + cross_inputs, outputs, precision)
    state_shape = (2 * dims.num_layers, *cache_shape[1:])
    states = [ct.StateType(wrapped_type=ct.TensorType(shape=state_shape, dtype=np.float16), name="self_cache")]
    return _convert(step, (token, position, *cross), shared_inputs + cross_inputs, [logits], precision, states)


def _describe(model: ct.models.MLModel, title: str) -> None:
    spec = model.get_spec()
    print(f"{title}: inputs {[(i.name, list(i.type.multiArrayType.shape)) for i in spec.description.input]}")
    print(f"{title}: outputs {[o.name for o in spec.description.output]}")


def build(model_name: str, precision: str, kind: str, out_dir: Path, dummy_cross: bool, ne_rewrite: bool) -> None:
    """Convert and save CrossKV and the TextDecoder of `kind` into `out_dir`."""
    _, reference, snapshot = common.load_reference(model_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [("CrossKV.mlpackage", lambda: convert_cross_kv(reference, precision, ne_rewrite))]
    if dummy_cross:
        jobs.append(
            ("TextDecoder-dummycross.mlpackage", lambda: convert_text_decoder(reference, precision, kind, 1, ne_rewrite))
        )
    else:
        jobs.append((package_name(kind), lambda: convert_text_decoder(reference, precision, kind, None, ne_rewrite)))
    for name, convert in jobs:
        start = time.perf_counter()
        with torch.no_grad():
            model = convert()
        cross = name.startswith("CrossKV")
        options = {
            "source_repo": common.repo_id(model_name),
            "source_revision": snapshot.name,
            "precision": precision,
            "ne_rewrite": ne_rewrite,
            "coremltools": ct.__version__,
        }
        if not cross:  # CrossKV is the same model for both decoder kinds
            options.update({"kind": kind, "dummy_cross": dummy_cross})
        part = "Cross-attention key/value projection" if cross else "Text decoder"
        recipes.set_model_properties(model, part, common.short_name(model_name), precision, options)
        path = out_dir / name
        if path.exists():
            shutil.rmtree(path)
        model.save(str(path))
        _describe(model, name)
        print(f"saved {path} ({time.perf_counter() - start:.0f} s)")


# --- Reference data ----------------------------------------------------------------------


def reference_cases(model_name: str) -> list[dec.ReferenceCase]:
    """The reference's run of every bundled clip in verbatim mode, computed once and cached on disk."""
    path = REFERENCE_CACHE / f"{model_name}-verbatim.pt"
    if path.exists():
        return [dec.ReferenceCase(**fields) for fields in torch.load(path, weights_only=False)]
    from transformers.audio_utils import load_audio

    processor, reference, snapshot = common.load_reference(model_name)
    samples = json.loads((snapshot / "tests/samples.json").read_text())["samples"]
    cases = []
    for sample in samples:
        audio = load_audio(str(snapshot / "tests" / sample["audio"]), sampling_rate=16000)
        case = dec.run_reference(processor, reference, sample["sample_id"], audio, sample["language"], "verbatim")
        if case.text != sample["outputs"]["verbatim"]["transcript"]:
            print(f"note: reference text of {sample['sample_id']} differs from samples.json")
        cases.append(case)
        print(f"reference {sample['sample_id']}: {len(case.token_ids)} tokens")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save([vars(case) for case in cases], path)
    return cases


# --- Core ML runs ------------------------------------------------------------------------


class CoreMLDecoder:
    """CrossKV and one TextDecoder loaded for one compute unit, driven like `ctk.decoder`."""

    def __init__(self, cross_kv_path: Path, decoder_path: Path, kind: str, units: ct.ComputeUnit, dtype):
        self.kind = kind
        self.dtype = dtype
        # Stable compiled copies (`common.compiled_model`): repeated loads reuse one Core ML
        # cache entry instead of compiling the package into a new temporary folder each time.
        cross_kv_compiled, decoder_compiled = common.compiled_model(cross_kv_path), common.compiled_model(decoder_path)
        start = time.perf_counter()
        self.cross_kv = ct.models.CompiledMLModel(str(cross_kv_compiled), compute_units=units)
        self.decoder = ct.models.CompiledMLModel(str(decoder_compiled), compute_units=units)
        self.load_s = time.perf_counter() - start
        spec = ct.utils.load_spec(str(decoder_path))
        shape = {i.name: tuple(i.type.multiArrayType.shape) for i in spec.description.input}
        self.cache_shape = shape.get("self_keys")
        self.cross_frames = shape["encoder_mask"][1]

    def cross(self, encoder_output: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """`encoder_output [1, 438, D]` -> `(cross_keys, cross_values)` as Core ML returns them."""
        out = self.cross_kv.predict({"encoder_output": encoder_output.astype(self.dtype)})
        return out["cross_keys"].astype(self.dtype), out["cross_values"].astype(self.dtype)

    def step_fn(self, cross_keys: np.ndarray, cross_values: np.ndarray, encoder_mask: np.ndarray, timings=None):
        """A `ctk.decoder.StepFn` over this TextDecoder with a fresh cache; appends predict times to `timings`."""
        feed = {"cross_keys": cross_keys, "cross_values": cross_values, "encoder_mask": encoder_mask.astype(np.float32)}
        if self.kind == "explicit":
            cache_keys = np.zeros(self.cache_shape, self.dtype)
            cache_values = np.zeros(self.cache_shape, self.dtype)
        else:
            state = self.decoder.make_state()

        def run(token_id: int, position: int) -> np.ndarray:
            inputs = {
                **feed,
                "input_ids": np.array([[token_id]], np.int32),
                "position": np.array([position], np.int32),
            }
            start = time.perf_counter()
            if self.kind == "explicit":
                out = self.decoder.predict({**inputs, "self_keys": cache_keys, "self_values": cache_values})
            else:
                out = self.decoder.predict(inputs, state=state)
            if timings is not None:
                timings.append(time.perf_counter() - start)
            if self.kind == "explicit":
                cache_keys[:, :, position : position + 1] = out["new_keys"]
                cache_values[:, :, position : position + 1] = out["new_values"]
            return out["logits"][0].astype(np.float32)

        return run


def compute_plan(path: Path, units: ct.ComputeUnit) -> dict:
    """Where the ops of a compiled model run: op count and estimated cost share per preferred device."""
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(str(common.compiled_model(path)), compute_units=units)
    ops, cost = Counter(), Counter()
    for operation in plan.model_structure.program.functions["main"].block.operations:
        if operation.operator_name == "const":
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(operation)
        device = type(usage.preferred_compute_device).__name__.removeprefix("ML").removesuffix("ComputeDevice") if usage else "unknown"
        ops[device, operation.operator_name] += 1
        estimate = plan.get_estimated_cost_for_mlprogram_operation(operation)
        cost[device] += estimate.weight if estimate else 0.0
    by_device: dict[str, dict] = {}
    for (device, op), count in sorted(ops.items()):
        entry = by_device.setdefault(device, {"ops": 0, "cost": round(cost[device], 4), "op_types": {}})
        entry["ops"] += count
        entry["op_types"][op] = count
    return by_device


def _pad(case: dec.ReferenceCase, frames: int) -> tuple[np.ndarray, np.ndarray]:
    padded, mask = dec.pad_encoder_output(case.encoder_output, frames)
    return padded.numpy(), mask.numpy()


def check_unit(
    model_name: str, variant_dir: Path, kind: str, precision: str, unit: str, cases, decoder_name: str
) -> dict:
    """All checks of one TextDecoder on one compute unit."""
    dtype = PRECISIONS[precision][1]
    model = CoreMLDecoder(variant_dir / "CrossKV.mlpackage", variant_dir / decoder_name, kind, COMPUTE_UNITS[unit], dtype)
    result: dict = {"load_s": round(model.load_s, 2)}
    by_id = {case.sample_id: case for case in cases}
    dummy = model.cross_frames != ENCODER_FRAMES

    if not dummy:
        logit_rows = []
        for sample_id in LOGIT_CLIPS:
            case = by_id[sample_id]
            padded, mask = _pad(case, ENCODER_FRAMES)
            keys, values = model.cross(padded)
            step = model.step_fn(keys, values, mask)
            logits = dec.teacher_forced_logits(step, case.prompt_ids + case.token_ids[:-1])[len(case.prompt_ids) - 1 :]
            diff = np.abs(logits - case.logits)
            logit_rows.append(
                {
                    "sample_id": sample_id,
                    "steps": len(case.token_ids),
                    "max_abs": float(diff.max()),
                    "argmax_equal": int((logits.argmax(-1) == np.array(case.token_ids)).sum()),
                    "cross_keys_max_abs": float(np.abs(keys[:, :, : case.cross_keys.shape[2]] - case.cross_keys.numpy()).max()),
                    "cross_values_max_abs": float(
                        np.abs(values[:, :, : case.cross_values.shape[2]] - case.cross_values.numpy()).max()
                    ),
                }
            )
        result["teacher_forced"] = logit_rows

        texts = []
        from transformers import AutoProcessor

        processor = AutoProcessor.from_pretrained(common.snapshot_dir(model_name))
        for case in cases:
            padded, mask = _pad(case, ENCODER_FRAMES)
            keys, values = model.cross(padded)
            tokens = dec.greedy_decode(model.step_fn(keys, values, mask), case.prompt_ids)
            text = processor.decode(case.prompt_ids + tokens, skip_special_tokens=True)
            texts.append(
                {"sample_id": case.sample_id, "tokens_equal": tokens == case.token_ids, "text_equal": text == case.text}
                | ({} if text == case.text else {"text": text, "reference": case.text})
            )
        result["greedy"] = texts

    # Timing: CrossKV, then a 100-token decode (after warm-up) on the longest reference path.
    case = max(cases, key=lambda c: len(c.token_ids))
    padded, mask = _pad(case, ENCODER_FRAMES)
    cross_times = []
    for _ in range(WARMUP_STEPS + 20):
        start = time.perf_counter()
        keys, values = model.cross(padded)
        cross_times.append(time.perf_counter() - start)
    result["cross_kv_ms"] = round(1e3 * statistics.median(cross_times[WARMUP_STEPS:]), 3)
    if dummy:
        keys, values, mask = keys[:, :, :1], values[:, :, :1], mask[:, :1]
    tokens = (case.prompt_ids + case.token_ids) * 3
    warm = model.step_fn(keys, values, mask)
    for position in range(WARMUP_STEPS):
        warm(tokens[position], position)
    timings: list[float] = []
    step = model.step_fn(keys, values, mask, timings)
    for position in range(TIMED_STEPS):
        step(tokens[position], position)
    result["step_ms_median"] = round(1e3 * statistics.median(timings), 3)
    result["step_ms_p90"] = round(1e3 * float(np.percentile(timings, 90)), 3)
    result["compute_plan"] = compute_plan(variant_dir / decoder_name, COMPUTE_UNITS[unit])
    if not dummy:
        result["compute_plan_cross_kv"] = compute_plan(variant_dir / "CrossKV.mlpackage", COMPUTE_UNITS[unit])
    return result


def check(
    model_name: str, precision: str, kind: str, variant_dir: Path, units: list[str], dummy_cross: bool
) -> None:
    """Run `check_unit` on each compute unit; print a summary and save each result as JSON."""
    cases = reference_cases(model_name)
    decoder_name = "TextDecoder-dummycross.mlpackage" if dummy_cross else package_name(kind)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    tag = f"{variant_dir.name}-{kind}" + ("-dummycross" if dummy_cross else "")
    for unit in units:
        print(f"== {tag} on {unit}")
        try:
            result = check_unit(model_name, variant_dir, kind, precision, unit, cases, decoder_name)
        except Exception as error:  # noqa: BLE001 - a failed unit is a result to report, not a crash
            result = {"error": f"{type(error).__name__}: {str(error).strip()[:2000]}"}
        (RESULTS_DIR / f"{tag}-{unit}.json").write_text(json.dumps(result, indent=1) + "\n")
        _summarize(result)


def _summarize(result: dict) -> None:
    if "error" in result:
        print("  FAILED:", result["error"][:500])
        return
    if "teacher_forced" in result:
        rows = result["teacher_forced"]
        steps = sum(r["steps"] for r in rows)
        print(
            f"  teacher-forced: max abs {max(r['max_abs'] for r in rows):.3g}, "
            f"argmax equal {sum(r['argmax_equal'] for r in rows)}/{steps}, "
            f"cross K/V max abs {max(r['cross_keys_max_abs'] for r in rows):.3g}/{max(r['cross_values_max_abs'] for r in rows):.3g}"
        )
        greedy = result["greedy"]
        print(
            f"  greedy: text equal {sum(g['text_equal'] for g in greedy)}/{len(greedy)}, "
            f"tokens equal {sum(g['tokens_equal'] for g in greedy)}/{len(greedy)}"
        )
        for g in greedy:
            if not g["text_equal"]:
                print(f"    {g['sample_id']}:\n      got {g['text']}\n      ref {g['reference']}")
    plan = {device: f"{v['ops']} ops, cost {v['cost']:.2f}" for device, v in result["compute_plan"].items()}
    print(f"  load {result['load_s']} s; CrossKV {result['cross_kv_ms']} ms; step median {result['step_ms_median']} ms (p90 {result['step_ms_p90']}); plan {plan}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="nano", choices=sorted(common.MODELS))
    parser.add_argument("--precision", required=True, choices=sorted(PRECISIONS))
    parser.add_argument("--kind", required=True, choices=KINDS)
    parser.add_argument("--out", type=Path, help="variant folder; default work.nosync/coreml/<model>-<precision>")
    parser.add_argument("--check", action="store_true", help="after building, run the checks")
    parser.add_argument("--check-only", action="store_true", help="run the checks on the saved models, do not build")
    parser.add_argument("--units", nargs="+", default=list(COMPUTE_UNITS), choices=list(COMPUTE_UNITS))
    parser.add_argument("--dummy-cross", action="store_true", help="the one-frame cross-input timing variant")
    parser.add_argument("--ne-rewrite", action=argparse.BooleanOptionalAction, default=None,
                        help="scaled q/k weights and SiLU from exp (see docstring); default: the recipe")
    args = parser.parse_args()
    common.require_free_disk()
    if args.kind == "stateful" and args.precision != "fp16":
        parser.error("a stateful TextDecoder can only be built in float16: Core ML states are float16 only")
    if args.ne_rewrite is None:
        args.ne_rewrite = recipes.decoder_recipe(args.model, args.precision)["ne_rewrite"]
    print(f"recipe: ne_rewrite={args.ne_rewrite}")
    out = args.out or common.COREML_DIR / f"{args.model}-{args.precision}"
    if not args.check_only:
        build(args.model, args.precision, args.kind, out, args.dummy_cross, args.ne_rewrite)
    if args.check or args.check_only:
        check(args.model, args.precision, args.kind, out, args.units, args.dummy_cross)


if __name__ == "__main__":
    main()
