"""Format 2 of a variant: `python -m ctk.windows`.

A format-2 variant folder holds two models, each with several functions that share one set of weights
(Core ML multifunction packages, iOS 18 / macOS 15):

    AudioEncoder.mlpackage   window_<T>   the encoder for an input of T feature frames
    TextDecoder.mlpackage    prefill_<S>  the start of a chunk in one call: CrossKV's work and the whole prompt
                             step_<S>     the explicit step of format 1, its cross-attention inputs S frames long
                                          and its cache as long as `CACHE_SLOTS` says for S

with `config.json` (`format_version` 2) and `tokenizer.json`. There is no CrossKV model: `prefill_<S>` returns
the cross-attention keys and values with the prompt's logits and cache slots.

Why (measured on an M5 Pro, 2026-12-16, docs/windows.md):

- The encoder of format 1 always runs a 35 s window. A 10 s window takes 8.5 ms on the GPU against 19.5 ms, and
  13 ms on the Neural Engine against 56 ms; the function on the valid frames is the same (`ctk.encoder`).
- A decoder call costs about the same for one token as for six: its time is one pass over the weights. Format 1
  feeds the six prompt tokens in six calls and runs CrossKV as a seventh.
- A step reads its cross-attention inputs and its cache at every call: 0.94 ms with 438 frames and 512 slots,
  0.87 ms with 128 frames, 0.81 ms with 128 frames and 128 slots (Neural Engine, 8-bit Nano).

Build the float16 variant (the parts, then the two merged packages):

    python -m ctk.windows --model nano

Build a compressed variant from the float16 parts, with the recipe of `ctk.recipes.COMPRESSED_VARIANTS`:

    python -m ctk.windows --model nano --compress nano-8bit

The float16 variant of a named encoder recipe (`2b-fp16-ne`, from which `2b-8bit-ne` is made):

    python -m ctk.windows --model 2b --recipe ne

Folders: `work.nosync/coreml/v2/<variant>/`, with the single-function packages each function was built as under
`parts/` (not part of a release: a compressed variant is made from them, because `ctk.compress` works on one
function at a time). The weights of two parts of one model are the same constants, so with
`ctk.compress.palette_cache` their lookup tables are the same arrays and `save_multifunction` stores them once.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

from ctk import common  # before transformers: importing it points HF_HOME at the local cache
from ctk import compress, recipes

FORMAT_VERSION = 2
#: Where format-2 variants are built.
VARIANTS_DIR = common.COREML_DIR / "v2"

#: The prompt is always six tokens (docs/model-contract.md, section 3).
PROMPT_TOKENS = 6

#: Encoder windows, in feature frames (10 ms each), ascending; the last is the contract's 3500. In steps of 512
#: frames as far as they go: on the Neural Engine the encoder's time grows faster than its window (8 ms at 512,
#: 13 at 1024, 29 at 2048, 56 at 3500), so a clip should not run in a window much longer than itself.
ENCODER_WINDOWS = (512, 1024, 1536, 2048, 2560, 3072, 3500)

#: Lengths of the decoder's cross-attention inputs, in encoder frames, ascending; the last is the contract's 438.
#: Fewer than the encoder's windows: an encoder output is copied into the smallest that holds its valid frames
#: (at most 0.7 MB), and what a step saves by a shorter input is small (5 MB less to read of about 87).
CROSS_FRAMES = (128, 256, 438)

#: Cache slots of `step_<S>` by S: enough for the text of audio that long in all but rare cases (128 frames are
#: 10.24 s; the released evaluation's clips up to that length make at most 53 decoder calls). A text that
#: outgrows its cache moves to the next size: the runtime copies the cache and the cross-attention inputs over.
CACHE_SLOTS = {128: 128, 256: 256, 438: common.MAX_DECODER_TOKENS}


#: Lanes of the `lanes<B>_<S>` step functions: sequences stepped in one call (batches and long audio). One call for
#: 16 lanes costs 1.8 times one lane's (Neural Engine, Nano, 128 frames), so from two busy lanes on it is the cheaper.
LANES = 16

#: Cache slots of `lanes<B>_<S>` by S where they differ from `CACHE_SLOTS`. A lane call reads every lane's cache, so
#: a shorter one pays: for 438 frames, 5.75 ms a call with 256 slots against 7.08 with 512 (16 lanes, Neural
#: Engine, Nano). The 35 s chunks of seven joined LibriSpeech recordings made at most 158 tokens; a text that outgrows its lane is decoded
#: again on its own by the runtime, with the cache that grows.
LANE_CACHE_SLOTS = {common.encoder_frames(common.MAX_FEATURE_FRAMES): 256}


def lane_cache_slots(frames: int) -> int:
    """Cache slots of `lanes<B>_<frames>`."""
    return LANE_CACHE_SLOTS.get(frames, cache_slots(frames))


def cache_slots(frames: int) -> int:
    """Cache slots of `step_<frames>`: `CACHE_SLOTS`, or the contract's 512 for a length it does not name."""
    return CACHE_SLOTS.get(frames, common.MAX_DECODER_TOKENS)


def window_function(frames: int) -> str:
    return f"window_{frames}"


def prefill_function(frames: int) -> str:
    return f"prefill_{frames}"


def step_function(frames: int) -> str:
    return f"step_{frames}"


def lanes_function(frames: int, lanes: int = LANES) -> str:
    return f"lanes{lanes}_{frames}"


def part_path(folder: Path, model: str, function: str) -> Path:
    """Where the single-function package of `function` of `model` ("AudioEncoder", "TextDecoder") is kept."""
    return folder / "parts" / f"{model}.{function}.mlpackage"


def check_sizes(windows: tuple[int, ...], cross_frames: tuple[int, ...]) -> None:
    if list(windows) != sorted(set(windows)) or windows[-1] != common.MAX_FEATURE_FRAMES:
        raise ValueError(f"windows {windows}: ascending, ending in {common.MAX_FEATURE_FRAMES}")
    full = common.encoder_frames(common.MAX_FEATURE_FRAMES)
    if list(cross_frames) != sorted(set(cross_frames)) or cross_frames[-1] != full:
        raise ValueError(f"cross frames {cross_frames}: ascending, ending in {full}")
    slots = [cache_slots(frames) for frames in cross_frames]
    if slots != sorted(slots) or slots[-1] != common.MAX_DECODER_TOKENS or slots[0] <= PROMPT_TOKENS:
        raise ValueError(f"cache slots {slots}: ascending, ending in {common.MAX_DECODER_TOKENS}")


# ---------------------------------------------------------------------------------------
# Conversion of the parts.


def convert_prefill(reference, precision: str, frames: int, ne_rewrite: bool):
    """`prefill_<frames>`: `input_ids [6]`, `encoder_output [1, frames, D]`, `encoder_mask [1, frames]` ->
    `logits [1, V]`, `new_keys`/`new_values [L, 4, 6, 128]`, `cross_keys`/`cross_values [L, 8, frames, 128]`."""
    import coremltools as ct
    import numpy as np
    import torch

    from ctk import decoder as dec
    from ctk import export_decoder

    dtype = export_decoder.PRECISIONS[precision][1]
    module = dec.PromptPrefill(reference, PROMPT_TOKENS, ne_rewrite)
    dims = module.dims
    example = (torch.zeros(PROMPT_TOKENS, dtype=torch.int32), torch.zeros(1, frames, dims.encoder_hidden_size),
               torch.ones(1, frames))
    inputs = [
        ct.TensorType(name="input_ids", shape=(PROMPT_TOKENS,), dtype=np.int32),
        ct.TensorType(name="encoder_output", shape=tuple(example[1].shape), dtype=dtype),
        ct.TensorType(name="encoder_mask", shape=(1, frames), dtype=np.float32),
    ]
    outputs = [ct.TensorType(name="logits", dtype=np.float32)] + [
        ct.TensorType(name=name, dtype=dtype) for name in ("new_keys", "new_values", "cross_keys", "cross_values")]
    return export_decoder._convert(module, example, inputs, outputs, precision)


def convert_lanes(reference, precision: str, frames: int, ne_rewrite: bool, lanes: int = LANES):
    """`lanes<B>_<frames>`: the explicit step for `lanes` sequences (`ctk.decoder.LaneStep`), every array lane first."""
    import coremltools as ct
    import numpy as np
    import torch

    from ctk import decoder as dec
    from ctk import export_decoder

    dtype = export_decoder.PRECISIONS[precision][1]
    module = dec.LaneStep(reference, lanes, ne_rewrite, lane_cache_slots(frames))
    dims = module.dims
    cache = (lanes, dims.num_layers, dims.num_kv_heads, dims.max_tokens, dims.head_dim)
    cross = (lanes, dims.num_layers, dims.num_heads, frames, dims.head_dim)
    example = (torch.zeros(lanes, 1, dtype=torch.int32), torch.full((lanes,), 3, dtype=torch.int32),
               torch.zeros(cache), torch.zeros(cache), torch.zeros(cross), torch.zeros(cross), torch.ones(lanes, frames))
    inputs = [
        ct.TensorType(name="input_ids", shape=(lanes, 1), dtype=np.int32),
        ct.TensorType(name="position", shape=(lanes,), dtype=np.int32),
        ct.TensorType(name="self_keys", shape=cache, dtype=dtype),
        ct.TensorType(name="self_values", shape=cache, dtype=dtype),
        ct.TensorType(name="cross_keys", shape=cross, dtype=dtype),
        ct.TensorType(name="cross_values", shape=cross, dtype=dtype),
        ct.TensorType(name="encoder_mask", shape=(lanes, frames), dtype=np.float32),
    ]
    outputs = [ct.TensorType(name="logits", dtype=np.float32), ct.TensorType(name="new_keys", dtype=dtype),
               ct.TensorType(name="new_values", dtype=dtype)]
    return export_decoder._convert(module, example, inputs, outputs, precision)


#: The functions of `TextDecoder.mlpackage` for each cross-attention length.
DECODER_FUNCTIONS = (prefill_function, step_function, lanes_function)

#: The two models of a format-2 variant.
MODELS = ("AudioEncoder", "TextDecoder")


def build_parts(model: str, out: Path, windows: tuple[int, ...], cross_frames: tuple[int, ...], log=print,
                only: tuple[str, ...] = MODELS, recipe: str | None = None) -> dict:
    """Converts every function of the float16 variant of `model` into `out/parts/` (with `only`, those of the
    models it names; the others' parts must exist). `recipe` names an encoder recipe of
    `ctk.recipes.NAMED_ENCODER_RECIPES` (`ne`: the variant `2b-fp16-ne`). Returns the variant's `config.json`
    (format 2)."""
    import torch

    from ctk import export_decoder, export_encoder

    precision = "fp16"
    check_sizes(windows, cross_frames)
    processor, reference, snapshot = common.load_reference(model)
    short = common.short_name(model)
    encoder_recipe = recipes.encoder_recipe(short, precision, recipe)
    ne_rewrite = recipes.decoder_recipe(short, precision)["ne_rewrite"]
    shared = {"source_repo": common.repo_id(model), "source_revision": snapshot.name, "precision": precision}

    def save(mlmodel, path: Path, part: str, options: dict) -> None:
        import coremltools as ct

        recipes.set_model_properties(mlmodel, part, short, precision, {**shared, **options, "coremltools": ct.__version__})
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            shutil.rmtree(path)
        mlmodel.save(str(path))

    for frames in windows if "AudioEncoder" in only else ():
        start = time.perf_counter()
        mlmodel = export_encoder.convert(
            reference.model.encoder, precision, encoder_recipe["norm"], encoder_recipe["activation"], False,
            encoder_recipe["ffn_scale"], encoder_recipe["qk_scale"], encoder_recipe["sub_scale"],
            encoder_recipe["layer_scales"], frames=frames)
        options = {key: value for key, value in encoder_recipe.items() if key != "layer_scales"}
        if encoder_recipe["layer_scales"]:
            options["layer_scales"] = export_encoder.layer_scales_text(encoder_recipe["layer_scales"])
        save(mlmodel, part_path(out, "AudioEncoder", window_function(frames)), "Audio encoder",
             {**options, "feature_frames": frames})
        log(f"AudioEncoder {window_function(frames)}: {time.perf_counter() - start:.0f} s")
    for frames in cross_frames if "TextDecoder" in only else ():
        start = time.perf_counter()
        with torch.no_grad():
            prefill = convert_prefill(reference, precision, frames, ne_rewrite)
            step = export_decoder.convert_text_decoder(reference, precision, "explicit", frames, ne_rewrite,
                                                       max_tokens=cache_slots(frames))
            lanes = convert_lanes(reference, precision, frames, ne_rewrite)
        save(prefill, part_path(out, "TextDecoder", prefill_function(frames)), "Text decoder, start of a chunk",
             {"ne_rewrite": ne_rewrite, "kind": "prefill", "cross_frames": frames, "prompt_tokens": PROMPT_TOKENS})
        save(step, part_path(out, "TextDecoder", step_function(frames)), "Text decoder",
             {"ne_rewrite": ne_rewrite, "kind": "explicit", "cross_frames": frames, "cache_slots": cache_slots(frames)})
        save(lanes, part_path(out, "TextDecoder", lanes_function(frames)), "Text decoder, several sequences",
             {"ne_rewrite": ne_rewrite, "kind": "lanes", "lanes": LANES, "cross_frames": frames,
              "cache_slots": lane_cache_slots(frames)})
        log(f"TextDecoder {prefill_function(frames)}, {step_function(frames)}, {lanes_function(frames)}: "
            f"{time.perf_counter() - start:.0f} s")

    config = export_encoder.variant_config(model, precision, "prefill", processor, reference, snapshot, recipe)
    return format_2_config(config, windows, cross_frames)


def format_2_config(config: dict, windows: tuple[int, ...], cross_frames: tuple[int, ...]) -> dict:
    """A format-1 `config.json` as format 2: the windows, the decoder's sizes, and no CrossKV in `runtime`."""
    config = json.loads(json.dumps(config))
    config["format_version"] = FORMAT_VERSION
    config["encoder"]["windows"] = list(windows)
    config["decoder"]["kind"] = "prefill"
    config["decoder"]["prompt_tokens"] = PROMPT_TOKENS
    config["decoder"]["cross_frames"] = list(cross_frames)
    config["decoder"]["cache_slots"] = [cache_slots(frames) for frames in cross_frames]
    config["decoder"]["lanes"] = LANES
    config["decoder"]["lane_cache_slots"] = [lane_cache_slots(frames) for frames in cross_frames]
    if "runtime" in config:
        config["runtime"] = recipes.window_runtime(config["runtime"], windows, config["variant"], cross_frames)
    return config


# ---------------------------------------------------------------------------------------
# Merging the parts.


def merge(folder: Path, windows: tuple[int, ...], cross_frames: tuple[int, ...], log=print) -> None:
    """Writes `AudioEncoder.mlpackage` and `TextDecoder.mlpackage` of `folder` from its parts. The default
    function of each is the one of format 1's size (`window_3500`, `step_438`)."""
    import coremltools as ct

    def write(model: str, functions: list[str], default: str, description: str) -> None:
        start = time.perf_counter()
        descriptor = ct.utils.MultiFunctionDescriptor()
        for function in functions:
            descriptor.add_function(str(part_path(folder, model, function)), src_function_name="main",
                                    target_function_name=function)
        descriptor.default_function_name = default
        destination = folder / f"{model}.mlpackage"
        scratch = folder / f".{model}.merging.mlpackage"
        for path in (destination, scratch):
            if path.exists():
                shutil.rmtree(path)
        ct.utils.save_multifunction(descriptor, str(scratch))
        # `save_multifunction` writes no license, author or metadata: take them from the default function's part.
        source = ct.models.MLModel(str(part_path(folder, model, default)), skip_model_load=True)
        merged = ct.models.MLModel(str(scratch), skip_model_load=True)
        merged.license, merged.author = source.license, source.author
        merged.short_description = f"{description}; functions: {', '.join(functions)}"
        metadata = dict(source.user_defined_metadata)
        for key in ("feature_frames", "cross_frames", "cache_slots", "kind", "lanes"):
            metadata.pop(key, None)
        metadata["functions"] = ",".join(functions)
        merged.user_defined_metadata.update(metadata)
        merged.save(str(destination))
        shutil.rmtree(scratch)
        parts = sum(compress.tree_size(part_path(folder, model, function)) for function in functions)
        log(f"{model}: {len(functions)} functions, {compress.tree_size(destination) / 1e6:.1f} MB "
            f"(the parts: {parts / 1e6:.1f} MB); {time.perf_counter() - start:.0f} s")

    encoder_title = "Audio encoder"
    write("AudioEncoder", [window_function(frames) for frames in windows], window_function(windows[-1]), encoder_title)
    decoder_functions = [name(frames) for frames in cross_frames for name in DECODER_FUNCTIONS]
    write("TextDecoder", decoder_functions, step_function(cross_frames[-1]), "Text decoder")


# ---------------------------------------------------------------------------------------
# A compressed variant.


def compress_variant(source: Path, out: Path, name: str, log=print, workers: int = 6,
                     only: tuple[str, ...] = MODELS) -> None:
    """Builds the compressed format-2 variant `name` (a recipe of `ctk.recipes.COMPRESSED_VARIANTS`) in `out`
    from the parts of the float16 variant in `source` (with `only`, the parts of the models it names are
    compressed again and the others' kept as they are in `out`)."""
    recipe = recipes.compressed_variant(name)
    source_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if source_config.get("format_version") != FORMAT_VERSION or source_config.get("precision") != "fp16":
        raise ValueError(f"{source} is not a float16 variant of format {FORMAT_VERSION}")
    windows = tuple(source_config["encoder"]["windows"])
    cross_frames = tuple(source_config["decoder"]["cross_frames"])
    encoder_settings = compress.Settings.from_dict(recipe["models"]["encoder"])
    decoder_settings = compress.Settings.from_dict(recipe["models"]["decoder"])
    if compress.Settings.from_dict(recipe["models"]["crosskv"]) != decoder_settings:
        raise ValueError(f"{name}: CrossKV and the decoder are one model in format 2 and need the same settings")
    common.require_free_disk()
    report = {"variant": name, "source_variant": source_config["variant"], "format_version": FORMAT_VERSION, "models": {}}
    jobs = [("AudioEncoder", window_function(frames), encoder_settings) for frames in windows]
    jobs += [("TextDecoder", function(frames), decoder_settings) for frames in cross_frames
             for function in DECODER_FUNCTIONS]
    previous = out / compress.REPORT_NAME
    if set(only) != set(MODELS) and previous.exists():
        report["models"] = json.loads(previous.read_text(encoding="utf-8")).get("models", {})
    jobs = [job for job in jobs if job[0] in only]
    with compress.palette_cache():
        for model, function, settings in jobs:
            result = compress.compress_package(part_path(source, model, function), part_path(out, model, function),
                                               settings, workers, source_variant=report["source_variant"])
            report["models"][f"{model}.{function}"] = result
            log(f"{model} {function}: {result['compressed']} constants compressed, {result['kept']} kept; "
                f"{result['bytes_before'] / 1e6:.1f} MB -> {result['bytes_after'] / 1e6:.1f} MB; {result['seconds']:.0f} s")
    merge(out, windows, cross_frames, log)
    config = dict(source_config)
    config["variant"] = name
    runtime = recipes.window_runtime(recipe["runtime"], windows, name, cross_frames)
    compress.check_runtime(runtime)
    config["runtime"] = runtime
    config["weights"] = {"base_variant": source_config["variant"], "encoder": encoder_settings.describe(),
                         "decoder": decoder_settings.describe()}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copyfile(source / "tokenizer.json", out / "tokenizer.json")
    (out / compress.REPORT_NAME).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ctk.windows", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(common.MODELS))
    parser.add_argument("--compress", metavar="VARIANT",
                        help="build this compressed variant (ctk.recipes.COMPRESSED_VARIANTS) from the float16 parts")
    parser.add_argument("--recipe", metavar="NAME",
                        help="build the float16 variant of this named encoder recipe (ctk.recipes.NAMED_ENCODER_RECIPES), "
                             "e.g. ne for 2b-fp16-ne")
    parser.add_argument("--windows", default=",".join(str(frames) for frames in ENCODER_WINDOWS),
                        help="encoder windows in feature frames, ascending, the last 3500")
    parser.add_argument("--cross-frames", default=",".join(str(frames) for frames in CROSS_FRAMES),
                        help="the decoder's cross-attention lengths in encoder frames, ascending, the last 438")
    parser.add_argument("--out", type=Path, help="variant folder (default work.nosync/coreml/v2/<variant>)")
    parser.add_argument("--source", type=Path, help="--compress: the float16 variant folder (default: the recipe's)")
    parser.add_argument("--merge-only", action="store_true", help="write the merged packages from existing parts")
    parser.add_argument("--only", choices=MODELS, action="append",
                        help="build the parts of this model only (repeatable); the other model's parts are kept")
    parser.add_argument("--workers", type=int, default=6, help="processes for k-means")
    args = parser.parse_args(argv)
    common.require_free_disk()
    short = common.short_name(args.model)
    if args.compress:
        source = args.source or VARIANTS_DIR / recipes.compressed_variant(args.compress)["source"]
        out = args.out or VARIANTS_DIR / args.compress
        compress_variant(source, out, args.compress, workers=args.workers, only=tuple(args.only or MODELS))
        print(f"wrote {out}")
        return 0
    windows = tuple(int(part) for part in args.windows.split(","))
    cross_frames = tuple(int(part) for part in args.cross_frames.split(","))
    out = args.out or VARIANTS_DIR / recipes.variant_name(short, "fp16", args.recipe)
    if not args.merge_only:
        config = build_parts(args.model, out, windows, cross_frames, only=tuple(args.only or MODELS), recipe=args.recipe)
        (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        shutil.copyfile(common.snapshot_dir(args.model) / "tokenizer.json", out / "tokenizer.json")
    merge(out, windows, cross_frames)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
