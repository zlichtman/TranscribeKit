"""Weight compression of a built float16 variant: `python -m ctk.compress`.

A compressed variant is made from the packages of a float16 variant, not from PyTorch, so
that the float16 rewrites of that build (scaled query/key weights, SiLU from `exp`, the 2B
feed-forward scale) stay in the graph. Only the storage of the weights changes: every
operation, the compute precision and the inputs and outputs are those of the float16
variant, and `config.json` keeps `"precision": "fp16"`.

    python -m ctk.compress --variant nano-8bit               # a recipe of ctk.recipes.COMPRESSED_VARIANTS
    python -m ctk.compress --variant nano-8bit --plan        # what would be compressed; writes nothing
    python -m ctk.compress --source work.nosync/coreml/nano-fp16 --out DIR --name NAME \
        --method palettize --bits 8 --group-size 16 [--keep-category depthwise] [--keep-name REGEX] \
        [--only-name REGEX] [--models AudioEncoder,CrossKV,TextDecoder]

Two methods, both from `coremltools.optimize.coreml` (coremltools 9):

- `palettize`: k-means lookup tables (`palettize_weights`, `per_grouped_channel`): the output
  channels of a weight are taken in groups of `group_size`, and each group gets its own table
  of 2^bits float16 values; the weight is stored as indices. coremltools clusters a group of
  10,000 or more float16 values with its bundled `kmeans1d` (the optimal one-dimensional
  k-means over the distinct values) and a smaller group with scikit-learn's `KMeans`.
- `linear`: symmetric linear quantization with one scale per output channel
  (`linear_quantize_weights`, `per_channel`): signed integers of `bits` bits times a float16 scale.

Which constants are compressed is decided here, per constant, and passed to coremltools by
name, so that nothing depends on its defaults. A constant is put in one category by the
operations that read it (`categorize`):

    linear      the weight of `linear` operations only
    pointwise   the weight of a convolution with kernel size 1
    depthwise   the weight of a convolution with one input channel per group
    conv        the weight of any other convolution
    embedding   a table read by `gather` and, as the tied output head, by `linear`
    table       anything else: the rotary cos/sin tables (read by `mul` or `gather`)

Tables are never compressed: they are not weights of a matrix product, they are small, and
8-bit rotary tables are an avoidable error other ports have.
Rank-1 constants (biases, norm weights) and constants of at most `weight_threshold` elements
are left alone by coremltools itself. A constant whose compressed form would not be smaller
(an 8-bit table of 256 values for a group of 16 x 9 depthwise weights) is kept as it is.

Only the compression pass of coremltools runs. Its public functions (`palettize_weights`,
`linear_quantize_weights`) then send the whole program through the conversion's optimization
passes a second time, and on these graphs that is not the identity: it rewrote the
permutation of 24 transposes of the Nano encoder (to an equal one), and added four integer
operations in front of the rotary-table `gather` of the decoder. Here the program is written
back with an empty pass pipeline (`_compress`), and the result is checked: every operation
that is not a constant is the same as in the source, in the same order, with the same inputs
and outputs; every constant that was not planned has the same value; exactly the planned
constants were replaced. The error of every compressed weight against its float16 original
is written to `<variant>/compression.json`, and the settings to the package metadata.

The source packages are not modified, not even their `Manifest.json`, which coremltools
rewrites when it opens a package in place (the Swift runtime's compiled-model cache is keyed
on the modification times of a package's files). No model is loaded, so this adds no Core ML
cache entry.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from ctk import common, recipes

#: The three models of a variant, by package name (docs/model-contract.md, section 2).
MODEL_NAMES = ("AudioEncoder", "CrossKV", "TextDecoder")
#: The key of each model in `config.json` (`runtime`, `weights`) and in a recipe's settings.
MODEL_KEYS = {"AudioEncoder": "encoder", "CrossKV": "crosskv", "TextDecoder": "decoder"}

METHODS = ("palettize", "linear")
CATEGORIES = ("linear", "pointwise", "depthwise", "conv", "embedding", "table")
#: The categories compressed unless a recipe says otherwise: every weight of a matrix product.
WEIGHT_CATEGORIES = ("linear", "pointwise", "depthwise", "conv", "embedding")
#: Bits each method can store (coremltools 9, iOS 18 operation set).
BITS = {"palettize": (1, 2, 3, 4, 6, 8), "linear": (4, 8)}

#: The coremltools graph pass of each method (`PASS_REGISTRY["compression::<name>"]`).
PASS_NAMES = {"palettize": "palettize_weights", "linear": "linear_quantize_weights"}

#: Where `palette_cache` keeps the lookup tables it has computed, one file per weight and setting.
PALETTE_CACHE_DIR = common.WORK_DIR / "cache" / "palettes"

REPORT_NAME = "compression.json"
#: Constants of at least this many elements are kept in a package's weight file (coremltools).
WEIGHT_FILE_MINIMUM = 10
#: Suffix coremltools gives the operation that replaces a compressed constant.
SUFFIX = {"palettize": "_palettized", "linear": "_quantized"}


@dataclass(frozen=True)
class Settings:
    """How the weights of one model are compressed. `method` None leaves the model as it is."""

    method: str | None = "palettize"
    bits: int = 8
    #: palettize: output channels per lookup table.
    group_size: int = 16
    #: Constants of at most this many elements are not compressed (coremltools' default).
    weight_threshold: int = 2048
    #: The categories to compress (`CATEGORIES` without "table").
    categories: tuple[str, ...] = WEIGHT_CATEGORIES
    #: Regular expressions (`re.search`) on constant names: a match is never compressed.
    keep: tuple[str, ...] = ()
    #: If not empty, only constants whose name matches one of these are compressed.
    only: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.method is None:
            return
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method!r}: expected one of {METHODS} or None")
        if self.bits not in BITS[self.method]:
            raise ValueError(f"{self.method} cannot store {self.bits} bits: expected one of {BITS[self.method]}")
        if self.method == "palettize" and self.group_size < 1:
            raise ValueError(f"group_size {self.group_size}")
        unknown = set(self.categories) - set(WEIGHT_CATEGORIES)
        if unknown:
            raise ValueError(f"categories {sorted(unknown)} cannot be compressed: expected a subset of {WEIGHT_CATEGORIES}")
        for pattern in (*self.keep, *self.only):
            re.compile(pattern)

    @classmethod
    def from_dict(cls, values: dict | None) -> "Settings":
        """Settings from a recipe entry (lists become tuples); None is "leave the model as it is"."""
        if values is None:
            return cls(method=None)
        values = dict(values)
        for key in ("categories", "keep", "only"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)

    def describe(self) -> dict:
        """The settings as written to `config.json` and the report: only what applies to the method."""
        if self.method is None:
            return {"method": "none"}
        out: dict = {"method": self.method, "bits": self.bits}
        if self.method == "palettize":
            out["group_size"] = self.group_size
        out["categories"] = list(self.categories)
        if self.keep:
            out["keep"] = list(self.keep)
        if self.only:
            out["only"] = list(self.only)
        if self.weight_threshold != 2048:
            out["weight_threshold"] = self.weight_threshold
        return out


@dataclass
class Constant:
    """One constant of a package and what the plan does with it."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    #: Operation types that read it, sorted.
    consumers: tuple[str, ...]
    category: str
    #: "palettize", "linear" or "keep".
    action: str
    #: Why it is kept, or empty.
    reason: str = ""
    #: Bytes as stored now and, when compressed, afterwards (estimate: data plus tables or scales).
    bytes_before: int = 0
    bytes_after: int = 0
    #: Filled in after compression: error of the stored weight against the float16 original.
    error: dict = field(default_factory=dict)

    @property
    def elements(self) -> int:
        return int(np.prod(self.shape))


def categorize(shape: tuple[int, ...], consumers: list[tuple[str, str]]) -> str:
    """The category of a constant of `shape` read by `consumers`: (operation type, parameter name) pairs.

    See the module docstring. A constant no operation reads, or one read in a way not listed
    there, is a "table": it is kept.
    """
    types = {op_type for op_type, _ in consumers}
    as_weight = all(parameter == "weight" for op_type, parameter in consumers if op_type in ("linear", "conv"))
    if not types or not as_weight:
        return "table"
    if types == {"linear"} and len(shape) == 2:
        return "linear"
    if types == {"conv"} and len(shape) >= 3:
        if shape[1] == 1:
            return "depthwise"
        if all(size == 1 for size in shape[2:]):
            return "pointwise"
        return "conv"
    if types == {"gather", "linear"} and len(shape) == 2:
        return "embedding"
    return "table"


def stored_bytes(shape: tuple[int, ...], settings: Settings) -> int:
    """Estimated bytes of a compressed weight of `shape`: packed data plus lookup tables or scales."""
    elements = int(np.prod(shape))
    data = -(-elements * settings.bits // 8)
    if settings.method == "palettize":
        return data + (shape[0] // settings.group_size) * (1 << settings.bits) * 2
    return data + shape[0] * 2


def open_untouched(package: Path, scratch: Path):
    """`package` opened with coremltools without loading it and without modifying it.

    coremltools rewrites the `Manifest.json` of a package it opens in place. So the package is
    opened through a view in `scratch`: its small files copied, its weight files hard-linked
    (copied if the scratch folder is on another volume). Returns the `MLModel`.
    """
    import coremltools as ct

    view = scratch / package.name
    for path in sorted(package.rglob("*")):
        target = view / path.relative_to(package)
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.stat().st_size > 1 << 20:
            try:
                os.link(path, target)
                continue
            except OSError:
                pass
        shutil.copy2(path, target)
    return ct.models.MLModel(str(view), skip_model_load=True)


def plan(model, settings: Settings) -> list[Constant]:
    """Every constant of `model` (an unloaded `MLModel`) that coremltools could compress, with the decision.

    Listed are the constants of rank 2 or more with more than `settings.weight_threshold`
    elements; smaller ones and rank-1 ones are never compressed.
    """
    return _plan(model, settings)[0]


def _plan(model, settings: Settings) -> tuple[list[Constant], dict[str, np.ndarray]]:
    """`plan`, and the value of every constant kept in the weight file, by name."""
    import coremltools.optimize.coreml as cto

    metadata = cto.get_weights_metadata(model, weight_threshold=WEIGHT_FILE_MINIMUM)
    constants, values = [], {}
    for name, entry in metadata.items():
        value = entry.val
        values[name] = value
        # What the pass itself would skip: rank 1, and at most `weight_threshold` elements.
        if value.ndim < 2 or value.size <= settings.weight_threshold:
            continue
        # Each operation that reads the constant, with the parameter it reads it as.
        consumers = [
            (child.op_type, next((key for key, constant in child.params_name_mapping.items() if constant == name), ""))
            for child in entry.child_ops
        ]
        shape = tuple(int(size) for size in value.shape)
        category = categorize(shape, consumers)
        constant = Constant(
            name=name,
            shape=shape,
            dtype=value.dtype.name,
            consumers=tuple(sorted({op_type for op_type, _ in consumers})),
            category=category,
            action="keep",
            bytes_before=value.nbytes,
            bytes_after=value.nbytes,
        )
        constants.append(constant)
        if settings.method is None:
            constant.reason = "the model is not compressed"
        elif value.dtype != np.float16:
            constant.reason = f"not float16 ({value.dtype.name})"
        elif category == "table":
            constant.reason = "a table, not a weight of a matrix product"
        elif category not in settings.categories:
            constant.reason = f"category {category} is kept by the settings"
        elif any(re.search(pattern, name) for pattern in settings.keep):
            constant.reason = "kept by name"
        elif settings.only and not any(re.search(pattern, name) for pattern in settings.only):
            constant.reason = "not among the names to compress"
        elif settings.method == "palettize" and shape[0] % settings.group_size:
            constant.reason = f"{shape[0]} output channels are not a multiple of the group size {settings.group_size}"
        elif stored_bytes(shape, settings) >= value.nbytes:
            constant.reason = "would not be smaller"
        else:
            constant.action = settings.method
            constant.bytes_after = stored_bytes(shape, settings)
    return constants, values


def _signatures(model, renamed: dict[str, str]) -> tuple[list, dict[str, bytes], dict[str, bytes], set[str]]:
    """The main function of `model` in a form that can be compared: the operations that are not
    constants as (type, inputs, outputs) in order, the small constants by name (value bytes), the
    constants kept in the weight file by name (type bytes), and the outputs of `constexpr_`
    operations. `renamed` maps variable names in input bindings back to their source names.
    """
    function = model.get_spec().mlProgram.functions["main"]
    (block,) = function.block_specializations.values()
    ops, small, stored, compressed = [], {}, {}, set()
    for op in block.operations:
        (output,) = op.outputs if len(op.outputs) == 1 else (None,)
        if op.type == "const":
            value = op.attributes["val"]
            if value.WhichOneof("value") == "blobFileValue":
                stored[output.name] = value.type.SerializeToString(deterministic=True)
            else:
                small[output.name] = value.SerializeToString(deterministic=True)
        elif op.type.startswith("constexpr_"):
            compressed.add(output.name)
        else:
            inputs = tuple(
                (parameter, tuple(
                    renamed.get(binding.name, binding.name) if binding.WhichOneof("binding") == "name"
                    else binding.value.SerializeToString(deterministic=True)
                    for binding in op.inputs[parameter].arguments))
                for parameter in sorted(op.inputs)
            )
            outputs = tuple((value.name, value.type.SerializeToString(deterministic=True)) for value in op.outputs)
            ops.append((op.type, inputs, outputs))
    return ops, small, stored, compressed


def check_structure(source, compressed, constants: list[Constant], values: dict[str, np.ndarray]) -> None:
    """Raises `ValueError` unless `compressed` is `source` with exactly the planned constants replaced.

    Every operation that is not a constant must be unchanged: type, order, inputs and outputs
    (which is what keeps the float16 rewrites in the graph). Every constant that was not planned
    must still be there with the same value (`values`: the source's weight-file constants). The
    constants replaced by `constexpr_` operations must be the planned ones. Operation names are
    not compared: coremltools renumbers the casts it generates.
    """
    import coremltools.optimize.coreml as cto

    planned = {c.name: c.name + SUFFIX[c.action] for c in constants if c.action != "keep"}
    before_ops, before_small, before_stored, _ = _signatures(source, {})
    after_ops, after_small, after_stored, replaced = _signatures(compressed, {new: old for old, new in planned.items()})
    if before_ops != after_ops:
        index = next((i for i, pair in enumerate(zip(before_ops, after_ops)) if pair[0] != pair[1]),
                     min(len(before_ops), len(after_ops)))
        raise ValueError(
            f"compression changed the graph: {len(before_ops)} operations before, {len(after_ops)} after; "
            f"first difference at operation {index}: {before_ops[index][0] if index < len(before_ops) else None} "
            f"-> {after_ops[index][0] if index < len(after_ops) else None}"
        )
    if replaced != set(planned.values()):
        raise ValueError(
            f"coremltools compressed other constants than planned: not compressed "
            f"{sorted(set(planned.values()) - replaced)[:5]}, unplanned {sorted(replaced - set(planned.values()))[:5]}"
        )
    changed = sorted(name for name, value in before_small.items() if after_small.get(name) != value)
    if changed:
        raise ValueError(f"small constants changed: {changed[:5]}")
    kept = {name: kind for name, kind in before_stored.items() if name not in planned}
    changed = sorted(name for name, kind in kept.items() if after_stored.get(name) != kind)
    if changed:
        raise ValueError(f"kept constants are missing or changed type: {changed[:5]}")
    after_values = {name: entry.val for name, entry in
                    cto.get_weights_metadata(compressed, weight_threshold=WEIGHT_FILE_MINIMUM).items() if name in kept}
    changed = sorted(name for name in kept if name in values and
                     not (name in after_values and np.array_equal(values[name], after_values[name])))
    if changed:
        raise ValueError(f"kept constants changed value: {changed[:5]}")


def stored_value(op) -> np.ndarray:
    """The weight a `constexpr_` operation of the compressed program stands for, as Core ML rebuilds it.

    For the two forms this module writes (lookup tables per group of output channels on the first
    axis, and integers with one scale per output channel) the value is computed directly.
    coremltools' own `materialized_val_inference` first repeats the table for every element (256
    values per weight: 8.6 GB for the Nano embedding); it is the fallback for any other layout.
    """
    if op.op_type == "constexpr_lut_to_dense":
        indices, lut = op.indices.val, op.lut.val
        groups = lut.shape[0]
        if lut.shape[-1] == 1 and lut.ndim == indices.ndim + 2 and all(size == 1 for size in lut.shape[1:-2]) \
                and indices.shape[0] % groups == 0:
            # Row r uses the table of its group, r // (rows per group).
            group = np.arange(indices.shape[0]) // (indices.shape[0] // groups)
            return lut.reshape(groups, -1)[group.reshape(-1, *([1] * (indices.ndim - 1))), indices]
    elif op.op_type == "constexpr_blockwise_shift_scale":
        data, scale = op.data.val, op.scale.val
        if op.offset is None and scale.ndim == data.ndim and scale.shape[0] == data.shape[0] \
                and all(size == 1 for size in scale.shape[1:]):
            return (data.astype(np.float32) * scale.astype(np.float32)).astype(scale.dtype)
    return np.asarray(op.materialized_val_inference())


def weight_error(original: np.ndarray, stored: np.ndarray) -> dict:
    """Error of a stored weight against its original (float64 arithmetic).

    `rel_rms`: RMS of the difference over RMS of the original. `worst_row_rel_rms`: the same per
    output channel (first axis), largest over the channels. `max_abs`: largest difference, and
    `max_abs_over_max`: that over the largest absolute weight.
    """
    w = original.astype(np.float64).reshape(original.shape[0], -1)
    q = stored.astype(np.float64).reshape(original.shape[0], -1)
    difference = q - w
    energy = float((w**2).sum())
    row_energy = (w**2).sum(axis=1)
    row_error = (difference**2).sum(axis=1)
    rows = np.sqrt(np.divide(row_error, row_energy, out=np.zeros_like(row_error), where=row_energy > 0))
    largest = float(np.abs(w).max())
    return {
        "rel_rms": float(np.sqrt((difference**2).sum() / energy)) if energy > 0 else 0.0,
        "worst_row_rel_rms": float(rows.max()),
        "max_abs": float(np.abs(difference).max()),
        "max_abs_over_max": float(np.abs(difference).max() / largest) if largest > 0 else 0.0,
    }


def _optimization_config(constants: list[Constant], settings: Settings, workers: int):
    """The coremltools configuration that compresses exactly the planned constants, by name."""
    import coremltools.optimize.coreml as cto

    if settings.method == "palettize":
        op_config = cto.OpPalettizerConfig(
            mode="kmeans",
            nbits=settings.bits,
            granularity="per_grouped_channel",
            group_size=settings.group_size,
            num_kmeans_workers=workers,
            weight_threshold=settings.weight_threshold,
        )
    else:
        op_config = cto.OpLinearQuantizerConfig(
            mode="linear_symmetric",
            dtype=f"int{settings.bits}",
            granularity="per_channel",
            weight_threshold=settings.weight_threshold,
        )
    # No global configuration: a constant that is not named is not compressed. A kept constant is
    # named with None, so that its consumers' types are never consulted.
    names = {constant.name: (op_config if constant.action != "keep" else None) for constant in constants}
    return cto.OptimizationConfig(global_config=None, op_name_configs=names)


def _compress(model, config, method: str):
    """`model` (an unloaded `MLModel`) with the compression pass of `method` applied: an unsaved,
    unloaded `MLModel`.

    This is what `coremltools.optimize.coreml.palettize_weights` and `linear_quantize_weights` do
    (the same registered pass with the same options), except for the last step: they convert the
    program back with the default pass pipeline, which changes these graphs (module docstring);
    this uses an empty one. It relies on coremltools internals (`_apply_graph_pass`,
    `mil_convert`), as pinned in `requirements.txt`; `check_structure` verifies the outcome.
    """
    import coremltools as ct
    from coremltools.converters.mil.converter import mil_convert
    from coremltools.converters.mil.mil.passes.graph_pass import PassOption
    from coremltools.converters.mil.mil.passes.pass_registry import PASS_REGISTRY
    from coremltools.models import utils as model_utils

    graph_pass = PASS_REGISTRY[f"compression::{PASS_NAMES[method]}"]
    graph_pass.set_options([PassOption("config", config), PassOption("joint_compression", False)])
    _reset_kmeans_pool()
    program = model_utils._apply_graph_pass(model, graph_pass, return_pymil_prog=True)
    spec = model.get_spec()
    return mil_convert(
        program,
        convert_to="mlprogram",
        convert_from="milinternal",
        specification_version=spec.specificationVersion,
        compute_units=model.compute_unit,
        model_description=spec.description,
        skip_model_load=True,
        pass_pipeline=ct.PassPipeline.EMPTY,
    )


@contextlib.contextmanager
def palette_cache(directory: Path | None = PALETTE_CACHE_DIR):
    """While active, coremltools' k-means palettization of a weight is computed once per weight and
    setting and then read back: from memory within the process, and from `directory` (if not None)
    across processes.

    Two builds of one model at different input sizes hold the same weights. With the cache their
    lookup tables are the same arrays, bit for bit, which is what lets
    `coremltools.utils.save_multifunction` store the weights of several functions once; and a
    second build costs seconds instead of the minutes k-means takes (Nano encoder: 110 to 185 s).

    The key is a SHA-256 over the weight's bytes, type and shape, the settings and the coremltools
    version. Only k-means without a custom function is cached; every other call goes through.
    """
    import coremltools as ct
    from coremltools.optimize import _utils as optimize_utils
    from coremltools.optimize.coreml._quantization_passes import palettize_weights

    original = palettize_weights.__dict__["blockwise_compress"]
    compute = original.__func__
    memory: dict[str, tuple] = {}

    def cached(original_data, mode, nbits, block_sizes, lut_function=None, cluster_dim=1, channel_axis=None,
               num_kmeans_workers=1):
        if lut_function is not None or str(mode).upper() != "KMEANS" or not isinstance(original_data, np.ndarray):
            return compute(original_data, mode, nbits, block_sizes, lut_function, cluster_dim, channel_axis, num_kmeans_workers)
        digest = hashlib.sha256()
        digest.update(repr((ct.__version__, original_data.dtype.str, original_data.shape, "KMEANS", nbits,
                            tuple(int(size) for size in block_sizes), cluster_dim, channel_axis)).encode())
        digest.update(np.ascontiguousarray(original_data).tobytes())
        key = digest.hexdigest()
        entry = memory.get(key)
        path = directory / f"{key}.npz" if directory is not None else None
        if entry is None and path is not None and path.exists():
            with np.load(path) as stored:
                axis = int(stored["vector_axis"]) if "vector_axis" in stored.files else None
                entry = (stored["indices"], stored["lut"], axis)
        if entry is None:
            params = compute(original_data, mode, nbits, block_sizes, lut_function, cluster_dim, channel_axis, num_kmeans_workers)
            if params is None:
                return None
            entry = (params.indices, params.lut, params.vector_axis)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
                extra = {} if entry[2] is None else {"vector_axis": np.asarray(entry[2])}
                np.savez(temporary, indices=entry[0], lut=entry[1], **extra)
                os.replace(temporary, path)
        memory[key] = entry
        return optimize_utils.LutParams(entry[0], entry[1], entry[2])

    palettize_weights.blockwise_compress = staticmethod(cached)
    try:
        yield
    finally:
        palettize_weights.blockwise_compress = original


def _reset_kmeans_pool() -> None:
    """Ends coremltools' k-means process pool, if there is one, so that the next use starts a new one.

    coremltools keeps the pool in a class attribute and closes it, without clearing the attribute,
    whenever any instance of the pass is destroyed. A second compression in the same process then
    fails with "Pool not running" (seen on the second package of a variant). Called before each
    use; the last pool is ended by coremltools' own exit handler.
    """
    from coremltools.optimize.coreml._quantization_passes import palettize_weights

    pool = palettize_weights._compress_pool
    if pool is not None:
        pool.terminate()
        palettize_weights._compress_pool = None
    # coremltools registered `atexit: _compress_pool.terminate()` when it made the pool, and that would now meet
    # None (when every later weight comes from the palette cache, no new pool is made). Handlers run last in,
    # first out, so this one, registered after it, puts a stand-in in place just before.
    import atexit

    atexit.register(_stand_in_for_ended_pool)


class _EndedPool:
    def terminate(self) -> None:
        pass


def _stand_in_for_ended_pool() -> None:
    from coremltools.optimize.coreml._quantization_passes import palettize_weights

    if palettize_weights._compress_pool is None:
        palettize_weights._compress_pool = _EndedPool()


def compress_package(source: Path, destination: Path, settings: Settings, workers: int = 1, source_variant: str = "") -> dict:
    """Compresses the weights of the package `source` into the package `destination`.

    Returns the report of this model: settings, sizes, seconds, and every listed constant with
    its decision and, when compressed, its error. With `settings.method` None, or when the plan
    compresses nothing, the package is copied unchanged. `workers` is the number of processes
    for k-means (more than 1 only from a program whose main module can be imported again, as
    multiprocessing requires). Inside `palette_cache()` a weight that was compressed before with
    the same settings takes its lookup table from the cache.
    """
    start = time.perf_counter()
    source, destination = Path(source), Path(destination)
    if destination.suffix != ".mlpackage":
        raise ValueError(f"{destination} is not a .mlpackage path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=".ctk-compress-", dir=destination.parent))
    try:
        model = open_untouched(source, scratch)
        constants, originals = _plan(model, settings)
        chosen = [constant for constant in constants if constant.action != "keep"]
        if destination.exists():
            shutil.rmtree(destination)
        if not chosen:
            shutil.copytree(source, destination)
        else:
            config = _optimization_config(constants, settings, workers)
            compressed = _compress(model, config, settings.method)
            check_structure(model, compressed, constants, originals)
            program = getattr(compressed, "_mil_program", None)
            if program is None:
                raise RuntimeError("coremltools returned no MIL program: the stored weights cannot be read back")
            stored = {op.name: op for op in program.functions["main"].operations if op.op_type.startswith("constexpr_")}
            for constant in chosen:
                value = stored_value(stored[constant.name + SUFFIX[constant.action]])
                constant.error = weight_error(originals[constant.name], value)
            _describe(compressed, settings, source_variant)
            compressed.save(str(destination))
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return {
        "source": str(source),
        "settings": settings.describe(),
        "bytes_before": tree_size(source),
        "bytes_after": tree_size(destination),
        "seconds": round(time.perf_counter() - start, 1),
        "compressed": len(chosen),
        "kept": len(constants) - len(chosen),
        "constants": [asdict(constant) for constant in constants],
    }


def tree_size(path: Path) -> int:
    """Total size in bytes of the files below `path`."""
    return sum(item.stat().st_size for item in Path(path).rglob("*") if item.is_file() and not item.is_symlink())


def _describe(mlmodel, settings: Settings, source_variant: str) -> None:
    """Records the compression in the model's description and user-defined metadata (string values)."""
    described = settings.describe()
    what = (f"{settings.bits}-bit lookup tables per {settings.group_size} output channels" if settings.method == "palettize"
            else f"{settings.bits}-bit linear, one scale per output channel")
    base = (mlmodel.short_description or "").strip()
    mlmodel.short_description = f"{base}; weights stored as {what}" if base else f"weights stored as {what}"
    metadata = {"compression": settings.method, "compression_bits": str(settings.bits),
                "compression_categories": ",".join(settings.categories)}
    if settings.method == "palettize":
        metadata["compression_group_size"] = str(settings.group_size)
    if "keep" in described:
        metadata["compression_keep"] = " ".join(settings.keep)
    if "only" in described:
        metadata["compression_only"] = " ".join(settings.only)
    if source_variant:
        metadata["compression_source"] = source_variant
    mlmodel.user_defined_metadata.update(metadata)


def variant_config(source_config: dict, name: str, settings: dict[str, Settings], runtime: dict | None) -> dict:
    """The `config.json` of a compressed variant: the source's, renamed, with its own `runtime`
    (when given) and a `weights` entry that says how each model's weights are stored.

    `precision` is unchanged: it is the precision of the computation and of the tensors that
    travel between the models, which compression does not touch.
    """
    config = dict(source_config)
    config["variant"] = name
    if runtime is not None:
        check_runtime(runtime)
        config["runtime"] = runtime
    config["weights"] = {
        "base_variant": source_config.get("variant", ""),
        **{MODEL_KEYS[model]: settings[model].describe() for model in MODEL_NAMES},
    }
    return config


def check_runtime(runtime: dict) -> None:
    """Raises `ValueError` for a `runtime` entry with an unknown unit, or with the GPU on iOS
    (docs/model-contract.md, section 6: an iPhone app has no address space for Core ML's GPU path)."""
    for platform, units in runtime.items():
        for model, unit in units.items():
            if model in ("windows", "decoder_sizes"):  # format 2: what a platform loads, comma-separated lists
                continue
            if unit not in recipes.UNIT_NAMES:
                raise ValueError(f"runtime.{platform}.{model}: unknown compute units {unit!r}")
            if platform == "ios" and unit in ("gpu", "all"):
                raise ValueError(f"runtime.ios.{model} names {unit!r}: iOS must use ne or cpu")


def compress_variant(
    source: Path,
    out: Path,
    name: str,
    settings: dict[str, Settings],
    runtime: dict | None = None,
    workers: int = 1,
    models: tuple[str, ...] = MODEL_NAMES,
    log=print,
) -> dict:
    """Builds the variant folder `out` from the float16 variant folder `source`.

    `settings` gives the `Settings` of each of the three models. `models` limits the work to
    some packages (for experiments); `config.json`, `tokenizer.json` and the report are then
    written all the same, and the report covers only the models built in this call.
    """
    source, out = Path(source), Path(out)
    source_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if source_config.get("precision") != "fp16":
        raise ValueError(f"{source} is a {source_config.get('precision')} variant: compression starts from float16")
    if source_config.get("decoder", {}).get("kind", "explicit") != "explicit":
        raise ValueError("only the explicit-cache TextDecoder is compressed")
    missing = set(MODEL_NAMES) - set(settings)
    if missing:
        raise ValueError(f"no settings for {sorted(missing)}")
    common.require_free_disk()
    out.mkdir(parents=True, exist_ok=True)
    report = {"variant": name, "source_variant": source_config.get("variant", source.name), "models": {}}
    for model in models:
        log(f"{model}: {json.dumps(settings[model].describe())}")
        result = compress_package(source / f"{model}.mlpackage", out / f"{model}.mlpackage", settings[model], workers,
                                  source_variant=report["source_variant"])
        report["models"][model] = result
        log(f"  {result['compressed']} constants compressed, {result['kept']} kept; "
            f"{result['bytes_before'] / 1e6:.1f} MB -> {result['bytes_after'] / 1e6:.1f} MB; {result['seconds']:.0f} s")
        for line in summarize_errors(result["constants"]):
            log("  " + line)
    config = variant_config(source_config, name, settings, runtime)
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copyfile(source / "tokenizer.json", out / "tokenizer.json")
    (out / REPORT_NAME).write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    return report


def summarize_errors(constants: list[dict]) -> list[str]:
    """One line per category: how many constants were compressed and kept, and the weight error."""
    lines = []
    for category in CATEGORIES:
        entries = [c for c in constants if c["category"] == category]
        if not entries:
            continue
        done = [c for c in entries if c["action"] != "keep"]
        line = f"{category}: {len(done)} compressed, {len(entries) - len(done)} kept"
        if done:
            errors = sorted(c["error"]["rel_rms"] for c in done)
            worst = max(done, key=lambda c: c["error"]["rel_rms"])
            line += (f"; weight error (relative RMS) median {errors[len(errors) // 2]:.4f}, "
                     f"worst {worst['error']['rel_rms']:.4f} ({worst['name']})")
        reasons = sorted({c["reason"] for c in entries if c["action"] == "keep"})
        if reasons:
            line += "; kept: " + "; ".join(reasons)
        lines.append(line)
    return lines


def print_plan(source: Path, settings: dict[str, Settings], models: tuple[str, ...]) -> None:
    """Prints, per model, what the settings would compress. Nothing is written beside a scratch folder."""
    for model in models:
        scratch = Path(tempfile.mkdtemp(prefix="ctk-compress-plan-"))
        try:
            constants = plan(open_untouched(Path(source) / f"{model}.mlpackage", scratch), settings[model])
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        before = sum(c.bytes_before for c in constants)
        after = sum(c.bytes_after for c in constants)
        print(f"{model}: {json.dumps(settings[model].describe())}")
        print(f"  listed constants: {before / 1e6:.1f} MB -> {after / 1e6:.1f} MB (estimate)")
        for category in CATEGORIES:
            entries = [c for c in constants if c.category == category]
            if not entries:
                continue
            done = [c for c in entries if c.action != "keep"]
            reasons = sorted({c.reason for c in entries if c.action == "keep"})
            elements = sum(c.elements for c in entries) / 1e6
            print(f"  {category}: {len(done)} of {len(entries)} compressed, {elements:.2f} M elements"
                  + (f"; kept: {'; '.join(reasons)}" if reasons else ""))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ctk.compress", description=__doc__.split("\n\n")[0])
    parser.add_argument("--variant", help="a compressed variant of ctk.recipes.COMPRESSED_VARIANTS, e.g. nano-8bit")
    parser.add_argument("--source", type=Path, help="float16 variant folder (default: the recipe's, under work.nosync/coreml)")
    parser.add_argument("--out", type=Path, help="variant folder to write (default work.nosync/coreml/<name>)")
    parser.add_argument("--name", help="variant name written to config.json (default: --variant, else the folder name)")
    parser.add_argument("--method", choices=(*METHODS, "none"), help="without --variant: the method for every model")
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16, help="palettize: output channels per lookup table")
    parser.add_argument("--weight-threshold", type=int, default=2048)
    parser.add_argument("--keep-category", action="append", default=[], choices=WEIGHT_CATEGORIES,
                        help="do not compress this category (repeatable)")
    parser.add_argument("--keep-name", action="append", default=[], metavar="REGEX",
                        help="do not compress constants whose name matches (repeatable)")
    parser.add_argument("--only-name", action="append", default=[], metavar="REGEX",
                        help="compress only constants whose name matches (repeatable)")
    parser.add_argument("--models", default=",".join(MODEL_NAMES),
                        help="comma-separated packages to build (default: all three)")
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1), help="processes for k-means")
    parser.add_argument("--plan", action="store_true", help="print what would be compressed and write nothing")
    args = parser.parse_args(argv)

    models = tuple(args.models.split(","))
    unknown = set(models) - set(MODEL_NAMES)
    if unknown:
        parser.error(f"unknown models {sorted(unknown)}: expected {MODEL_NAMES}")
    runtime = None
    if args.variant:
        if args.method:
            parser.error("--variant takes its settings from ctk.recipes: give --method without --variant")
        try:
            recipe = recipes.compressed_variant(args.variant)
        except ValueError as error:
            parser.error(str(error))
        source = args.source or common.COREML_DIR / recipe["source"]
        settings = {model: Settings.from_dict(recipe["models"][MODEL_KEYS[model]]) for model in MODEL_NAMES}
        runtime = recipe["runtime"]
        name = args.name or args.variant
    else:
        if not (args.source and args.method):
            parser.error("give --variant, or --source and --method")
        source = args.source
        try:
            one = Settings(
                method=None if args.method == "none" else args.method,
                bits=args.bits,
                group_size=args.group_size,
                weight_threshold=args.weight_threshold,
                categories=tuple(c for c in WEIGHT_CATEGORIES if c not in args.keep_category),
                keep=tuple(args.keep_name),
                only=tuple(args.only_name),
            )
        except (ValueError, re.error) as error:
            parser.error(str(error))
        settings = {model: one for model in MODEL_NAMES}
        name = args.name or (args.out.name if args.out else "")
    if args.plan:
        print_plan(source, settings, models)
        return 0
    if not name:
        parser.error("give --name or --out")
    out = args.out or common.COREML_DIR / name
    if out.resolve() == Path(source).resolve():
        parser.error("--out is the source folder")
    compress_variant(source, out, name, settings, runtime, workers=args.workers, models=models)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
