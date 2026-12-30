"""`ctk.compress` on a tiny synthetic model (pytest's tmp_path only).

The model is built with coremltools' MIL builder and converted to float16 without being
loaded (`skip_model_load`). It has one constant of every category the compression knows: a
large linear weight (groups of 10,240 values, which coremltools clusters with its bundled
kmeans1d), a small one (scikit-learn's KMeans), a pointwise and a depthwise convolution, an
embedding tied to the output head, a table read by `mul` and one read by `gather`. No test
loads a model, so none adds a Core ML cache entry, and none touches work.nosync or the
network.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from ctk import compress as C
from ctk import recipes

LINEAR_BIG = "big_weight_0_to_fp16"
LINEAR_SMALL = "out_weight_0_to_fp16"
POINTWISE = "pointwise_weight_0_to_fp16"
DEPTHWISE = "depthwise_weight_0_to_fp16"
EMBEDDING = "gather_0_x_0_to_fp16"
TABLE_MUL = "scaled_y_0_to_fp16"
TABLE_GATHER = "gather_1_x_0_to_fp16"

CONFIG = {
    "format_version": 1,
    "variant": "tiny-fp16",
    "source_repo": "CohereLabs/cohere-transcribe-2.0-nano",
    "source_revision": "0" * 40,
    "precision": "fp16",
    "decoder": {"kind": "explicit"},
    "runtime": {"macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
                "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"}},
}
RUNTIME = {"macos": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
           "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"}}


def _tiny_package(path: Path, seed: int = 0) -> Path:
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    rng = np.random.default_rng(seed)

    def weight(*shape: int, scale: float = 0.05) -> np.ndarray:
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    big, bias = weight(64, 640), weight(64)
    table = weight(1, 4, 640, scale=1.0)
    pointwise, depthwise = weight(256, 64, 1), weight(256, 1, 9)
    out = weight(48, 256)
    embedding, rotary = weight(64, 48), weight(64, 48, scale=1.0)

    @mb.program(
        input_specs=[mb.TensorSpec(shape=(1, 4, 640), dtype=types.fp32), mb.TensorSpec(shape=(1,), dtype=types.int32)],
        opset_version=ct.target.iOS18,
    )
    def program(x, ids):
        h = mb.mul(x=x, y=table, name="scaled")
        h = mb.linear(x=h, weight=big, bias=bias, name="big")
        h = mb.transpose(x=h, perm=[0, 2, 1])
        h = mb.conv(x=h, weight=pointwise, name="pointwise")
        h = mb.conv(x=h, weight=depthwise, groups=256, pad_type="same", name="depthwise")
        h = mb.transpose(x=h, perm=[0, 2, 1])
        h = mb.linear(x=h, weight=out, name="out")
        h = mb.add(x=h, y=mb.gather(x=embedding, indices=ids, axis=0))
        h = mb.mul(x=h, y=mb.gather(x=rotary, indices=ids, axis=0))
        return mb.linear(x=h, weight=embedding, name="logits")

    model = ct.convert(program, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
                       compute_precision=ct.precision.FLOAT16, skip_model_load=True)
    model.short_description = "Tiny model, float16"
    model.license = "Apache-2.0"
    model.user_defined_metadata.update({"precision": "fp16", "qk_scale": "256"})
    model.save(str(path))
    return path


@pytest.fixture(scope="module")
def package(tmp_path_factory) -> Path:
    """The tiny float16 package, built once per module."""
    return _tiny_package(tmp_path_factory.mktemp("tiny") / "Tiny.mlpackage")


@pytest.fixture(autouse=True)
def no_model_load(monkeypatch):
    """Compression must never load a model: a load would add a Core ML cache entry."""
    import coremltools.models.model as model_module

    class Refuse:
        def __init__(self, *args, **kwargs):
            raise AssertionError("ctk.compress loaded a model")

    monkeypatch.setattr(model_module, "_MLModelProxy", Refuse)


def _open(package: Path, tmp_path: Path):
    return C.open_untouched(package, tmp_path / "view")


def _operations(package: Path, tmp_path: Path) -> dict[str, object]:
    """The `constexpr_` operations of a saved package, by name (read back through coremltools' MIL loader)."""
    from coremltools.converters.mil.frontend.milproto import load as milproto
    from coremltools.models import utils as model_utils

    model = C.open_untouched(package, tmp_path / f"read-{package.stem}")
    program = model_utils._convert_model_spec_to_pymil_prog(model, model.get_spec().specificationVersion, milproto.load)
    return {op.name: op for op in program.functions["main"].operations if op.op_type.startswith("constexpr_")}


def _snapshot(folder: Path) -> dict[str, tuple[int, int, bytes]]:
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns, p.read_bytes())
            for p in sorted(folder.rglob("*")) if p.is_file()}


def test_categorize():
    assert C.categorize((768, 768), [("linear", "weight")]) == "linear"
    assert C.categorize((1536, 768, 1), [("conv", "weight")]) == "pointwise"
    assert C.categorize((256, 256, 1, 1), [("conv", "weight")]) == "pointwise"
    assert C.categorize((768, 1, 9), [("conv", "weight")]) == "depthwise"
    assert C.categorize((256, 1, 3, 3), [("conv", "weight")]) == "depthwise"
    assert C.categorize((64, 32, 3), [("conv", "weight")]) == "conv"
    assert C.categorize((16384, 1024), [("gather", "x"), ("linear", "weight")]) == "embedding"
    # The rotary tables, however they are read, and anything that is not a weight parameter.
    assert C.categorize((512, 128), [("gather", "x")]) == "table"
    assert C.categorize((1, 1, 438, 96), [("mul", "y"), ("mul", "y")]) == "table"
    assert C.categorize((768, 768), [("matmul", "y")]) == "table"
    assert C.categorize((768, 768), [("linear", "bias")]) == "table"
    assert C.categorize((768, 768), []) == "table"


def test_settings_are_validated():
    with pytest.raises(ValueError, match="unknown method"):
        C.Settings(method="prune")
    with pytest.raises(ValueError, match="cannot store 5 bits"):
        C.Settings(method="palettize", bits=5)
    with pytest.raises(ValueError, match="cannot store 6 bits"):
        C.Settings(method="linear", bits=6)
    with pytest.raises(ValueError, match="cannot be compressed"):
        C.Settings(categories=("linear", "table"))
    with pytest.raises(Exception):
        C.Settings(keep=("(",))
    assert C.Settings.from_dict(None).method is None
    assert C.Settings.from_dict({"method": "linear", "bits": 8, "keep": ["embed"]}).keep == ("embed",)
    assert C.Settings(method="palettize", bits=6).describe() == {
        "method": "palettize", "bits": 6, "group_size": 16, "categories": list(C.WEIGHT_CATEGORIES)}
    assert C.Settings(method=None).describe() == {"method": "none"}


def test_plan_palettize(package, tmp_path):
    plan = {c.name: c for c in C.plan(_open(package, tmp_path), C.Settings(method="palettize", bits=8))}
    assert set(plan) == {LINEAR_BIG, LINEAR_SMALL, POINTWISE, DEPTHWISE, EMBEDDING, TABLE_MUL, TABLE_GATHER}
    assert {name: c.category for name, c in plan.items()} == {
        LINEAR_BIG: "linear", LINEAR_SMALL: "linear", POINTWISE: "pointwise", DEPTHWISE: "depthwise",
        EMBEDDING: "embedding", TABLE_MUL: "table", TABLE_GATHER: "table"}
    assert {name for name, c in plan.items() if c.action == "palettize"} == {LINEAR_BIG, LINEAR_SMALL, POINTWISE, EMBEDDING}
    # 16 x 9 depthwise weights with a table of 256 values would be larger than float16.
    assert plan[DEPTHWISE].reason == "would not be smaller"
    assert "table" in plan[TABLE_MUL].reason and "table" in plan[TABLE_GATHER].reason
    # 64 x 640 values as bytes, and 4 tables of 256 float16 values.
    assert plan[LINEAR_BIG].bytes_before == 64 * 640 * 2
    assert plan[LINEAR_BIG].bytes_after == 64 * 640 + 4 * 256 * 2
    assert all(c.bytes_after == c.bytes_before for c in plan.values() if c.action == "keep")


def test_plan_linear_keep_and_only(package, tmp_path):
    model = _open(package, tmp_path)
    plan = {c.name: c for c in C.plan(model, C.Settings(method="linear", bits=8))}
    assert {name for name, c in plan.items() if c.action == "linear"} == {LINEAR_BIG, LINEAR_SMALL, POINTWISE, DEPTHWISE, EMBEDDING}
    assert plan[DEPTHWISE].bytes_after == 256 * 9 + 256 * 2

    kept = {c.name: c for c in C.plan(model, C.Settings(method="linear", categories=("linear",), keep=("^big_",)))}
    assert {name for name, c in kept.items() if c.action == "linear"} == {LINEAR_SMALL}
    assert kept[LINEAR_BIG].reason == "kept by name"
    assert kept[POINTWISE].reason == "category pointwise is kept by the settings"

    only = {c.name: c for c in C.plan(model, C.Settings(method="linear", only=("pointwise", "^out_")))}
    assert {name for name, c in only.items() if c.action == "linear"} == {POINTWISE, LINEAR_SMALL}

    assert all(c.action == "keep" for c in C.plan(model, C.Settings(method=None)))
    # A group size that does not divide the output channels cannot be used.
    odd = {c.name: c for c in C.plan(model, C.Settings(method="palettize", bits=4, group_size=48))}
    assert odd[LINEAR_BIG].action == "keep" and "multiple of the group size" in odd[LINEAR_BIG].reason
    assert odd[LINEAR_SMALL].action == "palettize"
    # The threshold: constants of at most that many elements are not listed.
    assert {c.name for c in C.plan(model, C.Settings(method="linear", weight_threshold=12288))} == {LINEAR_BIG, POINTWISE}


def test_linear_package(package, tmp_path):
    out = tmp_path / "out" / "Tiny.mlpackage"
    report = C.compress_package(package, out, C.Settings(method="linear", bits=8), source_variant="tiny-fp16")
    assert report["compressed"] == 5 and report["kept"] == 2
    assert report["bytes_after"] < report["bytes_before"]
    assert report["bytes_after"] == sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    ops = _operations(out, tmp_path)
    assert set(ops) == {name + "_quantized" for name in (LINEAR_BIG, LINEAR_SMALL, POINTWISE, DEPTHWISE, EMBEDDING)}
    original = {name: entry.val for name, entry in _metadata(package, tmp_path).items()}
    for name in (LINEAR_BIG, LINEAR_SMALL, POINTWISE, DEPTHWISE, EMBEDDING):
        op = ops[name + "_quantized"]
        assert op.op_type == "constexpr_blockwise_shift_scale"
        assert op.data.val.dtype == np.int8 and op.data.val.shape == original[name].shape
        # One scale per output channel, none for the other axes.
        assert op.scale.val.shape == (original[name].shape[0],) + (1,) * (original[name].ndim - 1)
        stored = C.stored_value(op)
        np.testing.assert_array_equal(stored, np.asarray(op.materialized_val_inference()))
        # Rounding to a step of max|row| / 127: half a step off at most, plus the float16 rounding of the scale
        # (127 x 2^-11 of a step) and of the result.
        rows = np.abs(original[name].astype(np.float64)).reshape(original[name].shape[0], -1).max(axis=1)
        error = np.abs(stored.astype(np.float64) - original[name].astype(np.float64)).reshape(len(rows), -1).max(axis=1)
        assert (error <= rows / 127 * 0.6).all()
    entry = {c["name"]: c for c in report["constants"]}
    assert 0 < entry[LINEAR_BIG]["error"]["rel_rms"] < 0.02
    assert entry[LINEAR_BIG]["error"]["worst_row_rel_rms"] >= entry[LINEAR_BIG]["error"]["rel_rms"]
    assert entry[TABLE_MUL]["action"] == "keep" and entry[TABLE_MUL]["error"] == {}


def _metadata(package: Path, tmp_path: Path):
    import coremltools.optimize.coreml as cto

    return cto.get_weights_metadata(C.open_untouched(package, tmp_path / f"meta-{package.stem}-{package.parent.name}"),
                                    weight_threshold=C.WEIGHT_FILE_MINIMUM)


@pytest.mark.parametrize("bits", [8, 6])
def test_palettize_package(package, tmp_path, bits):
    out = tmp_path / "out" / "Tiny.mlpackage"
    report = C.compress_package(package, out, C.Settings(method="palettize", bits=bits, group_size=16))
    # 16 x 9 depthwise weights: larger with a table of 256 values, smaller with one of 64.
    names = [LINEAR_BIG, LINEAR_SMALL, POINTWISE, EMBEDDING] + ([DEPTHWISE] if bits == 6 else [])
    assert report["compressed"] == len(names) and report["kept"] == 7 - len(names)
    ops = _operations(out, tmp_path)
    assert set(ops) == {name + "_palettized" for name in names}
    original = {name: entry.val for name, entry in _metadata(package, tmp_path).items()}
    for name in names:
        op = ops[name + "_palettized"]
        assert op.op_type == "constexpr_lut_to_dense"
        shape = original[name].shape
        # One table of 2^bits float16 values per 16 output channels; the indices have the weight's shape.
        assert op.lut.val.shape == (shape[0] // 16,) + (1,) * (len(shape) - 1) + (1 << bits, 1)
        assert op.lut.val.dtype == np.float16 and op.indices.val.shape == shape
        stored = C.stored_value(op)
        assert stored.dtype == np.float16
        np.testing.assert_array_equal(stored, np.asarray(op.materialized_val_inference()))
        for group in range(shape[0] // 16):
            rows = stored[group * 16:(group + 1) * 16]
            assert len(np.unique(rows)) <= 1 << bits
            assert set(np.unique(rows).tolist()) <= set(op.lut.val[group].ravel().tolist())
    entry = {c["name"]: c for c in report["constants"]}
    # 256 (64) clusters for a normal distribution: about 0.6% (2.6%) relative RMS error.
    limit = 0.012 if bits == 8 else 0.04
    assert all(0 < entry[name]["error"]["rel_rms"] < limit for name in names)
    # The kept constants are stored exactly as before.
    kept = {name: entry.val for name, entry in _metadata(out, tmp_path).items()}
    for name in {DEPTHWISE, TABLE_MUL, TABLE_GATHER} - set(names):
        np.testing.assert_array_equal(kept[name], original[name])

    # A recipe keeps a category by leaving it out.
    report = C.compress_package(package, tmp_path / "out2" / "Tiny.mlpackage", C.Settings(
        method="palettize", bits=bits, categories=("linear", "pointwise", "conv", "embedding")))
    assert {c["name"] for c in report["constants"] if c["action"] != "keep"} == {LINEAR_BIG, LINEAR_SMALL, POINTWISE, EMBEDDING}


def test_source_is_untouched_and_graph_unchanged(package, tmp_path):
    before = _snapshot(package)
    out = tmp_path / "out" / "Tiny.mlpackage"
    C.compress_package(package, out, C.Settings(method="palettize", bits=8))
    C.compress_package(package, tmp_path / "out2" / "Tiny.mlpackage", C.Settings(method="linear", bits=8))
    # Not even Manifest.json, which coremltools rewrites when it opens a package in place.
    assert _snapshot(package) == before
    assert not list((tmp_path / "out").glob(".ctk-compress-*")) and not list(package.parent.glob(".ctk-compress-*"))

    source, compressed = _open(package, tmp_path), C.open_untouched(out, tmp_path / "view-out")
    plain = lambda model: [op[0] for op in C._signatures(model, {})[0]]  # noqa: E731
    assert plain(source) == plain(compressed)
    assert "linear" in plain(source) and "conv" in plain(source) and "gather" in plain(source)


def test_check_structure_catches_changes(package, tmp_path):
    settings = C.Settings(method="linear", bits=8)
    source = _open(package, tmp_path)
    constants, values = C._plan(source, settings)
    compressed = C._compress(source, C._optimization_config(constants, settings, 1), "linear")
    C.check_structure(source, compressed, constants, values)

    # A constant compressed that the plan keeps.
    fewer = [c for c in constants]
    index = next(i for i, c in enumerate(fewer) if c.name == POINTWISE)
    fewer[index] = C.Constant(**{**fewer[index].__dict__, "action": "keep"})
    with pytest.raises(ValueError, match="compression changed the graph"):
        C.check_structure(source, compressed, fewer, values)

    # A kept constant with another value: the same graph from other weights.
    other = C.open_untouched(_tiny_package(tmp_path / "other" / "Tiny.mlpackage", seed=1), tmp_path / "view-other")
    other_constants, _ = C._plan(other, settings)
    other_compressed = C._compress(other, C._optimization_config(other_constants, settings, 1), "linear")
    with pytest.raises(ValueError, match="kept constants changed value"):
        C.check_structure(source, other_compressed, constants, values)

    # A planned constant that was not compressed.
    partly = C.Settings(method="linear", bits=8, only=("^big_",))
    some, _ = C._plan(source, partly)
    partly_compressed = C._compress(source, C._optimization_config(some, partly, 1), "linear")
    C.check_structure(source, partly_compressed, some, values)
    with pytest.raises(ValueError, match="other constants than planned: not compressed"):
        C.check_structure(source, partly_compressed, constants, values)


def test_metadata_records_the_compression(package, tmp_path):
    out = tmp_path / "out" / "Tiny.mlpackage"
    C.compress_package(package, out, C.Settings(method="palettize", bits=6, group_size=16, keep=("^out_",)),
                       source_variant="tiny-fp16")
    model = C.open_untouched(out, tmp_path / "view-out")
    metadata = dict(model.user_defined_metadata)
    assert metadata["compression"] == "palettize" and metadata["compression_bits"] == "6"
    assert metadata["compression_group_size"] == "16" and metadata["compression_keep"] == "^out_"
    assert metadata["compression_source"] == "tiny-fp16"
    assert metadata["compression_categories"] == ",".join(C.WEIGHT_CATEGORIES)
    # What the float16 export recorded is still there.
    assert metadata["precision"] == "fp16" and metadata["qk_scale"] == "256"
    assert model.license == "Apache-2.0"
    assert model.short_description == "Tiny model, float16; weights stored as 6-bit lookup tables per 16 output channels"


def test_uncompressed_model_is_copied(package, tmp_path):
    out = tmp_path / "out" / "Tiny.mlpackage"
    report = C.compress_package(package, out, C.Settings(method=None))
    assert report["compressed"] == 0 and report["settings"] == {"method": "none"}
    assert {k: v[2] for k, v in _snapshot(out).items()} == {k: v[2] for k, v in _snapshot(package).items()}
    with pytest.raises(ValueError, match="not a .mlpackage path"):
        C.compress_package(package, tmp_path / "out" / "Tiny.mlmodelc", C.Settings(method="linear"))


@pytest.fixture
def variant(tmp_path, package) -> Path:
    folder = tmp_path / "coreml" / "tiny-fp16"
    folder.mkdir(parents=True)
    for name in C.MODEL_NAMES:
        shutil.copytree(package, folder / f"{name}.mlpackage")
    (folder / "config.json").write_text(json.dumps(CONFIG))
    (folder / "tokenizer.json").write_text('{"model": "tiny"}')
    return folder


def test_variant_folder(variant, tmp_path, monkeypatch):
    monkeypatch.setattr(C.common, "require_free_disk", lambda *args, **kwargs: None)
    settings = {"AudioEncoder": C.Settings(method="palettize", bits=8), "CrossKV": C.Settings(method="linear", bits=8),
                "TextDecoder": C.Settings(method=None)}
    out = tmp_path / "coreml" / "tiny-8bit"
    lines: list[str] = []
    report = C.compress_variant(variant, out, "tiny-8bit", settings, RUNTIME, log=lines.append)
    assert sorted(p.name for p in out.iterdir()) == [
        "AudioEncoder.mlpackage", "CrossKV.mlpackage", "TextDecoder.mlpackage", "compression.json", "config.json",
        "tokenizer.json"]
    config = json.loads((out / "config.json").read_text())
    # The precision is that of the computation and of the tensors between the models: unchanged.
    assert config["variant"] == "tiny-8bit" and config["precision"] == "fp16"
    assert config["runtime"] == RUNTIME
    assert config["weights"] == {
        "base_variant": "tiny-fp16",
        "encoder": {"method": "palettize", "bits": 8, "group_size": 16, "categories": list(C.WEIGHT_CATEGORIES)},
        "crosskv": {"method": "linear", "bits": 8, "categories": list(C.WEIGHT_CATEGORIES)},
        "decoder": {"method": "none"},
    }
    assert {k: v for k, v in config.items() if k not in ("variant", "runtime", "weights")} == \
        {k: v for k, v in CONFIG.items() if k not in ("variant", "runtime")}
    assert (out / "tokenizer.json").read_bytes() == (variant / "tokenizer.json").read_bytes()
    saved = json.loads((out / "compression.json").read_text())
    assert saved == json.loads(json.dumps(report))
    assert saved["variant"] == "tiny-8bit" and saved["source_variant"] == "tiny-fp16"
    assert [saved["models"][m]["compressed"] for m in C.MODEL_NAMES] == [4, 5, 0]
    assert any("weight error" in line for line in lines)

    # Some models only (for experiments): the others are not written.
    partial = tmp_path / "coreml" / "tiny-partial"
    C.compress_variant(variant, partial, "tiny-partial", settings, None, models=("CrossKV",), log=lambda *_: None)
    assert sorted(p.name for p in partial.iterdir()) == ["CrossKV.mlpackage", "compression.json", "config.json", "tokenizer.json"]
    # Without a runtime of its own the variant keeps the source's.
    assert json.loads((partial / "config.json").read_text())["runtime"] == CONFIG["runtime"]


def test_variant_refusals(variant, tmp_path, monkeypatch):
    monkeypatch.setattr(C.common, "require_free_disk", lambda *args, **kwargs: None)
    settings = {name: C.Settings(method="linear") for name in C.MODEL_NAMES}
    with pytest.raises(ValueError, match="iOS must use ne or cpu"):
        C.compress_variant(variant, tmp_path / "x", "x", settings, {"ios": {"encoder": "gpu"}}, log=lambda *_: None)
    with pytest.raises(ValueError, match="unknown compute units"):
        C.check_runtime({"macos": {"encoder": "tpu"}})
    with pytest.raises(ValueError, match="no settings for"):
        C.compress_variant(variant, tmp_path / "y", "y", {"AudioEncoder": C.Settings()}, None, log=lambda *_: None)
    (variant / "config.json").write_text(json.dumps({**CONFIG, "precision": "fp32"}))
    with pytest.raises(ValueError, match="compression starts from float16"):
        C.compress_variant(variant, tmp_path / "z", "z", settings, None, log=lambda *_: None)


def test_command_line(variant, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(C.common, "require_free_disk", lambda *args, **kwargs: None)
    assert C.main(["--source", str(variant), "--method", "palettize", "--bits", "8", "--plan", "--models", "CrossKV"]) == 0
    printed = capsys.readouterr().out
    assert "linear: 2 of 2 compressed" in printed and "depthwise: 0 of 1 compressed" in printed
    assert sorted(p.name for p in variant.parent.iterdir()) == ["tiny-fp16"]

    out = tmp_path / "built"
    assert C.main(["--source", str(variant), "--out", str(out), "--method", "linear", "--bits", "8", "--workers", "1",
                   "--keep-category", "embedding", "--keep-name", "^out_", "--models", "CrossKV,TextDecoder"]) == 0
    config = json.loads((out / "config.json").read_text())
    assert config["variant"] == "built"
    assert config["weights"]["decoder"] == {"method": "linear", "bits": 8, "keep": ["^out_"],
                                            "categories": ["linear", "pointwise", "depthwise", "conv"]}
    report = json.loads((out / "compression.json").read_text())
    assert sorted(report["models"]) == ["CrossKV", "TextDecoder"]
    assert report["models"]["CrossKV"]["compressed"] == 3

    for arguments in (["--source", str(variant)], ["--variant", "no-such-variant"],
                      ["--source", str(variant), "--out", str(variant), "--method", "linear"],
                      ["--source", str(variant), "--method", "linear", "--models", "Encoder", "--plan"]):
        with pytest.raises(SystemExit):
            C.main(arguments)


def test_named_variant_uses_the_recipe(variant, tmp_path, monkeypatch):
    monkeypatch.setattr(C.common, "require_free_disk", lambda *args, **kwargs: None)
    monkeypatch.setattr(C.common, "COREML_DIR", variant.parent)
    monkeypatch.setitem(recipes.COMPRESSED_VARIANTS, "tiny-6bit", {
        "source": "tiny-fp16",
        "models": {"encoder": {"method": "palettize", "bits": 6, "group_size": 16}, "crosskv": None,
                   "decoder": {"method": "linear", "bits": 8, "keep": ["^gather_"]}},
        "runtime": RUNTIME,
    })
    assert C.main(["--variant", "tiny-6bit", "--workers", "1"]) == 0
    out = variant.parent / "tiny-6bit"
    config = json.loads((out / "config.json").read_text())
    assert config["variant"] == "tiny-6bit" and config["runtime"] == RUNTIME
    assert config["weights"]["encoder"]["bits"] == 6 and config["weights"]["crosskv"] == {"method": "none"}
    assert config["weights"]["decoder"]["keep"] == ["^gather_"]
    with pytest.raises(SystemExit):
        C.main(["--variant", "tiny-6bit", "--method", "linear"])


def test_recipes_of_compressed_variants():
    """Every compressed variant starts from a float16 variant (a default recipe or a named one),
    has valid settings for the three models, and names the Neural Engine or the CPU for iOS,
    never the GPU."""
    for name, recipe in recipes.COMPRESSED_VARIANTS.items():
        assert "-fp16" not in name and "-fp32" not in name, name
        model, _ = recipes.float16_variant(recipe["source"])
        assert (model, "fp16") in recipes.ENCODER_RECIPES, name
        assert name.startswith(model + "-"), name
        assert set(recipe["models"]) == set(C.MODEL_KEYS.values()), name
        for settings in recipe["models"].values():
            C.Settings.from_dict(settings)
        C.check_runtime(recipe["runtime"])
        assert set(recipe["runtime"]) == {"macos", "ios"}, name
        assert all(unit in ("ne", "cpu") for unit in recipe["runtime"]["ios"].values()), name
        assert recipes.compressed_variant(name) == recipe
    with pytest.raises(ValueError, match="no compressed variant"):
        recipes.compressed_variant("nano-1bit")
    # The 2B variant for the Neural Engine: the same storage as 2b-8bit, from the float16 variant
    # with the Neural Engine recipe, and the Neural Engine for all three models on iOS.
    ne, plain = recipes.COMPRESSED_VARIANTS["2b-8bit-ne"], recipes.COMPRESSED_VARIANTS["2b-8bit"]
    assert ne["source"] == "2b-fp16-ne" and recipes.float16_variant(ne["source"]) == ("2b", "ne")
    assert ne["models"] == plain["models"] and ne["runtime"]["macos"] == plain["runtime"]["macos"]
    assert ne["runtime"]["ios"] == {"encoder": "ne", "crosskv": "ne", "decoder": "ne"}
    assert plain["runtime"]["ios"]["encoder"] == "cpu"
