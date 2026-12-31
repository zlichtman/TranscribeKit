"""`ctk.encoder.AudioEncoder` against the reference encoder (Nano, float32, CPU).

Run from the repo root: `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest conversion/tests/test_encoder.py`.

Cases: four bundled clips of different lengths, a clip shorter than one second and one of
exactly 3500 feature frames. The reference runs on the features as the feature extractor
returns them (no padding beyond its own); ours on the same features padded to 3500 frames.
Only valid frames are compared.

Two kinds of test:
- float64, with the reference's float32 casts removed: the two are the same function, so
  they agree to about 1e-12 (measured 2.5e-13 on `encoder_output`).
- float32: the two order their arithmetic differently, and float32 rounding grows through
  24 blocks whose residual stream reaches a few hundred. The reference's own float32 output
  is up to 3.2e-4 away from its float64 value, and changes by up to 6.4e-5 when the same
  clip is padded to 3500 frames, so
  the float32 bound is the contract's float32 tolerance, 1e-4, and taps are compared
  relative to their largest value.
"""

from __future__ import annotations

import copy
import json

import numpy as np
import pytest
import soundfile

from ctk import common

import torch  # noqa: E402  (after ctk.common, which sets HF_HOME)

from ctk import encoder as E
from ctk import recipes
from ctk.export_encoder import apply_recipe, convert, op_counts, variant_config

MODEL = "nano"
#: float32: max abs difference of `encoder_output` (values of order 0.1 to 1), valid frames.
OUTPUT_MAX_ABS = 1e-4
#: float32: max abs difference of each tap, divided by the tap's largest reference value.
TAP_RELATIVE = 1e-4
#: float64: max abs difference of `encoder_output` and of each tap relative to its largest value.
FLOAT64_MAX = 1e-10
#: "precise" activations depart from SiLU and sigmoid below x = -11 (see `silu_precise`), so
#: they are held to the float16 build's tolerance: relative RMS error of `encoder_output`.
PRECISE_REL_RMS = 1e-2


@pytest.fixture(scope="module")
def reference():
    """`(processor, model, snapshot)` of the float32 reference."""
    return common.load_reference(MODEL)


def _samples(snapshot) -> list[dict]:
    with open(snapshot / "tests" / "samples.json", encoding="utf-8") as file:
        return json.load(file)["samples"]


def _waveform(snapshot, sample: dict) -> np.ndarray:
    waveform, rate = soundfile.read(snapshot / "tests" / sample["audio"], dtype="float32")
    assert rate == 16000 and waveform.ndim == 1
    return waveform


@pytest.fixture(scope="module")
def cases(reference) -> dict[str, dict]:
    """Case name -> features [1, F, 128], mask [1, F], reference output and taps (valid frames)."""
    processor, model, snapshot = reference
    samples = _samples(snapshot)
    by_length = sorted(samples, key=lambda sample: soundfile.info(snapshot / "tests" / sample["audio"]).frames)
    picks = [by_length[0], by_length[len(by_length) // 3], by_length[2 * len(by_length) // 3], by_length[-1]]
    waveforms = {sample["sample_id"]: _waveform(snapshot, sample) for sample in picks}
    waveforms["short_0.75s"] = waveforms[picks[0]["sample_id"]][:12000]
    max_samples = common.MAX_FEATURE_FRAMES * 160
    everything = np.concatenate([_waveform(snapshot, sample) for sample in samples])
    waveforms["full_3500_frames"] = everything[:max_samples]

    result = {}
    for name, waveform in waveforms.items():
        inputs = processor.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt")
        assert inputs["input_features"].shape[0] == 1
        n = int(inputs["attention_mask"].sum())
        s = common.encoder_frames(n)
        output, taps = E.run_reference(model.model.encoder, inputs["input_features"], inputs["attention_mask"])
        result[name] = {
            "features": inputs["input_features"][0, :n].numpy(),
            "output": output[:s],
            "taps": [tap[:s] for tap in taps],
        }
    assert result["short_0.75s"]["features"].shape[0] == 75
    assert result["full_3500_frames"]["features"].shape[0] == common.MAX_FEATURE_FRAMES
    return result


def _ours(model, features: np.ndarray, **options) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Our encoder on padded features: output and taps on the valid frames."""
    encoder = E.AudioEncoder(model.model.encoder, taps=True, **options).eval()
    input_features, feature_mask = E.pad_features(features)
    with torch.no_grad():
        output, *taps = encoder(torch.from_numpy(input_features), torch.from_numpy(feature_mask))
    s = common.encoder_frames(features.shape[0])
    return output[0, :s], [tap[0, :s] for tap in taps]


CASE_NAMES = ["shortest", "third", "two_thirds", "longest", "short_0.75s", "full_3500_frames"]


def _case(cases: dict, index: int) -> dict:
    return cases[list(cases)[index]]


@pytest.mark.parametrize("norm", sorted(E.RMS_NORMS))
@pytest.mark.parametrize("index", range(len(CASE_NAMES)), ids=CASE_NAMES)
def test_matches_reference(reference, cases, index: int, norm: str):
    case = _case(cases, index)
    output, taps = _ours(reference[1], case["features"], norm=norm)
    difference = (output - case["output"]).abs().max().item()
    print(f"\n{list(cases)[index]} [{norm}] n={case['features'].shape[0]}: output max abs {difference:.3g}")
    assert difference <= OUTPUT_MAX_ABS
    names = E.tap_names(len(taps) - 1)
    assert len(taps) == len(case["taps"]) == 25
    for name, ours, theirs in zip(names, taps, case["taps"]):
        relative = ((ours - theirs).abs().max() / theirs.abs().max()).item()
        assert relative <= TAP_RELATIVE, f"{name}: {relative:.3g}"


@pytest.mark.parametrize("index", range(len(CASE_NAMES)), ids=CASE_NAMES)
def test_precise_activations(reference, cases, index: int):
    case = _case(cases, index)
    output, _ = _ours(reference[1], case["features"], activation="precise")
    difference = (output - case["output"]).double()
    rel_rms = (difference.pow(2).mean() / case["output"].double().pow(2).mean()).sqrt().item()
    print(f"\n{list(cases)[index]} [precise]: output max abs {difference.abs().max():.3g}, rel RMS {rel_rms:.3g}")
    assert rel_rms <= PRECISE_REL_RMS


@pytest.fixture
def float64_reference(reference, monkeypatch):
    """A float64 copy of the reference encoder whose RMSNorm and softmax stay in float64."""
    from transformers.models.cohere_asr_v2 import modeling_cohere_asr_v2 as modeling

    def rms_norm(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    def eager_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
        weights = torch.matmul(query, key.transpose(2, 3)) * scaling
        if attention_mask is not None:
            weights = weights + attention_mask
        output = torch.matmul(torch.softmax(weights, dim=-1), value)
        return output.transpose(1, 2).contiguous(), weights

    assert reference[1].model.encoder.config.num_key_value_heads == reference[1].model.encoder.config.num_attention_heads
    monkeypatch.setattr(modeling.CohereAsrV2RMSNorm, "forward", rms_norm)
    monkeypatch.setattr(modeling, "eager_attention_forward", eager_attention)
    return copy.deepcopy(reference[1].model.encoder).double()


@pytest.mark.parametrize("norm", sorted(E.RMS_NORMS))
def test_same_function_in_float64(reference, float64_reference, norm: str):
    """On the bundled clip with the largest float32 difference (ja_jp-1961__row_000592)."""
    processor, _, snapshot = reference
    waveform = _waveform(snapshot, {"audio": "audio/ja_jp-1961__row_000592.wav"})
    inputs = processor.feature_extractor(waveform, sampling_rate=16000, return_tensors="pt")
    n = int(inputs["attention_mask"].sum())
    s = common.encoder_frames(n)
    expected, expected_taps = E.run_reference(float64_reference, inputs["input_features"].double(), inputs["attention_mask"])
    encoder = E.AudioEncoder(float64_reference, norm=norm, taps=True)
    input_features, feature_mask = (torch.from_numpy(a).double() for a in E.pad_features(inputs["input_features"][0, :n].numpy()))
    with torch.no_grad():
        output, *taps = encoder(input_features, feature_mask)
    assert (output[0, :s] - expected[:s]).abs().max().item() <= FLOAT64_MAX
    for ours, theirs in zip(taps, expected_taps):
        assert ((ours[0, :s] - theirs[:s]).abs().max() / theirs[:s].abs().max()).item() <= FLOAT64_MAX


def test_norm_variants_agree_in_float64():
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, 768, generator=generator, dtype=torch.float64)
    x = x * torch.logspace(-8, 3, 64, dtype=torch.float64)[:, None]
    x[0] = 0.0
    weight = torch.rand(768, generator=generator, dtype=torch.float64) + 0.5
    eps = 2.0**-32
    plain = E.rms_norm_plain(x, weight, eps)
    maxabs = E.rms_norm_maxabs(x, weight, eps)
    assert torch.isfinite(maxabs).all()
    assert torch.allclose(maxabs, plain, rtol=1e-12, atol=1e-300)


def test_maxabs_does_not_overflow_in_float16():
    """A residual vector with a channel of 800, as in Nano's last blocks."""
    x = torch.randn(4, 768, generator=torch.Generator().manual_seed(0))
    x[:, 7] = 800.0
    weight = torch.ones(768)
    exact = E.rms_norm_plain(x.double(), weight.double(), 2.0**-32)
    plain16 = E.rms_norm_plain(x.half(), weight.half(), 2.0**-32)
    maxabs16 = E.rms_norm_maxabs(x.half(), weight.half(), 2.0**-32)
    assert plain16.abs().max() == 0  # the square overflowed to infinity, so rsqrt gave 0
    assert ((maxabs16.double() - exact).abs().max() / exact.abs().max()).item() < 2e-3


def test_precise_activation_formula():
    x = torch.linspace(-11, 40, 100001, dtype=torch.float32)
    assert torch.allclose(E.silu_precise(x), torch.nn.functional.silu(x), rtol=2e-6, atol=1e-7)
    assert torch.allclose(E.sigmoid_precise(x), torch.sigmoid(x), rtol=2e-6, atol=1e-7)
    below = torch.linspace(-60, -11, 1001)
    assert (E.silu_precise(below) - torch.nn.functional.silu(below)).abs().max() <= 60 / 59875
    assert (E.sigmoid_precise(below) <= 1 / 59875 * 1.0001).all()


@pytest.mark.parametrize("activation", sorted(E.ACTIVATIONS))
def test_converted_graph_avoids_inexact_ops(reference, tmp_path, activation: str):
    """The Core ML graph has no `pow` and no `inverse` (which adds 1e-4 to its input); the
    "precise" and "exact" activations leave no `silu` or `sigmoid` op."""
    mlmodel = convert(reference[1].model.encoder, "fp16", "maxabs", activation, taps=False)
    mlmodel.save(str(tmp_path / "AudioEncoder.mlpackage"))
    counts = op_counts(tmp_path / "AudioEncoder.mlpackage")
    assert "pow" not in counts and "inverse" not in counts, counts
    if activation != "native":
        assert "silu" not in counts and "sigmoid" not in counts, counts
    else:
        assert counts["silu"] == 3 + 24 * 3 and counts["sigmoid"] == 24, counts


def test_exact_activation_formula():
    """"exact" is the reference function in float32 over the whole range (atol: near x = -88
    `F.silu` returns 0 where this returns a subnormal of 1e-37), and finite in float16."""
    x = torch.linspace(-120, 120, 240001, dtype=torch.float32)
    assert torch.allclose(E.silu_exact(x), torch.nn.functional.silu(x), rtol=4e-7, atol=1e-30)
    assert torch.allclose(E.sigmoid_exact(x), torch.sigmoid(x), rtol=4e-7, atol=1e-30)
    half = torch.linspace(-60000, 60000, 100001).half()
    assert torch.isfinite(E.silu_exact(half)).all() and torch.isfinite(E.sigmoid_exact(half)).all()


@pytest.mark.parametrize("index", [0, 3], ids=["shortest", "longest"])
def test_exact_rewrites_are_the_same_function(reference, cases, index: int):
    """`ffn_scale` and `qk_scale` change no float32 value of the output or of any tap; the
    "exact" activations stay within float32 rounding of the native ones."""
    case = _case(cases, index)
    output, taps = _ours(reference[1], case["features"])
    scaled, scaled_taps = _ours(reference[1], case["features"], ffn_scale=32.0, qk_scale=256.0, sub_scale=128.0)
    assert torch.equal(scaled, output)
    assert all(torch.equal(a, b) for a, b in zip(scaled_taps, taps))
    exact, _ = _ours(reference[1], case["features"], activation="exact", ffn_scale=32.0, qk_scale=256.0)
    difference = (exact - case["output"]).abs().max().item()
    print(f"\n{list(cases)[index]} [exact, ffn 32, qk 256]: output max abs {difference:.3g}")
    assert difference <= OUTPUT_MAX_ABS


def test_scales_must_be_powers_of_two(reference):
    for options in ({"ffn_scale": 3.0}, {"qk_scale": 0.0}, {"qk_scale": -2.0}, {"sub_scale": 100.0},
                    {"layer_scales": {"b0.att.o": 3.0}}, {"layer_scales": {"b0.ff1.down": 0.0}}):
        with pytest.raises(ValueError):
            E.AudioEncoder(reference[1].model.encoder, **options)


def test_layer_scale_names(reference):
    """Six scalable layers per block, in graph order; a name of no layer is refused."""
    assert E.BLOCK_SCALE_NAMES == recipes.LAYER_SCALE_KINDS
    assert E.layer_scale_names(2) == [
        "b0.ff1.up", "b0.ff1.down", "b0.att.o", "b0.conv.pw2", "b0.ff2.up", "b0.ff2.down",
        "b1.ff1.up", "b1.ff1.down", "b1.att.o", "b1.conv.pw2", "b1.ff2.up", "b1.ff2.down"]
    for name in ("b24.att.o", "b0.att.q", "b0.ff1.gate", "sub.linear", "att.o"):
        with pytest.raises(ValueError, match="names no layer"):
            E.AudioEncoder(reference[1].model.encoder, layer_scales={name: 2.0})


@pytest.mark.parametrize("index", [0, 3], ids=["shortest", "longest"])
def test_layer_scales_are_the_same_function(reference, cases, index: int):
    """A scale on every scalable layer, each its own power of two, changes no float32 value of
    the output or of any tap, alone and together with the uniform scales."""
    case = _case(cases, index)
    output, taps = _ours(reference[1], case["features"])
    names = E.layer_scale_names(len(reference[1].model.encoder.layers))
    generator = np.random.default_rng(0)
    # Up projections also below 1 (the overflow guard); the others only above, as the recipes use them.
    scales = {name: 2.0 ** int(generator.integers(-4 if name.endswith(".up") else 0, 10)) for name in names}
    scaled, scaled_taps = _ours(reference[1], case["features"], layer_scales=scales)
    assert torch.equal(scaled, output)
    assert all(torch.equal(a, b) for a, b in zip(scaled_taps, taps))
    # A layer's own scale replaces 1 / ffn_scale for that layer; the uniform scales stay exact with it.
    both, both_taps = _ours(reference[1], case["features"], ffn_scale=32.0, qk_scale=256.0, sub_scale=512.0,
                            layer_scales={name: scale for name, scale in scales.items() if name.startswith(("b0.", "b23."))})
    assert torch.equal(both, output)
    assert all(torch.equal(a, b) for a, b in zip(both_taps, taps))


def test_scaled_layers_in_the_converted_graph(reference, tmp_path):
    """A scaled layer keeps its multiply in the Core ML graph (coremltools folds one that directly
    follows a convolution into its weights, so the convolution's comes after the transpose), and
    its constants keep the names of the unscaled layer."""
    import coremltools as ct

    scales = {"b0.ff1.up": 0.25, "b0.ff1.down": 16.0, "b0.att.o": 256.0, "b0.conv.pw2": 64.0}
    mlmodel = convert(reference[1].model.encoder, "fp16", "plain", "exact", taps=False, sub_scale=512.0, layer_scales=scales)
    mlmodel.save(str(tmp_path / "AudioEncoder.mlpackage"))
    spec = ct.utils.load_spec(str(tmp_path / "AudioEncoder.mlpackage"))
    (block,) = spec.mlProgram.functions["main"].block_specializations.values()
    operations = [op for op in block.operations if op.type != "const"]

    def following(weight: str, count: int) -> list[str]:
        """The types of the operation that reads the constant `weight` and of the `count` after it."""
        (index,) = [i for i, op in enumerate(operations)
                    if any(argument.name == weight for value in op.inputs.values() for argument in value.arguments)]
        return [op.type for op in operations[index:index + count + 1]]

    assert following("subsampler_linear_weight_to_fp16", 1) == ["linear", "mul"]
    assert following("blocks_0_feed_forward1_down_weight_to_fp16", 3) == ["linear", "mul", "mul", "add"]
    assert following("blocks_0_attention_o_proj_weight_to_fp16", 2) == ["linear", "mul", "add"]
    assert following("blocks_0_convolution_pointwise2_weight_to_fp16", 3) == ["conv", "transpose", "mul", "add"]
    # The same layers of the next block, which are not scaled.
    assert following("blocks_1_feed_forward1_down_weight_to_fp16", 2) == ["linear", "mul", "add"]
    assert following("blocks_1_attention_o_proj_weight_to_fp16", 1) == ["linear", "add"]
    assert following("blocks_1_convolution_pointwise2_weight_to_fp16", 2) == ["conv", "transpose", "add"]
    assert following("blocks_0_feed_forward1_up_weight_to_fp16", 0) == ["linear"]


def test_variant_config(reference):
    processor, model, snapshot = reference
    config = variant_config(MODEL, "fp16", "stateful", processor, model, snapshot)
    assert config["variant"] == "nano-fp16" and config["source_revision"] == snapshot.name
    assert config["encoder"] == {"hidden_size": 768, "num_layers": 24, "max_feature_frames": 3500,
                                 "max_encoder_frames": 438, "num_mel_bins": 128}
    assert config["decoder"] == {"kind": "stateful", "num_layers": 4, "hidden_size": 1024, "num_heads": 8,
                                 "num_kv_heads": 4, "head_dim": 128, "vocab_size": 16384, "max_tokens": 512}
    assert config["frontend"] == {"sample_rate": 16000, "n_fft": 512, "win_length": 400, "hop_length": 160,
                                  "preemphasis": 0.97, "dither": 1e-05, "max_audio_clip_s": 35,
                                  "overlap_chunk_second": 5, "min_energy_window_samples": 1600}
    assert config["runtime"] == recipes.runtime("nano", "fp16")
    # A named encoder recipe changes the variant's name and nothing else.
    named = variant_config(MODEL, "fp16", "stateful", processor, model, snapshot, recipe="ne")
    assert named == {**config, "variant": "nano-fp16-ne"}
    assert config["tokens"] == {
        "decoder_start": 13764, "start_of_context": 7, "start_of_transcript": 4, "pnc": 5, "verbatim": 221,
        "clean": 222, "unklang": 21, "eos": 3, "pad": 2, "last_special_id": 254,
        "languages": {"ar": 28, "de": 76, "el": 77, "en": 62, "es": 169, "fr": 69, "it": 97, "ja": 98,
                      "ko": 110, "nl": 60, "pl": 148, "pt": 149, "vi": 194, "zh": 50},
    }


def test_variant_config_runtime_per_precision(reference):
    """`runtime` (contract section 6) comes from `ctk.recipes` for the variant's precision."""
    processor, model, snapshot = reference
    for precision in ("fp32", "fp16"):
        config = variant_config(MODEL, precision, "explicit", processor, model, snapshot)
        assert config["runtime"] == recipes.runtime("nano", precision)


def test_default_recipes():
    """float32 builds are the plain reference function; float16 builds get the exact rewrites;
    every scale is a power of two and every runtime entry names known compute units."""
    for model in ("nano", "2b"):
        assert recipes.encoder_recipe(model, "fp32") == recipes.PLAIN_ENCODER
        assert recipes.decoder_recipe(model, "fp32") == {"ne_rewrite": False}
        fp16 = recipes.encoder_recipe(model, "fp16")
        assert fp16["activation"] == "exact" and fp16["qk_scale"] == 256.0 and fp16["norm"] == "plain"
        assert recipes.decoder_recipe(model, "fp16") == {"ne_rewrite": True}
        for precision in ("fp32", "fp16"):
            recipe = recipes.encoder_recipe(model, precision)
            assert set(recipe) == set(recipes.PLAIN_ENCODER)
            assert all(E._is_power_of_two(recipe[key]) for key in ("ffn_scale", "qk_scale", "sub_scale"))
            runtime = recipes.runtime(model, precision)
            assert set(runtime) == {"macos", "ios"}
            for platform in runtime.values():
                assert set(platform) == {"encoder", "crosskv", "decoder"}
                assert set(platform.values()) <= set(recipes.UNIT_NAMES)
            if precision == "fp32":  # float32 cannot run on the Neural Engine
                assert all("ne" not in platform.values() for platform in runtime.values())
            # The GPU is not usable on iOS (docs/benchmarks.md, "On an iPhone").
            assert not {"gpu", "all"} & set(runtime["ios"].values())
            assert recipe["layer_scales"] is None
    assert recipes.encoder_recipe("2b", "fp16")["ffn_scale"] == 32.0
    with pytest.raises(ValueError):
        recipes.encoder_recipe("nano", "int8")
    # the tables hand out copies
    recipes.encoder_recipe("nano", "fp32")["qk_scale"] = 2.0
    assert recipes.encoder_recipe("nano", "fp32")["qk_scale"] == 1.0


def test_named_encoder_recipes():
    """A named recipe has the options of a default one; its per-layer scales name layers of the
    model, are powers of two, shrink only up projections and enlarge only the others; and its
    table and the expanded form are each other's inverse."""
    assert set(recipes.LAYER_SCALE_EXPONENTS) == {"2b-ne"}
    for (model, precision, name), stored in recipes.NAMED_ENCODER_RECIPES.items():
        recipe = recipes.encoder_recipe(model, precision, name)
        assert precision == "fp16" and set(recipe) == set(recipes.PLAIN_ENCODER)
        assert all(E._is_power_of_two(recipe[key]) for key in ("ffn_scale", "qk_scale", "sub_scale"))
        assert recipes.variant_name(model, precision, name) == f"{model}-{precision}-{name}"
        assert recipes.float16_variant(f"{model}-fp16-{name}") == (model, name)
        table = recipes.LAYER_SCALE_EXPONENTS[stored["layer_scales"]]
        blocks = {"nano": 24, "2b": 48}[model]
        assert set(table) == set(recipes.LAYER_SCALE_KINDS) and all(len(row) == blocks for row in table.values())
        scales = recipe["layer_scales"]
        assert scales == recipes.layer_scales(stored["layer_scales"])
        assert recipes.layer_scale_exponents(scales, blocks) == table
        assert list(scales) == [name for name in E.layer_scale_names(blocks) if name in scales]
        for layer, scale in scales.items():
            assert E._is_power_of_two(scale) and scale != 1.0
            assert (scale < 1.0) == layer.endswith(".up"), layer
    ne = recipes.encoder_recipe("2b", "fp16", "ne")
    # No uniform feed-forward scale: it is what made the Neural Engine wrong (docs/compression.md).
    assert ne["ffn_scale"] == 1.0 and ne["qk_scale"] == 256.0 and ne["activation"] == "exact"
    assert recipes.variant_name("nano", "fp16") == "nano-fp16" and recipes.float16_variant("nano-fp16") == ("nano", None)
    for wrong in ("2b-fp16-none", "2b-8bit", "2b-fp32", "2b-fp16ne", "2b-fp16-"):
        with pytest.raises(ValueError):
            recipes.float16_variant(wrong)
    with pytest.raises(ValueError, match="no encoder recipe"):
        recipes.encoder_recipe("nano", "fp16", "ne")
    with pytest.raises(ValueError):
        recipes.layer_scale_exponents({"b0.att.q": 2.0}, 24)
    # the tables hand out copies
    recipes.encoder_recipe("2b", "fp16", "ne")["layer_scales"].clear()
    assert recipes.encoder_recipe("2b", "fp16", "ne")["layer_scales"]


def test_flags_override_the_recipe():
    """`apply_recipe` fills only the options the command line left unset."""
    import argparse

    args = argparse.Namespace(model="nano", precision="fp16", recipe=None, norm=None, activation="native",
                              ffn_scale=None, qk_scale=None, sub_scale=4.0, layer_scales=None)
    apply_recipe(args)
    assert (args.norm, args.activation, args.ffn_scale, args.qk_scale, args.sub_scale, args.layer_scales) == (
        "plain", "native", 1.0, 256.0, 4.0, None)
    args = argparse.Namespace(model="CohereLabs/cohere-transcribe-2.0", precision="fp32", recipe=None, norm=None,
                              activation=None, ffn_scale=None, qk_scale=None, sub_scale=None, layer_scales=None)
    apply_recipe(args)
    assert {key: getattr(args, key) for key in recipes.PLAIN_ENCODER} == recipes.PLAIN_ENCODER
    # A named recipe, with one option and the per-layer scales overridden on the command line.
    args = argparse.Namespace(model="2b", precision="fp16", recipe="ne", norm=None, activation=None,
                              ffn_scale=None, qk_scale=None, sub_scale=None, layer_scales=None)
    apply_recipe(args)
    assert {key: getattr(args, key) for key in recipes.PLAIN_ENCODER} == recipes.encoder_recipe("2b", "fp16", "ne")
    args = argparse.Namespace(model="2b", precision="fp16", recipe="ne", norm=None, activation=None,
                              ffn_scale=None, qk_scale=None, sub_scale=64.0, layer_scales={"b0.att.o": 2.0})
    apply_recipe(args)
    assert (args.ffn_scale, args.sub_scale, args.layer_scales) == (1.0, 64.0, {"b0.att.o": 2.0})
    args = argparse.Namespace(model="nano", precision="fp16", recipe="ne")
    with pytest.raises(ValueError, match="no encoder recipe"):
        apply_recipe(args)


def test_model_properties():
    """One helper sets license, author, description and the export options of every package."""
    import types

    fake = types.SimpleNamespace(user_defined_metadata={})
    recipes.set_model_properties(fake, "Audio encoder", "nano", "fp16", {"qk_scale": 256.0, "taps": False, "kind": "explicit"})
    assert fake.license == "Apache-2.0"
    assert fake.author == "Cohere and Cohere Labs (original model); Core ML conversion by the TranscribeKit project"
    assert fake.short_description == "Audio encoder of Cohere Transcribe 2 Nano, float16"
    assert fake.user_defined_metadata == {"qk_scale": "256", "taps": "false", "kind": "explicit"}
    recipes.set_model_properties(fake, "Text decoder", "CohereLabs/cohere-transcribe-2.0", "fp32", {})
    assert fake.short_description == "Text decoder of Cohere Transcribe 2, float32"
