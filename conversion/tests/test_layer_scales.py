"""`ctk.layer_scales`: the rule on made-up ranges, and the measurement on the Nano encoder.

Run from the repo root: `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest conversion/tests/test_layer_scales.py`.

The measurement test runs the float32 Nano reference on one bundled clip (CPU, no Core ML model
is built or loaded) and checks the tool against the encoder it is for: the scales it chooses
leave the float32 function unchanged, and measured again on the scaled encoder, no worst partial
sum exceeds the target. The limits that hold for every input are checked against that clip,
against noise of any size, and against a stream aimed at a feed-forward's worst direction.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import soundfile

from ctk import common

import torch  # noqa: E402  (after ctk.common, which sets HF_HOME)

from ctk import encoder as E
from ctk import layer_scales as L
from ctk import recipes

FLOAT16_MAX = 65504.0


def _ranges(**layers: tuple[float, float]) -> dict[str, L.Range]:
    """Ranges of a one-block encoder: `name=(bound, input_max)` with dots written as underscores."""
    return {name.replace("_", "."): L.Range(bound=bound, input_max=input_max) for name, (bound, input_max) in layers.items()}


def test_choose_follows_the_rule():
    ranges = _ranges(
        sub_linear=(5.2, 7.8),
        b0_ff1_up=(17.2, 2.0), b0_ff1_down=(10.0, 17.5),         # small everywhere: only the down projection is scaled
        b0_att_o=(5.1, 4.2), b0_conv_pw2=(23.4, 31.6),
        b0_ff2_up=(240.6, 2.0), b0_ff2_down=(9714.2, 29364.0),   # a product near float16's limit: the guard
    )
    scales, sub_scale = L.choose(ranges, target=12, product_limit=13)
    assert sub_scale == 512.0                                     # 5.2 * 512 = 2662 <= 4096 < 5.2 * 1024
    assert scales == {
        "b0.ff1.down": 256.0,                                     # 10 * 256 = 2560
        "b0.att.o": 512.0,                                        # 5.1 * 512 = 2611
        "b0.conv.pw2": 128.0,                                     # 23.4 * 128 = 2995
        "b0.ff2.up": 0.25,                                        # 29364 / 4 = 7341 <= 8192
        # b0.ff2.down: 9714.2 / 4 = 2429 is already above half the target: it runs as it is
    }
    assert list(scales) == ["b0.ff1.down", "b0.att.o", "b0.conv.pw2", "b0.ff2.up"]  # graph order
    # Other targets move every scale by the same power of two; the guard follows its own limit.
    larger, larger_sub = L.choose(ranges, target=14, product_limit=13)
    assert larger_sub == 2048.0 and larger["b0.ff1.down"] == 1024.0 and larger["b0.ff2.up"] == 0.25
    assert larger["b0.ff2.down"] == 4.0
    tighter, _ = L.choose(ranges, target=12, product_limit=11)
    assert tighter["b0.ff2.up"] == 1 / 16 and tighter["b0.ff2.down"] == 4.0 and "b0.ff1.up" not in tighter
    # A layer whose worst partial sum is already above the target is left alone: no scale below 1.
    big = _ranges(sub_linear=(9000.0, 1.0), b0_ff1_up=(1.0, 1.0), b0_ff1_down=(5000.0, 100.0), b0_att_o=(4097.0, 1.0),
                  b0_conv_pw2=(4096.0, 1.0), b0_ff2_up=(1.0, 1.0), b0_ff2_down=(2049.0, 8192.0))
    assert L.choose(big, target=12, product_limit=13) == ({}, 1.0)


def test_headroom():
    ranges = _ranges(sub_linear=(5.2, 7.8), b0_ff1_up=(17.2, 2.0), b0_ff1_down=(10.0, 17.5), b0_att_o=(5.1, 4.2),
                     b0_conv_pw2=(23.4, 31.6), b0_ff2_up=(240.6, 2.0), b0_ff2_down=(9714.2, 29364.0))
    scales, sub_scale = L.choose(ranges, target=12, product_limit=13)
    room = L.headroom(ranges, scales, sub_scale)
    assert set(room) == {"sub.linear", "ff.up.partial_sum", "ff.up", "ff.down", "att.o", "conv.pw2"}
    assert room["ff.up"] == pytest.approx(FLOAT16_MAX / (29364.0 / 4))
    assert room["ff.down"] == pytest.approx(FLOAT16_MAX / 2560.0)   # the layer nearest the limit: 10 * 256
    for kind in ("sub.linear", "ff.down", "att.o", "conv.pw2"):
        assert FLOAT16_MAX / 2**12 <= room[kind] < 2 * FLOAT16_MAX / 2**12, kind
    assert room["ff.up"] >= FLOAT16_MAX / 2**13
    # At a lower target the scaled layers have the room the target gives, and the layer whose sum is already
    # above it, which is left alone, is the nearest to the limit: 9714.2 / 4.
    scales, sub_scale = L.choose(ranges, target=10, product_limit=13)
    room = L.headroom(ranges, scales, sub_scale)
    assert "b0.ff2.down" not in scales and room["ff.down"] == pytest.approx(FLOAT16_MAX / (9714.2 / 4))
    for kind in ("sub.linear", "att.o", "conv.pw2"):
        assert FLOAT16_MAX / 2**10 <= room[kind] < 2 * FLOAT16_MAX / 2**10, kind
    # The defaults are the rule the recipes were made with.
    assert L.choose(ranges) == L.choose(ranges, target=L.TARGET, product_limit=L.PRODUCT_LIMIT) and (L.TARGET, L.PRODUCT_LIMIT) == (10, 13)
    # Without the guard the product itself is the nearest thing to an overflow.
    assert L.headroom(ranges, {}, 1.0)["ff.up"] == pytest.approx(FLOAT16_MAX / 29364.0)


@pytest.fixture(scope="module")
def reference():
    return common.load_reference("nano")


@pytest.fixture(scope="module")
def clip(reference) -> np.ndarray:
    """The valid features [n, 128] of the shortest bundled clip."""
    processor, _, snapshot = reference
    with open(snapshot / "tests" / "samples.json", encoding="utf-8") as file:
        samples = json.load(file)["samples"]
    sample = min(samples, key=lambda item: soundfile.info(snapshot / "tests" / item["audio"]).frames)
    waveform, rate = soundfile.read(snapshot / "tests" / sample["audio"], dtype="float32")
    inputs = processor.feature_extractor(waveform, sampling_rate=rate, return_tensors="pt")
    return inputs["input_features"][0, : int(inputs["attention_mask"].sum())].numpy()


def test_measure_and_choose_on_nano(reference, clip):
    encoder_reference = reference[1].model.encoder
    blocks = len(encoder_reference.layers)
    plain = E.AudioEncoder(encoder_reference, taps=True).eval()
    ranges = L.measure(plain, [clip])
    assert list(ranges) == [L.SUBSAMPLER, *E.layer_scale_names(blocks)]
    assert list(L.scalable_layers(plain)) == list(ranges)
    for name, entry in ranges.items():
        assert 0 < entry.output_rms < entry.bound and entry.input_max > 0 and math.isfinite(entry.bound), name
    assert plain.subsampler.linear._forward_hooks == {}  # the hooks are gone

    scales, sub_scale = L.choose(ranges)
    assert sub_scale > 1 and len(scales) >= 3 * blocks
    assert recipes.layer_scales_from_exponents(recipes.layer_scale_exponents(scales, blocks)) == scales
    # The scaled encoder is the same float32 function ...
    scaled = E.AudioEncoder(encoder_reference, taps=True, sub_scale=sub_scale, layer_scales=scales).eval()
    input_features, feature_mask = (torch.from_numpy(array) for array in E.pad_features(clip))
    with torch.no_grad():
        expected, got = plain(input_features, feature_mask), scaled(input_features, feature_mask)
    assert all(torch.equal(a, b) for a, b in zip(got, expected))
    # ... and measured as it runs, every scaled layer's worst partial sum is between half the target
    # and the target, and none exceeds what `headroom` computed from the plain ranges.
    limit = 2.0**L.TARGET
    measured = L.measure(scaled, [clip])
    for name, scale in {L.SUBSAMPLER: sub_scale, **scales}.items():
        if not name.endswith(".up"):
            assert limit / 2 < measured[name].bound <= limit * (1 + 1e-6), name
    room = L.headroom(ranges, scales, sub_scale)
    worst = max(entry.bound for name, entry in measured.items() if not name.endswith(".up"))
    assert FLOAT16_MAX / worst == pytest.approx(min(room[kind] for kind in ("sub.linear", "ff.down", "att.o", "conv.pw2")), rel=1e-5)


def test_certain_limits_on_nano(reference, clip):
    """`certain`: nothing measured exceeds a limit, whatever the input, and a feed-forward's
    limit is the value a stream aimed at its worst channel gives."""
    plain = E.AudioEncoder(reference[1].model.encoder, taps=True).eval()
    blocks = len(plain.blocks)
    limits = L.certain(plain)
    assert list(limits) == [f"b{index}.{name}" for index in range(blocks) for name in ("ff1.product", "ff2.product", "att.o")]
    assert all(math.isfinite(limit) and limit > 0 for limit in limits.values())
    # The bundled clip, and features that are no speech at all: tiny, ordinary and huge noise, a constant.
    rng = np.random.default_rng(7)
    junk = [(size * rng.standard_normal((300, 128))).astype(np.float32) for size in (1e-3, 1.0, 1e3)]
    junk.append(np.full((200, 128), 5.0, dtype=np.float32))
    for features in (clip, *junk):
        ranges = L.measure(plain, [features])
        for index in range(blocks):
            for ff in ("ff1", "ff2"):
                assert ranges[f"b{index}.{ff}.down"].input_max <= limits[f"b{index}.{ff}.product"] * (1 + 1e-5), (index, ff)
            assert ranges[f"b{index}.att.o"].bound <= limits[f"b{index}.att.o"] * (1 + 1e-5), index
    # The scaled limits: the guard's scale counts for a product, the layer's own for the attention.
    room = L.certain_room(limits, {"b0.ff1.up": 0.25, "b0.att.o": 8.0})
    assert set(room) == {"ff.up", "att.o"}
    assert room["att.o"][0] == pytest.approx(min(FLOAT16_MAX / (limits[f"b{i}.att.o"] * (8.0 if i == 0 else 1.0)) for i in range(blocks)))
    assert room["ff.up"][0] == pytest.approx(min(
        FLOAT16_MAX / (limits[f"b{i}.{ff}.product"] * (0.25 if (i, ff) == (0, "ff1") else 1.0)) for i in range(blocks) for ff in ("ff1", "ff2")))

    # A stream aimed at the channel with the largest limit: the norm turns it into sqrt(D) times its direction,
    # and (a . n)(c . n) is then the limit's first term exactly.
    block = plain.blocks[0]
    norm, module = block.norm_feed_forward1, block.feed_forward1
    gain = norm.weight.detach().double()
    a, c = module.gate.weight.detach().double() * gain, module.up.weight.detach().double() * gain
    width = a.shape[1]
    a_norm, c_norm, dot = a.norm(dim=1), c.norm(dim=1), (a * c).sum(dim=1)
    first = width * (a_norm * c_norm + dot.abs()) / 2
    channel = int(first.argmax())
    direction = a[channel] / a_norm[channel] + torch.sign(dot[channel]) * c[channel] / c_norm[channel]
    n = math.sqrt(width) * direction / direction.norm()
    assert float((a[channel] @ n) * (c[channel] @ n)) == pytest.approx(float(first[channel]) * float(torch.sign(dot[channel])), rel=1e-9)
    with torch.no_grad():
        x = norm(direction.float()[None, None, :])
        product = (module.activations.silu(module.gate(x)) * module.up(x))[0, 0].double()
    assert torch.allclose(x[0, 0].double(), gain * n, rtol=1e-3, atol=1e-4)
    assert float(product.abs().max()) <= limits["b0.ff1.product"] * (1 + 1e-5)
    # The aimed channel carries the gate's sign; with the gate positive its product is near the first term.
    with torch.no_grad():
        flipped = norm(-direction.float()[None, None, :])
        other = (module.activations.silu(module.gate(flipped)) * module.up(flipped))[0, 0].double()
    assert max(float(product[channel].abs()), float(other[channel].abs())) > 0.5 * float(first[channel])


def test_command_line(reference, tmp_path, capsys, monkeypatch):
    """One clip through the command: the table it prints is the one it writes, and `--check`
    compares it with a table of `ctk.recipes`."""
    path = tmp_path / "scales.json"
    assert L.main(["--model", "nano", "--clips", "1", "--json", str(path)]) == 0
    printed = capsys.readouterr().out
    data = json.loads(path.read_text())
    assert data["model"] == "nano" and len(data["clips"]) == 1 and data["target"] == L.TARGET
    assert set(data["ranges"]) == {L.SUBSAMPLER, *E.layer_scale_names(24)}
    table = recipes.layer_scale_exponents(data["layer_scales"], 24)
    for kind in recipes.LAYER_SCALE_KINDS:
        assert f'"{kind}": ({", ".join(str(e) for e in table[kind])}),' in printed
    assert f"sub_scale {data['sub_scale']:g}" in printed
    assert set(data["limits"]) == {f"b{index}.{name}" for index in range(24) for name in ("ff1.product", "ff2.product", "att.o")}
    assert "Limits that hold for every input, from the weights alone: smallest ratio of 65,504 to a scaled limit:" in printed
    # `--certain` fails exactly when a scaled limit is above float16's largest value.
    room = L.certain_room(data["limits"], data["layer_scales"])
    assert L.main(["--model", "nano", "--clips", "1", "--certain"]) == int(min(ratio for ratio, _ in room.values()) < 1)
    capsys.readouterr()
    monkeypatch.setitem(recipes.LAYER_SCALE_EXPONENTS, "nano-test", table)
    assert L.main(["--model", "nano", "--clips", "1", "--check", "nano-test"]) == 0
    changed = {**table, "att.o": (table["att.o"][0] + 1, *table["att.o"][1:])}
    monkeypatch.setitem(recipes.LAYER_SCALE_EXPONENTS, "nano-test", changed)
    assert L.main(["--model", "nano", "--clips", "1", "--check", "nano-test"]) == 1
    assert "att.o[0]" in capsys.readouterr().out
