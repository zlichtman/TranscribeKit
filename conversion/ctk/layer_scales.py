"""Per-layer scales of the encoder, chosen from its own value ranges: `python -m ctk.layer_scales`.

    python -m ctk.layer_scales --model 2b                  # measure on the bundled clips, print the scales
    python -m ctk.layer_scales --model 2b --json FILE      # also write them, with the measured ranges
    python -m ctk.layer_scales --model 2b --check 2b-ne    # compare with a table of ctk.recipes
    python -m ctk.layer_scales --model 2b --check 2b-ne --certain   # and fail if a limit below is passed

Why: the Neural Engine computes a matrix product with an absolute error that does not depend
on the size of the values, about 7e-6 times the square root of the number of inputs (2.6e-4
for 1,280 inputs, 4.5e-4 for 3,840). The layers that write into the residual stream have small
outputs (2B: RMS 0.02 to 0.5, against a stream of about 0.5 per element), so that error is a
visible share of what they write. Running such a layer with its weights times a power of two,
and dividing its output by the same, is the same function and makes the error that much
smaller. How far a layer can be scaled is limited by float16's range: the CPU and the Neural
Engine accumulate a matrix product's partial sums in float16, and a sum beyond 65,504
overflows (docs/encoder-export.md; docs/compression.md,
"2B on the Neural Engine").

What is measured (`measure`), by forward hooks on the plain float32 encoder (`ctk.encoder.
AudioEncoder` without scales), for every layer that can be scaled:

    bound       the largest sum over an output of |input_j * weight_ij|, plus |bias_i|: the worst
                partial sum any order of accumulation can reach. Over all 438 rows, the padded
                ones included: they run through the same operations.
    input_max   the largest |input|. For a feed-forward's down projection that is the largest
                SwiGLU product.
    output_rms  root mean square of the output on the valid rows (for the report only).

The rule (`choose`), with T = 2^target and P = 2^product_limit:

    b{i}.ff{1,2}.up     2^min(0, floor(log2(P / input_max of the down projection))): only ever
                        below 1, a guard that keeps the SwiGLU product under P
    b{i}.ff{1,2}.down   2^max(0, floor(log2(T / (bound * up scale))))
    b{i}.att.o          2^max(0, floor(log2(T / bound)))
    b{i}.conv.pw2       2^max(0, floor(log2(T / bound)))
    sub.linear          2^max(0, floor(log2(T / bound))): the encoder's `sub_scale`

So every scaled layer's worst partial sum lies in (T / 2, T], a factor 65,504 / T below
float16's limit on the clips measured. The scales are exact rewrites: only the margin against
overflow depends on the clips, not the function.

For two kinds of values the margin does not depend on the clips either (`certain`): the SwiGLU
products and the worst partial sums of the attention's output projections have upper limits
that follow from the weights alone and hold for every input, because every sub-module reads
the stream through an RMSNorm. The command prints how far the scaled limits stay below 65,504;
for the down projections, the pointwise convolutions and the subsampler there is no such limit
here, only the measured ranges.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass

import numpy as np

from ctk import common  # before torch / transformers: points HF_HOME at the local cache
from ctk import recipes

#: Defaults of the rule: worst partial sums near 2^10 (64 times below float16's limit of
#: 65,504), SwiGLU products below 2^13 (8 times below). The target is not higher because on
#: the Neural Engine 2B's encoder error is the same from 2^10 to 2^14 (the scaled layers'
#: error is then below everything else's), while audio unlike the clips (digital silence,
#: very quiet noise, a click) makes the worst partial sums of the first blocks up to 4 times
#: larger: docs/compression.md, "2B on the Neural Engine".
TARGET = 10
PRODUCT_LIMIT = 13
#: The name `measure` and `choose` give the subsampler's linear layer.
SUBSAMPLER = "sub.linear"


@dataclass
class Range:
    """What `measure` records for one layer, over all clips."""

    bound: float = 0.0
    input_max: float = 0.0
    square_sum: float = 0.0
    count: int = 0

    @property
    def output_rms(self) -> float:
        return math.sqrt(self.square_sum / self.count) if self.count else 0.0


def scalable_layers(encoder) -> dict[str, object]:
    """The layers of an `AudioEncoder` that can be scaled, by name: `sub.linear` and every name
    of `ctk.encoder.layer_scale_names`, each with its module."""
    layers = {SUBSAMPLER: encoder.subsampler.linear}
    for index, block in enumerate(encoder.blocks):
        layers[f"b{index}.ff1.up"] = block.feed_forward1.up
        layers[f"b{index}.ff1.down"] = block.feed_forward1.down
        layers[f"b{index}.att.o"] = block.attention.o_proj
        layers[f"b{index}.conv.pw2"] = block.convolution.pointwise2
        layers[f"b{index}.ff2.up"] = block.feed_forward2.up
        layers[f"b{index}.ff2.down"] = block.feed_forward2.down
    return layers


def measure(encoder, clips) -> dict[str, Range]:
    """Value ranges of every scalable layer of `encoder` over `clips`.

    Args:
        encoder: an `AudioEncoder` built without scales (the plain float32 function), in eval mode.
        clips: float32 arrays [n, 128], the valid features of each clip.
    """
    import torch
    import torch.nn.functional as F

    from ctk.encoder import pad_features

    ranges = {name: Range() for name in scalable_layers(encoder)}
    valid = {"frames": 0}

    def hook(name: str):
        def record(module, inputs, output) -> None:
            (x,) = inputs
            entry = ranges[name]
            weight, bias = module.weight, module.bias
            if weight.dim() == 3:  # a convolution of kernel size 1 over [B, C, S]
                sums = F.conv1d(x.abs(), weight.abs(), None if bias is None else bias.abs())
                rows = output[:, :, : valid["frames"]]
            else:  # a linear layer over [B, S, C]
                sums = F.linear(x.abs(), weight.abs(), None if bias is None else bias.abs())
                rows = output[:, : valid["frames"]]
            entry.bound = max(entry.bound, float(sums.max()))
            entry.input_max = max(entry.input_max, float(x.abs().max()))
            entry.square_sum += float((rows.double() ** 2).sum())
            entry.count += rows.numel()

        return record

    handles = [module.register_forward_hook(hook(name)) for name, module in scalable_layers(encoder).items()]
    try:
        with torch.no_grad():
            for features in clips:
                valid["frames"] = common.encoder_frames(features.shape[0])
                input_features, feature_mask = pad_features(features)
                encoder(torch.from_numpy(input_features), torch.from_numpy(feature_mask))
    finally:
        for handle in handles:
            handle.remove()
    return ranges


def _exponent(limit: float, value: float) -> int:
    """The largest e with value * 2^e <= limit."""
    return math.floor(math.log2(limit / value))


def choose(ranges: dict[str, Range], target: int = TARGET, product_limit: int = PRODUCT_LIMIT) -> tuple[dict[str, float], float]:
    """The scales the rule of the module docstring gives for measured `ranges`.

    Returns `layer_scales` (layer name -> power of two, the layers at 1 left out) for
    `AudioEncoder(layer_scales=...)`, and `sub_scale`.
    """
    limit, product = 2.0**target, 2.0**product_limit
    scales: dict[str, float] = {}
    for name, entry in ranges.items():
        if name == SUBSAMPLER or name.endswith(".up"):
            continue
        up = 0
        if name.endswith(".down"):
            up = min(0, _exponent(product, entry.input_max))
            if up:
                scales[name[: -len("down")] + "up"] = 2.0**up
        exponent = max(0, _exponent(limit, entry.bound * 2.0**up))
        if exponent:
            scales[name] = 2.0**exponent
    # In graph order, whatever order the ranges came in.
    order = {name: position for position, name in enumerate(ranges)}
    scales = dict(sorted(scales.items(), key=lambda item: order[item[0]]))
    return scales, 2.0 ** max(0, _exponent(limit, ranges[SUBSAMPLER].bound))


def headroom(ranges: dict[str, Range], layer_scales: dict[str, float], sub_scale: float) -> dict[str, float]:
    """How far below float16's largest value (65,504) the scaled layers stay on measured `ranges`.

    Returns, per layer kind (`ff.up` for the SwiGLU product, `ff.down`, `att.o`, `conv.pw2`,
    `sub.linear`), the smallest ratio of 65,504 to the scaled worst partial sum (for `ff.up`: to
    the scaled product). A ratio below 1 is an overflow.
    """
    largest = float(np.finfo(np.float16).max)
    out: dict[str, float] = {}

    def note(kind: str, value: float) -> None:
        out[kind] = min(out.get(kind, math.inf), largest / value)

    for name, entry in ranges.items():
        if name == SUBSAMPLER:
            note(SUBSAMPLER, entry.bound * sub_scale)
        elif name.endswith(".up"):
            note("ff.up.partial_sum", entry.bound * layer_scales.get(name, 1.0))
        elif name.endswith(".down"):
            up = layer_scales.get(name[: -len("down")] + "up", 1.0)
            note("ff.up", entry.input_max * up)
            note("ff.down", entry.bound * up * layer_scales.get(name, 1.0))
        else:
            note(name.split(".", 1)[1], entry.bound * layer_scales.get(name, 1.0))
    return out


def certain(encoder) -> dict[str, float]:
    """Upper limits that hold for every input, from the weights alone, where one can be had.

    A sub-module reads the residual stream through an RMSNorm, so its input is `weight * n`
    with `|n| <= sqrt(D)`, whatever the stream holds. From that, per block:

        b{i}.ff{1,2}.product   the SwiGLU product `silu(gate) * up` of a channel. With a and c the
                               channel's gate and up rows times the norm's weight:
                               D (|a| |c| + |a . c|) / 2 + sqrt(D) (|gate bias| |c| + |up bias| |a|)
                               + |gate bias| |up bias|. The first term is the largest value of
                               (a . n)(c . n), or of its negative, on the sphere; |silu(g)| <= |g|.
                               The largest over the channels is returned.
        b{i}.att.o             the worst partial sum of the attention's output projection. A
                               head's context is a convex combination of that head's value
                               vectors, each at most sqrt(D) sigma_h long (sigma_h: the largest
                               singular value of the head's value rows times the norm's weight),
                               so by Cauchy-Schwarz a row's sum of |context * weight| is at most
                               sum_h (sqrt(D) sigma_h + |value bias_h|) |row, head h| + |bias|.
                               The largest over the rows is returned.

    `encoder` is an `AudioEncoder` built without scales. A limit is reached only by a stream
    that points exactly along the worst direction, so it is not a prediction: on the bundled
    clips 2B's products reach 1/3 to 1/175 of theirs, its attention sums 1/5 to 1/17. There is
    no limit here for the down projections, the pointwise convolutions and the subsampler's
    linear layer; for those only the measured ranges exist.
    """
    import torch

    limits: dict[str, float] = {}

    def magnitude(bias, like):
        return torch.zeros(like.shape[0], dtype=torch.float64) if bias is None else bias.detach().double().abs()

    for index, block in enumerate(encoder.blocks):
        feed_forwards = (("ff1", block.norm_feed_forward1, block.feed_forward1),
                         ("ff2", block.norm_feed_forward2, block.feed_forward2))
        for name, norm, module in feed_forwards:
            gain = norm.weight.detach().double()
            a = module.gate.weight.detach().double() * gain
            c = module.up.weight.detach().double() * gain
            gate_bias, up_bias = magnitude(module.gate.bias, a), magnitude(module.up.bias, c)
            width = a.shape[1]
            a_norm, c_norm = a.norm(dim=1), c.norm(dim=1)
            limit = (width * (a_norm * c_norm + (a * c).sum(dim=1).abs()) / 2
                     + math.sqrt(width) * (gate_bias * c_norm + up_bias * a_norm) + gate_bias * up_bias)
            limits[f"b{index}.{name}.product"] = float(limit.max())
        attention = block.attention
        heads = (attention.num_heads, attention.head_dim)
        value = attention.v_proj.weight.detach().double() * block.norm_attention.weight.detach().double()
        sigma = torch.linalg.matrix_norm(value.unflatten(0, heads), ord=2)
        length = math.sqrt(value.shape[1]) * sigma + magnitude(attention.v_proj.bias, value).unflatten(0, heads).norm(dim=1)
        output = attention.o_proj.weight.detach().double()
        limit = (output.unflatten(1, heads).norm(dim=2) * length).sum(dim=1) + magnitude(attention.o_proj.bias, output)
        limits[f"b{index}.att.o"] = float(limit.max())
    return limits


def certain_room(limits: dict[str, float], layer_scales: dict[str, float]) -> dict[str, tuple[float, str]]:
    """How far below float16's largest value the scaled limits of `certain` stay: per kind
    (`ff.up` for the SwiGLU products, `att.o`), the smallest ratio of 65,504 to a scaled limit
    and its layer. A ratio above 1 means that no input can overflow there."""
    largest = float(np.finfo(np.float16).max)
    out: dict[str, tuple[float, str]] = {}
    for name, limit in limits.items():
        if name.endswith(".product"):
            kind, scale = "ff.up", layer_scales.get(name[: -len("product")] + "up", 1.0)
        else:
            kind, scale = "att.o", layer_scales.get(name, 1.0)
        ratio = largest / (limit * scale)
        if kind not in out or ratio < out[kind][0]:
            out[kind] = (ratio, name)
    return out


def print_report(ranges: dict[str, Range], layer_scales: dict[str, float], sub_scale: float, table: dict) -> None:
    print(f"sub.linear: bound {ranges[SUBSAMPLER].bound:.2f}, output RMS {ranges[SUBSAMPLER].output_rms:.4f} -> sub_scale {sub_scale:g}")
    print("\n| block | " + " | ".join(f"{kind}: bound, RMS, 2^e" for kind in recipes.LAYER_SCALE_KINDS) + " | largest product, ff1 / ff2 |")
    print("| --- |" + " --- |" * (len(recipes.LAYER_SCALE_KINDS) + 1))
    blocks = len(next(iter(table.values())))
    for index in range(blocks):
        cells = []
        for kind in recipes.LAYER_SCALE_KINDS:
            entry = ranges[f"b{index}.{kind}"]
            cells.append(f"{entry.bound:.1f}, {entry.output_rms:.3f}, {table[kind][index]:+d}")
        products = " / ".join(f"{ranges[f'b{index}.{ff}.down'].input_max:.0f}" for ff in ("ff1", "ff2"))
        print(f"| {index} | " + " | ".join(cells) + f" | {products} |")
    print("\nSmallest ratio of 65,504 to a scaled worst partial sum (to the scaled product for ff.up), by kind:")
    for kind, ratio in headroom(ranges, layer_scales, sub_scale).items():
        print(f"  {kind}: {ratio:.1f}")
    print("\nFor ctk.recipes.LAYER_SCALE_EXPONENTS (exponents of two per block):")
    for kind in recipes.LAYER_SCALE_KINDS:
        print(f'    "{kind}": ({", ".join(str(e) for e in table[kind])}),')


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ctk.layer_scales", description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, choices=sorted(common.MODELS))
    parser.add_argument("--target", type=int, default=TARGET, help="worst partial sums are brought near 2^TARGET")
    parser.add_argument("--product-limit", type=int, default=PRODUCT_LIMIT, help="SwiGLU products are kept under 2^LIMIT")
    parser.add_argument("--clips", type=int, help="only the first N bundled clips")
    parser.add_argument("--json", metavar="FILE", help="write the scales and the measured ranges here")
    parser.add_argument("--check", metavar="NAME", help="compare with this table of ctk.recipes.LAYER_SCALE_EXPONENTS; exit 1 if it differs")
    parser.add_argument("--certain", action="store_true",
                        help="exit 1 if a limit that holds for every input (SwiGLU products, attention output projections) "
                             "is above float16's largest value with the scales chosen, or with the table of --check")
    args = parser.parse_args(argv)

    from ctk.encoder import AudioEncoder
    from ctk.export_encoder import OUTPUT_NAME, load_clips

    clips = load_clips(args.model, [OUTPUT_NAME], args.clips)
    _, reference, _ = common.load_reference(args.model)
    encoder = AudioEncoder(reference.model.encoder).eval()
    ranges = measure(encoder, [clip.features for clip in clips])
    layer_scales, sub_scale = choose(ranges, args.target, args.product_limit)
    table = recipes.layer_scale_exponents(layer_scales, len(encoder.blocks))
    print(f"{common.short_name(args.model)}: {len(clips)} clips; target 2^{args.target}, product limit 2^{args.product_limit}\n")
    print_report(ranges, layer_scales, sub_scale, table)
    limits = certain(encoder)
    judged = recipes.layer_scales(args.check) if args.check else layer_scales
    room = certain_room(limits, judged)
    print("\nLimits that hold for every input, from the weights alone" + (f", with the table {args.check}" if args.check else "")
          + ": smallest ratio of 65,504 to a scaled limit:")
    names = {"ff.up": "SwiGLU products", "att.o": "attention output projections"}
    for kind, (ratio, layer) in room.items():
        print(f"  {names[kind]}: {ratio:.2f} ({layer}; limit {limits[layer]:,.0f}, measured "
              + (f"{ranges[layer[: -len('product')] + 'down'].input_max:,.0f}" if kind == "ff.up" else f"{ranges[layer].bound:,.1f}") + ")")
    largest = float(np.finfo(np.float16).max)
    passed = [layer for layer, limit in limits.items()
              if limit * judged.get(layer[: -len("product")] + "up" if layer.endswith(".product") else layer, 1.0) > largest]
    without = [layer for layer, limit in limits.items() if limit > largest]
    print(f"  above 65,504 as scaled: {', '.join(passed) or 'none'}; without any scale: {', '.join(without) or 'none'}")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as file:
            json.dump({"model": common.short_name(args.model), "clips": [clip.sample_id for clip in clips],
                       "target": args.target, "product_limit": args.product_limit,
                       "layer_scales": layer_scales, "sub_scale": sub_scale, "limits": limits,
                       "ranges": {name: {**asdict(entry), "output_rms": entry.output_rms} for name, entry in ranges.items()}},
                      file, indent=1)
            file.write("\n")
    if args.check:
        expected = recipes.LAYER_SCALE_EXPONENTS[args.check]
        different = [f"{kind}[{index}]: recipe {expected[kind][index]}, measured {table[kind][index]}"
                     for kind in recipes.LAYER_SCALE_KINDS for index in range(len(table[kind]))
                     if expected[kind][index] != table[kind][index]]
        print(f"\n{args.check}: " + ("the recipe's table is what these clips give" if not different
                                   else f"{len(different)} entries differ: " + "; ".join(different[:8])))
        if different:
            return 1
    return 1 if args.certain and passed else 0


if __name__ == "__main__":
    sys.exit(main())
