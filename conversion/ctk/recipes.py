"""The default export recipe per model and precision, and the compute units written to
`config.json` (docs/model-contract.md, section 6, `runtime`).

`python -m ctk.export_encoder --model M --precision P` and `python -m ctk.export_decoder`
build with these settings unless a flag overrides one. Every encoder and decoder option
here is an exact rewrite (the same function in float32; see `ctk.encoder` and
`ctk.decoder`), chosen for its float16 error on Core ML. float32 builds use none of them:
they stay the plain reference function.

Evidence for every value: docs/encoder-export.md and docs/decoder-export.md; for the compressed
variants and the Neural Engine recipe of 2B, docs/compression.md.
"""

from __future__ import annotations

from copy import deepcopy

from ctk.common import PROJECT_NAME

#: Encoder options (`ctk.encoder.AudioEncoder`): norm, activation, the uniform scales, and the
#: per-layer scales (`layer_scales`: layer name -> power of two, or None).
PLAIN_ENCODER = {"norm": "plain", "activation": "native", "ffn_scale": 1.0, "qk_scale": 1.0, "sub_scale": 1.0,
                 "layer_scales": None}

ENCODER_RECIPES: dict[tuple[str, str], dict] = {
    ("nano", "fp32"): PLAIN_ENCODER,
    ("2b", "fp32"): PLAIN_ENCODER,
    # q/k weights x256 (absorbed by the per-head norms) and SiLU / sigmoid from exp
    # ("exact", the reference function, no Neural Engine silu / sigmoid op): Neural Engine
    # encoder error median 0.063 -> 0.012, GPU unchanged (0.002), and the only Neural Engine
    # setting without a token difference beyond the 0.0006 near-tie. sub_scale 128 lowers
    # the Neural Engine error further (0.008) but flipped a 0.031 near-tie in the all-Neural
    # Engine run, so it is off by default (docs/encoder-export.md).
    ("nano", "fp16"): {"norm": "plain", "activation": "exact", "ffn_scale": 1.0, "qk_scale": 256.0, "sub_scale": 1.0,
                       "layer_scales": None},
    # As Nano, plus the feed-forward x1/32 guard against float16 partial-sum overflow
    # (SwiGLU products up to 29,364): docs/encoder-export.md.
    ("2b", "fp16"): {"norm": "plain", "activation": "exact", "ffn_scale": 32.0, "qk_scale": 256.0, "sub_scale": 1.0,
                     "layer_scales": None},
}

#: The matrix products of an encoder block that can run at a scale of their own, in graph order
#: (`ctk.encoder.BLOCK_SCALE_NAMES`): the up and down projections of the two feed-forwards, the
#: attention's output projection, the convolution module's second pointwise convolution.
LAYER_SCALE_KINDS = ("ff1.up", "ff1.down", "att.o", "conv.pw2", "ff2.up", "ff2.down")

#: Per-layer scales by name: for each kind of `LAYER_SCALE_KINDS`, the exponent of two of every
#: block (0: the layer runs as it is). `layer_scales(NAME)` gives them as `AudioEncoder` takes them.
LAYER_SCALE_EXPONENTS: dict[str, dict[str, tuple[int, ...]]] = {
    # 2B for the Neural Engine, which computes a matrix product with an absolute error that does
    # not depend on the size of the values (about 4.5e-4 for a feed-forward's down projection).
    # Each layer that writes into the residual stream runs so much larger that its worst partial
    # sum, over the 28 bundled clips, lies between 2^9 and 2^10, 64 times below float16's limit;
    # the one feed-forward whose SwiGLU product nears that limit by itself (block 45: 29,364) runs
    # 4 times smaller. Not larger than 2^10: the Neural Engine's error is the same from 2^10 to
    # 2^14, and near-silent audio enlarges the sums of the first blocks up to 4 times.
    # `python -m ctk.layer_scales --model 2b --check 2b-ne` measures the ranges and compares;
    # docs/compression.md, "2B on the Neural Engine", has the evidence.
    "2b-ne": {
        "ff1.up": (
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0, 0,
        ),
        "ff1.down": (
            6, 5, 3, 1, 1, 1, 2, 0, 0, 2, 0, 1, 0, 2, 2, 2,
            2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2,
            2, 2, 3, 2, 1, 4, 4, 4, 4, 4, 4, 4, 3, 0, 3, 3,
        ),
        "att.o": (
            7, 7, 5, 5, 6, 6, 6, 6, 7, 6, 6, 5, 5, 6, 6, 7,
            7, 6, 5, 6, 6, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
            6, 6, 6, 5, 3, 7, 7, 6, 6, 6, 7, 6, 6, 7, 6, 5,
        ),
        "conv.pw2": (
            5, 5, 4, 3, 3, 4, 4, 4, 4, 4, 4, 3, 4, 4, 4, 4,
            4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
            3, 4, 3, 3, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5,
        ),
        "ff2.up": (
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        ),
        "ff2.down": (
            6, 4, 2, 2, 2, 0, 0, 2, 2, 2, 0, 2, 2, 2, 2, 2,
            2, 2, 1, 2, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 3,
            3, 3, 2, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3,
        ),
    },
}

#: Float16 encoder recipes beside the default one, by (model, precision, name). `python -m
#: ctk.export_encoder --model M --precision P --recipe NAME` builds the variant `M-P-NAME`;
#: `layer_scales` names a table of `LAYER_SCALE_EXPONENTS`.
NAMED_ENCODER_RECIPES: dict[tuple[str, str, str], dict] = {
    # 2B for the Neural Engine. The default 2B recipe divides every feed-forward's up projection
    # by 32, a guard against overflow in block 45; that makes every feed-forward's output 32 times
    # smaller in front of the Neural Engine's fixed absolute error, which is then 3% to 26% of what
    # the feed-forwards of the first blocks write (encoder error 0.45 on the Neural Engine). Here
    # the guard is kept for block 45 alone, and the layers with small outputs run larger: the
    # subsampler's linear layer 128 times, the others by the table.
    ("2b", "fp16", "ne"): {"norm": "plain", "activation": "exact", "ffn_scale": 1.0, "qk_scale": 256.0, "sub_scale": 128.0,
                           "layer_scales": "2b-ne"},
}

#: Decoder options (`ctk.decoder`): ne_rewrite (q/k weights scaled, SiLU from exp).
DECODER_RECIPES: dict[tuple[str, str], dict] = {
    ("nano", "fp32"): {"ne_rewrite": False},
    ("2b", "fp32"): {"ne_rewrite": False},
    ("nano", "fp16"): {"ne_rewrite": True},
    ("2b", "fp16"): {"ne_rewrite": True},
}

#: `config.json` "runtime": compute units per platform for encoder, crosskv, decoder
#: (`cpu`, `gpu`, `ne`, `all`). macOS values are measured with `ctk-parity` (token parity
#: first, then speed).
#:
#: iOS values never name the GPU: Core ML's GPU path needs more address space than an iPhone
#: app has and stops the app when it runs out (found on an iPhone 16 Pro Max with iOS 27.3,
#: docs/benchmarks.md, "On an iPhone"). The variants published on 2026-12-11 were built
#: before that and name the GPU for three of the four; the Swift runtime does not follow a
#: `gpu` or `all` for iOS, whatever a config says. Speed on iOS is not measured yet.
RUNTIME: dict[tuple[str, str], dict] = {
    # float32 cannot run on the Neural Engine. macOS: 57/57 token-equal with these units
    # (docs/swift-runtime.md, docs/compression.md); iOS: the CPU, the only place left.
    ("nano", "fp32"): {
        "macos": {"encoder": "gpu", "crosskv": "gpu", "decoder": "cpu"},
        "ios": {"encoder": "cpu", "crosskv": "cpu", "decoder": "cpu"},
    },
    ("2b", "fp32"): {
        "macos": {"encoder": "gpu", "crosskv": "gpu", "decoder": "cpu"},
        "ios": {"encoder": "cpu", "crosskv": "cpu", "decoder": "cpu"},
    },
    # macOS measured (docs/encoder-export.md): encoder on the GPU, CrossKV and decoder
    # on the Neural Engine: 56/57 token-equal, the miss being the 0.0006 near-tie; the
    # decoder on the CPU flips a second near-tie (0.034). iOS: everything on the Neural
    # Engine, which gave 56/57 on the Mac and loads and transcribes on an iPhone 16 Pro Max.
    ("nano", "fp16"): {
        "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
        "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
    },
    # macOS measured: 57/57 (docs/swift-runtime.md). The Neural Engine does not take the 3.7 GB
    # float16 encoder (Core ML then runs it on the CPU), and the GPU is not usable on iOS, so
    # this variant is not suited to phones; `ne` is what is left to name.
    ("2b", "fp16"): {
        "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
        "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
    },
}

UNIT_NAMES = ("cpu", "gpu", "ne", "all")

#: Format 2 (`ctk.windows`), macOS: the encoder windows that run on the Neural Engine where the variant's
#: other windows run on the GPU, written to `runtime.macos` as `encoder_<frames>`. Measured on an M5 Pro with
#: the 8-bit Nano encoder inside the runtime (median per window, GPU against Neural Engine): 512 frames
#: 11.2 ms against 6.4; 1024 frames 12.3 to 21.7 against 13.2; 1536 frames 14.6 against 22.2; 2560 frames 19.8
#: against 38.2. The GPU slows down while it idles through the decoding of the chunk before (the decoder runs
#: on the Neural Engine, which so stays busy), which is what moves its 1024-frame time: 12.3 ms after a short
#: text, 21.7 ms after a long one. docs/windows.md.
MACOS_NEURAL_ENGINE_WINDOWS = (512, 1024)

#: The windows a Mac loads when the long ones run on the GPU, by model; a model not named loads all.
#:
#: Nano: two windows on the GPU, not five. A window on the GPU costs memory in the app (the first about 240 MB
#: with the 8-bit Nano, each further one 50 to 110 MB), and the GPU's time grows slowly with the window (19 ms at
#: 2048 frames, 28 ms at 3500), so the windows between gain little. Measured over three evaluation sets, 8-bit
#: Nano on an M5 Pro, a call per file: 172 to 209 times real time and 411 MB with these four windows, 174 to 213
#: and 647 MB with all seven. With every window on the Neural Engine (what
#: `Transcriber.Configuration.lowMemory` loads, and what iOS runs): 168 to 194, 69 MB, and there all seven are
#: loaded: its time grows with the window (6 ms at 512 frames, 57 ms at 3500).
#:
#: 2B: all seven. Its time on the GPU grows faster with the window (48, 55, 67, 86, 96, 104 and 120 ms from 512 to
#: 3500 frames, 8-bit), and further windows cost it no memory that shows beside its 2.2 to 2.4 GB: 95 to 96 times
#: real time on Earnings-22 and 85 to 87 on Monsoon with seven windows, 88 to 92 and 82 with four.
MACOS_GPU_ENCODER_WINDOWS = {"nano": (512, 1024, 2048, 3500)}


#: The variants whose encoder computes correctly on a Mac's Neural Engine, so that its short windows may run
#: there. Not the float16 2B variants (the Neural Engine does not take their 3.7 GB of weights) and not
#: `2b-8bit` (its encoder's output there is wrong: `COMPRESSED_VARIANTS`); `2b-8bit-ne` is the 2B built for it.
MACOS_NEURAL_ENGINE_ENCODERS = ("nano-fp16", "nano-8bit", "2b-8bit-ne")


#: iOS loads what version 0.1 loads, the full window and the largest decoder size, until further functions are
#: measured on a phone. There an app's memory includes the models the Neural Engine runs (0.8 GB for the 8-bit
#: Nano of version 0.1 and 2.6 GB for the 8-bit 2B on an iPhone 16 Pro Max, which gives an app about 3.5 GB), and
#: whether two functions of one package share their weights there is not known: if not, seven windows of the 8-bit
#: Nano are 2.6 GB. The Swift runtime also asks for the room before each further piece (`MemoryRoom`), so a config
#: that names more is safe to try on a device. Set to False once that is measured.
IOS_LOADS_THE_FULL_SIZES_ONLY = True


def window_runtime(runtime: dict, windows: tuple[int, ...] | list[int], variant: str,
                   cross_frames: tuple[int, ...] | list[int] | None = None) -> dict:
    """`runtime` of the format-2 variant `variant`: without CrossKV, and on macOS, when the encoder is on the GPU,
    with the short windows on the Neural Engine (`MACOS_NEURAL_ENGINE_WINDOWS`, for a variant of
    `MACOS_NEURAL_ENGINE_ENCODERS`) and the windows to load named where the model has a list
    (`MACOS_GPU_ENCODER_WINDOWS`). On iOS the windows and, given `cross_frames`, the decoder sizes to load are
    named (`IOS_LOADS_THE_FULL_SIZES_ONLY`)."""
    out = deepcopy(runtime)
    for units in out.values():
        units.pop("crosskv", None)
    ios = out.get("ios")
    if ios and IOS_LOADS_THE_FULL_SIZES_ONLY:
        ios["windows"] = str(windows[-1])
        if cross_frames:
            ios["decoder_sizes"] = str(cross_frames[-1])
    macos = out.get("macos")
    if macos and macos.get("encoder") == "gpu":
        if variant in MACOS_NEURAL_ENGINE_ENCODERS:
            for frames in windows:
                if frames in MACOS_NEURAL_ENGINE_WINDOWS:
                    macos[f"encoder_{frames}"] = "ne"
        chosen = MACOS_GPU_ENCODER_WINDOWS.get(variant.split("-")[0])
        loaded = [frames for frames in windows if chosen is None or frames in chosen or frames == windows[-1]]
        if len(loaded) < len(windows):
            macos["windows"] = ",".join(str(frames) for frames in loaded)
    return out

#: 8-bit lookup tables (k-means), one table of 256 float16 values per 16 output channels, for
#: every weight of a matrix product: linear layers, pointwise convolutions and the embedding
#: (which is also the output head). The depthwise convolutions stay float16 (16 x 9 weights
#: with a table of 256 values would be larger), and so do the rotary tables, which are never
#: compressed. Weight error 0.57% relative RMS in every layer, against 0.81% (and up to 2.4%
#: in the feed-forward down projections of blocks 19 to 23) for 8-bit linear quantization per
#: channel: docs/compression.md.
LOOKUP_8 = {"method": "palettize", "bits": 8, "group_size": 16, "categories": ["linear", "pointwise", "conv", "embedding"]}

#: Variants made by compressing the weights of a built float16 variant (`python -m ctk.compress
#: --variant NAME`). Per variant: the float16 variant it starts from (`float16_variant` reads
#: its name: a default recipe, or a named one such as 2b-fp16-ne), the settings of each of
#: the three models (the fields of `ctk.compress.Settings`; None leaves a model in float16),
#: and the `runtime` written to its `config.json`. Evidence for every value: docs/compression.md.
COMPRESSED_VARIANTS: dict[str, dict] = {
    # Nano with 8-bit lookup tables: 0.46 GB instead of 0.89 GB. The subsampler (one linear layer
    # and two pointwise convolutions, 0.9% of the encoder's weights) stays float16: it is where
    # weight error costs most (6-bit tables there alone give two thirds of the whole 6-bit
    # encoder error), and keeping it lowers the 8-bit encoder error a little for 3 MB.
    # Quick tier: no set worse than nano-fp16 on either setting; 97.9% (all on the Neural Engine)
    # and 98.5% (encoder on the GPU) of utterances with the original's tokens, against 98.7% and
    # 99.4% for nano-fp16. macOS as nano-fp16: the encoder on the GPU has the lower encoder
    # error and is the fastest setting measured (137 times real time, against 117 with all three
    # on the Neural Engine). iOS: the Neural Engine, as for every float16 variant.
    "nano-8bit": {
        "source": "nano-fp16",
        "models": {"encoder": {**LOOKUP_8, "keep": ["^subsampler"]}, "crosskv": LOOKUP_8, "decoder": LOOKUP_8},
        "runtime": {
            "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
            "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
        },
    },
    # 2B with 8-bit lookup tables: 2.2 GB instead of 4.26 GB. The float16 subsampler matters far
    # more here than for Nano: its three weights alone, at 8 bits, give the encoder error of the
    # build with every weight compressed (0.082 against 0.074, median over the parity clips);
    # left in float16 the error is 0.031. Quick tier, encoder on the GPU: no set worse than
    # 2b-fp16, 99.0% of utterances with the original's tokens (2b-fp16: 99.8%), every flip at a
    # gap below 0.06. macOS as 2b-fp16.
    # iOS: unlike the float16 encoder, this one fits the Neural Engine (all 5,965 operations
    # placed there, 214 ms per window on an M5 Pro), but its output there is wrong: encoder
    # error 0.45 (median) and 33 of 57 parity cases with the reference's tokens. So the encoder
    # is sent to the CPU, where it is right (53 of 57, the differences at margins below 0.06)
    # and slow (0.6 s per window on the Mac). Nothing of this is measured on a phone.
    "2b-8bit": {
        "source": "2b-fp16",
        "models": {"encoder": {**LOOKUP_8, "keep": ["^subsampler"]}, "crosskv": LOOKUP_8, "decoder": LOOKUP_8},
        "runtime": {
            "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
            "ios": {"encoder": "cpu", "crosskv": "ne", "decoder": "ne"},
        },
    },
    # 2B with 8-bit lookup tables for the Neural Engine: as 2b-8bit, but made from the float16
    # variant 2b-fp16-ne (NAMED_ENCODER_RECIPES), whose encoder runs its matrix products at scales
    # chosen for the Neural Engine. CrossKV and the decoder are those of 2b-8bit; the encoder is
    # the same function with the same 8-bit storage, so the size is the same. iOS: all three
    # models on the Neural Engine, which is what the variant is for. macOS as 2b-8bit: the GPU
    # runs the encoder twice as fast as the Neural Engine. Evidence: docs/compression.md, "2B on
    # the Neural Engine". Nothing of this is measured on a phone.
    "2b-8bit-ne": {
        "source": "2b-fp16-ne",
        "models": {"encoder": {**LOOKUP_8, "keep": ["^subsampler"]}, "crosskv": LOOKUP_8, "decoder": LOOKUP_8},
        "runtime": {
            "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
            "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
        },
    },
}


def compressed_variant(name: str) -> dict:
    """The recipe of a compressed variant: `source`, `models` (encoder, crosskv, decoder), `runtime`."""
    try:
        return deepcopy(COMPRESSED_VARIANTS[name])
    except KeyError:
        known = ", ".join(sorted(COMPRESSED_VARIANTS)) or "none"
        raise ValueError(f"no compressed variant {name!r} (known: {known})") from None


def _get(table: dict, model: str, precision: str) -> dict:
    try:
        return deepcopy(table[(model, precision)])
    except KeyError:
        raise ValueError(f"no recipe for model {model!r}, precision {precision!r}") from None


def encoder_recipe(model: str, precision: str, name: str | None = None) -> dict:
    """The encoder options for `model` ('nano', '2b') and `precision` ('fp32', 'fp16'): the default
    recipe, or with `name` the one of `NAMED_ENCODER_RECIPES`. `layer_scales` comes expanded
    (layer name -> power of two) or is None."""
    if name is None:
        return _get(ENCODER_RECIPES, model, precision)
    try:
        recipe = deepcopy(NAMED_ENCODER_RECIPES[(model, precision, name)])
    except KeyError:
        known = ", ".join(sorted("-".join(key) for key in NAMED_ENCODER_RECIPES)) or "none"
        raise ValueError(f"no encoder recipe {name!r} for model {model!r}, precision {precision!r} (known: {known})") from None
    if isinstance(recipe["layer_scales"], str):
        recipe["layer_scales"] = layer_scales(recipe["layer_scales"])
    return recipe


def variant_name(model: str, precision: str, name: str | None = None) -> str:
    """The name of the variant an export builds: `<model>-<precision>`, with `-<name>` for a named recipe."""
    return f"{model}-{precision}" + (f"-{name}" if name else "")


def float16_variant(variant: str) -> tuple[str, str | None]:
    """The model and the recipe name (None for the default recipe) of a float16 variant name such
    as `nano-fp16` or `2b-fp16-ne`. Raises `ValueError` for any other name or an unknown recipe."""
    model, separator, rest = variant.partition("-fp16")
    name = rest[1:] if rest.startswith("-") else None
    if not separator or (rest and name is None) or name == "":
        raise ValueError(f"{variant!r} is not the name of a float16 variant")
    encoder_recipe(model, "fp16", name)
    return model, name


def layer_scales(name: str) -> dict[str, float]:
    """The table `name` of `LAYER_SCALE_EXPONENTS` as `AudioEncoder(layer_scales=...)` takes it."""
    return layer_scales_from_exponents(LAYER_SCALE_EXPONENTS[name])


def layer_scales_from_exponents(table: dict[str, tuple[int, ...]]) -> dict[str, float]:
    """A table of exponents per kind and block as layer name (`b{i}.<kind>`) -> power of two, in
    graph order, the layers at 1 left out."""
    blocks = len(table[LAYER_SCALE_KINDS[0]])
    return {f"b{index}.{kind}": 2.0 ** table[kind][index]
            for index in range(blocks) for kind in LAYER_SCALE_KINDS if table[kind][index]}


def layer_scale_exponents(scales: dict[str, float], blocks: int) -> dict[str, tuple[int, ...]]:
    """`scales` (layer name -> power of two) as a table of `LAYER_SCALE_EXPONENTS` for `blocks` blocks."""
    import math

    rows = {kind: [0] * blocks for kind in LAYER_SCALE_KINDS}
    for name, scale in scales.items():
        block, kind = name.split(".", 1)
        exponent = math.log2(scale)
        if kind not in rows or exponent != int(exponent):
            raise ValueError(f"{name}: {scale} is not a scale of a known layer")
        rows[kind][int(block[1:])] = int(exponent)
    return {kind: tuple(row) for kind, row in rows.items()}


def decoder_recipe(model: str, precision: str) -> dict:
    """The default decoder options."""
    return _get(DECODER_RECIPES, model, precision)


def runtime(model: str, precision: str) -> dict:
    """The `runtime` field of the variant's `config.json`."""
    return _get(RUNTIME, model, precision)


def resolve(defaults: dict, overrides: dict) -> dict:
    """`defaults` with every override that is not None applied."""
    out = dict(defaults)
    out.update({key: value for key, value in overrides.items() if value is not None})
    return out


#: Model properties every exported package carries (`set_model_properties`).
LICENSE = "Apache-2.0"
AUTHOR = f"Cohere and Cohere Labs (original model); Core ML conversion by the {PROJECT_NAME} project"
MODEL_TITLES = {"nano": "Cohere Transcribe 2 Nano", "2b": "Cohere Transcribe 2"}
PRECISION_NAMES = {"fp32": "float32", "fp16": "float16"}


def set_model_properties(mlmodel, part: str, model: str, precision: str, options: dict) -> None:
    """License, author and a one-line description on a Core ML model, plus its export
    options as user-defined metadata (string values). The one place for all three exports.

    part: e.g. "Audio encoder", "Cross-attention key/value projection", "Text decoder".
    """
    short = model if model in MODEL_TITLES else ("nano" if model.endswith("-nano") else "2b" if model.endswith("2.0") else model)
    mlmodel.license = LICENSE
    mlmodel.author = AUTHOR
    mlmodel.short_description = f"{part} of {MODEL_TITLES.get(short, model)}, {PRECISION_NAMES.get(precision, precision)}"
    mlmodel.user_defined_metadata.update({key: _meta(value) for key, value in options.items()})


def _meta(value) -> str:
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)
