"""The default export recipe per model and precision, and the compute units written to
`config.json` (docs/model-contract.md, section 6, `runtime`).

`python -m ctk.export_encoder --model M --precision P` and `python -m ctk.export_decoder`
build with these settings unless a flag overrides one. Every encoder and decoder option
here is an exact rewrite (the same function in float32; see `ctk.encoder` and
`ctk.decoder`), chosen for its float16 error on Core ML. float32 builds use none of them:
they stay the plain reference function.

Evidence for every value: docs/research/11-precision-float16-ane.md ("Chosen recipes") and,
for 2B, docs/2b-rollout.md.
"""

from __future__ import annotations

from copy import deepcopy

from ctk.common import PROJECT_NAME

#: Encoder options (`ctk.encoder.AudioEncoder`): norm, activation, ffn_scale, qk_scale.
PLAIN_ENCODER = {"norm": "plain", "activation": "native", "ffn_scale": 1.0, "qk_scale": 1.0, "sub_scale": 1.0}

ENCODER_RECIPES: dict[tuple[str, str], dict] = {
    ("nano", "fp32"): PLAIN_ENCODER,
    ("2b", "fp32"): PLAIN_ENCODER,
    # q/k weights x256 (absorbed by the per-head norms) and SiLU / sigmoid from exp
    # ("exact", the reference function, no Neural Engine silu / sigmoid op): Neural Engine
    # encoder error median 0.063 -> 0.012, GPU unchanged (0.002), and the only Neural Engine
    # setting without a token difference beyond the 0.0006 near-tie. sub_scale 128 lowers
    # the Neural Engine error further (0.008) but flipped a 0.031 near-tie in the all-Neural
    # Engine run, so it is off by default (report 11).
    ("nano", "fp16"): {"norm": "plain", "activation": "exact", "ffn_scale": 1.0, "qk_scale": 256.0, "sub_scale": 1.0},
    # As Nano, plus the feed-forward x1/32 guard against float16 partial-sum overflow
    # (SwiGLU products up to 29,364): docs/2b-rollout.md.
    ("2b", "fp16"): {"norm": "plain", "activation": "exact", "ffn_scale": 32.0, "qk_scale": 256.0, "sub_scale": 1.0},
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
    # (docs/swift-runtime.md, docs/2b-rollout.md); iOS: the CPU, the only place left.
    ("nano", "fp32"): {
        "macos": {"encoder": "gpu", "crosskv": "gpu", "decoder": "cpu"},
        "ios": {"encoder": "cpu", "crosskv": "cpu", "decoder": "cpu"},
    },
    ("2b", "fp32"): {
        "macos": {"encoder": "gpu", "crosskv": "gpu", "decoder": "cpu"},
        "ios": {"encoder": "cpu", "crosskv": "cpu", "decoder": "cpu"},
    },
    # macOS measured (report 11, "Chosen recipes"): encoder on the GPU, CrossKV and decoder
    # on the Neural Engine: 56/57 token-equal, the miss being the 0.0006 near-tie; the
    # decoder on the CPU flips a second near-tie (0.034). iOS: everything on the Neural
    # Engine, which gave 56/57 on the Mac and loads and transcribes on an iPhone 16 Pro Max.
    ("nano", "fp16"): {
        "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
        "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
    },
    # macOS measured: 57/57 (docs/2b-rollout.md). The Neural Engine does not take the 3.7 GB
    # float16 encoder (Core ML then runs it on the CPU), and the GPU is not usable on iOS, so
    # this variant is not suited to phones; `ne` is what is left to name.
    ("2b", "fp16"): {
        "macos": {"encoder": "gpu", "crosskv": "ne", "decoder": "ne"},
        "ios": {"encoder": "ne", "crosskv": "ne", "decoder": "ne"},
    },
}

UNIT_NAMES = ("cpu", "gpu", "ne", "all")

#: 8-bit lookup tables (k-means), one table of 256 float16 values per 16 output channels, for
#: every weight of a matrix product: linear layers, pointwise convolutions and the embedding
#: (which is also the output head). The depthwise convolutions stay float16 (16 x 9 weights
#: with a table of 256 values would be larger), and so do the rotary tables, which are never
#: compressed. Weight error 0.57% relative RMS in every layer, against 0.81% (and up to 2.4%
#: in the feed-forward down projections of blocks 19 to 23) for 8-bit linear quantization per
#: channel: docs/compression.md.
LOOKUP_8 = {"method": "palettize", "bits": 8, "group_size": 16, "categories": ["linear", "pointwise", "conv", "embedding"]}

#: Variants made by compressing the weights of a built float16 variant (`python -m ctk.compress
#: --variant NAME`). Per variant: the float16 variant it starts from, the settings of each of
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


def encoder_recipe(model: str, precision: str) -> dict:
    """The default encoder options for `model` ('nano', '2b') and `precision` ('fp32', 'fp16')."""
    return _get(ENCODER_RECIPES, model, precision)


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
