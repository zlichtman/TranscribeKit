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
