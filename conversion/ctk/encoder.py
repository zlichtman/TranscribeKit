"""The audio encoder as our own forward pass over the reference weights.

`AudioEncoder` is built from a loaded `CohereAsrV2Encoder` and computes the same function
with a fixed input size and plain tensor operations that coremltools converts
(docs/model-contract.md, section 2.1). It shares the reference's parameters without copying
them and calls no `transformers` code on the forward path.

Shapes, with `T = 3500` feature frames, `S = encoder_frames(T) = 438` encoder frames, width
`D`, and `H` heads of `D / H` dimensions:

    input_features  [B, T, 128]  log-mel features, frame-major; rows at and after n are 0
    feature_mask    [B, T]       1.0 for the n valid frames, then 0.0 (a prefix mask)
    encoder_output  [B, S, D]    the reference's last_hidden_state; rows at and after
                                 s = encoder_frames(n) are unspecified

Two numerical choices are named and swappable, because they change the intermediate values
(which matters in float16) but not the function: the RMSNorm formula (`RMS_NORMS`) and the
implementation of SiLU and sigmoid (`ACTIVATIONS`).

Conversion notes that shape the code: squares are written `x * x`, because coremltools turns
`x.pow(2)` into the Core ML `pow` op, reported inexact on some Neural Engines; and a constant
divided by a tensor is written `torch.div(const_tensor, x)`, because `c / x` traces to
`reciprocal`, which coremltools converts to `inverse`, which computes `1 / (x + 1e-4)`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ctk.common import MAX_FEATURE_FRAMES, encoder_frames

#: Added to the attention logits of padded keys. Finite, so that float16 (largest value
#: 65504) holds it; large enough that a masked key gets a weight of exactly 0, given that
#: `Attention` bounds the logits themselves (see `MAX_LOGIT`).
MASKED_LOGIT = -1e4

#: Largest absolute attention logit `Attention` accepts (checked in its constructor). A
#: masked key then sits at least `-MASKED_LOGIT - 2 * MAX_LOGIT` below the largest valid
#: logit of its row, far beyond where `exp` underflows to 0 (about 104 in float32, 17 in
#: float16).
MAX_LOGIT = 1e3


def _scalar(value: float, like: Tensor) -> Tensor:
    """`value` as a scalar tensor of `like`'s dtype, so that `torch.div(_scalar(c, y), y)`
    is a true division in the converted graph (see the module docstring)."""
    return torch.full((), value, dtype=like.dtype)


# ---------------------------------------------------------------------------------------
# RMSNorm variants: (x, weight, eps) -> weight * x / sqrt(mean(x^2) + eps) over the last
# dimension. They agree in exact arithmetic and differ in their intermediate values.

RMSNorm = Callable[[Tensor, Tensor, float], Tensor]


def rms_norm_plain(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """The reference formula (`CohereAsrV2RMSNorm`), in the reference's order.

    In float16 the square overflows to infinity once |x| exceeds 255.9, and the residual
    stream of the last blocks reaches about 800 in Nano.
    """
    mean_square = (x * x).mean(-1, keepdim=True)
    return weight * (x * torch.rsqrt(mean_square + eps))


#: Smallest divisor in `rms_norm_maxabs`: a power of two above the smallest normal float16
#: (2^-14), so that it and every constant derived from it below are normal float16 numbers.
_MAXABS_FLOOR = 2.0**-10


def rms_norm_maxabs(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """The same value with every intermediate bounded, whatever the magnitude of `x`.

    Each vector is divided by `scale = max(max|x|, floor)`, so `y = x / scale` lies in
    [-1, 1], and the identity

        x * rsqrt(mean(x^2) + eps) == y * rsqrt(mean(y^2) + eps / scale^2)

    holds for any positive `scale`. The term `eps / scale^2` is computed as `(c * r)^2` with
    `c = sqrt(eps) / floor` (2^-6 for the model's eps of 2^-32, a normal float16) and
    `r = floor / scale` in (0, 1]. If it underflows to 0, nothing is lost: `max|y| = 1`, so
    `mean(y^2) >= 1 / len(y)`. The sum under the square root therefore lies in
    `[1 / len(y), 1 + c^2]`: no overflow, and no division by 0 even for an all-zero vector.
    """
    scale = x.abs().amax(-1, keepdim=True).clamp_min(_MAXABS_FLOOR)
    y = x / scale
    eps_root = (eps**0.5 / _MAXABS_FLOOR) * torch.div(_scalar(_MAXABS_FLOOR, scale), scale)
    mean_square = (y * y).mean(-1, keepdim=True)
    return weight * (y * torch.rsqrt(mean_square + eps_root * eps_root))


#: RMSNorm variants by name; `AudioEncoder(norm=...)` and `--norm` take one of these keys.
RMS_NORMS: dict[str, RMSNorm] = {
    "plain": rms_norm_plain,
    "maxabs": rms_norm_maxabs,
}


# ---------------------------------------------------------------------------------------
# Activation variants: SiLU and sigmoid, the only nonlinearities besides softmax.


@dataclass(frozen=True)
class Activations:
    """One implementation of the encoder's two pointwise nonlinearities."""

    silu: Callable[[Tensor], Tensor]
    sigmoid: Callable[[Tensor], Tensor]


#: Largest argument of `exp` in the "precise" activations: e^11 = 59874.1 fits in float16
#: (largest value 65504), e^12 does not.
_EXP_LIMIT = 11.0


def _one_plus_exp_neg(x: Tensor) -> Tensor:
    """`1 + exp(min(-x, 11))`: `1 + exp(-x)` for x >= -11, bounded below that."""
    return 1.0 + torch.exp(torch.clamp_max(-x, _EXP_LIMIT))


def silu_precise(x: Tensor) -> Tensor:
    """SiLU as `x / (1 + exp(min(-x, 11)))`.

    Equal to `x * sigmoid(x)` for x >= -11. Below that it returns `x / 59875` instead of
    about `x * e^x`: an absolute error under |x| / 59875 (3.3e-4 at x = -20).
    """
    return x / _one_plus_exp_neg(x)


def sigmoid_precise(x: Tensor) -> Tensor:
    """Sigmoid as `1 / (1 + exp(min(-x, 11)))`; below x = -11 it returns 1.67e-5, not ~e^x."""
    return torch.div(_scalar(1.0, x), _one_plus_exp_neg(x))


def sigmoid_exact(x: Tensor) -> Tensor:
    """Sigmoid as `exp(min(x, 0)) / (1 + exp(-|x|))`, equal to `1 / (1 + exp(-x))` for every x.

    For x >= 0 it is `1 / (1 + exp(-x))`; for x < 0 it is `exp(x) / (1 + exp(x))`, the same
    number. Both `exp` arguments are <= 0, so nothing overflows in float16 and, unlike
    `sigmoid_precise`, no clip changes the function (docs/decoder-export.md, Review).
    """
    return torch.exp(torch.clamp_max(x, 0.0)) / (1.0 + torch.exp(-x.abs()))


def silu_exact(x: Tensor) -> Tensor:
    """SiLU as `x * exp(min(x, 0)) / (1 + exp(-|x|))`: `x * sigmoid_exact(x)`, exact in float32."""
    return x * sigmoid_exact(x)


#: Activation variants by name; `AudioEncoder(activation=...)` and `--activation` take one
#: of these keys. "native" converts to the Core ML `silu` and `sigmoid` ops; "precise" to
#: `exp`, `minimum`, `add` and `real_div`, as one existing Neural Engine port does
#: (docs/research/15-existing-ports.md); "exact" to the same kinds of op, written so that
#: it is the reference function (the decoder's `--ne-rewrite` SiLU).
ACTIVATIONS: dict[str, Activations] = {
    "native": Activations(silu=F.silu, sigmoid=torch.sigmoid),
    "precise": Activations(silu=silu_precise, sigmoid=sigmoid_precise),
    "exact": Activations(silu=silu_exact, sigmoid=sigmoid_exact),
}


# ---------------------------------------------------------------------------------------
# The modules.


def _require(condition: bool, what: str) -> None:
    """Refuses a reference whose structure this forward pass does not reproduce."""
    if not condition:
        raise ValueError(f"unsupported reference encoder: {what}")


def _is_power_of_two(scale: float) -> bool:
    """True for 2^k with integer k (positive or negative): scaling by it is exact in binary
    floating point as long as nothing leaves the normal range."""
    mantissa, _ = np.frexp(scale)
    return scale > 0 and mantissa == 0.5


def _scaled_copy(tensor: Tensor | None, scale: float) -> Tensor | None:
    """A frozen copy of `tensor` times `scale`, or `tensor` itself when `scale` is 1."""
    if tensor is None or scale == 1.0:
        return tensor
    return nn.Parameter(tensor.detach() * scale, requires_grad=False)


class Norm(nn.Module):
    """One RMSNorm site: the reference's weight and eps, applied with the chosen variant.

    `input_scale` is the factor by which the caller's input is larger than the reference's
    (a power of two, from scaled projection weights). RMSNorm is invariant to it once eps is
    multiplied by its square: `rms(s * x, eps * s^2) == rms(x, eps)`.
    """

    def __init__(self, reference: nn.Module, variant: RMSNorm, input_scale: float = 1.0):
        super().__init__()
        self.weight = reference.weight
        self.eps = float(reference.variance_epsilon) * input_scale**2
        self.variant = variant

    def forward(self, x: Tensor) -> Tensor:
        return self.variant(x, self.weight, self.eps)


class Subsampler(nn.Module):
    """Three stride-2 convolution stages over (time, mel), then a linear layer to width D.

    The stages map [B, 1, T, 128] to [B, 256, S, 16], which is flattened to [B, S, 256 * 16]
    with the channel as the slower index, as the reference does.
    """

    def __init__(self, reference: nn.Module, activations: Activations, scale: float = 1.0):
        super().__init__()
        # The reference keeps one flat list: a strided convolution opens a stage, a 1x1
        # convolution may follow, and an activation module closes it.
        kinds = "".join("c" if isinstance(layer, nn.Conv2d) else "a" for layer in reference.layers)
        _require(kinds == "ca" + "cca" * ((len(kinds) - 2) // 3), f"layer order {kinds}")
        stages: list[nn.ModuleList] = []
        for layer in reference.layers:
            if not isinstance(layer, nn.Conv2d):
                continue
            if layer.stride != (1, 1):
                # mask[:, ::2] below is the reference's length rule only for this geometry:
                # (n + 2 * 1 - 3) // 2 + 1 = ceil(n / 2).
                _require(
                    layer.stride == (2, 2) and layer.kernel_size == (3, 3) and layer.padding == (1, 1),
                    f"strided convolution {layer}",
                )
                stages.append(nn.ModuleList([layer]))
            else:
                _require(layer.kernel_size == (1, 1), f"convolution {layer}")
                stages[-1].append(layer)
        self.stages = nn.ModuleList(stages)
        # With `scale` (a power of two) the final linear layer runs with its weight and bias
        # times `scale` and its output is multiplied by 1 / `scale`: the same numbers in
        # float32. Its outputs are small (Nano: rms 0.075, max 2), and the Neural Engine's
        # matrix products have an absolute error floor near 2e-4, so a larger output keeps
        # more of their precision (docs/research/11-precision-float16-ane.md, Finding D).
        self.linear_weight = _scaled_copy(reference.linear.weight, scale)
        self.linear_bias = _scaled_copy(reference.linear.bias, scale)
        self.scale = scale
        self.activations = activations

    def forward(self, features: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Returns the residual stream [B, S, D] and the encoder-frame mask [B, S]."""
        x = (features * mask[:, :, None])[:, None]
        for stage in self.stages:
            # A stride-2 stage maps a valid length n to ceil(n / 2); for a prefix mask that
            # is every second element.
            mask = mask[:, ::2]
            for conv in stage:
                # Padded frames are zeroed after every convolution, as in the reference: the
                # bias makes them non-zero, and the next strided convolution reads one frame
                # past the last valid one.
                x = conv(x) * mask[:, None, :, None]
            x = self.activations.silu(x)
        x = F.linear(x.transpose(1, 2).flatten(2), self.linear_weight, self.linear_bias)
        return (x if self.scale == 1.0 else x * (1.0 / self.scale)), mask


class FeedForward(nn.Module):
    """SwiGLU feed-forward: `down(silu(gate(x)) * up(x))`.

    With `scale` (a power of two) it computes `scale * down'(silu(gate(x)) * up'(x))`, where
    `up'` has the up projection's weight and bias divided by `scale` and `down'` has the down
    projection's bias divided by `scale`. Every intermediate after the up projection is then
    `scale` times smaller and the result is the same number, bit for bit in float32. This
    keeps the SwiGLU product and the down projection's partial sums inside float16 on the
    CPU and the Neural Engine, which accumulate in float16 range (2B: products up to about
    29,000 in block 45; docs/research/11-precision-float16-ane.md, Finding E).
    """

    def __init__(self, reference: nn.Module, activations: Activations, scale: float = 1.0):
        super().__init__()
        self.gate: nn.Linear = reference.gate_proj
        self.up_weight = _scaled_copy(reference.up_proj.weight, 1.0 / scale)
        self.up_bias = _scaled_copy(reference.up_proj.bias, 1.0 / scale)
        self.down_weight = reference.down_proj.weight
        self.down_bias = _scaled_copy(reference.down_proj.bias, 1.0 / scale)
        self.scale = scale
        self.activations = activations

    def forward(self, x: Tensor) -> Tensor:
        product = self.activations.silu(self.gate(x)) * F.linear(x, self.up_weight, self.up_bias)
        output = F.linear(product, self.down_weight, self.down_bias)
        return output if self.scale == 1.0 else output * self.scale


def rotate(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotary position embedding of `x` [B, H, S, d], with tables [1, 1, S, d].

    Dimension `i` is paired with dimension `i + d / 2`, as in the reference's `rotate_half`.
    """
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class Attention(nn.Module):
    """Bidirectional self-attention with RMSNorm on each head's queries and keys.

    The norm comes before the rotary embedding, and its weight has one entry per head
    dimension, shared by all heads.

    With `qk_scale` (a power of two) the query and key projection weights are multiplied by
    it and the per-head norms' eps by its square, which leaves the normalized queries and
    keys unchanged. The projections' outputs are small (2B: head RMS down to 1.4e-4), and the
    Neural Engine's matrix products lose small values (docs/research/11-precision-float16-ane.md,
    Finding D).
    """

    def __init__(self, reference: nn.Module, variant: RMSNorm, qk_scale: float = 1.0):
        super().__init__()
        _require(reference.num_key_value_groups == 1, "grouped key/value heads")
        _require(reference.q_proj.bias is None and reference.k_proj.bias is None or qk_scale == 1.0,
                 "query/key bias with a query/key scale")
        self.head_dim: int = reference.head_dim
        self.num_heads = reference.q_proj.out_features // self.head_dim
        self.scaling: float = reference.scaling
        self.q_weight = _scaled_copy(reference.q_proj.weight, qk_scale)
        self.q_bias = reference.q_proj.bias
        self.k_weight = _scaled_copy(reference.k_proj.weight, qk_scale)
        self.k_bias = reference.k_proj.bias
        self.v_proj: nn.Linear = reference.v_proj
        self.o_proj: nn.Linear = reference.o_proj
        self.q_norm = Norm(reference.q_norm, variant, qk_scale)
        self.k_norm = Norm(reference.k_norm, variant, qk_scale)
        # A normalized head vector has an L2 norm of at most sqrt(head_dim) * max|weight|,
        # the rotary embedding keeps that norm, so by Cauchy-Schwarz no logit exceeds:
        q_max = float(self.q_norm.weight.abs().max())
        k_max = float(self.k_norm.weight.abs().max())
        bound = self.head_dim * q_max * k_max * self.scaling
        _require(bound <= MAX_LOGIT, f"attention logits can reach {bound:.0f}")

    def forward(self, x: Tensor, key_bias: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        """`x` [B, S, D]; `key_bias` [B, 1, 1, S] is added to every query's logits."""
        heads = (self.num_heads, self.head_dim)
        q = self.q_norm(F.linear(x, self.q_weight, self.q_bias).unflatten(-1, heads)).transpose(1, 2)
        k = self.k_norm(F.linear(x, self.k_weight, self.k_bias).unflatten(-1, heads)).transpose(1, 2)
        v = self.v_proj(x).unflatten(-1, heads).transpose(1, 2)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        logits = torch.matmul(q, k.transpose(2, 3)) * self.scaling + key_bias
        context = torch.matmul(torch.softmax(logits, dim=-1), v)
        return self.o_proj(context.transpose(1, 2).flatten(2))


class Convolution(nn.Module):
    """The Conformer convolution module on [B, S, D].

    Pointwise convolution to 2D channels, GLU, depthwise convolution over time with its
    batch norm (eval mode), SiLU, pointwise convolution.
    """

    def __init__(self, reference: nn.Module, activations: Activations):
        super().__init__()
        depthwise: nn.Conv1d = reference.depthwise_conv
        _require(depthwise.groups == depthwise.in_channels, "convolution module is not depthwise")
        self.pointwise1: nn.Conv1d = reference.pointwise_conv1
        self.pointwise2: nn.Conv1d = reference.pointwise_conv2
        self.padding = depthwise.padding[0]
        # Batch norm in eval mode is a fixed scale and shift per channel. It is folded into
        # the depthwise weights (in float64, rounded once) so that this module does not
        # depend on train/eval mode and the graph holds a single convolution.
        norm: nn.BatchNorm1d = reference.norm
        with torch.no_grad():
            scale = norm.weight.double() / torch.sqrt(norm.running_var.double() + norm.eps)
            weight = depthwise.weight.double() * scale[:, None, None]
            bias = (depthwise.bias.double() - norm.running_mean.double()) * scale + norm.bias.double()
        dtype = depthwise.weight.dtype
        self.register_buffer("depthwise_weight", weight.to(dtype), persistent=False)
        self.register_buffer("depthwise_bias", bias.to(dtype), persistent=False)
        self.activations = activations

    def forward(self, x: Tensor, frame_mask: Tensor) -> Tensor:
        """`frame_mask` [B, 1, S] zeroes padded frames before the depthwise convolution."""
        x = self.pointwise1(x.transpose(1, 2))
        channels = x.shape[1] // 2
        x = x[:, :channels] * self.activations.sigmoid(x[:, channels:])
        x = F.conv1d(
            x * frame_mask,
            self.depthwise_weight,
            self.depthwise_bias,
            padding=self.padding,
            groups=channels,
        )
        return self.pointwise2(self.activations.silu(x)).transpose(1, 2)


class Block(nn.Module):
    """One Conformer block: feed-forward, attention, convolution, feed-forward.

    Each part reads the residual stream through its own RMSNorm; the two feed-forwards are
    added with a factor of 0.5. There is no norm on the block's output.
    """

    def __init__(
        self, reference: nn.Module, variant: RMSNorm, activations: Activations, ffn_scale: float, qk_scale: float
    ):
        super().__init__()
        self.norm_feed_forward1 = Norm(reference.norm_feed_forward1, variant)
        self.feed_forward1 = FeedForward(reference.feed_forward1, activations, ffn_scale)
        self.norm_attention = Norm(reference.norm_self_att, variant)
        self.attention = Attention(reference.self_attn, variant, qk_scale)
        self.norm_convolution = Norm(reference.norm_conv, variant)
        self.convolution = Convolution(reference.conv, activations)
        self.norm_feed_forward2 = Norm(reference.norm_feed_forward2, variant)
        self.feed_forward2 = FeedForward(reference.feed_forward2, activations, ffn_scale)

    def forward(self, x: Tensor, key_bias: Tensor, frame_mask: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
        x = x + 0.5 * self.feed_forward1(self.norm_feed_forward1(x))
        x = x + self.attention(self.norm_attention(x), key_bias, cos, sin)
        x = x + self.convolution(self.norm_convolution(x), frame_mask)
        return x + 0.5 * self.feed_forward2(self.norm_feed_forward2(x))


def tap_names(num_layers: int) -> list[str]:
    """Names of the taps, in the order `AudioEncoder(taps=True)` returns them."""
    return ["tap_subsampler"] + [f"tap_block_{index:02d}" for index in range(num_layers)]


class AudioEncoder(nn.Module):
    """The encoder for inputs of exactly `MAX_FEATURE_FRAMES` (3500) frames.

    Args:
        reference: a loaded `CohereAsrV2Encoder` (`model.model.encoder`). Its parameters are
            shared, not copied.
        norm: key of `RMS_NORMS`, the RMSNorm variant used at every norm site.
        activation: key of `ACTIVATIONS`, the SiLU and sigmoid implementation.
        taps: also return the residual stream [B, S, D] after the subsampler and after every
            block (before the final norm), named by `tap_names`.
        ffn_scale: a power of two; every feed-forward computes its SwiGLU product and down
            projection `ffn_scale` times smaller and multiplies the result back (`FeedForward`).
        qk_scale: a power of two; the attention query and key projection weights are
            multiplied by it, and the per-head norms absorb it (`Attention`).
        sub_scale: a power of two; the subsampler's final linear layer runs `sub_scale`
            times larger and its output is scaled back (`Subsampler`).

    The three scales are exact rewrites for float16 builds: in float32 they give the same
    numbers as 1 (tests/test_encoder.py). `forward(input_features, feature_mask)` returns
    `encoder_output`, or with `taps` the tuple `(encoder_output, *taps)`. See the module
    docstring for shapes.
    """

    def __init__(
        self,
        reference: nn.Module,
        norm: str = "plain",
        activation: str = "native",
        taps: bool = False,
        ffn_scale: float = 1.0,
        qk_scale: float = 1.0,
        sub_scale: float = 1.0,
    ):
        super().__init__()
        config = reference.config
        _require(config.rope_parameters["rope_type"] == "default", "rotary embedding type")
        # Every nonlinearity is SiLU or the GLU's sigmoid; `activation` replaces them all.
        _require(config.hidden_act == "silu", f"activation {config.hidden_act!r}")
        _require(config.subsampler_hidden_act == "silu", f"subsampler activation {config.subsampler_hidden_act!r}")
        for name, scale in (("ffn_scale", ffn_scale), ("qk_scale", qk_scale), ("sub_scale", sub_scale)):
            if not _is_power_of_two(scale):
                raise ValueError(f"{name} must be a power of two, got {scale}")
        variant = RMS_NORMS[norm]
        activations = ACTIVATIONS[activation]
        self.taps = taps
        self.subsampler = Subsampler(reference.subsampler, activations, sub_scale)
        self.blocks = nn.ModuleList(
            Block(block, variant, activations, ffn_scale, qk_scale) for block in reference.layers
        )
        self.out_norm = Norm(reference.out_norm, variant)

        # Rotary tables for positions 0..S-1, computed as the reference computes them
        # (float32, `CohereAsrV2EncoderRotaryEmbedding` with the default rope type).
        head_dim = self.blocks[0].attention.head_dim
        theta = config.rope_parameters["rope_theta"]
        inverse_frequency = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        positions = torch.arange(encoder_frames(MAX_FEATURE_FRAMES), dtype=torch.float)
        angles = positions[:, None] * inverse_frequency[None, :]
        angles = torch.cat((angles, angles), dim=-1)[None, None]
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, input_features: Tensor, feature_mask: Tensor) -> Tensor | tuple[Tensor, ...]:
        if input_features.shape[1] != MAX_FEATURE_FRAMES:
            raise ValueError(f"expected {MAX_FEATURE_FRAMES} feature frames, got {input_features.shape[1]}")
        x, mask = self.subsampler(input_features, feature_mask)
        key_bias = (1.0 - mask)[:, None, None, :] * MASKED_LOGIT
        frame_mask = mask[:, None, :]
        taps = [x]
        for block in self.blocks:
            x = block(x, key_bias, frame_mask, self.cos, self.sin)
            taps.append(x)
        output = self.out_norm(x)
        return (output, *taps) if self.taps else output


def pad_features(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pads the valid features of one clip to the encoder's fixed input.

    Args:
        features: float32 [n, 128], valid frames only, `1 <= n <= 3500`.

    Returns:
        `input_features` float32 [1, 3500, 128] (zeros after frame n) and `feature_mask`
        float32 [1, 3500] (1 for the first n frames).
    """
    n = features.shape[0]
    if not 1 <= n <= MAX_FEATURE_FRAMES:
        raise ValueError(f"{n} feature frames: need 1 to {MAX_FEATURE_FRAMES}")
    input_features = np.zeros((1, MAX_FEATURE_FRAMES, features.shape[1]), dtype=np.float32)
    input_features[0, :n] = features
    feature_mask = np.zeros((1, MAX_FEATURE_FRAMES), dtype=np.float32)
    feature_mask[0, :n] = 1.0
    return input_features, feature_mask


def run_reference(reference: nn.Module, features: Tensor, mask: Tensor) -> tuple[Tensor, list[Tensor]]:
    """The reference encoder on one clip, with the same taps as `AudioEncoder(taps=True)`.

    Args:
        reference: the loaded `CohereAsrV2Encoder`.
        features: [1, F, 128] and `mask` [1, F], as the feature extractor returns them.

    Returns:
        `last_hidden_state` [S', D] and the taps, each [S', D], for the
        `S' = encoder_frames(F)` frames the reference computes; the first
        `encoder_frames(mask.sum())` of them are valid.
    """
    taps: list[Tensor] = []
    modules = [reference.subsampler, *reference.layers]
    hooks = [module.register_forward_hook(lambda _m, _i, output: taps.append(output[0])) for module in modules]
    try:
        with torch.no_grad():
            output = reference(features, attention_mask=mask).last_hidden_state[0]
    finally:
        for hook in hooks:
            hook.remove()
    return output, taps
