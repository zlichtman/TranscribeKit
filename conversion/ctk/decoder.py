"""Our own forward pass for the decoder side of `cohere_asr_v2`, over the reference weights.

Four modules, with the fixed sizes of docs/model-contract.md (`S` = 438 encoder frames,
`N` = 512 decoder positions, `L` decoder layers):

- `CrossKV`: once per audio chunk, the cross-attention keys and values of every layer
  (contract section 2.2).
- `TextDecoderStep`: the "explicit" step (section 2.3). One token in; the next-token
  logits and this token's self-attention key and value out. The caller owns the cache.
- `StatefulTextDecoderStep`: the same step with the cache held in one module buffer,
  which the Core ML conversion turns into state.
- `PromptPrefill`: the start of a chunk in one call: `CrossKV`'s work and the whole prompt.
  It gives what `CrossKV` and one `TextDecoderStep` call per prompt token give together.

Also here: `run_reference` (the reference's own run of one clip, for the checks) and a
plain greedy loop over any step function.

They are built from a loaded reference model and share its weight tensors (no copy, except
the few scaled ones of `ne_rewrite`). No `transformers` code runs on the forward path: the
math is written out here so that it converts to Core ML, and `tests/test_decoder.py`
checks it against the reference.

`ne_rewrite=True` writes two parts of the math differently, to the same function, so that
a float16 build loses less precision on the Neural Engine (docs/decoder-export.md, Review):
the query and key projections that feed a per-head RMSNorm use weights scaled by
`NE_QK_WEIGHT_SCALE` (the norm, with its epsilon scaled to match, cancels the scale; the
weights, median 1.5e-3, are small enough that the Neural Engine loses their products), and SiLU is computed from `exp`
(`silu_from_exp`). It does not help the CPU or the GPU.

Conventions used throughout:

- Heads are laid out as in the reference: a 1024-wide projection splits into 8 heads of
  128, head `i` being elements `128 * i` to `128 * i + 127`.
- Self-attention is grouped-query: 8 query heads share 4 key/value heads, key/value head
  `j` serving query heads `2 * j` and `2 * j + 1` (the reference's `repeat_kv`).
- Masks are additive: 0 where attention is allowed, `MASK_VALUE` where it is not.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ctk.common import MAX_DECODER_TOKENS, MAX_FEATURE_FRAMES, encoder_frames

#: Added to the attention scores of slots that must not be attended. The softmax turns it
#: into an exact zero in float32 and in float16 alike, and unlike the reference's
#: `finfo(float32).min` it is representable in float16.
MASK_VALUE = -1e4

#: One decoding step as the loops below see it: `(token_id, position) -> logits [vocab]`.
#: The callable owns the self-attention cache and the per-chunk tensors.
StepFn = Callable[[int, int], np.ndarray]

#: Smallest normal float16 number; see `rms_norm`.
_RMS_FLOOR = 2.0**-14

#: With `ne_rewrite`, the factor on the q_proj/k_proj weights in front of a per-head RMSNorm.
#: A power of two, so the scaling is exact; measured on the Neural Engine, 16 and above
#: remove most of the loss; with 256 the pre-norm values peak at 534 on Nano (28 clips).
NE_QK_WEIGHT_SCALE = 256.0


@dataclass(frozen=True)
class DecoderDims:
    """Sizes of the decoder side of one model (contract section 1)."""

    num_layers: int
    hidden_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    encoder_hidden_size: int
    rms_norm_eps: float
    rope_theta: float
    max_tokens: int = MAX_DECODER_TOKENS
    max_encoder_frames: int = encoder_frames(MAX_FEATURE_FRAMES)

    @classmethod
    def from_reference(cls, reference: nn.Module) -> DecoderDims:
        """Read the sizes from a loaded `CohereAsrV2ForConditionalGeneration`."""
        config = reference.config.decoder_config
        if config.rope_parameters["rope_type"] != "default":
            raise ValueError(f"unsupported rotary embedding type {config.rope_parameters['rope_type']!r}")
        if config.hidden_act != "silu" or config.attention_bias or config.mlp_bias:
            raise ValueError("this forward pass assumes a bias-free decoder with SiLU, as in both released models")
        return cls(
            num_layers=config.num_hidden_layers,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            head_dim=config.head_dim,
            vocab_size=config.vocab_size,
            encoder_hidden_size=reference.config.encoder_config.hidden_size,
            rms_norm_eps=config.rms_norm_eps,
            rope_theta=config.rope_parameters["rope_theta"],
        )


def rms_norm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """The reference's RMSNorm over the last axis: `weight * x / sqrt(mean(x^2) + eps)`.

    Computed on `y = x / m`, with `m` the largest `|x|` of the vector, which leaves the result
    unchanged (`y / sqrt(mean(y^2) + eps / m^2)` is the same number) but keeps float16 in
    range: the decoder's residual stream reaches |x| of about 920 on Nano, whose square
    overflows float16, while per-head vectors can be small enough for their squares to
    underflow. With `y` in [-1, 1] and one element at +-1, `mean(y^2)` lies in [1/n, 1].
    `eps / m^2` is written `(sqrt(eps) * 2^14 / (m * 2^14))^2` because neither eps
    (2.4e-10) nor sqrt(eps) is a normal float16 number. In float16, `m * 2^14` overflows to
    infinity once `m >= 4` and the term becomes 0; that is harmless, since eps / m^2 is then
    below 1.6e-11, far under float16 resolution next to `mean(y^2) >= 1/n`. `m` is floored
    at 2^-14 so that an all-zero vector gives 0 rather than NaN. Squares are written
    `y * y`: `pow` converts to the Core ML `pow` op, which was found inexact on some Neural
    Engines.
    """
    peak = x.abs().amax(-1, keepdim=True).clamp_min(_RMS_FLOOR)
    y = x / peak
    scaled_eps = (eps**0.5 / _RMS_FLOOR) / (peak / _RMS_FLOOR)
    variance = (y * y).mean(-1, keepdim=True) + scaled_eps * scaled_eps
    return weight * (y * torch.rsqrt(variance))


def silu_from_exp(x: Tensor) -> Tensor:
    """SiLU as `x * exp(min(x, 0)) / (1 + exp(-|x|))`, which equals `x * sigmoid(x)` exactly.

    Converts to `exp` and a division instead of the Core ML `silu` op, whose Neural Engine
    version is inexact (docs/encoder-export.md for the encoder, docs/decoder-export.md for the
    decoder). Both `exp` arguments are <= 0, so nothing overflows in float16 and no clip is
    needed: the encoder's `x / (1 + exp(clip(-x, max 11)))` was measured to move the float32
    logits by 1.3e-3 here (the MLP gate reaches -35), this form by nothing measurable.
    """
    return x * torch.exp(torch.clamp(x, max=0.0)) / (1.0 + torch.exp(-x.abs()))


def _scaled(weight: Tensor, scale: float) -> Tensor:
    """`weight` itself if `scale` is 1, else a scaled copy (a frozen parameter)."""
    return weight if scale == 1.0 else nn.Parameter(weight.detach() * scale, requires_grad=False)


def rotary_table(dims: DecoderDims) -> tuple[Tensor, Tensor]:
    """`(cos, sin)`, each `[max_tokens, head_dim]` float32: the rotary embedding of every position.

    Computed in float32 exactly as the reference's `CohereAsrV2RotaryEmbedding` does, so
    that row `p` is bit-equal to what the reference uses at position `p`.
    """
    exponents = torch.arange(0, dims.head_dim, 2, dtype=torch.float) / dims.head_dim
    inv_freq = 1.0 / (dims.rope_theta**exponents)
    angles = torch.arange(dims.max_tokens)[:, None].float() * inv_freq
    angles = torch.cat((angles, angles), dim=-1)
    return angles.cos(), angles.sin()


def apply_rotary(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """Rotate `x [..., head_dim]` by one position's `cos`/`sin` rows (`[1, head_dim]`)."""
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cos + rotated * sin


class CrossKV(nn.Module):
    """Cross-attention keys and values of every decoder layer, from the encoder output."""

    def __init__(self, reference: nn.Module, ne_rewrite: bool = False):
        super().__init__()
        self.dims = DecoderDims.from_reference(reference)
        self.projector = reference.model.multi_modal_projector.linear.weight
        layers = [layer.encoder_attn for layer in reference.model.decoder.layers]
        qk_scale = NE_QK_WEIGHT_SCALE if ne_rewrite else 1.0
        self.k_proj = nn.ParameterList([_scaled(attn.k_proj.weight, qk_scale) for attn in layers])
        # rms_norm(s * x, eps * s^2) == rms_norm(x, eps): the scaled weights change nothing.
        self.head_norm_eps = self.dims.rms_norm_eps * qk_scale**2
        self.v_proj = nn.ParameterList([attn.v_proj.weight for attn in layers])
        self.k_norm = nn.ParameterList([attn.k_norm.weight for attn in layers])

    def forward(self, encoder_output: Tensor) -> tuple[Tensor, Tensor]:
        """`encoder_output [1, S, D]` -> `(cross_keys, cross_values)`, each `[L, 8, S, 128]`.

        Keys are RMS-normalized per head (the reference's `k_norm`); values are not.
        Works for any `S`; the Core ML model fixes it at 438.
        """
        keys, values = self.per_layer(encoder_output)
        return torch.stack(keys), torch.stack(values)

    def per_layer(self, encoder_output: Tensor) -> tuple[list[Tensor], list[Tensor]]:
        """`forward` before the stacking: the keys and the values of each layer, each `[8, S, 128]`."""
        dims = self.dims
        memory = F.linear(encoder_output[0], self.projector)
        frames = memory.shape[0]
        keys, values = [], []
        for k_proj, v_proj, k_norm in zip(self.k_proj, self.v_proj, self.k_norm):
            key = F.linear(memory, k_proj).view(frames, dims.num_heads, dims.head_dim)
            value = F.linear(memory, v_proj).view(frames, dims.num_heads, dims.head_dim)
            keys.append(rms_norm(key, k_norm, self.head_norm_eps).transpose(0, 1))
            values.append(value.transpose(0, 1))
        return keys, values


class _StepLayer(nn.Module):
    """The weights of one decoder layer, minus the cross-attention key/value projections."""

    def __init__(self, layer: nn.Module, qk_scale: float):
        super().__init__()
        self.input_norm = layer.input_layernorm.weight
        self.self_q = _scaled(layer.self_attn.q_proj.weight, qk_scale)
        self.self_k = _scaled(layer.self_attn.k_proj.weight, qk_scale)
        self.self_v = layer.self_attn.v_proj.weight
        self.self_o = layer.self_attn.o_proj.weight
        self.self_q_norm = layer.self_attn.q_norm.weight
        self.self_k_norm = layer.self_attn.k_norm.weight
        self.cross_norm = layer.post_attention_layernorm.weight
        self.cross_q = _scaled(layer.encoder_attn.q_proj.weight, qk_scale)
        self.cross_o = layer.encoder_attn.o_proj.weight
        self.cross_q_norm = layer.encoder_attn.q_norm.weight
        self.mlp_norm = layer.final_layernorm.weight
        self.mlp_gate = layer.mlp.gate_proj.weight
        self.mlp_up = layer.mlp.up_proj.weight
        self.mlp_down = layer.mlp.down_proj.weight


class _StepBase(nn.Module):
    """What both step kinds share: the weights, the constant tables and the layer math.

    `max_tokens` is the number of cache slots, and so of positions (the contract's 512 unless given). A
    shorter cache computes the same function for the positions it has: a step reads the whole cache at
    every call, so a short one is cheaper (measured on the Neural Engine, 8-bit Nano, 128 audio frames:
    0.81 ms a step with 128 slots, 0.87 ms with 512).
    """

    def __init__(self, reference: nn.Module, ne_rewrite: bool = False, max_tokens: int | None = None):
        super().__init__()
        self.dims = DecoderDims.from_reference(reference)
        if max_tokens is not None:
            if not 2 <= max_tokens <= MAX_DECODER_TOKENS:
                raise ValueError(f"max_tokens {max_tokens}: need 2 to {MAX_DECODER_TOKENS}")
            self.dims = replace(self.dims, max_tokens=max_tokens)
        decoder = reference.model.decoder
        if reference.proj_out.weight is not decoder.embed_tokens.weight:
            raise ValueError("expected the output projection to be tied to the token embedding")
        self.embed_tokens = decoder.embed_tokens.weight
        qk_scale = NE_QK_WEIGHT_SCALE if ne_rewrite else 1.0
        self.layers = nn.ModuleList([_StepLayer(layer, qk_scale) for layer in decoder.layers])
        # rms_norm(s * x, eps * s^2) == rms_norm(x, eps): the scaled weights change nothing.
        self.head_norm_eps = self.dims.rms_norm_eps * qk_scale**2
        self.silu = silu_from_exp if ne_rewrite else F.silu
        self.final_norm = decoder.norm.weight
        cos, sin = rotary_table(self.dims)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.register_buffer("slot_index", torch.arange(self.dims.max_tokens, dtype=torch.int32), persistent=False)
        self.scale = self.dims.head_dim**-0.5

    def _self_projections(self, layer: _StepLayer, hidden: Tensor, cos: Tensor, sin: Tensor):
        """Query `[4, 2, 128]`, key `[4, 1, 128]` and value `[4, 1, 128]` of the token.

        The query is grouped by key/value head: `query[j, r]` is query head `2 * j + r`.
        Query and key are RMS-normalized per head, then rotated to the token's position.
        """
        dims = self.dims
        group = dims.num_heads // dims.num_kv_heads
        x = rms_norm(hidden, layer.input_norm, dims.rms_norm_eps)
        query = F.linear(x, layer.self_q).view(dims.num_kv_heads, group, dims.head_dim)
        key = F.linear(x, layer.self_k).view(dims.num_kv_heads, 1, dims.head_dim)
        value = F.linear(x, layer.self_v).view(dims.num_kv_heads, 1, dims.head_dim)
        query = apply_rotary(rms_norm(query, layer.self_q_norm, self.head_norm_eps), cos, sin)
        key = apply_rotary(rms_norm(key, layer.self_k_norm, self.head_norm_eps), cos, sin)
        return query, key, value

    def _attend(self, query: Tensor, keys: Tensor, values: Tensor, mask: Tensor) -> Tensor:
        """Scaled dot-product attention of `query [h, q, 128]` over `keys`/`values [h, n, 128]`.

        `mask` is additive and broadcasts against the scores `[h, q, n]`. Returns the
        attended values flattened to `[1, h * q * 128]`, heads in the reference's order.
        """
        scores = torch.matmul(query, keys.transpose(1, 2)) * self.scale + mask
        attended = torch.matmul(F.softmax(scores, dim=-1), values)
        return attended.reshape(1, self.dims.hidden_size)

    def _cross_and_mlp(
        self, layer: _StepLayer, hidden: Tensor, cross_keys: Tensor, cross_values: Tensor, cross_mask: Tensor
    ) -> Tensor:
        """The second and third sub-blocks of a layer: cross-attention, then the SwiGLU MLP."""
        dims = self.dims
        x = rms_norm(hidden, layer.cross_norm, dims.rms_norm_eps)
        query = F.linear(x, layer.cross_q).view(dims.num_heads, 1, dims.head_dim)
        query = rms_norm(query, layer.cross_q_norm, self.head_norm_eps)
        hidden = hidden + F.linear(self._attend(query, cross_keys, cross_values, cross_mask), layer.cross_o)
        x = rms_norm(hidden, layer.mlp_norm, dims.rms_norm_eps)
        return hidden + F.linear(self.silu(F.linear(x, layer.mlp_gate)) * F.linear(x, layer.mlp_up), layer.mlp_down)

    def _logits(self, hidden: Tensor) -> Tensor:
        return F.linear(rms_norm(hidden, self.final_norm, self.dims.rms_norm_eps), self.embed_tokens)


class TextDecoderStep(_StepBase):
    """The "explicit" step: the caller passes the cache in and stores the returned slot."""

    def forward(
        self,
        input_ids: Tensor,
        position: Tensor,
        self_keys: Tensor,
        self_values: Tensor,
        cross_keys: Tensor,
        cross_values: Tensor,
        encoder_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Consume one token.

        Args:
            input_ids: `[1, 1]` integer, the token.
            position: `[1]` integer, its 0-based index in the sequence.
            self_keys, self_values: `[L, 4, N, 128]`, the cache. Only slots before
                `position` are read; what slot `position` and later slots hold is ignored.
            cross_keys, cross_values: `[L, 8, S, 128]`, from `CrossKV`.
            encoder_mask: `[1, S]`, 1 for valid encoder frames and 0 for padding.

        Returns:
            `(logits [1, vocab], new_keys [L, 4, 1, 128], new_values [L, 4, 1, 128])`. The
            caller copies `new_keys` and `new_values` into slot `position` of the cache.
        """
        cos, sin = self.rope_cos[position], self.rope_sin[position]
        # The token's own key and value are not in the cache yet, so attention runs over
        # the N cache slots plus one more: N + 1 scores, the last one always visible.
        earlier = (self.slot_index < position).to(cos.dtype)
        self_mask = F.pad((1.0 - earlier) * MASK_VALUE, (0, 1))
        cross_mask = (1.0 - encoder_mask) * MASK_VALUE
        hidden = self.embed_tokens[input_ids[0]]
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            query, key, value = self._self_projections(layer, hidden, cos, sin)
            keys = torch.cat((self_keys[index], key), dim=1)
            values = torch.cat((self_values[index], value), dim=1)
            hidden = hidden + F.linear(self._attend(query, keys, values, self_mask), layer.self_o)
            hidden = self._cross_and_mlp(layer, hidden, cross_keys[index], cross_values[index], cross_mask)
            new_keys.append(key)
            new_values.append(value)
        return self._logits(hidden), torch.stack(new_keys), torch.stack(new_values)


class StatefulTextDecoderStep(_StepBase):
    """The "stateful" step: the cache lives in one buffer, `self_cache [2 * L, 4, N, 128]`.

    Row `l` holds layer `l`'s keys (after `k_norm` and the rotary embedding) and row
    `L + l` its values (rank 4 rather than `[2, L, ...]`, which the Neural Engine does not
    load: see docs/decoder-export.md). Each call puts the token's key and value into slot
    `position`, attends over all N slots with the later ones masked, and writes the cache
    back once, at the end. Zero the buffer (`reset`) before each new chunk; stale slots
    after `position` are harmless as long as they are finite.

    The write is a one-hot blend, `cache * (1 - onehot) + new * onehot`, rather than a
    slice assignment at `position`, and keys and values share one state written once:
    on macOS 27.2 the Core ML CPU backend refuses to load a model that reads a state after
    writing one, or that writes two states (error -14, docs/decoder-export.md), and on the
    Neural Engine the blend runs on the Neural Engine where `slice_update` falls back to the
    CPU. The blend is exact: `onehot` is 0 or 1.
    """

    def __init__(self, reference: nn.Module, ne_rewrite: bool = False, max_tokens: int | None = None):
        super().__init__(reference, ne_rewrite, max_tokens)
        dims = self.dims
        shape = (2 * dims.num_layers, dims.num_kv_heads, dims.max_tokens, dims.head_dim)
        self.register_buffer("self_cache", torch.zeros(shape), persistent=False)

    def reset(self) -> None:
        """Empty the cache, as a fresh Core ML state would be."""
        self.self_cache.zero_()

    def forward(
        self, input_ids: Tensor, position: Tensor, cross_keys: Tensor, cross_values: Tensor, encoder_mask: Tensor
    ) -> Tensor:
        """Consume one token; arguments as in `TextDecoderStep.forward`. Returns `logits [1, vocab]`."""
        cos, sin = self.rope_cos[position], self.rope_sin[position]
        visible = (self.slot_index <= position).to(cos.dtype)
        self_mask = (1.0 - visible) * MASK_VALUE
        cross_mask = (1.0 - encoder_mask) * MASK_VALUE
        onehot = (self.slot_index == position).to(cos.dtype)[:, None]  # [N, 1]
        keep = 1.0 - onehot
        cache = self.self_cache
        hidden = self.embed_tokens[input_ids[0]]
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            query, key, value = self._self_projections(layer, hidden, cos, sin)
            keys = cache[index] * keep + key * onehot
            values = cache[self.dims.num_layers + index] * keep + value * onehot
            new_keys.append(keys)
            new_values.append(values)
            hidden = hidden + F.linear(self._attend(query, keys, values, self_mask), layer.self_o)
            hidden = self._cross_and_mlp(layer, hidden, cross_keys[index], cross_values[index], cross_mask)
        self.self_cache[:] = torch.stack(new_keys + new_values)
        return self._logits(hidden)


class LaneStep(_StepBase):
    """The explicit step for `lanes` sequences at once, each with its own token, position, cache and audio.

    The linear layers run on `[B, D]`, so one call reads the weights once for all lanes; attention runs per lane.
    Every array is lane first, so that one lane's part is one contiguous block. Measured on the Neural Engine of
    an M5 Pro (Nano, float16, 128 frames and 128 slots): 1.84 ms a call for one lane, 3.34 ms for 16 (0.21 ms a
    token per lane); with 438 frames and 512 slots, 2.03 and 6.99 ms.
    """

    def __init__(self, reference: nn.Module, lanes: int, ne_rewrite: bool = False, max_tokens: int | None = None):
        super().__init__(reference, ne_rewrite, max_tokens)
        self.lanes = lanes

    def forward(self, input_ids, position, self_keys, self_values, cross_keys, cross_values, encoder_mask):
        """Consume one token in each lane.

        Args:
            input_ids: `[B, 1]` integer, each lane's token.
            position: `[B]` integer, each token's 0-based index in its lane's sequence.
            self_keys, self_values: `[B, L, 4, N, 128]`, each lane's cache (as in `TextDecoderStep`).
            cross_keys, cross_values: `[B, L, 8, S, 128]`, each lane's audio, from the prefill.
            encoder_mask: `[B, S]`, 1 for each lane's valid encoder frames and 0 for padding.

        Returns:
            `(logits [B, vocab], new_keys [B, L, 4, 1, 128], new_values [B, L, 4, 1, 128])`.
        """
        dims, lanes = self.dims, self.lanes
        group = dims.num_heads // dims.num_kv_heads
        cos, sin = self.rope_cos[position][:, None, None, :], self.rope_sin[position][:, None, None, :]
        earlier = (self.slot_index[None, :] < position[:, None]).to(cos.dtype)
        self_mask = F.pad((1.0 - earlier) * MASK_VALUE, (0, 1))[:, None, None, :]
        cross_mask = ((1.0 - encoder_mask) * MASK_VALUE)[:, None, None, :]
        hidden = self.embed_tokens[input_ids[:, 0]]
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            x = rms_norm(hidden, layer.input_norm, dims.rms_norm_eps)
            query = F.linear(x, layer.self_q).view(lanes, dims.num_kv_heads, group, dims.head_dim)
            key = F.linear(x, layer.self_k).view(lanes, dims.num_kv_heads, 1, dims.head_dim)
            value = F.linear(x, layer.self_v).view(lanes, dims.num_kv_heads, 1, dims.head_dim)
            query = apply_rotary(rms_norm(query, layer.self_q_norm, self.head_norm_eps), cos, sin)
            key = apply_rotary(rms_norm(key, layer.self_k_norm, self.head_norm_eps), cos, sin)
            keys = torch.cat((self_keys[:, index], key), dim=2)
            values = torch.cat((self_values[:, index], value), dim=2)
            scores = torch.matmul(query, keys.transpose(2, 3)) * self.scale + self_mask
            attended = torch.matmul(F.softmax(scores, dim=-1), values).reshape(lanes, dims.hidden_size)
            hidden = hidden + F.linear(attended, layer.self_o)
            x = rms_norm(hidden, layer.cross_norm, dims.rms_norm_eps)
            cross_query = F.linear(x, layer.cross_q).view(lanes, dims.num_heads, 1, dims.head_dim)
            cross_query = rms_norm(cross_query, layer.cross_q_norm, self.head_norm_eps)
            scores = torch.matmul(cross_query, cross_keys[:, index].transpose(2, 3)) * self.scale + cross_mask
            attended = torch.matmul(F.softmax(scores, dim=-1), cross_values[:, index]).reshape(lanes, dims.hidden_size)
            hidden = hidden + F.linear(attended, layer.cross_o)
            x = rms_norm(hidden, layer.mlp_norm, dims.rms_norm_eps)
            hidden = hidden + F.linear(self.silu(F.linear(x, layer.mlp_gate)) * F.linear(x, layer.mlp_up), layer.mlp_down)
            new_keys.append(key)
            new_values.append(value)
        return self._logits(hidden), torch.stack(new_keys, 1), torch.stack(new_values, 1)


class PromptPrefill(_StepBase):
    """The start of a chunk in one call: the cross-attention keys and values, and the whole prompt.

    A decoder call costs about the same whether it feeds one token or several: its time goes to
    reading the weights once (measured on the Neural Engine of an M5 Pro, 8-bit Nano: 0.80 ms
    for six tokens at once, 0.93 ms for one step). So the `prompt_tokens` prompt tokens, which
    the step-by-step loop feeds in as many calls, are fed here in one, and the work of `CrossKV`
    rides along.

    Positions are 0 to `prompt_tokens - 1`, attention among them is causal, and the cache starts
    empty, so the result is that of `CrossKV` followed by `prompt_tokens` calls of
    `TextDecoderStep` (tests/test_decoder.py).

    Each layer attends over `CrossKV`'s keys and values of that layer as they are computed, and they
    are stacked only for the output. Stacking them first and slicing the layer out again is the same
    function, but Core ML's CPU backend then takes minutes to load the model (seen on macOS 27.3:
    over 90 s against 0.2 s; the Neural Engine loads either form in 1.5 s).
    """

    def __init__(self, reference: nn.Module, prompt_tokens: int = 6, ne_rewrite: bool = False):
        super().__init__(reference, ne_rewrite)
        if not 1 <= prompt_tokens < self.dims.max_tokens:
            raise ValueError(f"prompt_tokens {prompt_tokens}")
        self.prompt_tokens = prompt_tokens
        self.cross = CrossKV(reference, ne_rewrite)
        causal = torch.triu(torch.full((prompt_tokens, prompt_tokens), MASK_VALUE), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)

    def forward(self, input_ids: Tensor, encoder_output: Tensor, encoder_mask: Tensor):
        """Feed the prompt.

        Args:
            input_ids: `[P]` integer, the prompt's tokens (P = `prompt_tokens`).
            encoder_output: `[1, S, D]`, from the audio encoder.
            encoder_mask: `[1, S]`, 1 for valid encoder frames and 0 for padding.

        Returns:
            `(logits [1, vocab], new_keys [L, 4, P, 128], new_values [L, 4, P, 128],
            cross_keys [L, 8, S, 128], cross_values [L, 8, S, 128])`: the logits after the last
            prompt token, the cache slots of positions 0 to P - 1, and what `CrossKV` returns.
        """
        dims = self.dims
        tokens = self.prompt_tokens
        kv, heads, width = dims.num_kv_heads, dims.num_heads, dims.head_dim
        group = heads // kv
        cross_keys, cross_values = self.cross.per_layer(encoder_output)
        cross_mask = (1.0 - encoder_mask) * MASK_VALUE
        cos, sin = self.rope_cos[:tokens], self.rope_sin[:tokens]
        mask = self.causal.repeat(group, 1)  # row r * P + t: query head r of a key/value head, token t
        hidden = self.embed_tokens[input_ids]
        new_keys, new_values = [], []
        for index, layer in enumerate(self.layers):
            x = rms_norm(hidden, layer.input_norm, dims.rms_norm_eps)
            query = F.linear(x, layer.self_q).view(tokens, kv, group, width)
            key = F.linear(x, layer.self_k).view(tokens, kv, width)
            value = F.linear(x, layer.self_v).view(tokens, kv, width).transpose(0, 1)
            query = apply_rotary(rms_norm(query, layer.self_q_norm, self.head_norm_eps),
                                 cos[:, None, None, :], sin[:, None, None, :])
            key = apply_rotary(rms_norm(key, layer.self_k_norm, self.head_norm_eps),
                               cos[:, None, :], sin[:, None, :]).transpose(0, 1)
            query = query.permute(1, 2, 0, 3).reshape(kv, group * tokens, width)
            scores = torch.matmul(query, key.transpose(1, 2)) * self.scale + mask
            attended = torch.matmul(F.softmax(scores, dim=-1), value)
            attended = attended.view(kv, group, tokens, width).permute(2, 0, 1, 3).reshape(tokens, dims.hidden_size)
            hidden = hidden + F.linear(attended, layer.self_o)

            x = rms_norm(hidden, layer.cross_norm, dims.rms_norm_eps)
            query = F.linear(x, layer.cross_q).view(tokens, heads, width)
            query = rms_norm(query, layer.cross_q_norm, self.head_norm_eps).transpose(0, 1)
            scores = torch.matmul(query, cross_keys[index].transpose(1, 2)) * self.scale + cross_mask
            attended = torch.matmul(F.softmax(scores, dim=-1), cross_values[index])
            hidden = hidden + F.linear(attended.transpose(0, 1).reshape(tokens, dims.hidden_size), layer.cross_o)

            x = rms_norm(hidden, layer.mlp_norm, dims.rms_norm_eps)
            hidden = hidden + F.linear(self.silu(F.linear(x, layer.mlp_gate)) * F.linear(x, layer.mlp_up), layer.mlp_down)
            new_keys.append(key)
            new_values.append(value)
        return (self._logits(hidden[tokens - 1 :]), torch.stack(new_keys), torch.stack(new_values),
                torch.stack(cross_keys), torch.stack(cross_values))


@dataclass
class ReferenceCase:
    """What the reference computes for one single-chunk clip in one transcript mode.

    `token_ids` are the tokens `generate` returned after the prompt (ending with EOS when it
    was emitted); row `i` of `logits` is the logits whose argmax is `token_ids[i]`.
    `cross_keys`/`cross_values` are the reference's cached cross-attention keys and values
    over the `s` valid encoder frames.
    """

    sample_id: str
    language: str | None
    mode: str
    prompt_ids: list[int]
    token_ids: list[int]
    text: str
    encoder_output: Tensor  # [1, s, D]
    logits: np.ndarray  # [len(token_ids), vocab] float32
    cross_keys: Tensor  # [L, 8, s, 128]
    cross_values: Tensor  # [L, 8, s, 128]


def run_reference(
    processor,
    model: nn.Module,
    sample_id: str,
    audio: np.ndarray,
    language: str | None,
    mode: str,
    max_length: int | None = None,
) -> ReferenceCase:
    """Run the reference on one clip of at most 35 s: the encoder, then greedy `generate`.

    `audio` is mono float32 at 16 kHz. `max_length` overrides the generation config's 512
    (it counts the prompt). Raises if the processor cuts the clip into several chunks.
    """
    inputs = processor.apply_transcription_request(audio, language=language, transcript_mode=mode, return_tensors="pt")
    if inputs["input_features"].shape[0] != 1:
        raise ValueError("run_reference handles single-chunk clips only")
    prompt = inputs["decoder_input_ids"]
    with torch.no_grad():
        encoded = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"])
        extra = {} if max_length is None else {"max_length": max_length}
        generated = model.generate(
            attention_mask=inputs["attention_mask"],
            encoder_outputs=encoded,
            decoder_input_ids=prompt,
            output_logits=True,
            return_dict_in_generate=True,
            **extra,
        )
    valid = int(encoded.attention_mask.sum())
    cross = generated.cache.cross_attention_cache
    sequence = generated.sequences[0].tolist()
    return ReferenceCase(
        sample_id=sample_id,
        language=language,
        mode=mode,
        prompt_ids=prompt[0].tolist(),
        token_ids=sequence[prompt.shape[1] :],
        text=processor.decode(sequence, skip_special_tokens=True),
        encoder_output=encoded.last_hidden_state[:, :valid],
        logits=torch.cat(generated.logits).numpy(),
        cross_keys=torch.cat([layer.keys for layer in cross.layers])[:, :, :valid],
        cross_values=torch.cat([layer.values for layer in cross.layers])[:, :, :valid],
    )


def pad_encoder_output(encoder_output: Tensor, max_frames: int) -> tuple[Tensor, Tensor]:
    """Zero-pad `encoder_output [1, s, D]` to `max_frames`; also return `encoder_mask [1, max_frames]`."""
    valid = encoder_output.shape[1]
    if valid > max_frames:
        raise ValueError(f"{valid} encoder frames do not fit in {max_frames}")
    padded = F.pad(encoder_output, (0, 0, 0, max_frames - valid))
    mask = (torch.arange(max_frames) < valid).to(encoder_output.dtype)[None]
    return padded, mask


def explicit_step_fn(
    step: TextDecoderStep, cross_keys: Tensor, cross_values: Tensor, encoder_mask: Tensor
) -> StepFn:
    """Wrap an explicit step for one chunk: the returned function owns a fresh cache."""
    dims = step.dims
    shape = (dims.num_layers, dims.num_kv_heads, dims.max_tokens, dims.head_dim)
    self_keys, self_values = torch.zeros(shape), torch.zeros(shape)

    def run(token_id: int, position: int) -> np.ndarray:
        with torch.no_grad():
            logits, new_keys, new_values = step(
                torch.tensor([[token_id]], dtype=torch.int32),
                torch.tensor([position], dtype=torch.int32),
                self_keys,
                self_values,
                cross_keys,
                cross_values,
                encoder_mask,
            )
        self_keys[:, :, position : position + 1] = new_keys
        self_values[:, :, position : position + 1] = new_values
        return logits[0].numpy()

    return run


def stateful_step_fn(
    step: StatefulTextDecoderStep, cross_keys: Tensor, cross_values: Tensor, encoder_mask: Tensor
) -> StepFn:
    """Wrap a stateful step for one chunk: resets the module's cache, then steps it."""
    step.reset()

    def run(token_id: int, position: int) -> np.ndarray:
        with torch.no_grad():
            logits = step(
                torch.tensor([[token_id]], dtype=torch.int32),
                torch.tensor([position], dtype=torch.int32),
                cross_keys,
                cross_values,
                encoder_mask,
            )
        return logits[0].numpy()

    return run


def teacher_forced_logits(step: StepFn, token_ids: Sequence[int]) -> np.ndarray:
    """Feed `token_ids` at positions 0, 1, ...; row `i` is the logits after token `i`."""
    return np.stack([step(token_id, position) for position, token_id in enumerate(token_ids)])


def greedy_decode(
    step: StepFn, prompt_ids: Sequence[int], max_length: int = MAX_DECODER_TOKENS, eos_token_id: int = 3
) -> list[int]:
    """Greedy decoding as the reference's `generate` does it (contract section 3).

    `max_length` counts the prompt, as in the reference. Returns the tokens generated
    after the prompt, ending with EOS when the model emitted it before the limit.
    """
    if not prompt_ids:
        raise ValueError("the prompt is empty: the first logits come from its last token")
    if len(prompt_ids) >= max_length:
        # The reference raises here too, rather than return the prompt unchanged.
        raise ValueError(f"the prompt has {len(prompt_ids)} tokens, but max_length is {max_length}")
    for position, token_id in enumerate(prompt_ids):
        logits = step(token_id, position)
    generated: list[int] = []
    while True:
        token_id = int(np.argmax(logits))
        generated.append(token_id)
        if token_id == eos_token_id or len(prompt_ids) + len(generated) >= max_length:
            return generated
        logits = step(token_id, len(prompt_ids) + len(generated) - 1)
