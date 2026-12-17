"""Checks `ctk.decoder` (our decoder forward pass) against the PyTorch reference, on Nano.

Six clips in six languages (Arabic, Chinese and Japanese among them), each in both
transcript modes. Run from the repo root:

    HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest conversion/tests/test_decoder.py -s

`-s` shows the measured differences. Everything runs in float32 on the CPU.
"""

from __future__ import annotations

import json

import ctk.common as common  # noqa: I001 - must come before transformers

import numpy as np
import pytest
import torch
from transformers.audio_utils import load_audio

from ctk import decoder as dec

#: One clip per language; Arabic, Chinese and Japanese are required.
SAMPLE_IDS = [
    "ar_eg-1672__row_000408",
    "cmn_hans_cn-1972__row_000562",
    "ja_jp-1961__row_000592",
    "en_us-1671__row_000110",
    "de_de-1919__row_000298",
    "ko_kr-1670__row_000138",
]
MODES = ["verbatim", "clean"]
CASES = [(sample_id, mode) for sample_id in SAMPLE_IDS for mode in MODES]

#: Contract section 7, float32 build: logits along the reference tokens.
LOGITS_MAX_ABS = 1e-3


@pytest.fixture(scope="module")
def reference():
    torch.manual_seed(0)
    processor, model, snapshot = common.load_reference("nano")
    samples = {s["sample_id"]: s for s in json.loads((snapshot / "tests/samples.json").read_text())["samples"]}
    return processor, model, snapshot, samples


@pytest.fixture(scope="module")
def modules(reference):
    _, model, _, _ = reference
    return dec.CrossKV(model).eval(), dec.TextDecoderStep(model).eval(), dec.StatefulTextDecoderStep(model).eval()


def _audio(reference, sample_id: str) -> np.ndarray:
    _, _, snapshot, samples = reference
    return load_audio(str(snapshot / "tests" / samples[sample_id]["audio"]), sampling_rate=16000)


_cases: dict[tuple[str, str], dec.ReferenceCase] = {}


def _case(reference, sample_id: str, mode: str) -> dec.ReferenceCase:
    """The reference run of one case, computed once per test session."""
    key = (sample_id, mode)
    if key not in _cases:
        processor, model, _, samples = reference
        language = samples[sample_id]["language"]
        _cases[key] = dec.run_reference(processor, model, sample_id, _audio(reference, sample_id), language, mode)
    return _cases[key]


def _padded_cross(cross_kv: dec.CrossKV, case: dec.ReferenceCase, garbage: bool = False):
    """Cross keys/values and mask for the encoder output padded to 438 frames.

    With `garbage`, the padded rows hold random values instead of zeros: the contract leaves
    them unspecified, so the decoder must not depend on them.
    """
    padded, mask = dec.pad_encoder_output(case.encoder_output, cross_kv.dims.max_encoder_frames)
    if garbage:
        valid = case.encoder_output.shape[1]
        padded[:, valid:] = torch.randn_like(padded[:, valid:]) * 3.0
    with torch.no_grad():
        keys, values = cross_kv(padded)
    return keys, values, mask


def _step_fns(modules, keys, values, mask):
    _, explicit, stateful = modules
    return {
        "explicit": dec.explicit_step_fn(explicit, keys, values, mask),
        "stateful": dec.stateful_step_fn(stateful, keys, values, mask),
    }


@pytest.mark.parametrize(("sample_id", "mode"), CASES)
def test_cross_kv_equals_reference_cache(reference, modules, sample_id, mode):
    case = _case(reference, sample_id, mode)
    cross_kv = modules[0]
    valid = case.encoder_output.shape[1]
    for garbage in (False, True):
        keys, values, _ = _padded_cross(cross_kv, case, garbage)
        key_diff = (keys[:, :, :valid] - case.cross_keys).abs().max().item()
        value_diff = (values[:, :, :valid] - case.cross_values).abs().max().item()
        print(f"\n{sample_id} {mode} garbage={garbage}: cross keys max abs {key_diff:.3g}, values {value_diff:.3g}")
        assert keys.shape == (4, 8, 438, 128)
        assert key_diff <= 1e-5 and value_diff <= 1e-5


@pytest.mark.parametrize(("sample_id", "mode"), CASES)
def test_teacher_forced_logits_match_reference(reference, modules, sample_id, mode):
    case = _case(reference, sample_id, mode)
    keys, values, mask = _padded_cross(modules[0], case)
    fed = case.prompt_ids + case.token_ids[:-1]
    first = len(case.prompt_ids) - 1
    for kind, step in _step_fns(modules, keys, values, mask).items():
        logits = dec.teacher_forced_logits(step, fed)[first:]
        diff = float(np.abs(logits - case.logits).max())
        print(f"\n{sample_id} {mode} {kind}: {len(case.token_ids)} steps, logits max abs diff {diff:.3g}")
        assert diff <= LOGITS_MAX_ABS
        assert (logits.argmax(-1) == np.array(case.token_ids)).all()


@pytest.mark.parametrize(("sample_id", "mode"), CASES)
def test_greedy_loop_reproduces_generate(reference, modules, sample_id, mode):
    case = _case(reference, sample_id, mode)
    assert case.token_ids[-1] == 3, "the reference did not stop on EOS"
    keys, values, mask = _padded_cross(modules[0], case)
    for kind, step in _step_fns(modules, keys, values, mask).items():
        assert dec.greedy_decode(step, case.prompt_ids) == case.token_ids, kind


@pytest.mark.parametrize("max_length", [7, 8, 12, 20])
def test_token_limit_matches_reference_max_length(reference, modules, max_length):
    """`max_length` counts the prompt: with 6 prompt tokens, 7 allows one generated token."""
    processor, model, _, samples = reference
    sample_id = "de_de-1919__row_000298"
    limited = dec.run_reference(
        processor, model, sample_id, _audio(reference, sample_id), "de", "verbatim", max_length=max_length
    )
    assert len(limited.prompt_ids) + len(limited.token_ids) == max_length
    keys, values, mask = _padded_cross(modules[0], limited)
    for kind, step in _step_fns(modules, keys, values, mask).items():
        assert dec.greedy_decode(step, limited.prompt_ids, max_length=max_length) == limited.token_ids, kind


def test_prompt_at_token_limit_is_an_error(reference, modules):
    """The reference refuses a prompt that already fills `max_length`; so does the loop."""
    processor, model, _, _ = reference
    sample_id = "de_de-1919__row_000298"
    with pytest.raises(ValueError):
        dec.run_reference(processor, model, sample_id, _audio(reference, sample_id), "de", "verbatim", max_length=6)
    case = _case(reference, sample_id, "verbatim")
    keys, values, mask = _padded_cross(modules[0], case)
    with pytest.raises(ValueError):
        dec.greedy_decode(_step_fns(modules, keys, values, mask)["explicit"], case.prompt_ids, max_length=6)


@pytest.mark.parametrize(("sample_id", "mode"), CASES[:: len(MODES)])
def test_padded_encoder_frames_do_not_change_logits(reference, modules, sample_id, mode):
    """Logits from the valid frames alone equal those from 438 frames with a mask, zeros or garbage after."""
    case = _case(reference, sample_id, mode)
    cross_kv = modules[0]
    with torch.no_grad():
        keys, values = cross_kv(case.encoder_output)
    unpadded_mask = torch.ones(1, case.encoder_output.shape[1])
    fed = case.prompt_ids + case.token_ids[:-1]
    baselines = {
        kind: dec.teacher_forced_logits(step, fed) for kind, step in _step_fns(modules, keys, values, unpadded_mask).items()
    }
    for garbage in (False, True):
        padded = _padded_cross(cross_kv, case, garbage)
        for kind, step in _step_fns(modules, *padded).items():
            diff = float(np.abs(dec.teacher_forced_logits(step, fed) - baselines[kind]).max())
            print(f"\n{sample_id} {kind} garbage={garbage}: padded vs unpadded logits max abs diff {diff:.3g}")
            assert diff <= 1e-5


# --- Added in review: cases the first round did not cover ----------------------------------


def test_unklang_prompt_reproduces_generate(reference, modules):
    """Language detection: the `<|unklang|>` prompt, on a clip outside SAMPLE_IDS."""
    processor, model, _, _ = reference
    sample_id = "el_gr-1716__row_000235"
    case = dec.run_reference(processor, model, sample_id, _audio(reference, sample_id), None, "verbatim")
    assert 21 in case.prompt_ids
    keys, values, mask = _padded_cross(modules[0], case)
    for kind, step in _step_fns(modules, keys, values, mask).items():
        assert dec.greedy_decode(step, case.prompt_ids) == case.token_ids, kind


@pytest.mark.parametrize("num_samples", [960, 560_000])
def test_encoder_length_limits(reference, modules, num_samples):
    """1 valid encoder frame (960 samples) and all 438 (35 s); no bundled clip reaches 438."""
    processor, model, _, _ = reference
    long = np.concatenate([_audio(reference, "en_us-1852__row_000300"), _audio(reference, "en_us-1671__row_000110")])
    audio = long[16_000 : 16_000 + num_samples] if num_samples < 16_000 else long[:num_samples]
    case = dec.run_reference(processor, model, "en", audio, "en", "verbatim")
    assert case.encoder_output.shape[1] == (1 if num_samples < 16_000 else 438)
    keys, values, mask = _padded_cross(modules[0], case)
    for kind, step in _step_fns(modules, keys, values, mask).items():
        assert dec.greedy_decode(step, case.prompt_ids) == case.token_ids, kind


def test_last_position_matches_reference(reference, modules):
    """Positions up to 511 (the last slot): 512 teacher-forced tokens against the reference's forward."""
    _, model, _, _ = reference
    case = _case(reference, "ko_kr-1670__row_000138", "verbatim")
    fed = case.prompt_ids + case.token_ids[:-1]
    fed += torch.randint(255, 16384, (512 - len(fed),), generator=torch.Generator().manual_seed(0)).tolist()
    with torch.no_grad():
        expected = model(encoder_outputs=(case.encoder_output,), decoder_input_ids=torch.tensor([fed])).logits[0].numpy()
    keys, values, mask = _padded_cross(modules[0], case)
    for kind, step in _step_fns(modules, keys, values, mask).items():
        diff = np.abs(dec.teacher_forced_logits(step, fed) - expected).max(-1)
        print(f"\n512 tokens {kind}: logits max abs diff {diff.max():.3g}, at position 511 {diff[511]:.3g}")
        assert diff.max() <= LOGITS_MAX_ABS


def test_stateful_stale_slots_are_invisible(reference, modules):
    """Clip B on the buffer left by a longer clip A, without `reset`, equals B on a fresh buffer."""
    stateful = modules[2]
    a = _case(reference, "ja_jp-1961__row_000592", "verbatim")
    b = _case(reference, "ar_eg-1672__row_000408", "verbatim")
    assert len(a.token_ids) > len(b.token_ids)
    keys_b, values_b, mask_b = _padded_cross(modules[0], b)
    fed_b = b.prompt_ids + b.token_ids[:-1]
    fresh = dec.teacher_forced_logits(dec.stateful_step_fn(stateful, keys_b, values_b, mask_b), fed_b)
    dec.teacher_forced_logits(dec.stateful_step_fn(stateful, *_padded_cross(modules[0], a)), a.prompt_ids + a.token_ids[:-1])

    def no_reset(token_id: int, position: int) -> np.ndarray:
        with torch.no_grad():
            ids, pos = torch.tensor([[token_id]], dtype=torch.int32), torch.tensor([position], dtype=torch.int32)
            return stateful(ids, pos, keys_b, values_b, mask_b)[0].numpy()

    assert np.array_equal(dec.teacher_forced_logits(no_reset, fed_b), fresh)


@pytest.mark.parametrize("sample_id", SAMPLE_IDS[:3])
def test_ne_rewrite_matches_reference(reference, sample_id):
    """`ne_rewrite` computes the same function: in float32 it meets the same tolerance."""
    _, model, _, _ = reference
    case = _case(reference, sample_id, "verbatim")
    cross_kv = dec.CrossKV(model, ne_rewrite=True).eval()
    keys, values, mask = _padded_cross(cross_kv, case)
    valid = case.encoder_output.shape[1]
    assert (keys[:, :, :valid] - case.cross_keys).abs().max().item() <= 1e-5
    fed = case.prompt_ids + case.token_ids[:-1]
    for step_module, wrap in (
        (dec.TextDecoderStep(model, ne_rewrite=True), dec.explicit_step_fn),
        (dec.StatefulTextDecoderStep(model, ne_rewrite=True), dec.stateful_step_fn),
    ):
        logits = dec.teacher_forced_logits(wrap(step_module.eval(), keys, values, mask), fed)[len(case.prompt_ids) - 1 :]
        diff = float(np.abs(logits - case.logits).max())
        print(f"\n{sample_id} ne_rewrite {type(step_module).__name__}: logits max abs diff {diff:.3g}")
        assert diff <= LOGITS_MAX_ABS
        assert (logits.argmax(-1) == np.array(case.token_ids)).all()


@pytest.mark.parametrize("ne_rewrite", [False, True])
@pytest.mark.parametrize("frames", [320, 438])
def test_prompt_prefill_equals_cross_kv_and_six_steps(reference, frames, ne_rewrite):
    """`PromptPrefill` is `CrossKV` and one `TextDecoderStep` call per prompt token, in one call: the logits
    after the prompt, the six cache slots and the cross-attention keys and values agree, whatever the padded
    rows of the encoder output hold, and the logits are the reference's first row."""
    _, model, _, _ = reference
    cross_kv = dec.CrossKV(model, ne_rewrite).eval()
    step = dec.TextDecoderStep(model, ne_rewrite).eval()
    prefill = dec.PromptPrefill(model, ne_rewrite=ne_rewrite).eval()
    for sample_id, mode in [("ar_eg-1672__row_000408", "verbatim"), ("ja_jp-1961__row_000592", "clean")]:
        case = _case(reference, sample_id, mode)
        valid = case.encoder_output.shape[1]
        assert valid <= frames, "the test clips fit the shorter window"
        padded, mask = dec.pad_encoder_output(case.encoder_output, frames)
        padded[:, valid:] = torch.randn_like(padded[:, valid:]) * 3.0
        with torch.no_grad():
            keys, values = cross_kv(padded)
            run = dec.explicit_step_fn(step, keys, values, mask)
            for position, token in enumerate(case.prompt_ids):
                logits = run(token, position)
            cells = [cell for cell in run.__closure__ if isinstance(cell.cell_contents, torch.Tensor)]
            logits2, new_keys, new_values, keys2, values2 = prefill(
                torch.tensor(case.prompt_ids, dtype=torch.int32), padded, mask)
        count = len(case.prompt_ids)
        caches = [cell.cell_contents for cell in cells if cell.cell_contents.shape[-2:] == (dec.MAX_DECODER_TOKENS, 128)]
        assert len(caches) == 2
        slots = sorted(float((cache[:, :, :count] - new).abs().max()) for cache in caches for new in (new_keys, new_values))
        diffs = {
            "logits": float(np.abs(logits2[0].numpy() - logits).max()),
            "logits vs reference": float(np.abs(logits2[0].numpy() - case.logits[0]).max()),
            "cache slots": max(slots[:2]),  # each cache against its own output: the two smallest of the four
            "cross keys": float((keys2 - keys).abs().max()),
            "cross values": float((values2 - values).abs().max()),
        }
        print(f"\n{sample_id} {mode} frames={frames} ne_rewrite={ne_rewrite}: " + ", ".join(f"{k} {v:.3g}" for k, v in diffs.items()))
        assert new_keys.shape == (4, 4, count, 128) and keys2.shape == (4, 8, frames, 128)
        assert diffs["cross keys"] == 0 and diffs["cross values"] == 0
        assert diffs["logits"] <= 2e-4 and diffs["cache slots"] <= 2e-4
        assert diffs["logits vs reference"] <= LOGITS_MAX_ABS
        assert int(logits2.argmax()) == case.token_ids[0]
