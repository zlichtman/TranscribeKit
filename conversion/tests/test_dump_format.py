"""Checks one parity dump per model against docs/model-contract.md, section 5.

Run after `python -m ctk.dump_reference`: `HF_HUB_OFFLINE=1 work.nosync/venv/bin/python -m pytest conversion/tests`.
A model without a dump of the case is skipped.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from ctk import common

CASE = "en_us-1671__row_000110__verbatim"
VOCABULARY = 16384
MEL_BINS = 128
HOP = 160
ENCODER_WIDTH = {"nano": 768, "2b": 1280}
META_KEYS = {
    "model", "source_repo", "revision", "sample_id", "language", "mode", "dither", "num_samples",
    "num_feature_frames", "num_encoder_frames", "prompt_ids", "token_ids", "text", "expected_text",
    "matches_expected", "versions",
}  # fmt: skip


def load_npy(path) -> np.ndarray:
    """Loads an array after checking the header: format 1.0, little-endian float32, C order."""
    with open(path, "rb") as file:
        assert np.lib.format.read_magic(file) == (1, 0), f"{path.name}: not .npy version 1.0"
        shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(file)
    assert not fortran_order, f"{path.name}: not C order"
    assert dtype == np.dtype("<f4"), f"{path.name}: {dtype}, not little-endian float32"
    array = np.load(path, allow_pickle=False)
    assert array.shape == shape
    return array


@pytest.fixture(params=sorted(ENCODER_WIDTH))
def dump(request):
    folder = common.PARITY_DIR / request.param / CASE
    if not folder.is_dir():
        pytest.skip(f"no dump at {folder}")
    return request.param, folder


def test_dump_matches_contract(dump):
    model, folder = dump
    assert {path.name for path in folder.iterdir()} == {
        "meta.json", "audio.npy", "features.npy", "encoder_output.npy", "logits.npy",
    }  # fmt: skip
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert META_KEYS <= meta.keys()
    assert meta["model"] == model and meta["source_repo"] == common.repo_id(model)
    assert f"{meta['sample_id']}__{meta['mode']}" == CASE

    audio = load_npy(folder / "audio.npy")
    features = load_npy(folder / "features.npy")
    encoder_output = load_npy(folder / "encoder_output.npy")
    logits = load_npy(folder / "logits.npy")

    n, s, k = meta["num_feature_frames"], meta["num_encoder_frames"], len(meta["token_ids"])
    assert audio.shape == (meta["num_samples"],)
    assert n == meta["num_samples"] // HOP
    assert s == common.encoder_frames(n)
    assert features.shape == (n, MEL_BINS)
    assert encoder_output.shape == (s, ENCODER_WIDTH[model])
    assert logits.shape == (k, VOCABULARY)
    assert np.isfinite(features).all() and np.isfinite(encoder_output).all() and np.isfinite(logits).all()

    assert len(meta["prompt_ids"]) == 6
    assert logits.argmax(-1).tolist() == meta["token_ids"]
    assert meta["matches_expected"] == (meta["text"] == meta["expected_text"])


def test_text_is_decoding_of_token_ids(dump):
    from transformers import AutoProcessor

    model, folder = dump
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    processor = AutoProcessor.from_pretrained(common.snapshot_dir(model))
    assert processor.decode(meta["token_ids"], skip_special_tokens=True) == meta["text"]
