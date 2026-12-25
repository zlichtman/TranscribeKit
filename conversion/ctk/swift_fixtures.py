"""Test fixtures for the Swift front end: `python -m ctk.swift_fixtures`.

Writes into `Tests/TranscribeKitTests/Fixtures/` what the Python reference (`transformers` 5.27.0, the Nano
processor; no model weights) computes for synthetic inputs and for the expected transcripts of the snapshot's
`tests/samples.json`. Every waveform is synthetic; the snapshot's audio clips are not copied, only the SHA-256 of
the float32 samples the reference decodes them to.

Arrays are `.npy` version 1.0, little-endian, C order. Files:

- `hann_window.npy` float32 [400]: `torch.hann_window(400, periodic=False)`.
- `mel_filterbank.npy` float32 [257, 128]: `transformers.audio_utils.mel_filter_bank` as the extractor builds it.
- `randn_<m>.npy` float32 [m]: `torch.randn(m, generator=torch.Generator().manual_seed(m))`, the dither noise.
- `waveform_<name>.npy` float32 [m]; `features_<name>_dither.npy` and `features_<name>_nodither.npy` float32
  [m // 160, 128]: the extractor's `input_features`, valid frames only, with its default dither (1e-5) and with 0.
- `npy_<dtype>.npy`: small arrays of known content for the Swift `.npy` reader (values listed in `npy_values`).
- `chunker.json`: the recipe of a synthetic 100 s waveform (reproducible bit for bit in Swift, see
  `chunker_waveform`), its SHA-256, and for several prefixes of it the chunks `[start, end)` the extractor cuts.
- `transcripts.json`: for all 56 expected transcripts, the ids (prompt, transcript, EOS) and
  `processor.decode(ids, skip_special_tokens=True)`.
- `decode_cases.json`: random and hand-made id sequences (byte-fallback runs, whitespace) with their decoded text.
- `join_cases.json`: chunked ids and the text `processor.decode(..., audio_chunk_index=...)` joins them into.
- `test_audio.json`: per snapshot clip, the sample count and SHA-256 of the reference's float32 samples.
- `manifest.json`: library versions, extractor settings and the file list with sizes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from ctk import common  # before transformers: importing it points HF_HOME at the local cache

import torch
from transformers import AutoProcessor
from transformers.audio_utils import load_audio, mel_filter_bank

FIXTURES_DIR = common.REPO_ROOT / "Tests" / "TranscribeKitTests" / "Fixtures"
MAX_TOTAL_BYTES = 3 * 1024 * 1024
SAMPLE_RATE = 16000

#: Synthetic waveforms for the features: name -> sample count (0.5 s; an odd count near 3.2 s; 6 s; and 0.5 s of
#: digital silence, whose features are the dither alone, or with dither off the float32 round-off of constant bins).
WAVEFORMS = {"short": 8000, "odd": 51203, "long": 96001, "silence": 8000}
#: Lengths of torch.randn fixtures: the scalar path (< 16), whole and partial blocks of 16, and the waveforms.
RANDN_LENGTHS = sorted({*range(1, 18), 31, 32, 33, 48, 100, 1000, 4097, *WAVEFORMS.values()})


def save(name: str, array: np.ndarray) -> None:
    """Saves C-ordered; the native byte order of this Mac (arm64) is little-endian, as the contract requires."""
    np.save(FIXTURES_DIR / name, np.ascontiguousarray(array))


def write_json(name: str, data) -> None:
    (FIXTURES_DIR / name).write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def sha256_float32(samples: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(samples, dtype="<f4").tobytes()).hexdigest()


# ---------------------------------------------------------------- feature extractor


def synthetic_waveform(num_samples: int, seed: int) -> np.ndarray:
    """Tones, a linear chirp from 100 Hz to 7 kHz and white noise under a slow envelope, with exact-zero gaps:
    one at the start (frames that see only padding and silence) and two inside."""
    rng = np.random.default_rng(seed)
    t = np.arange(num_samples) / SAMPLE_RATE
    duration = num_samples / SAMPLE_RATE
    x = 0.20 * np.sin(2 * np.pi * 220.0 * t + 0.3)
    x += 0.08 * np.sin(2 * np.pi * 1375.5 * t + 1.1)
    x += 0.03 * np.sin(2 * np.pi * 3150.0 * t + 2.0)
    x += 0.10 * np.sin(2 * np.pi * (100.0 * t + 0.5 * (6900.0 / duration) * t * t))
    x += 0.02 * rng.standard_normal(num_samples)
    x *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t)
    for start_s, end_s in ((0.0, 0.05), (0.30 * duration, 0.30 * duration + 0.08), (0.71 * duration, 0.78 * duration)):
        x[int(start_s * SAMPLE_RATE) : int(end_s * SAMPLE_RATE)] = 0.0
    return x.astype(np.float32)


def reference_features(extractor, waveform: np.ndarray, dither: float) -> np.ndarray:
    """The extractor's features of one waveform (no padding: it is alone in the batch), valid frames only."""
    saved = extractor.dither
    extractor.dither = dither
    try:
        out = extractor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    finally:
        extractor.dither = saved
    frames = int(out["attention_mask"][0].sum())
    assert frames == len(waveform) // 160, (frames, len(waveform))
    return out["input_features"][0, :frames].numpy().astype(np.float32)


def write_frontend_fixtures(extractor) -> None:
    save("hann_window.npy", torch.hann_window(400, periodic=False).numpy())
    filters = mel_filter_bank(
        num_frequency_bins=257, num_mel_filters=128, min_frequency=0.0, max_frequency=8000.0,
        sampling_rate=SAMPLE_RATE, norm="slaney", mel_scale="slaney", dtype=np.float32,
    )
    assert np.array_equal(filters.T, extractor.mel_filters.numpy())
    save("mel_filterbank.npy", filters.astype(np.float32))
    for m in RANDN_LENGTHS:
        save(f"randn_{m}.npy", torch.randn(m, generator=torch.Generator().manual_seed(m), dtype=torch.float32).numpy())
    for seed, (name, m) in enumerate(WAVEFORMS.items()):
        waveform = np.zeros(m, dtype=np.float32) if name == "silence" else synthetic_waveform(m, seed)
        save(f"waveform_{name}.npy", waveform)
        save(f"features_{name}_dither.npy", reference_features(extractor, waveform, extractor.dither))
        save(f"features_{name}_nodither.npy", reference_features(extractor, waveform, 0.0))


# ---------------------------------------------------------------- .npy reader


def npy_values() -> dict[str, np.ndarray]:
    """Arrays of known content; the Swift test spells out the same values."""
    return {
        "float32": np.array([[0.0, 1.5, -2.25], [3.4028235e38, 1e-45, -0.0]], dtype=np.float32),
        "float16": np.array([0.5, -1.25, 65504.0, 2.0**-24, np.inf, -0.0], dtype=np.float16),
        "int32": np.array([[-2147483648, -1, 0], [1, 2, 2147483647]], dtype=np.int32),
        "int64": np.array([-(2**40), -1, 0, 2**40 + 1], dtype=np.int64),
    }


# ---------------------------------------------------------------- chunker

#: The 100 s chunker waveform: noise of amplitude `base` except in the listed spans `[start, end)` of samples.
#: The spans are placed in the search regions (the last 5 s of each 35 s span) of the cuts they are meant to win:
#: a quiet span covering two whole energy windows of equal amplitude (decided by the noise itself), an exact-zero
#: span covering two whole windows (a tie at 0: the first window wins), and two quiet spans of close amplitude.
#: Exact zeros also fill the last window of the first search region, which the reference does not examine.
CHUNKER_SPANS = [
    (100_000, 140_000, 0.3),
    (530_000, 535_000, 0.001),
    (558_400, 560_000, 0.0),
    (1_020_000, 1_024_000, 0.0),
    (1_200_000, 1_300_000, 0.25),
    (1_512_000, 1_514_000, 0.0011),
    (1_545_000, 1_547_000, 0.0010),
]
CHUNKER_BASE_AMPLITUDE = 0.1
CHUNKER_SEED = 20261209
CHUNKER_TOTAL = 1_600_000
#: Prefixes: 0.5 s; 30 s (fast path); 30 s + 1 (splitter, one chunk); 35 s; 35 s + 1 (first cut); about 77 s; 100 s.
CHUNKER_LENGTHS = [8000, 480_000, 480_001, 560_000, 560_001, 1_234_567, CHUNKER_TOTAL]


def chunker_waveform() -> np.ndarray:
    """`amplitude[i] * (u[i] - 0.5)` in float32, where `u[i]` is the top 24 bits of a 32-bit hash of `i` scaled by
    2^-24. Every operation is exact or one correctly rounded float32 product, so Swift reproduces it bit for bit.

    hash(i): x = (i * 0x9E3779B9 + seed) mod 2^32; x ^= x >> 16; x *= 0x7FEB352D; x ^= x >> 15; x *= 0x846CA68B;
    x ^= x >> 16 (multiplications mod 2^32).
    """
    x = np.arange(CHUNKER_TOTAL, dtype=np.uint64)
    x = (x * 0x9E3779B9 + CHUNKER_SEED) & 0xFFFFFFFF
    x ^= x >> 16
    x = (x * 0x7FEB352D) & 0xFFFFFFFF
    x ^= x >> 15
    x = (x * 0x846CA68B) & 0xFFFFFFFF
    x ^= x >> 16
    u = (x >> 8).astype(np.float32) * np.float32(2.0**-24)
    amplitude = np.full(CHUNKER_TOTAL, CHUNKER_BASE_AMPLITUDE, dtype=np.float32)
    for start, end, value in CHUNKER_SPANS:
        amplitude[start:end] = np.float32(value)
    return (amplitude * (u - np.float32(0.5))).astype(np.float32)


def reference_chunks(extractor, waveform: np.ndarray) -> list[list[int]]:
    """The chunks `[start, end)` that the extractor's `__call__` cuts: its fast path (no split up to
    `max_audio_clip_s - overlap_chunk_second`), else `_split_audio_chunks_energy`, recorded as it runs."""
    recorded: list[list[int]] = []
    original = extractor._split_audio_chunks_energy

    def recording(speech: torch.Tensor) -> list[torch.Tensor]:
        chunks = original(speech)
        start = 0
        for chunk in chunks:
            recorded.append([start, start + len(chunk)])
            start += len(chunk)
        return chunks

    extractor._split_audio_chunks_energy = recording
    try:
        out = extractor(waveform, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    finally:
        del extractor._split_audio_chunks_energy
    if not recorded:
        recorded = [[0, len(waveform)]]
    assert len(out["audio_chunk_index"]) == len(recorded)
    return recorded


def write_chunker_fixture(extractor) -> None:
    waveform = chunker_waveform()
    cases = [{"num_samples": n, "chunks": reference_chunks(extractor, waveform[:n])} for n in CHUNKER_LENGTHS]
    write_json("chunker.json", {
        "seed": CHUNKER_SEED,
        "num_samples": CHUNKER_TOTAL,
        "base_amplitude": CHUNKER_BASE_AMPLITUDE,
        "spans": [{"start": s, "end": e, "amplitude": a} for s, e, a in CHUNKER_SPANS],
        "sha256_float32": sha256_float32(waveform),
        "cases": cases,
    })


# ---------------------------------------------------------------- tokenizer


def transcript_ids(tokenizer, prompt_ids: list[int], text: str) -> list[int]:
    """What `generate` returns for a transcript: the prompt, the transcript's ids, then EOS."""
    return prompt_ids + tokenizer.encode(text, add_special_tokens=False) + [tokenizer.eos_token_id]


def write_transcript_fixture(processor, samples: list[dict]) -> list[dict]:
    tokenizer = processor.tokenizer
    cases = []
    for sample in samples:
        for mode in ("verbatim", "clean"):
            output = sample["outputs"][mode]
            prompt = list(output["decoder_prompt_ids"])
            ids = transcript_ids(tokenizer, prompt, output["transcript"])
            text = processor.decode(ids, skip_special_tokens=True)
            cases.append({
                "sample_id": sample["sample_id"], "language": sample["language"], "mode": mode,
                "prompt_ids": prompt, "ids": ids, "text": text,
                "equals_expected_transcript": text == output["transcript"],
            })
    write_json("transcripts.json", cases)
    return cases


def write_decode_fixture(processor) -> None:
    """Sequences that stress the decoder chain: random ids over the whole vocabulary, runs of byte tokens (valid
    and invalid UTF-8, split code points), whitespace that Python's `str.strip` removes but U+0020 alone isn't,
    and ids past the vocabulary (dropped)."""
    tokenizer = processor.tokenizer
    byte = lambda b: 255 + b  # noqa: E731  (`<0x00>` is id 255)
    word = tokenizer.convert_tokens_to_ids("▁")
    hand_made = [
        [],
        [word],
        [word, word],
        [3, 2, 0],
        [byte(b) for b in "é中🎙".encode()],
        [byte(b) for b in "中".encode()][:2],
        [byte(0xE4), byte(0xB8), 300, byte(0xAD)],
        [byte(0xC0), byte(0x80)],
        [byte(0xED), byte(0xA0), byte(0x80)],
        [byte(0xF4), byte(0x90), byte(0x80), byte(0x80)],
        [byte(0xFF)],
        [byte(0x41), byte(0xFF), byte(0x42)],
        [byte(0x1C), 300, byte(0x1F)],
        [byte(b) for b in "\u0085x ".encode()],
        [byte(b) for b in "　​　".encode()],
        [byte(0x20), byte(0x20), 300, byte(0x09)],
        [word, byte(0x0A), 300, byte(0x0D), word],
        [4, byte(0x20), 3, 300],
        [byte(0x2D), tokenizer.vocab_size, 99_999, byte(0x2D)],
    ]
    rng = np.random.default_rng(7)
    random_cases = []
    for _ in range(150):
        length = int(rng.integers(1, 40))
        ids = []
        for _ in range(length):
            pick = rng.random()
            if pick < 0.35:
                ids.append(int(rng.integers(255, 511)))
            elif pick < 0.45:
                ids.append(int(rng.integers(0, 255)))
            elif pick < 0.55:
                ids.append(word)
            else:
                ids.append(int(rng.integers(511, tokenizer.vocab_size)))
        random_cases.append(ids)
    cases = [{"ids": ids, "text": processor.decode(ids, skip_special_tokens=True)} for ids in hand_made + random_cases]
    write_json("decode_cases.json", cases)


def write_join_fixture(processor, transcripts: list[dict]) -> None:
    """Long-audio joining as `processor.decode(rows, audio_chunk_index=...)` does it, one audio per case."""
    tokenizer = processor.tokenizer
    by_language: dict[str, list[dict]] = {}
    for case in transcripts:
        if case["mode"] == "verbatim":
            by_language.setdefault(case["language"], []).append(case)
    unklang = by_language["en"][0]["prompt_ids"][:-1] + [tokenizer.convert_tokens_to_ids("<|unklang|>")]
    word = tokenizer.convert_tokens_to_ids("▁")

    def body(case: dict) -> list[int]:
        return case["ids"][len(case["prompt_ids"]):]

    cases = []
    for language, pair in sorted(by_language.items()):
        prompt = pair[0]["prompt_ids"]
        rows = [prompt + body(pair[0]), prompt + [3], prompt + [word, 3], prompt + body(pair[1])]
        cases.append({"language": language, "rows": rows})
    for languages in (["zh"], ["ja"], ["en"], ["zh", "en"], ["en", "ja", "ko"], ["ko"]):
        rows = [unklang + body(by_language[language][0]) for language in languages]
        cases.append({"language": None, "rows": rows})
    cases.append({"language": None, "rows": [unklang + [3], unklang + [word, 3]]})
    for case in cases:
        index = [(0, chunk) for chunk in range(len(case["rows"]))]
        (case["text"],) = processor.decode(case["rows"], skip_special_tokens=True, audio_chunk_index=index)
    write_json("join_cases.json", cases)


# ---------------------------------------------------------------- audio loader


def write_audio_fixture(processor, snapshot: Path, samples: list[dict]) -> None:
    clips = []
    for sample in samples:
        waveform = np.asarray(load_audio(str(snapshot / "tests" / sample["audio"]),
                                         sampling_rate=processor.feature_extractor.sampling_rate), dtype=np.float32)
        clips.append({"audio": sample["audio"], "num_samples": len(waveform), "sha256_float32": sha256_float32(waveform)})
    write_json("test_audio.json", clips)


# ---------------------------------------------------------------- main


def main() -> None:
    snapshot = common.snapshot_dir("nano")
    processor = AutoProcessor.from_pretrained(snapshot)
    extractor = processor.feature_extractor
    samples = json.loads((snapshot / "tests" / "samples.json").read_text(encoding="utf-8"))["samples"]

    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIXTURES_DIR.iterdir():
        old.unlink()

    write_frontend_fixtures(extractor)
    for dtype, values in npy_values().items():
        save(f"npy_{dtype}.npy", values)
    write_chunker_fixture(extractor)
    transcripts = write_transcript_fixture(processor, samples)
    write_decode_fixture(processor)
    write_join_fixture(processor, transcripts)
    write_audio_fixture(processor, snapshot, samples)

    import tokenizers
    import transformers

    files = {p.name: p.stat().st_size for p in sorted(FIXTURES_DIR.iterdir())}
    write_json("manifest.json", {
        "generator": "python -m ctk.swift_fixtures",
        "source_repo": common.repo_id("nano"),
        "snapshot": snapshot.name,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                     "tokenizers": tokenizers.__version__, "numpy": np.__version__},
        "feature_extractor": {key: getattr(extractor, key) for key in (
            "sampling_rate", "n_fft", "win_length", "hop_length", "preemphasis", "dither",
            "max_audio_clip_s", "overlap_chunk_second", "min_energy_window_samples")},
        "files": files,
    })
    total = sum(p.stat().st_size for p in FIXTURES_DIR.iterdir())
    mismatched = [c["sample_id"] + "/" + c["mode"] for c in transcripts if not c["equals_expected_transcript"]]
    print(f"wrote {len(files) + 1} files, {total / 1e6:.2f} MB, to {FIXTURES_DIR}")
    print(f"decode(encode(transcript)) differs from samples.json for: {mismatched or 'none'}")
    if total > MAX_TOTAL_BYTES:
        raise SystemExit(f"fixtures are {total} bytes, over the budget of {MAX_TOTAL_BYTES}")


if __name__ == "__main__":
    main()
