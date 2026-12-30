"""Shared helpers: where things live, and how the PyTorch reference is loaded.

Import this module before `transformers` or `huggingface_hub`: it points the Hugging Face
cache at `work.nosync/hf` unless `HF_HOME` is already set.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = Path(os.environ.get("CTK_WORK_DIR", REPO_ROOT / "work.nosync"))
os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf"))

PARITY_DIR = WORK_DIR / "parity"
COREML_DIR = WORK_DIR / "coreml"

#: The project's name, as written into exported models' metadata (the one place it is spelled).
PROJECT_NAME = "TranscribeKit"

#: Short names accepted wherever a model is asked for.
MODELS = {
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "2b": "CohereLabs/cohere-transcribe-2.0",
}

#: Fixed sizes of the Core ML models (docs/model-contract.md, section 1).
MAX_FEATURE_FRAMES = 3500
MAX_DECODER_TOKENS = 512

SNAPSHOT_FILES = ["*.json", "*.jinja", "model.safetensors", "alignment_tokenizer/*", "tests/*"]


def repo_id(model: str) -> str:
    """The Hub id for a short name ('nano', '2b'), or the argument itself."""
    return MODELS.get(model, model)


def short_name(model: str) -> str:
    """The short name for a Hub id, or the argument itself."""
    for name, repo in MODELS.items():
        if model in (name, repo):
            return name
    return model.split("/")[-1]


def snapshot_dir(model: str) -> Path:
    """Local snapshot folder of a model, downloading the needed files on first use."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id(model), allow_patterns=SNAPSHOT_FILES))


def encoder_frames(feature_frames: int) -> int:
    """Encoder frames produced for `feature_frames` valid feature frames."""
    n = feature_frames
    for _ in range(3):
        n = (n + 1) // 2
    return n


#: Exports and checks refuse to start with less free disk space than this, in GB (conversion/README.md,
#: "Disk space": every Core ML load can add a cache entry of the model's full size).
MIN_FREE_DISK_GB = 100.0


def free_disk_gb(path: Path = REPO_ROOT) -> float:
    """Free space, in GB (10^9 bytes), on the disk that holds `path`."""
    import shutil

    return shutil.disk_usage(path).free / 1e9


def require_free_disk(minimum_gb: float = MIN_FREE_DISK_GB) -> None:
    """Raises `SystemExit` with the cleanup command if the disk has less than `minimum_gb` free."""
    free = free_disk_gb()
    if free < minimum_gb:
        raise SystemExit(
            f"only {free:.0f} GB free on disk (need {minimum_gb:.0f} GB): run "
            "`work.nosync/venv/bin/python -m ctk.clean` to delete this project's Core ML caches, then retry"
        )


#: Stable home of the Python checks' compiled models (`compiled_model`). Not beside the
#: package: the Swift runtime prefers a `.mlmodelc` in a variant folder, and a stale one
#: there would silently shadow a re-exported package.
COMPILED_DIR = WORK_DIR / "compiled"


def compiled_model(package: Path) -> Path:
    """`package` compiled once to a stable `.mlmodelc` under `COMPILED_DIR`, recompiled when
    the package's model or weights change.

    Loading that `.mlmodelc` with `coremltools.models.CompiledMLModel` reuses one Core ML
    cache entry across loads; loading the `.mlpackage` with `MLModel` compiles it into a new
    temporary folder each time, and each of those adds a cache entry of the model's full
    size. The package is identified by the size and modification time of the files under
    its `Data/` folder, not by `Manifest.json`, which coremltools rewrites whenever it opens
    a package; a changed signature means a new compile, and so a new cache entry.
    """
    import json
    import shutil

    import coremltools as ct

    package = package.resolve()
    try:
        key = package.relative_to(WORK_DIR.resolve())
    except ValueError:
        key = package.relative_to(package.anchor)
    compiled = (COMPILED_DIR / key).with_suffix(".mlmodelc")
    stamp = compiled.with_name(compiled.name + ".source.json")
    signature = json.dumps(
        sorted(
            [str(path.relative_to(package)), path.stat().st_size, path.stat().st_mtime_ns]
            for path in (package / "Data").rglob("*")
            if path.is_file()
        )
    )
    if not compiled.exists() or not stamp.exists() or stamp.read_text() != signature:
        compiled.parent.mkdir(parents=True, exist_ok=True)
        if compiled.exists():
            shutil.rmtree(compiled)
        ct.models.utils.compile_model(str(package), str(compiled))
        stamp.write_text(signature)
    return compiled


def load_reference(model: str, device: str = "cpu"):
    """The reference: processor and float32 model with eager attention, in eval mode.

    Returns `(processor, model, snapshot_dir)`.
    """
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    snapshot = snapshot_dir(model)
    processor = AutoProcessor.from_pretrained(snapshot)
    reference = AutoModelForSpeechSeq2Seq.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager"
    )
    return processor, reference.to(device).eval(), snapshot
