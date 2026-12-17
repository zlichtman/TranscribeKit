"""Manifests and audio for the test sets: `python -m ctk.eval.prepare --set KEY --tier quick`.

Writes `work.nosync/eval/manifests/<set>-<q|r>.jsonl` (`bundled28.jsonl` for the bundled clips) and the selected
utterances' audio under `work.nosync/eval/audio/<set>/`. Audio that is 16 kHz mono as shipped is stored byte for
byte (FLAC or WAV); anything else is decoded and resampled once with the reference's own loader
(`transformers.audio_utils.load_audio`, soundfile and soxr) and stored as 16 kHz float32 WAV, so that the reference
and the Swift runtime read the same samples. Every stored file's SHA-256 goes into the manifest.

Sources are read over HTTPS at their pinned revision (`https://huggingface.co/datasets/<repo>/resolve/<revision>/
<path>`), whole files into memory, with no token; nothing but the selected utterances is written. Reading the
network needs `--allow-download`, and sets whose terms are not clearly permissive are refused
(`DatasetSpec.fetch_allowed`). Downloaded bytes are data: parsed with pyarrow, csv, json, tarfile and soundfile,
never executed. Running again with an existing manifest only checks the stored files' hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import re
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import soundfile

from ctk import common
from ctk.eval import datasets, formats

EVAL_DIR = common.WORK_DIR / "eval"
TIERS = {"quick": "q", "release": "r"}
SAMPLE_RATE = 16000
_CREATED_BY = "ctk.eval.prepare 1"


class Source:
    """Reads files of one Hub dataset at a pinned revision, over HTTPS, if downloads are allowed."""

    def __init__(self, repo: str, revision: str, allow_download: bool):
        self.repo, self.revision, self.allow_download = repo, revision, allow_download
        self.bytes_read = 0

    def other(self, repo: str, revision: str) -> Source:
        """A source for another repository, with the same permission to download."""
        return Source(repo, revision, self.allow_download)

    def url(self, path: str) -> str:
        return f"https://huggingface.co/datasets/{self.repo}/resolve/{self.revision}/{path}"

    def read(self, path: str) -> bytes:
        if not self.allow_download:
            raise SystemExit(f"reading {self.url(path)} needs --allow-download")
        request = urllib.request.Request(self.url(path), headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=600) as response:
            data = response.read()
        self.bytes_read += len(data)
        return data


def safe_name(utterance_id: str) -> str:
    """A file name for an id: characters other than letters, digits, `.`, `-` and `_` become `_`."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", utterance_id)


def store_audio(data: bytes, folder: Path, name: str) -> dict:
    """Stores one utterance's audio under `folder` and returns its manifest fields (`audio` relative to the set's
    audio folder, `sha256`, `num_samples`, `duration_s`)."""
    info = soundfile.info(io.BytesIO(data))
    folder.mkdir(parents=True, exist_ok=True)
    if info.samplerate == SAMPLE_RATE and info.channels == 1 and info.format in ("FLAC", "WAV"):
        path = folder / f"{name}.{info.format.lower()}"
        path.write_bytes(data)
        num_samples = info.frames
    else:
        from transformers.audio_utils import load_audio

        with tempfile.TemporaryDirectory() as scratch:
            shipped = Path(scratch) / f"shipped.{info.format.lower()}"
            shipped.write_bytes(data)
            samples = load_audio(str(shipped), sampling_rate=SAMPLE_RATE, backend="soundfile")
        path = folder / f"{name}.wav"
        soundfile.write(path, np.asarray(samples, dtype=np.float32), SAMPLE_RATE, subtype="FLOAT")
        num_samples = len(samples)
    return {"audio": path.name, "sha256": formats.sha256_file(path), "num_samples": num_samples,
            "duration_s": round(num_samples / SAMPLE_RATE, 4)}


# MARK: readers. Each returns (utterances, source facts for the header) and stores the selected audio.


def read_bundled(spec: datasets.DatasetSpec, manifest_dir: Path) -> tuple[list[dict], dict, str]:
    """The 28 clips bundled with the Nano snapshot: audio stays in the snapshot. Returns utterances, source and
    the audio root relative to the manifest folder."""
    snapshot = common.snapshot_dir("nano")
    samples = json.loads((snapshot / "tests" / "samples.json").read_text(encoding="utf-8"))["samples"]
    utterances = []
    for sample in samples:
        path = snapshot / "tests" / sample["audio"]
        sha = formats.sha256_file(path)
        if sha != sample["audio_sha256"]:
            raise SystemExit(f"{path}: SHA-256 {sha} is not samples.json's {sample['audio_sha256']}")
        frames = soundfile.info(path).frames
        utterances.append({
            "id": sample["sample_id"], "audio": sample["audio"], "sha256": sha, "num_samples": frames,
            "duration_s": round(frames / SAMPLE_RATE, 4), "language": sample["language"],
            "text": sample["reference"], "group": sample["sample_id"], "parent_id": None, "chunk_index": None,
            "tags": {"config": sample["sample_id"].split("-")[0]},
            "expected": {mode: output["transcript"] for mode, output in sample["outputs"].items()},
        })
    source = {"repo": spec.repo, "revision": snapshot.name, "file": "tests/samples.json", "text_field": "reference"}
    return utterances, source, os.path.relpath(snapshot / "tests", manifest_dir)


def _audio_bytes(cell: dict) -> bytes:
    if not cell or not cell.get("bytes"):
        raise ValueError("a parquet row has no embedded audio bytes")
    return cell["bytes"]


def read_parquet(spec: datasets.DatasetSpec, source: Source, count: int | None, audio_dir: Path) -> list[dict]:
    import pyarrow.parquet as pq

    tables = [pq.read_table(io.BytesIO(source.read(path))) for path in spec.files]
    rows = [row for table in tables for row in table.to_pylist()]
    by_id = {str(row["id"]): row for row in rows}
    if len(by_id) != len(rows):
        raise SystemExit(f"{spec.key}: duplicate ids in the source")
    utterances = []
    for utterance_id in datasets.select(spec.key, list(by_id), count):
        row = by_id[utterance_id]
        stored = store_audio(_audio_bytes(row["audio"]), audio_dir, safe_name(utterance_id))
        tags = {key: row[key] for key in ("speaker_id", "gender", "snr_db") if key in row}
        utterances.append({"id": utterance_id, **stored, "language": "en", "text": row[spec.text_field],
                           "group": datasets.group_of(spec, utterance_id, row), "parent_id": None,
                           "chunk_index": None, "tags": tags})
    return utterances


def read_e22(spec: datasets.DatasetSpec, source: Source, sessions: int | None, audio_dir: Path) -> list[dict]:
    chunks = [json.loads(line) for line in source.read(spec.files[0]).decode("utf-8").splitlines() if line.strip()]
    texts_source = source.other(spec.extra["text_repo"], spec.extra["text_revision"])
    parents = [json.loads(line) for line in texts_source.read(spec.extra["text_file"]).decode("utf-8").splitlines()
               if line.strip()]
    if texts_source is not source:
        source.bytes_read += texts_source.bytes_read
    text_of = {str(p["id"]): p[spec.text_field] for p in parents}
    chosen = set(datasets.select(spec.key, sorted({str(c["parent_id"]) for c in chunks}), sessions))
    utterances = []
    for chunk in sorted(chunks, key=lambda c: (str(c["parent_id"]), c["chunk_index"])):
        parent = str(chunk["parent_id"])
        if parent not in chosen:
            continue
        data = source.read(f"{spec.extra['audio_dir']}/{chunk['file_name']}")
        stored = store_audio(data, audio_dir, safe_name(chunk["id"]))
        utterances.append({"id": chunk["id"], **stored, "language": "en", "text": text_of[parent], "group": parent,
                           "parent_id": parent, "chunk_index": chunk["chunk_index"], "tags": {}})
    return utterances


def read_fleurs(spec: datasets.DatasetSpec, source: Source, count: int | None, audio_dir: Path) -> list[dict]:
    utterances = []
    for config, language in datasets.FLEURS_LANGUAGES.items():
        table = source.read(f"data/{config}/test.tsv").decode("utf-8")
        rows = {}
        for fields in csv.reader(io.StringIO(table), delimiter="\t", quoting=csv.QUOTE_NONE):
            if not fields:
                continue
            numeric_id, file_name, raw, normalized = fields[0], fields[1], fields[2], fields[3]
            rows[f"{config}/{numeric_id}/{file_name}"] = {"file": file_name, "raw_transcription": raw,
                                                          "transcription": normalized, "gender": fields[-1]}
        chosen = datasets.select(spec.key, list(rows), count)
        wanted = {rows[i]["file"]: i for i in chosen}
        found: dict[str, bytes] = {}
        with tarfile.open(fileobj=io.BytesIO(source.read(f"data/{config}/audio/test.tar.gz")), mode="r:gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if member.isfile() and name in wanted:
                    found[name] = tar.extractfile(member).read()
        missing = sorted(set(wanted) - set(found))
        if missing:
            raise SystemExit(f"fleurs14/{config}: {len(missing)} selected files not in the archive: {missing[:3]}")
        for utterance_id in chosen:
            row = rows[utterance_id]
            stored = store_audio(found[row["file"]], audio_dir / config, Path(row["file"]).stem)
            stored["audio"] = f"{config}/{stored['audio']}"
            utterances.append({"id": utterance_id, **stored, "language": language, "text": row[spec.text_field],
                               "group": utterance_id.rsplit("/", 1)[0], "parent_id": None, "chunk_index": None,
                               "tags": {"gender": row["gender"], "transcription": row["transcription"]}})
    return utterances


def read_hush(spec: datasets.DatasetSpec, source: Source, count: int | None, audio_dir: Path) -> list[dict]:
    clips = list(csv.DictReader(io.StringIO(source.read("clips.csv").decode("utf-8"))))
    held_out = {row["id"] for row in csv.DictReader(io.StringIO(source.read("holdout.csv").decode("utf-8")))}
    headline = {row["id"]: row for row in clips
                if row["category"] in spec.extra["headline_categories"] and row["id"] not in held_out}
    utterances = []
    for clip_id in datasets.select(spec.key, list(headline), count):
        row = headline[clip_id]
        data = source.read(row["file"])
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise SystemExit(f"hush/{clip_id}: SHA-256 differs from clips.csv")
        stored = store_audio(data, audio_dir, safe_name(clip_id))
        utterances.append({"id": clip_id, **stored, "language": "en", "text": "", "group": row["category"],
                           "parent_id": None, "chunk_index": None,
                           "tags": {"category": row["category"], "subcategory": row["subcategory"]}})
    return utterances


READERS = {"oasr-parquet": read_parquet, "e22-chunked": read_e22, "fleurs": read_fleurs, "hush": read_hush}


def manifest_name(spec: datasets.DatasetSpec, tier: str) -> str:
    return spec.key if spec.reader == "local" else f"{spec.key}-{TIERS[tier]}"


def verify(manifest: formats.Manifest) -> list[str]:
    """Utterances whose stored audio is missing or has another SHA-256 than the manifest's."""
    bad = []
    for utterance in manifest.utterances:
        path = manifest.audio_path(utterance)
        if not path.exists() or formats.sha256_file(path) != utterance["sha256"]:
            bad.append(utterance["id"])
    return bad


def prepare(key: str, tier: str, allow_download: bool, eval_dir: Path = EVAL_DIR) -> formats.Manifest:
    spec = datasets.REGISTRY[key]
    manifest_dir = eval_dir / "manifests"
    path = manifest_dir / f"{manifest_name(spec, tier)}.jsonl"
    if path.exists():
        manifest = formats.load_manifest(path)
        bad = verify(manifest)
        if bad:
            raise SystemExit(f"{path}: {len(bad)} audio files missing or changed, e.g. {bad[:3]}")
        print(f"{path}: {len(manifest.utterances)} utterances, every audio file present and unchanged")
        return manifest
    header = {"name": manifest_name(spec, tier), "set": spec.key, "license": spec.license,
              "sample_rate": SAMPLE_RATE, "created_by": _CREATED_BY}
    scoring = {"normalizer": "oasr@5c801ba", "unit": "word", "cer_languages": ["zh", "ja", "ko"],
               "group": spec.group, "merge": "parent_id" if spec.reader == "e22-chunked" else None}
    if spec.reader == "local":
        utterances, source, audio_root = read_bundled(spec, manifest_dir)
        header |= {"source": source, "subset": {"tier": "all", "rule": "all"}, "audio_root": audio_root}
    else:
        if not spec.fetch_allowed:
            raise SystemExit(f"{key}: not fetched this round (license: {spec.license})")
        if spec.reader not in READERS:
            raise SystemExit(f"{key}: no reader")
        count = spec.quick if tier == "quick" else None
        audio_dir = eval_dir / "audio" / spec.key
        source = Source(spec.repo, spec.revision, allow_download)
        utterances = READERS[spec.reader](spec, source, count, audio_dir)
        print(f"{key}: read {source.bytes_read / 1e9:.2f} GB over the network")
        stratum = {"fleurs": "language", "e22-chunked": "session"}.get(spec.reader)
        header |= {
            "source": {"repo": spec.repo, "revision": spec.revision, "config": spec.config, "split": spec.split,
                       "files": list(spec.files), "text_field": spec.text_field, **spec.extra},
            "subset": {"tier": tier, "rule": "sha256-rank", "salt": datasets.SALT, "per_stratum": count,
                       "stratum": stratum},
            "audio_root": os.path.relpath(audio_dir, manifest_dir),
        }
    header["scoring"] = scoring
    manifest = formats.write_manifest(path, header, utterances)
    print(f"wrote {path}: {len(utterances)} utterances, {manifest.header['total_duration_s'] / 3600:.2f} h")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", required=True, choices=sorted(datasets.REGISTRY))
    parser.add_argument("--tier", default="quick", choices=sorted(TIERS))
    parser.add_argument("--allow-download", action="store_true", help="allow reading the source over HTTPS")
    parser.add_argument("--eval-dir", type=Path, default=EVAL_DIR)
    args = parser.parse_args()
    prepare(args.set, args.tier, args.allow_download, args.eval_dir)


if __name__ == "__main__":
    main()
