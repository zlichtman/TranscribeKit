"""Manifest and result files (docs/research/17-evaluation-plan.md, sections 6.3 and 6.4).

Both are JSON Lines in UTF-8. A manifest is a header line (`"type": "manifest"`) and one `"utterance"` line per
utterance; `audio` paths are relative to the header's `audio_root`, itself relative to the manifest's folder unless
absolute. A result file is append-only: a `"run"` header, one `"result"` line per utterance, and a `"summary"`
line when a pass ends. A resumed run appends a new `"run"` line (host conditions change between sessions) whose
`system`, `decoding` and `manifest.sha256` must equal the first one's, then only the utterances not yet present.
An interrupted write can leave a partial last line; resuming drops it, so at most one utterance is lost.

Token ids in results exclude the prompt and the end-of-text token; `ended_with_eos` says whether the chunk ended
with it. Chunk bounds `start`/`end` are `[start, end)` in samples at 16 kHz. Times are seconds.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

FORMAT_VERSION = 1

#: Header fields that must be equal for results to be appended to an existing file.
RESUME_KEYS = ("system", "decoding")

_UTTERANCE_FIELDS = ("id", "audio", "language", "text")
_RESULT_FIELDS = ("id", "text", "chunks", "error")


class FormatError(ValueError):
    """A manifest or result file that does not follow the format."""


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def dumps(record: dict) -> str:
    """One JSON Lines line (without the newline): UTF-8 text kept as is, no NaN."""
    return json.dumps(record, ensure_ascii=False, allow_nan=False)


def _parse_lines(path: Path, allow_partial_last: bool) -> tuple[list[dict], int]:
    """The records of a JSON Lines file, and the byte length of its complete lines.

    With `allow_partial_last`, a last line that does not parse (an interrupted write) is left out.
    """
    data = path.read_bytes()
    records, offset = [], 0
    lines = data.split(b"\n")
    for index, line in enumerate(lines):
        is_last = index == len(lines) - 1
        if line.strip():
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                if allow_partial_last and (is_last or all(not rest.strip() for rest in lines[index + 1 :])):
                    break
                raise FormatError(f"{path}: line {index + 1} is not JSON: {error}") from None
        offset += len(line) + (0 if is_last else 1)
    return records, offset


@dataclass
class Manifest:
    """A manifest file: its header, its utterances in file order, and the SHA-256 of the file."""

    path: Path
    header: dict
    utterances: list[dict]
    sha256: str

    @property
    def name(self) -> str:
        return self.header["name"]

    @property
    def audio_root(self) -> Path:
        root = Path(self.header["audio_root"])
        return root if root.is_absolute() else (self.path.parent / root)

    def audio_path(self, utterance: dict) -> Path:
        return self.audio_root / utterance["audio"]

    def by_id(self) -> dict[str, dict]:
        return {utterance["id"]: utterance for utterance in self.utterances}


def load_manifest(path: Path) -> Manifest:
    """Reads and checks a manifest: header first, required fields present, ids unique, counts consistent."""
    path = Path(path)
    records, _ = _parse_lines(path, allow_partial_last=False)
    if not records or records[0].get("type") != "manifest":
        raise FormatError(f"{path}: the first line is not a manifest header")
    header = records[0]
    if header.get("format_version") != FORMAT_VERSION:
        raise FormatError(f"{path}: format_version {header.get('format_version')}, expected {FORMAT_VERSION}")
    utterances = records[1:]
    seen = set()
    for number, utterance in enumerate(utterances, start=2):
        if utterance.get("type") != "utterance":
            raise FormatError(f"{path}: line {number} is not an utterance")
        missing = [field for field in _UTTERANCE_FIELDS if field not in utterance]
        if missing:
            raise FormatError(f"{path}: line {number} lacks {missing}")
        if utterance["id"] in seen:
            raise FormatError(f"{path}: duplicate id {utterance['id']!r}")
        seen.add(utterance["id"])
    if header.get("num_utterances") != len(utterances):
        raise FormatError(f"{path}: header says {header.get('num_utterances')} utterances, file has {len(utterances)}")
    return Manifest(path=path, header=header, utterances=utterances, sha256=sha256_file(path))


def write_manifest(path: Path, header: dict, utterances: list[dict]) -> Manifest:
    """Writes a manifest, filling in the header's `type`, `format_version`, `num_utterances` and
    `total_duration_s` (the sum of the utterances' `duration_s`)."""
    path = Path(path)
    header = {
        "type": "manifest",
        "format_version": FORMAT_VERSION,
        **{key: value for key, value in header.items() if key not in ("type", "format_version")},
        "num_utterances": len(utterances),
        "total_duration_s": round(sum(u.get("duration_s") or 0.0 for u in utterances), 3),
    }
    lines = [dumps(header)] + [dumps({"type": "utterance", **u}) for u in utterances]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_manifest(path)


@dataclass
class Results:
    """A result file: its first header, every header (one per session), results by id in file order, and the
    summary lines."""

    path: Path
    header: dict
    headers: list[dict]
    results: dict[str, dict]
    summaries: list[dict]

    def missing(self, manifest: Manifest) -> list[str]:
        """Ids of the manifest with no result."""
        return [u["id"] for u in manifest.utterances if u["id"] not in self.results]


def _check_result(path: Path, record: dict) -> None:
    missing = [field for field in _RESULT_FIELDS if field not in record]
    if missing:
        raise FormatError(f"{path}: result {record.get('id')!r} lacks {missing}")
    for chunk in record["chunks"]:
        for field in ("start", "end", "token_ids", "ended_with_eos"):
            if field not in chunk:
                raise FormatError(f"{path}: result {record['id']!r} has a chunk without {field!r}")


def _same_run(first: dict, other: dict) -> list[str]:
    """Header fields that differ between two sessions of one result file."""
    differing = [key for key in RESUME_KEYS if first.get(key) != other.get(key)]
    if first.get("manifest", {}).get("sha256") != other.get("manifest", {}).get("sha256"):
        differing.append("manifest.sha256")
    return differing


def load_results(path: Path, allow_partial_last: bool = True) -> Results:
    """Reads and checks a result file. Ids must be unique; every session's header must match the first."""
    path = Path(path)
    records, _ = _parse_lines(path, allow_partial_last)
    if not records or records[0].get("type") != "run":
        raise FormatError(f"{path}: the first line is not a run header")
    headers, results, summaries = [], {}, []
    for record in records:
        kind = record.get("type")
        if kind == "run":
            if record.get("format_version") != FORMAT_VERSION:
                raise FormatError(f"{path}: format_version {record.get('format_version')}")
            if headers and (differing := _same_run(headers[0], record)):
                raise FormatError(f"{path}: a later session differs in {differing}")
            headers.append(record)
        elif kind == "result":
            _check_result(path, record)
            if record["id"] in results:
                raise FormatError(f"{path}: duplicate result for {record['id']!r}")
            results[record["id"]] = record
        elif kind == "summary":
            summaries.append(record)
        else:
            raise FormatError(f"{path}: unknown line type {kind!r}")
    return Results(path=path, header=headers[0], headers=headers, results=results, summaries=summaries)


class ResultWriter:
    """Appends results to a file, starting it or resuming it.

    Without `resume`, an existing file is an error (results are never overwritten silently). With `resume`, the
    file's header must match `header` in `system`, `decoding` and `manifest.sha256`; a partial last line is cut
    off; `done` holds the ids already there.
    """

    def __init__(self, path: Path, header: dict, resume: bool):
        self.path = Path(path)
        self.header = {"type": "run", "format_version": FORMAT_VERSION, **header}
        self.done: set[str] = set()
        if self.path.exists():
            if not resume:
                raise FileExistsError(f"{self.path} exists; pass --resume to continue it")
            existing = load_results(self.path)
            if differing := _same_run(existing.header, self.header):
                raise SystemExit(
                    f"{self.path}: cannot resume, the existing run differs in {differing}:\n"
                    + "\n".join(f"  {key}: {existing.header.get(key)} != {self.header.get(key)}"
                                for key in differing if key in self.header)
                )
            self.done = set(existing.results)
            _, complete = _parse_lines(self.path, allow_partial_last=True)
            with open(self.path, "r+b") as file:
                file.truncate(complete)
                file.seek(complete - 1)
                if file.read(1) != b"\n":
                    file.write(b"\n")
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")
        self._write(self.header)

    def _write(self, record: dict) -> None:
        self._file.write(dumps(record) + "\n")
        self._file.flush()

    def write(self, result: dict) -> None:
        """Appends one result line and flushes it."""
        record = {"type": "result", **result}
        _check_result(self.path, record)
        self._write(record)
        self.done.add(record["id"])

    def finish(self, summary: dict) -> None:
        """Appends the summary line and closes the file."""
        self._write({"type": "summary", **summary})
        self._file.close()
