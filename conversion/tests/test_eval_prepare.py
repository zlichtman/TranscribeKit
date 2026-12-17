"""The readers of ctk.eval.prepare on small synthetic sources shaped like the real ones (no network)."""

import csv
import hashlib
import io
import json
import tarfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import soundfile

from ctk.eval import datasets, formats, prepare


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to use the network")

    monkeypatch.setattr(prepare.urllib.request, "urlopen", refuse)


class FakeSource(prepare.Source):
    """A Source that serves files from a dict instead of the network (for every repository)."""

    def __init__(self, files):
        super().__init__("repo", "rev", allow_download=True)
        self.files = files

    def other(self, repo, revision):
        return self

    def read(self, path):
        data = self.files[path]
        self.bytes_read += len(data)
        return data


def audio_bytes(seconds=1.0, rate=16000, fmt="WAV", subtype="PCM_16"):
    t = np.arange(int(seconds * rate)) / rate
    buffer = io.BytesIO()
    soundfile.write(buffer, (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), rate, format=fmt, subtype=subtype)
    return buffer.getvalue()


def test_store_audio_keeps_16k_files_and_resamples_others(tmp_path):
    flac = audio_bytes(fmt="FLAC")
    stored = prepare.store_audio(flac, tmp_path, "a")
    assert stored["audio"] == "a.flac" and (tmp_path / "a.flac").read_bytes() == flac
    assert stored["num_samples"] == 16000 and stored["sha256"] == hashlib.sha256(flac).hexdigest()
    stored = prepare.store_audio(audio_bytes(rate=44100), tmp_path, "b")
    info = soundfile.info(tmp_path / "b.wav")
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "FLOAT")
    assert stored["num_samples"] == info.frames == 16000


def test_parquet_reader(tmp_path):
    spec = datasets.REGISTRY["oasr-voxpopuli"]
    ids = [f"20181210-0900-PLENARY-en_20181210-22:04:{i:02d}_4" for i in range(8)]
    table = pa.table({"audio": [{"bytes": audio_bytes(0.5), "path": f"{i}.wav"} for i in ids], "id": ids,
                      "text": [f"text {i}" for i in range(8)]})
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    source = FakeSource({spec.files[0]: buffer.getvalue()})
    utterances = prepare.read_parquet(spec, source, 3, tmp_path)
    assert [u["id"] for u in utterances] == datasets.select(spec.key, ids, 3)
    first = utterances[0]
    assert ":" not in first["audio"]  # ids become safe file names
    assert first["group"] == first["id"].split("_")[0]
    assert first["text"] == f"text {ids.index(first['id'])}"
    assert (tmp_path / first["audio"]).exists()


def test_e22_reader_keeps_whole_sessions(tmp_path):
    spec = datasets.REGISTRY["oasr-e22"]
    chunks, files = [], {}
    for session in range(4):
        for index in range(3):
            name = f"s{session}_chunk_{index}.wav"
            chunks.append({"id": f"id-{session}-{index}", "parent_id": f"s{session}", "chunk_index": index,
                           "file_name": name})
            files[f"audio/{name}"] = audio_bytes(0.3)
    files[spec.files[0]] = "\n".join(json.dumps(c) for c in chunks).encode()
    files[spec.extra["text_file"]] = "\n".join(
        json.dumps({"id": f"s{s}", "transcript": f"session {s} text"}) for s in range(4)).encode()
    utterances = prepare.read_e22(spec, FakeSource(files), 2, tmp_path)
    sessions = datasets.select(spec.key, [f"s{s}" for s in range(4)], 2)
    assert sorted({u["parent_id"] for u in utterances}) == sorted(sessions)
    assert len(utterances) == 6
    assert all(u["text"] == f"session {u['parent_id'][1:]} text" and u["group"] == u["parent_id"] for u in utterances)
    assert [u["chunk_index"] for u in utterances if u["parent_id"] == sessions[0]] == [0, 1, 2]


def test_fleurs_reader(tmp_path, monkeypatch):
    monkeypatch.setattr(datasets, "FLEURS_LANGUAGES", {"en_us": "en", "cmn_hans_cn": "zh"})
    spec = datasets.REGISTRY["fleurs14"]
    files = {}
    for config in ("en_us", "cmn_hans_cn"):
        rows = [[str(1000 + i // 2), f"{config}{i}.wav", f"Raw {i}.", f"raw {i}", "phon", "16000", "MALE"]
                for i in range(6)]
        files[f"data/{config}/test.tsv"] = "\n".join("\t".join(r) for r in rows).encode()
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w:gz") as tar:
            for row in rows:
                data = audio_bytes(0.2, subtype="FLOAT")
                info = tarfile.TarInfo(f"test/{row[1]}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        files[f"data/{config}/audio/test.tar.gz"] = archive.getvalue()
    utterances = prepare.read_fleurs(spec, FakeSource(files), 2, tmp_path)
    assert len(utterances) == 4
    zh = [u for u in utterances if u["language"] == "zh"]
    assert len(zh) == 2 and all(u["id"].startswith("cmn_hans_cn/") for u in zh)
    first = utterances[0]
    assert first["text"].startswith("Raw ") and first["tags"]["transcription"].startswith("raw ")
    assert first["group"] == first["id"].rsplit("/", 1)[0]
    assert (tmp_path / first["audio"]).exists()


def test_hush_reader_takes_headline_clips_only(tmp_path):
    spec = datasets.REGISTRY["hush"]
    rows, files = [], {}
    for i, category in enumerate(["silence", "noise", "music", "nonverbal", "speech+nonspeech", "music"]):
        data = audio_bytes(0.4)
        files[f"clips/c{i}.wav"] = data
        rows.append({"id": f"c{i}", "category": category, "subcategory": "x", "file": f"clips/c{i}.wav",
                     "sha256": hashlib.sha256(data).hexdigest()})
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    files["clips.csv"] = table.getvalue().encode()
    files["holdout.csv"] = b"id,category\nc5,music\n"
    utterances = prepare.read_hush(spec, FakeSource(files), None, tmp_path)
    assert sorted(u["id"] for u in utterances) == ["c0", "c1", "c2"]
    assert all(u["text"] == "" and u["group"] == u["tags"]["category"] for u in utterances)


def test_prepare_refuses_without_permission(tmp_path):
    with pytest.raises(SystemExit, match="allow-download"):
        prepare.Source("r", "v", allow_download=False).read("x")
    with pytest.raises(SystemExit, match="not fetched"):
        prepare.prepare("oasr-giga", "quick", allow_download=True, eval_dir=tmp_path)


def test_existing_manifest_is_verified(tmp_path):
    audio = tmp_path / "audio" / "s"
    audio.mkdir(parents=True)
    (audio / "a.wav").write_bytes(audio_bytes(0.1))
    manifest = formats.write_manifest(
        tmp_path / "manifests" / "hush-q.jsonl", {"name": "hush-q", "set": "hush", "audio_root": "../audio/s"},
        [{"id": "a", "audio": "a.wav", "language": "en", "text": "", "sha256": formats.sha256_file(audio / "a.wav")}])
    assert prepare.verify(manifest) == []
    (audio / "a.wav").write_bytes(b"changed")
    assert prepare.verify(manifest) == ["a"]
