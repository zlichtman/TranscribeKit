"""Manifest and result files of the evaluation harness (ctk.eval.formats): reading, checks, resume."""

import json

import pytest

from ctk.eval import formats


def utterance(i, **extra):
    return {"id": f"u{i}", "audio": f"u{i}.wav", "language": "en", "text": f"text {i}", "duration_s": 1.5, **extra}


def header(**extra):
    return {"system": {"kind": "swift", "variant": "nano-fp16"}, "decoding": {"mode": "verbatim", "language": "given"},
            "manifest": {"name": "m", "sha256": "abc"}, "host": {"load_avg_1m": 1.0}, **extra}


def result(i, text="hello"):
    return {"id": f"u{i}", "text": text, "chunks": [{"start": 0, "end": 16000, "token_ids": [5, 6], "ended_with_eos": True}],
            "error": None}


def test_manifest_round_trip(tmp_path):
    path = tmp_path / "manifests" / "m.jsonl"
    manifest = formats.write_manifest(path, {"name": "m", "set": "s", "audio_root": "../audio/s"},
                                      [utterance(1), utterance(2)])
    assert manifest.header["num_utterances"] == 2
    assert manifest.header["total_duration_s"] == 3.0
    assert manifest.header["format_version"] == formats.FORMAT_VERSION
    assert manifest.audio_path(manifest.utterances[0]) == tmp_path / "manifests" / "../audio/s" / "u1.wav"
    assert manifest.sha256 == formats.sha256_file(path)
    assert [u["type"] for u in manifest.utterances] == ["utterance", "utterance"]


def test_manifest_checks(tmp_path):
    path = tmp_path / "m.jsonl"
    formats.write_manifest(path, {"name": "m", "set": "s", "audio_root": "/abs"}, [utterance(1)])
    assert formats.load_manifest(path).audio_root.as_posix() == "/abs"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines + [lines[1]]) + "\n")
    with pytest.raises(formats.FormatError, match="duplicate id|utterances"):
        formats.load_manifest(path)
    record = json.loads(lines[1])
    del record["text"]
    path.write_text("\n".join([lines[0], json.dumps(record)]) + "\n")
    with pytest.raises(formats.FormatError, match="lacks"):
        formats.load_manifest(path)
    path.write_text(lines[1] + "\n")
    with pytest.raises(formats.FormatError, match="header"):
        formats.load_manifest(path)


def test_results_write_and_read(tmp_path):
    path = tmp_path / "r.jsonl"
    writer = formats.ResultWriter(path, header(), resume=False)
    writer.write(result(1))
    writer.write(result(2, text="Grüße, 你好"))
    writer.finish({"utterances": 2, "errors": 0})
    results = formats.load_results(path)
    assert list(results.results) == ["u1", "u2"]
    assert results.results["u2"]["text"] == "Grüße, 你好"
    assert "你好" in path.read_text(encoding="utf-8")  # UTF-8, not escaped
    assert results.summaries == [{"type": "summary", "utterances": 2, "errors": 0}]
    assert results.header["format_version"] == formats.FORMAT_VERSION
    with pytest.raises(FileExistsError):
        formats.ResultWriter(path, header(), resume=False)


def test_resume_skips_done_and_drops_a_partial_line(tmp_path):
    path = tmp_path / "r.jsonl"
    writer = formats.ResultWriter(path, header(), resume=False)
    writer.write(result(1))
    writer._file.close()
    with open(path, "a", encoding="utf-8") as file:  # an interrupted write
        file.write('{"type": "result", "id": "u2", "te')
    resumed = formats.ResultWriter(path, header(host={"load_avg_1m": 3.0}), resume=True)
    assert resumed.done == {"u1"}
    resumed.write(result(2))
    resumed.finish({"utterances": 1, "errors": 0})
    results = formats.load_results(path, allow_partial_last=False)
    assert list(results.results) == ["u1", "u2"]
    assert len(results.headers) == 2


@pytest.mark.parametrize("change", [{"system": {"kind": "swift", "variant": "nano-fp32"}},
                                    {"decoding": {"mode": "clean", "language": "given"}},
                                    {"manifest": {"name": "m", "sha256": "other"}}])
def test_resume_refuses_another_run(tmp_path, change):
    path = tmp_path / "r.jsonl"
    formats.ResultWriter(path, header(), resume=False).finish({"utterances": 0, "errors": 0})
    with pytest.raises(SystemExit, match="cannot resume"):
        formats.ResultWriter(path, header(**change), resume=True)


def test_results_reject_bad_lines(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text(json.dumps({"type": "run", "format_version": 1, **header()}) + "\n"
                    + json.dumps({"type": "result", "id": "u1", "text": "x", "chunks": [{"start": 0}], "error": None}) + "\n")
    with pytest.raises(formats.FormatError, match="chunk without"):
        formats.load_results(path)
    path.write_text(json.dumps({"type": "run", "format_version": 1, **header()}) + "\n"
                    + json.dumps({"type": "result", **result(1)}) + "\n" + json.dumps({"type": "result", **result(1)}) + "\n")
    with pytest.raises(formats.FormatError, match="duplicate"):
        formats.load_results(path)


def test_missing_ids(tmp_path):
    manifest = formats.write_manifest(tmp_path / "m.jsonl", {"name": "m", "set": "s", "audio_root": "."},
                                      [utterance(1), utterance(2)])
    path = tmp_path / "r.jsonl"
    writer = formats.ResultWriter(path, header(), resume=False)
    writer.write(result(2))
    writer.finish({})
    assert formats.load_results(path).missing(manifest) == ["u1"]
