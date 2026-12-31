"""`ctk.package` on tiny synthetic variant folders (pytest's tmp_path only).

The three "models" are one-op Core ML programs built with coremltools and saved without being
loaded (`skip_model_load`), then compiled by `xcrun coremlcompiler`, which only writes files:
no test loads a model, so none adds a Core ML cache entry. No test touches work.nosync or the
network.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest

from ctk import package as P

CONFIG = {
    "format_version": 1,
    "variant": "tiny-fp16",
    "source_repo": "CohereLabs/cohere-transcribe-2.0-nano",
    "source_revision": "0" * 40,
    "precision": "fp16",
    "decoder": {"kind": "explicit"},
    "tokens": {"languages": {"en": 62, "de": 76}},
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Packaging must never contact the network."""

    def refuse(*args, **kwargs):
        raise AssertionError("ctk.package tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


def _tiny_package(path: Path, options: dict[str, str] | None = None) -> Path:
    import coremltools as ct
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.mil import types

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, 4), dtype=types.fp32)])
    def prog(x):
        return mb.add(x=x, y=1.0, name="y")

    model = ct.convert(prog, convert_to="mlprogram", skip_model_load=True,
                       minimum_deployment_target=ct.target.macOS15)
    model.short_description = f"tiny {path.stem}"
    for key, value in (options or {}).items():
        model.user_defined_metadata[key] = value
    model.save(str(path))
    return path


@pytest.fixture(scope="module")
def packages(tmp_path_factory) -> Path:
    """Three tiny packages, built once per module (conversion takes a second)."""
    root = tmp_path_factory.mktemp("pkgs")
    _tiny_package(root / "AudioEncoder.mlpackage", {"activation": "exact", "qk_scale": "256", "precision": "fp16"})
    _tiny_package(root / "CrossKV.mlpackage")
    _tiny_package(root / "TextDecoder.mlpackage")
    return root


@pytest.fixture
def variant(tmp_path, packages) -> Path:
    folder = tmp_path / "coreml" / "tiny-fp16"
    folder.mkdir(parents=True)
    import shutil

    for name in ("AudioEncoder", "CrossKV", "TextDecoder"):
        shutil.copytree(packages / f"{name}.mlpackage", folder / f"{name}.mlpackage")
    (folder / "config.json").write_text(json.dumps(CONFIG))
    (folder / "tokenizer.json").write_text('{"model": "tiny"}')
    return folder


def _run(variant: Path, tmp_path: Path, **kwargs) -> P.VariantResult:
    return P.package_variant(variant, tmp_path / "out", tmp_path / "state", log=lambda *_: None, **kwargs)


def test_layout_and_manifest(variant, tmp_path):
    result = _run(variant, tmp_path)
    out = tmp_path / "out" / "tiny-fp16"
    assert sorted(p.name for p in out.iterdir()) == [
        "AudioEncoder.mlmodelc", "CrossKV.mlmodelc", "TextDecoder.mlmodelc", "config.json", "manifest.json",
        "tokenizer.json"]
    assert set(result.compiled) == {"AudioEncoder", "CrossKV", "TextDecoder"}
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["source_repo"] == CONFIG["source_repo"]
    assert manifest["source_revision"] == CONFIG["source_revision"]
    assert manifest["models"]["AudioEncoder"]["export_options"] == {"activation": "exact", "precision": "fp16",
                                                                     "qk_scale": "256"}
    assert "version" in manifest["models"]["AudioEncoder"]["converter"]
    # Every file but the manifest is listed, with the right size and hash.
    on_disk = {p.relative_to(out).as_posix(): p for p in out.rglob("*") if p.is_file() and p.name != "manifest.json"}
    assert {e["path"] for e in manifest["files"]} == set(on_disk)
    for entry in manifest["files"]:
        data = on_disk[entry["path"]].read_bytes()
        assert entry["size"] == len(data)
        assert entry["sha256"] == hashlib.sha256(data).hexdigest()
    assert manifest["total_size"] == sum(e["size"] for e in manifest["files"])
    assert (out / "config.json").read_bytes() == (variant / "config.json").read_bytes()
    assert P.verify_variant(out) == []


def test_rerun_reuses_everything(variant, tmp_path):
    _run(variant, tmp_path)
    manifest_before = (tmp_path / "out" / "tiny-fp16" / "manifest.json").read_text()
    again = _run(variant, tmp_path)
    assert again.compiled == {}
    assert sorted(again.reused) == ["AudioEncoder", "CrossKV", "TextDecoder"]
    assert again.hashed_bytes == 0
    # Nothing changed, so the manifest (and its timestamp) is left as it was.
    assert (tmp_path / "out" / "tiny-fp16" / "manifest.json").read_text() == manifest_before


def test_changed_package_is_recompiled(variant, tmp_path):
    _run(variant, tmp_path)
    weights = next((variant / "CrossKV.mlpackage" / "Data").rglob("model.mlmodel"))
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    again = _run(variant, tmp_path)
    assert set(again.compiled) == {"CrossKV"}
    assert sorted(again.reused) == ["AudioEncoder", "TextDecoder"]


def test_manifest_json_rewrite_alone_does_not_recompile(variant, tmp_path):
    """coremltools rewrites a package's Manifest.json whenever it opens one; that is not a change."""
    _run(variant, tmp_path)
    manifest = variant / "AudioEncoder.mlpackage" / "Manifest.json"
    manifest.write_text(manifest.read_text())
    assert _run(variant, tmp_path).compiled == {}


def test_stale_files_are_removed_and_verify_catches_tampering(variant, tmp_path):
    _run(variant, tmp_path)
    out = tmp_path / "out" / "tiny-fp16"
    (out / "TextDecoder-stateful.mlmodelc").mkdir()
    (out / "TextDecoder-stateful.mlmodelc" / "x").write_text("old")
    _run(variant, tmp_path)
    assert not (out / "TextDecoder-stateful.mlmodelc").exists()
    tokenizer = out / "tokenizer.json"
    tokenizer.write_text('{"model": "TINY"}')  # same size, other bytes
    assert any("SHA-256" in p for p in P.verify_variant(out))
    (out / "extra.txt").write_text("x")
    assert any("not in the manifest" in p for p in P.verify_variant(out))


def test_missing_model_is_an_error(variant, tmp_path):
    import shutil

    shutil.rmtree(variant / "CrossKV.mlpackage")
    with pytest.raises(P.PackagingError, match="CrossKV"):
        _run(variant, tmp_path)


def test_stateful_kind_packages_the_stateful_decoder():
    assert P.model_names({"decoder": {"kind": "stateful"}})[-1] == "TextDecoder-stateful"
    # Format 2: two models, no CrossKV.
    assert P.model_names({"format_version": 2, "decoder": {"kind": "prefill"}}) == ["AudioEncoder", "TextDecoder"]
    with pytest.raises(P.PackagingError):
        P.model_names({"decoder": {"kind": "other"}})


def test_repository_files(variant, tmp_path):
    _run(variant, tmp_path)
    out = tmp_path / "out"
    warnings = P.write_repository_files(out, "someone/some-repo", "https://example.invalid/pkg")
    readme = (out / "README.md").read_text()
    front, body = readme.split("---\n")[1], readme.split("---\n", 2)[2]
    assert "license: apache-2.0" in front
    assert "- CohereLabs/cohere-transcribe-2.0-nano" in front
    assert "library_name: coreml" in front and "- en" in front and "- de" in front
    assert "someone/some-repo" in body and "https://example.invalid/pkg" in body
    assert "{{" not in readme
    assert "`tiny-fp16`" in body and "not measured yet" in body  # no facts for this variant
    assert any("tiny-fp16" in w for w in warnings)
    assert hashlib.sha256((out / "LICENSE").read_bytes()).hexdigest() == P.APACHE_2_SHA256
    notice = (out / "NOTICE").read_text()
    assert "not made, endorsed" in notice and "{{" not in notice


def test_examples_name_nano_8bit_when_the_release_holds_it():
    # The examples name the variant the card recommends first, wherever it sorts in the tables.
    assert P.example_variant([{"variant": "nano-fp16"}, {"variant": "nano-8bit"}, {"variant": "2b-fp16"}]) == "nano-8bit"
    assert P.example_variant([{"variant": "2b-8bit"}, {"variant": "2b-fp16"}]) == "2b-8bit"


def test_wrong_license_text_is_refused(variant, tmp_path):
    _run(variant, tmp_path)
    templates = tmp_path / "templates"
    templates.mkdir()
    for name in ("model-card.md", "NOTICE-models.txt", "variants.json"):
        (templates / name).write_bytes((P.TEMPLATE_DIR / name).read_bytes())
    (templates / "LICENSE-2.0.txt").write_text("MIT License\n")
    with pytest.raises(P.PackagingError, match="Apache"):
        P.write_repository_files(tmp_path / "out", "a/b", "https://example.invalid", template_dir=templates)


def test_render_refuses_unfilled_placeholders():
    with pytest.raises(P.PackagingError, match="MISSING"):
        P.render("{{A}} {{MISSING}}", {"A": "x"})


def test_state_is_per_output_folder(variant, tmp_path):
    """Packaging into a second folder must not make the first one look up to date."""
    _run(variant, tmp_path)
    weights = next((variant / "CrossKV.mlpackage" / "Data").rglob("model.mlmodel"))
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
    P.package_variant(variant, tmp_path / "other", tmp_path / "state", log=lambda *_: None)
    assert set(_run(variant, tmp_path).compiled) == {"CrossKV"}


def _git(root: Path, *arguments: str) -> str:
    return subprocess.run(["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                           *arguments], check=True, capture_output=True, text=True).stdout.strip()


def _repository(root: Path, conversion_text: str, extra: str = "") -> Path:
    (root / "conversion").mkdir(parents=True)
    (root / "conversion" / "export.py").write_text(conversion_text)
    (root / "other.txt").write_text(extra)
    _git(root, "init", "-q", "-b", "main")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "first")
    return root


def test_published_code_names_the_public_commit_only_when_it_holds_this_code(tmp_path):
    here = _repository(tmp_path / "here", "code\n", extra="private notes\n")
    public = _repository(tmp_path / "public", "code\n")
    url = "https://example.invalid/owner/package"
    # Not pushed yet: refused.
    with pytest.raises(P.PackagingError, match="not on a remote branch"):
        P.published_code(public, url, repo_root=here)
    remote = tmp_path / "remote.git"
    _git(tmp_path, "init", "-q", "--bare", str(remote))
    _git(public, "remote", "add", "origin", str(remote))
    _git(public, "push", "-q", "-u", "origin", "main")
    assert P.published_code(public, url, repo_root=here) == {"repository": url, "commit": _git(public, "rev-parse", "HEAD")}
    # Uncommitted conversion code here, or anything uncommitted in the public checkout: refused.
    (here / "conversion" / "export.py").write_text("changed\n")
    with pytest.raises(P.PackagingError, match="uncommitted"):
        P.published_code(public, url, repo_root=here)
    # Committed, the two trees differ: refused.
    _git(here, "commit", "-q", "-am", "changed")
    with pytest.raises(P.PackagingError, match="different conversion code"):
        P.published_code(public, url, repo_root=here)
    (public / "other.txt").write_text("edited\n")
    with pytest.raises(P.PackagingError, match="uncommitted"):
        P.published_code(public, url, repo_root=here)


def test_manifest_keeps_its_record_until_the_content_changes_or_restamp(variant, tmp_path, monkeypatch):
    out = tmp_path / "out" / "tiny-fp16" / "manifest.json"
    monkeypatch.setattr(P, "git_commit", lambda: {"commit": "a" * 40, "conversion_code_modified": True})
    _run(variant, tmp_path)
    first = out.read_text()
    assert "published_code" not in json.loads(first)
    # Another commit and a published commit, nothing else changed: the manifest stays as it is.
    monkeypatch.setattr(P, "git_commit", lambda: {"commit": "b" * 40, "conversion_code_modified": False})
    published = {"repository": "https://example.invalid/owner/package", "commit": "c" * 40}
    _run(variant, tmp_path, published=published)
    assert out.read_text() == first
    # With restamp it is written anew, with the new record, and no model file is touched.
    again = _run(variant, tmp_path, published=published, restamp=True)
    assert again.compiled == {}
    manifest = json.loads(out.read_text())
    assert manifest["repository_when_packaged"] == {"commit": "b" * 40, "conversion_code_modified": False}
    assert manifest["published_code"] == published
    assert manifest["files"] == json.loads(first)["files"]
    assert P.verify_variant(out.parent) == []
