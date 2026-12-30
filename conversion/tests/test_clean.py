"""`ctk.clean` on a fake caches folder and a fake temporary folder (pytest's tmp_path only).

No test touches a real cache or temporary folder: every path below is under `tmp_path`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from ctk import clean as C
from ctk import common


def _file(path: Path, size: int = 10) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)
    return path


@pytest.fixture
def tree(tmp_path: Path) -> dict[str, Path]:
    caches, temp = tmp_path / "Caches", tmp_path / "T"
    paths = {
        # Removed: the Core ML cache of this project's processes.
        "python_cache": _file(caches / "python" / C.CACHE_FOLDER / "a" / "model.bundle", 100).parents[1],
        "parity_cache": _file(caches / "ctk-parity" / C.CACHE_FOLDER / "b", 50).parent,
        "demo_cache": _file(caches / "local.transcribekit.TranscribeDemo" / C.CACHE_FOLDER / "d").parent,
        # Kept: other files of the same process folder, and other apps' caches.
        "python_other": _file(caches / "python" / "Cache.db"),
        "other_app_cache": _file(caches / "Safari" / C.CACHE_FOLDER / "c").parent,
        # Removed: model leftovers at the top of the temporary folder.
        "temp_compiled": _file(temp / "x.mlmodelc" / "model.mil").parent,
        "temp_package": _file(temp / "y.mlpackage" / "Manifest.json").parent,
        "temp_tmp_with_model": _file(temp / "tmpab12" / "AudioEncoder.mlmodelc" / "coremldata.bin").parents[1],
        # Kept: tmp folders without a model, other folders and files, nested models elsewhere.
        "temp_tmp_without_model": _file(temp / "tmpzz" / "notes.txt").parent,
        "temp_other_folder": _file(temp / "com.apple.Something" / "z.mlmodelc" / "f").parents[1],
        "temp_file": _file(temp / "tmpfile.mlmodelc.txt"),
    }
    return {"caches": caches, "temp": temp, **paths}


REMOVED = ["python_cache", "parity_cache", "demo_cache", "temp_compiled", "temp_package", "temp_tmp_with_model"]
KEPT = ["python_other", "other_app_cache", "temp_tmp_without_model", "temp_other_folder", "temp_file"]


def test_targets_are_exactly_the_project_caches_and_model_leftovers(tree):
    found = set(C.targets(tree["caches"], tree["temp"]))
    assert found == {tree[name] for name in REMOVED}


def test_dry_run_removes_nothing(tree):
    listed = C.clean(tree["caches"], tree["temp"], dry_run=True)
    assert {path for path, _ in listed} == {tree[name] for name in REMOVED}
    assert all(tree[name].exists() for name in REMOVED + KEPT)


def test_clean_removes_targets_and_keeps_everything_else(tree):
    removed = C.clean(tree["caches"], tree["temp"])
    assert dict(removed)[tree["python_cache"]] == 100
    assert not any(tree[name].exists() for name in REMOVED)
    assert all(tree[name].exists() for name in KEPT)
    assert C.clean(tree["caches"], tree["temp"]) == []


def test_also_adds_a_one_off_program_by_name(tree):
    extra = _file(tree["caches"] / "probe-tool" / C.CACHE_FOLDER / "e", 7).parent
    assert extra not in C.targets(tree["caches"], tree["temp"])
    removed = C.clean(tree["caches"], tree["temp"], extra_names=["probe-tool"])
    assert dict(removed)[extra] == 7
    assert not extra.exists()
    assert all(tree[name].exists() for name in KEPT)


@pytest.mark.parametrize("name", ["", ".", "..", "a/b", "../Safari", "/etc", "com.apple.duetexpertd"])
def test_also_refuses_paths_and_system_processes(tree, name):
    with pytest.raises(ValueError):
        C.clean(tree["caches"], tree["temp"], dry_run=True, extra_names=[name])
    assert all(tree[key].exists() for key in REMOVED + KEPT)


TEMP_MODELS = ["temp_compiled", "temp_package", "temp_tmp_with_model"]


@pytest.mark.parametrize(
    ("programs", "kept"),
    [
        # A running tool keeps its own cache and every temporary model; other caches go.
        ({"ctk-parity": [11]}, ["parity_cache", *TEMP_MODELS]),
        # venv/bin/python runs as python3.12: any Python interpreter keeps the Python caches.
        ({"python3.12": [12, 13]}, ["python_cache", *TEMP_MODELS]),
        # An app's cache is named by bundle identifier, its executable by the last part.
        ({"TranscribeDemo": [14]}, ["demo_cache", *TEMP_MODELS]),
        # Programs that are not this project's keep nothing.
        ({"Safari": [15], "zsh": [16], "ps": [17]}, []),
        ({}, []),
    ],
)
def test_what_running_programs_may_use_is_kept(tree, programs, kept):
    removed = C.clean(tree["caches"], tree["temp"], programs=programs)
    assert {path for path, _ in removed} == {tree[name] for name in REMOVED if name not in kept}
    assert all(tree[name].exists() for name in kept + KEPT)
    assert not any(tree[name].exists() for name in REMOVED if name not in kept)


def test_kept_targets_come_with_the_reason(tree):
    names = C.PROCESS_NAMES
    found = C.targets(tree["caches"], tree["temp"], names)
    held = C.held_back(found, tree["caches"], names, {"ctk-parity": [11], "python": [12]})
    assert set(held) == {tree[name] for name in ["parity_cache", "python_cache", *TEMP_MODELS]}
    assert held[tree["parity_cache"]] == "ctk-parity is running (pid 11)"
    assert held[tree["temp_package"]] == "a program of this project is running (pid 11, 12)"


def test_test_bundles_run_inside_xctest():
    assert C.uses_cache("local.transcribekit.TranscribeDemoTests", "xctest")
    assert not C.uses_cache("local.transcribekit.TranscribeDemo", "xctest")
    assert C.uses_cache("python", "Python") and not C.uses_cache("ctk-parity", "python3.12")


def test_running_programs_leaves_out_this_process_and_its_ancestors():
    import os

    programs = C.running_programs()
    pids = {pid for found in programs.values() for pid in found}
    assert programs and os.getpid() not in pids and os.getppid() not in pids
    assert all(name and "/" not in name for name in programs)


def test_symlinks_are_not_followed(tmp_path):
    outside = _file(tmp_path / "outside" / "keep.mlmodelc" / "f").parent
    caches, temp = tmp_path / "Caches", tmp_path / "T"
    (caches / "python").mkdir(parents=True)
    (caches / "python" / C.CACHE_FOLDER).symlink_to(outside.parent)
    temp.mkdir()
    (temp / "link.mlmodelc").symlink_to(outside)
    assert C.targets(caches, temp) == []


def test_missing_folders_are_fine(tmp_path):
    assert C.targets(tmp_path / "none", tmp_path / "none-either") == []


def test_disk_guard(monkeypatch):
    monkeypatch.setattr(common, "free_disk_gb", lambda path=common.REPO_ROOT: 50.0)
    with pytest.raises(SystemExit, match="ctk.clean"):
        common.require_free_disk()
    common.require_free_disk(minimum_gb=10.0)
