"""Delete this project's Core ML caches and leftover temporary models: `python -m ctk.clean`.

Core ML keeps a compiled copy of every model a process loads, in
`~/Library/Caches/<process name>/com.apple.e5rt.e5bundlecache`, and coremltools compiles an
`.mlpackage` into a fresh temporary folder on every load. A night of tests filled 550 GB
this way ("Disk space" in conversion/README.md). This command removes, permanently (with
`shutil.rmtree`, not the shell's `rm`, which in this user's shell moves files to the Trash
and frees nothing):

1. `com.apple.e5rt.e5bundlecache` under `~/Library/Caches/<name>/` for the process names in
   `PROCESS_NAMES`, the programs this project runs;
2. in the user temporary folder (`getconf DARWIN_USER_TEMP_DIR`): top-level `*.mlmodelc`
   and `*.mlpackage`, and top-level `tmp*` folders that contain a compiled model or a
   package (coremltools' `tempfile.mkdtemp` folders).

Nothing else: the caches folder and the temporary folder belong to every app on the
machine. It only touches caches this project fills. `--dry-run` lists what would go.

A one-off test program of this project (an experiment binary, a renamed copy of a tool)
gets a cache folder under its own name. `--also NAME` (repeatable) adds such a name for one
run. Pass only names of programs this project built and ran.

Deleting a cache folder while a program is loading a model from it makes that load fail
(seen as an MPSGraph "error creating temporary URL" crash), and the temporary models may
belong to a job that is still running. So the cleanup keeps what a running program of this
project may be using: the cache folder of every program that is running now, and all
temporary models while any of them runs. It lists what it kept; run it again when those
jobs have finished. `--force` removes everything regardless.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from ctk.common import free_disk_gb

#: Processes of this project that load Core ML models, by the name macOS gives their cache
#: folder: the Python interpreter (coremltools), the Swift tools and benchmarks, and the
#: SwiftPM / XCTest test runners, and the demo app and its tests (named by bundle identifier).
#: The Python names are shared with any other Python program of this user that loads Core ML
#: models; their entries are caches too and are rebuilt on load.
PROCESS_NAMES = (
    "python",
    "python3",
    "python3.12",
    "ctk-parity",
    "transcribekit-cli",
    "bench_decoder",
    "swiftpm-testing-helper",
    "xctest",
    "local.transcribekit.TranscribeDemo",
    "local.transcribekit.TranscribeDemoTests",
)

#: The Core ML (E5 runtime) cache folder inside a process's cache folder.
CACHE_FOLDER = "com.apple.e5rt.e5bundlecache"

#: Suffixes of compiled models and packages.
MODEL_SUFFIXES = (".mlmodelc", ".mlpackage")


def user_temp_dir() -> Path:
    """The per-user temporary folder (`getconf DARWIN_USER_TEMP_DIR`), where `tempfile` writes."""
    output = subprocess.run(["getconf", "DARWIN_USER_TEMP_DIR"], check=True, capture_output=True, text=True)
    return Path(output.stdout.strip())


def _contains_model(folder: Path) -> bool:
    """True if `folder` holds a compiled model or a package anywhere below it."""
    try:
        return any(path.suffix in MODEL_SUFFIXES for path in folder.rglob("*"))
    except OSError:
        return False


def targets(caches: Path, temp: Path, process_names: Iterable[str] = PROCESS_NAMES) -> list[Path]:
    """What the cleanup removes, given the caches folder and the temporary folder."""
    found = [caches / name / CACHE_FOLDER for name in process_names]
    found = [path for path in found if path.is_dir() and not path.is_symlink()]
    if temp.is_dir():
        for entry in sorted(temp.iterdir()):
            if entry.is_symlink() or not entry.is_dir():
                continue
            if entry.suffix in MODEL_SUFFIXES or (entry.name.startswith("tmp") and _contains_model(entry)):
                found.append(entry)
    return found


def size_bytes(path: Path) -> int:
    """Total size of the files below `path` (symlinks not followed)."""
    total = 0
    for item in path.rglob("*"):
        try:
            if item.is_file() and not item.is_symlink():
                total += item.stat().st_size
        except OSError:
            pass
    return total


def checked_names(names: Iterable[str]) -> tuple[str, ...]:
    """Extra process names for one run, refused unless each is a plain folder name.

    A name with a path separator could point outside the caches folder, and `com.apple.`
    names are the system's own processes, which this project never runs under its name.
    """
    checked = []
    for name in names:
        if name in ("", ".", "..") or "/" in name or name != Path(name).name:
            raise ValueError(f"not a plain process name: {name!r}")
        if name.lower().startswith("com.apple."):
            raise ValueError(f"refusing a system process name: {name!r}")
        checked.append(name)
    return tuple(checked)


def running_programs() -> dict[str, list[int]]:
    """The executables this user is running now: base name to process ids.

    The cleanup's own process and its ancestors (the shell or script that started it) are
    left out, so that a cleanup started from Python does not count itself.
    """
    output = subprocess.run(["ps", "-x", "-o", "pid=,ppid=,comm="], check=True, capture_output=True, text=True)
    table: dict[int, tuple[int, str]] = {}
    for line in output.stdout.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = (int(parts[1]), Path(parts[2].strip()).name)
    own: set[int] = set()
    pid = os.getpid()
    while pid in table and pid not in own:
        own.add(pid)
        pid = table[pid][0]
    programs: dict[str, list[int]] = {}
    for pid, (_, name) in sorted(table.items()):
        if pid not in own:
            programs.setdefault(name, []).append(pid)
    return programs


def uses_cache(cache_name: str, program: str) -> bool:
    """True if a running executable called `program` uses the cache folder `cache_name`.

    Every Python interpreter counts for the Python names (`venv/bin/python` runs as
    `python3.12`). An app's cache is named by bundle identifier and its executable by the last
    part of it; a test bundle runs inside `xctest`.
    """
    if cache_name.lower().startswith("python"):
        return program.lower().startswith("python")
    if cache_name.startswith("local."):
        last = cache_name.rsplit(".", 1)[-1]
        return program == last or (last.endswith("Tests") and program == "xctest")
    return program == cache_name


def held_back(
    found: Iterable[Path], caches: Path, names: Iterable[str], programs: Mapping[str, Sequence[int]]
) -> dict[Path, str]:
    """The targets a running program may be using, each with the reason it is kept.

    A cache folder is kept while a program of its name runs. Temporary models are kept while
    any program of this project runs, because any of them may have written them.
    """
    users = {
        name: sorted(pid for program, pids in programs.items() if uses_cache(name, program) for pid in pids)
        for name in names
    }
    everyone = sorted({pid for pids in users.values() for pid in pids})
    held: dict[Path, str] = {}
    for path in found:
        if path.name == CACHE_FOLDER and path.parent.parent == caches:
            pids = users.get(path.parent.name, [])
            if pids:
                held[path] = f"{path.parent.name} is running (pid {', '.join(map(str, pids))})"
        elif everyone:
            held[path] = f"a program of this project is running (pid {', '.join(map(str, everyone))})"
    return held


def clean(
    caches: Path,
    temp: Path,
    dry_run: bool = False,
    extra_names: Iterable[str] = (),
    programs: Mapping[str, Sequence[int]] | None = None,
) -> list[tuple[Path, int]]:
    """Removes (or with `dry_run` only lists) the targets; returns each with its size.

    `extra_names` are process names of one-off test programs, in addition to `PROCESS_NAMES`.
    `programs` are the running executables (`running_programs()`): what they may be using is
    kept, see `held_back`. None keeps nothing back.
    """
    names = (*PROCESS_NAMES, *checked_names(extra_names))
    found = targets(caches, temp, names)
    kept = held_back(found, caches, names, programs or {})
    removed = []
    for path in found:
        if path in kept:
            continue
        size = size_bytes(path)
        if not dry_run:
            try:
                shutil.rmtree(path)
            except FileNotFoundError:
                pass  # another cleanup removed it at the same moment
        removed.append((path, size))
    return removed


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m ctk.clean", description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry-run", action="store_true", help="list what would be removed, remove nothing")
    parser.add_argument(
        "--also",
        action="append",
        default=[],
        metavar="NAME",
        help="also clean the Core ML cache of a one-off test program of this project, by process name (repeatable)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="remove everything even while programs of this project run (their model loads may then fail)",
    )
    args = parser.parse_args()
    before = free_disk_gb()
    caches, temp = Path.home() / "Library" / "Caches", user_temp_dir()
    programs = {} if args.force else running_programs()
    try:
        names = (*PROCESS_NAMES, *checked_names(args.also))
    except ValueError as error:
        parser.error(str(error))
    kept = held_back(targets(caches, temp, names), caches, names, programs)
    removed = clean(caches, temp, args.dry_run, args.also, programs)
    verb = "would remove" if args.dry_run else "removed"
    for path, size in removed:
        print(f"{verb} {size / 1e9:8.2f} GB  {path}")
    for path, reason in kept.items():
        print(f"kept, {reason}: {path}")
    total = sum(size for _, size in removed)
    print(f"{verb} {len(removed)} folders, {total / 1e9:.2f} GB; free disk space {before:.0f} GB before, {free_disk_gb():.0f} GB after")
    if kept:
        print(f"kept {len(kept)} folders that running jobs may be using; run this again when they have finished")


if __name__ == "__main__":
    main()
