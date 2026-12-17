"""Release form of the variant folders: `python -m ctk.package`.

Turns built variant folders (`work.nosync/coreml/<variant>`, docs/model-contract.md section 2)
into the layout of a Hugging Face model repository, under `work.nosync/release/huggingface/`:

    README.md            model card (from release/model-card.md and release/variants.json)
    LICENSE              Apache License 2.0 (release/LICENSE-2.0.txt, hash checked)
    NOTICE               attribution and statement of changes (release/NOTICE-models.txt)
    <variant>/           one folder per variant, e.g. nano-fp16
      AudioEncoder.mlmodelc, CrossKV.mlmodelc, TextDecoder.mlmodelc
      config.json, tokenizer.json   copied unchanged from the variant folder
      manifest.json      every file with size and SHA-256, the source model and revision,
                         the export options each package recorded, the compiler version

The models are compiled with the system's Core ML compiler (`xcrun coremlcompiler compile`),
which writes files and loads nothing, so packaging adds no Core ML cache entry. The
repository name is free: it is a parameter (`--repo-id`) used only in the
text of the model card. Nothing here contacts the network.

Re-running is cheap: a model is recompiled only when its package changed (size and
modification time of the files under `Data/`, as in `ctk.common.compiled_model`), and a
file is re-hashed only when its size or modification time changed. The bookkeeping lives in
`work.nosync/release/state/`, outside the folder that is uploaded.

Usage:

    python -m ctk.package                      # every variant folder under work.nosync/coreml
    python -m ctk.package nano-fp16 2b-fp16    # some
    python -m ctk.package --repo-id OWNER/NAME --package-url https://github.com/OWNER/REPO
    python -m ctk.package --card-only          # README, LICENSE, NOTICE from existing manifests
    python -m ctk.package --verify             # recompute sizes and hashes against manifests
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from ctk.common import COREML_DIR, REPO_ROOT, WORK_DIR

RELEASE_DIR = WORK_DIR / "release"
#: The folder whose contents are uploaded to the Hugging Face repository.
DEFAULT_OUT = RELEASE_DIR / "huggingface"
#: Bookkeeping for cheap re-runs; not uploaded.
DEFAULT_STATE = RELEASE_DIR / "state"
#: Templates kept in git.
TEMPLATE_DIR = REPO_ROOT / "release"

#: SHA-256 of https://www.apache.org/licenses/LICENSE-2.0.txt.
APACHE_2_SHA256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"

PLACEHOLDER_REPO_ID = "OWNER/REPOSITORY-NAME"
PLACEHOLDER_PACKAGE_URL = "https://github.com/OWNER/REPOSITORY-NAME"
#: Manifest keys that say where and when a variant was packaged, not what it holds.
PROVENANCE_KEYS = ("packaged_at", "repository_when_packaged", "published_code")

MANIFEST = "manifest.json"
MANIFEST_FORMAT = 1
#: The variant the model card's examples name when the release holds it: the one the card names
#: for an iPhone and for a Mac (the smallest, and the faster Nano variant on both).
EXAMPLE_VARIANT = "nano-8bit"
COPIED_FILES = ("config.json", "tokenizer.json")
#: Metadata keys coremltools writes itself; recorded under "converter", not "export_options".
COREMLTOOLS_PREFIX = "com.github.apple.coremltools."


class PackagingError(Exception):
    """A variant folder cannot be packaged as it is."""


def model_names(config: dict) -> list[str]:
    """The models of a variant: three in format 1 (contract section 2), the decoder by `decoder.kind`; two in
    format 2 (docs/windows.md), whose decoder (`prefill`) does CrossKV's work."""
    kind = config.get("decoder", {}).get("kind", "explicit")
    if kind == "prefill":
        return ["AudioEncoder", "TextDecoder"]
    decoder = {"explicit": "TextDecoder", "stateful": "TextDecoder-stateful"}.get(kind)
    if decoder is None:
        raise PackagingError(f"unknown decoder kind {kind!r} in config.json")
    return ["AudioEncoder", "CrossKV", decoder]


def sha256_file(path: Path, chunk: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def tree_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file() and not p.is_symlink())


def package_signature(package: Path) -> list:
    """What identifies a package's content: size and modification time of every file under
    `Data/` (not `Manifest.json`, which coremltools rewrites whenever it opens a package)."""
    root = package / "Data" if (package / "Data").is_dir() else package
    return sorted(
        [str(p.relative_to(package)), p.stat().st_size, p.stat().st_mtime_ns]
        for p in root.rglob("*")
        if p.is_file()
    )


def read_package_metadata(package: Path) -> dict:
    """The model description of an `.mlpackage`, read from its protobuf without loading or
    compiling the model (so no Core ML cache entry and no rewrite of `Manifest.json`)."""
    from coremltools.proto import Model_pb2

    spec_path = package / "Data" / "com.apple.CoreML" / "model.mlmodel"
    spec = Model_pb2.Model()
    spec.ParseFromString(spec_path.read_bytes())
    meta = spec.description.metadata
    user = dict(sorted(meta.userDefined.items()))
    return {
        "specification_version": spec.specificationVersion,
        "short_description": meta.shortDescription,
        "author": meta.author,
        "license": meta.license,
        "version": meta.versionString,
        "export_options": {k: v for k, v in user.items() if not k.startswith(COREMLTOOLS_PREFIX)},
        "converter": {k[len(COREMLTOOLS_PREFIX):]: v for k, v in user.items() if k.startswith(COREMLTOOLS_PREFIX)},
    }


def read_compiled_metadata(compiled: Path) -> dict:
    """The same fields from a compiled model's `metadata.json` (for a variant folder that
    already holds `.mlmodelc` models)."""
    entries = json.loads((compiled / "metadata.json").read_text())
    meta = entries[0] if isinstance(entries, list) else entries
    user = dict(sorted((meta.get("userDefinedMetadata") or {}).items()))
    return {
        "specification_version": int(meta.get("specificationVersion", 0)),
        "short_description": meta.get("shortDescription", ""),
        "author": meta.get("author", ""),
        "license": meta.get("license", ""),
        "version": meta.get("version", ""),
        "export_options": {k: v for k, v in user.items() if not k.startswith(COREMLTOOLS_PREFIX)},
        "converter": {k[len(COREMLTOOLS_PREFIX):]: v for k, v in user.items() if k.startswith(COREMLTOOLS_PREFIX)},
    }


def compiler_version() -> str:
    out = subprocess.run(["xcrun", "coremlcompiler", "version"], check=True, capture_output=True, text=True)
    return out.stdout.strip()


def compile_package(package: Path, destination: Path, scratch: Path) -> float:
    """Compiles `package` to `destination` (a `.mlmodelc` path) through a scratch folder, so
    that an interrupted compile never leaves a half-written model in place. Returns seconds."""
    scratch.mkdir(parents=True, exist_ok=True)
    work = scratch / f"compile-{os.getpid()}-{package.stem}"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir()
    start = time.perf_counter()
    result = subprocess.run(["xcrun", "coremlcompiler", "compile", str(package), str(work)],
                            capture_output=True, text=True)
    seconds = time.perf_counter() - start
    produced = work / (package.stem + ".mlmodelc")
    if result.returncode != 0 or not produced.is_dir():
        shutil.rmtree(work, ignore_errors=True)
        raise PackagingError(f"coremlcompiler failed on {package}:\n{result.stdout}{result.stderr}")
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    produced.rename(destination)
    shutil.rmtree(work, ignore_errors=True)
    return seconds


def git_commit() -> dict:
    """The conversion code's commit, and whether the checkout had uncommitted changes."""
    try:
        head = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], check=True,
                              capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "conversion"],
                               check=True, capture_output=True, text=True).stdout.strip() != ""
        return {"commit": head, "conversion_code_modified": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "conversion_code_modified": None}


def published_code(checkout: Path, url: str, repo_root: Path = REPO_ROOT) -> dict:
    """The public commit that holds this checkout's conversion code: `{"repository": url, "commit": hash}`.

    `checkout` is the public checkout of the package (`release/export_public.sh`). Refused unless that
    checkout has nothing uncommitted, the conversion code here has nothing uncommitted, both `conversion/`
    trees are identical, and the commit is on a remote branch. So the commit a manifest names is published
    code that holds the conversion code of the build.
    """

    def git(root: Path, *arguments: str) -> str:
        return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True,
                              text=True).stdout.strip()

    try:
        if git(checkout, "status", "--porcelain"):
            raise PackagingError(f"{checkout} has uncommitted changes")
        if git(repo_root, "status", "--porcelain", "--", "conversion"):
            raise PackagingError("the conversion code of this checkout has uncommitted changes")
        if git(checkout, "rev-parse", "HEAD:conversion") != git(repo_root, "rev-parse", "HEAD:conversion"):
            raise PackagingError(f"{checkout} holds different conversion code than this checkout")
        if not git(checkout, "branch", "--remotes", "--contains", "HEAD"):
            raise PackagingError(f"the last commit of {checkout} is not on a remote branch: push it first")
        return {"repository": url, "commit": git(checkout, "rev-parse", "HEAD")}
    except (OSError, subprocess.CalledProcessError) as error:
        raise PackagingError(f"cannot read the published commit from {checkout}: {error}") from error


@dataclass
class VariantResult:
    variant: str
    folder: Path
    compiled: dict[str, float] = field(default_factory=dict)  # model -> compile seconds
    reused: list[str] = field(default_factory=list)  # models not recompiled
    hashed_bytes: int = 0
    size_bytes: int = 0
    warnings: list[str] = field(default_factory=list)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _file_key(path: Path) -> list:
    st = path.stat()
    return [st.st_size, st.st_mtime_ns]


def file_entries(folder: Path, previous: dict[str, dict] | None = None) -> tuple[list[dict], int, dict]:
    """Every file under `folder` except the manifest, sorted, with size and SHA-256. A file
    whose size and modification time equal those in `previous` keeps its old hash.
    Returns (entries, bytes hashed, new cache)."""
    previous = previous or {}
    entries, cache, hashed = [], {}, 0
    for path in sorted(p for p in folder.rglob("*") if p.is_file() and not p.is_symlink()):
        rel = path.relative_to(folder).as_posix()
        if rel == MANIFEST or path.name == ".DS_Store":
            continue
        key = _file_key(path)
        old = previous.get(rel)
        if old and old.get("key") == key:
            digest = old["sha256"]
        else:
            digest = sha256_file(path)
            hashed += key[0]
        entries.append({"path": rel, "size": key[0], "sha256": digest})
        cache[rel] = {"key": key, "sha256": digest}
    return entries, hashed, cache


def package_variant(source: Path, out_root: Path, state_dir: Path, force: bool = False,
                    log=print, published: dict | None = None, restamp: bool = False) -> VariantResult:
    """Builds `out_root/<variant>` from the variant folder `source`; see the module docstring.

    `published` (from `published_code`) is recorded in the manifest as `published_code`. The manifest's
    record of where and when it was packaged is written when the manifest is: the first time, when
    anything in the folder changed, or with `restamp`, which recompiles nothing. A re-run that changes
    nothing leaves the manifest as it is, whatever the commit, because a published manifest names the
    version of its variant.
    """
    config_path = source / "config.json"
    if not config_path.is_file():
        raise PackagingError(f"{source} has no config.json: not a variant folder")
    config = json.loads(config_path.read_text())
    variant = config.get("variant") or source.name
    result = VariantResult(variant=variant, folder=out_root / variant)
    if variant != source.name:
        result.warnings.append(f"config.json names variant {variant!r} but the folder is {source.name!r}")
    for key in ("source_repo", "source_revision", "precision"):
        if not config.get(key):
            raise PackagingError(f"{config_path} lacks {key!r}")
    if "runtime" not in config:
        result.warnings.append("config.json has no `runtime` entry: the library will use its platform defaults")
    for name in COPIED_FILES:
        if not (source / name).is_file():
            raise PackagingError(f"{source} lacks {name}")

    names = model_names(config)
    dest = result.folder
    dest.mkdir(parents=True, exist_ok=True)
    # One state file per (variant, release folder): a record made for another output folder
    # says nothing about the models in this one.
    out_key = hashlib.sha256(str(dest.resolve()).encode()).hexdigest()[:10]
    state_path = state_dir / f"{variant}-{out_key}.json"
    state = {} if force else _load_json(state_path)
    if state.get("source") != str(source.resolve()):
        state = {}
    new_state: dict = {"source": str(source.resolve()), "models": {}, "files": {}}
    scratch = state_dir.parent / "tmp"

    models_meta = {}
    for name in names:
        package = source / f"{name}.mlpackage"
        compiled_src = source / f"{name}.mlmodelc"
        target = dest / f"{name}.mlmodelc"
        if compiled_src.is_dir():  # already compiled in the variant folder: copy it
            signature = package_signature(compiled_src)
            meta = read_compiled_metadata(compiled_src)
            old = state.get("models", {}).get(name, {})
            if old.get("signature") == signature and target.is_dir():
                result.reused.append(name)
            else:
                if target.exists():
                    shutil.rmtree(target)
                shutil.copytree(compiled_src, target)
                result.compiled[name] = 0.0
            source_form = "mlmodelc"
        elif package.is_dir():
            signature = package_signature(package)
            meta = read_package_metadata(package)
            old = state.get("models", {}).get(name, {})
            if old.get("signature") == signature and target.is_dir() and \
                    tree_size(target) == old.get("compiled_size"):
                result.reused.append(name)
            else:
                log(f"  compiling {name}.mlpackage ({tree_size(package) / 1e9:.2f} GB) ...")
                result.compiled[name] = compile_package(package, target, scratch)
                log(f"  compiled {name} in {result.compiled[name]:.1f} s")
                if package_signature(package) != signature:  # rewritten while we compiled it
                    shutil.rmtree(target)
                    raise PackagingError(f"{package} changed while it was being compiled (a re-export "
                                         "in progress?): wait for it to finish, then re-run")
            source_form = "mlpackage"
        else:
            raise PackagingError(f"{source} has neither {name}.mlpackage nor {name}.mlmodelc")
        new_state["models"][name] = {"signature": signature, "compiled_size": tree_size(target)}
        models_meta[name] = {"source_form": source_form, **meta}
        if name == "AudioEncoder" and not meta["export_options"]:
            result.warnings.append("AudioEncoder records no export options")
        if name != "AudioEncoder" and not meta["export_options"]:
            result.warnings.append(f"{name} records no export options in its metadata (only the converter's)")

    for name in COPIED_FILES:
        src, dst = source / name, dest / name
        if not dst.is_file() or sha256_file(src) != sha256_file(dst):
            shutil.copyfile(src, dst)

    # Anything else in the release folder (a model of an older decoder kind, stray files) goes.
    expected = {f"{n}.mlmodelc" for n in names} | set(COPIED_FILES) | {MANIFEST}
    for entry in dest.iterdir():
        if entry.name not in expected:
            log(f"  removing stale {entry.name}")
            shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()

    entries, hashed, cache = file_entries(dest, state.get("files"))
    new_state["files"] = cache
    result.hashed_bytes = hashed
    result.size_bytes = sum(e["size"] for e in entries)

    manifest = {
        "format_version": MANIFEST_FORMAT,
        "variant": variant,
        "source_repo": config["source_repo"],
        "source_revision": config["source_revision"],
        "source_license": "apache-2.0",
        "precision": config["precision"],
        "decoder_kind": config.get("decoder", {}).get("kind", "explicit"),
        "models": models_meta,
        "compiler": {"tool": "xcrun coremlcompiler", "version": compiler_version()},
        "repository_when_packaged": git_commit(),
        **({"published_code": published} if published else {}),
        "total_size": result.size_bytes,
        "files": entries,
    }
    old_manifest = _load_json(dest / MANIFEST)

    def content(m: dict) -> dict:
        return {k: v for k, v in m.items() if k not in PROVENANCE_KEYS}

    if restamp or content(old_manifest) != content(manifest):
        manifest = {**manifest, "packaged_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        (dest / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    state_dir.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(new_state, indent=1) + "\n")
    return result


def verify_variant(folder: Path) -> list[str]:
    """Problems found when the files of a release variant folder are checked against its
    manifest (sizes and SHA-256, missing and extra files). Empty when it is intact."""
    manifest = _load_json(folder / MANIFEST)
    if not manifest:
        return [f"{folder}: no readable {MANIFEST}"]
    problems = []
    listed = {e["path"]: e for e in manifest.get("files", [])}
    present = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*")
               if p.is_file() and p.name not in (MANIFEST, ".DS_Store")}
    for rel in sorted(set(listed) - set(present)):
        problems.append(f"{folder.name}/{rel}: missing")
    for rel in sorted(set(present) - set(listed)):
        problems.append(f"{folder.name}/{rel}: not in the manifest")
    for rel in sorted(set(listed) & set(present)):
        entry, path = listed[rel], present[rel]
        if path.stat().st_size != entry["size"]:
            problems.append(f"{folder.name}/{rel}: size {path.stat().st_size}, manifest {entry['size']}")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"{folder.name}/{rel}: SHA-256 differs from the manifest")
    return problems


# ---------------------------------------------------------------------------------------
# Repository files: model card, LICENSE, NOTICE


def _human(n: int) -> str:
    return f"{n / 1e9:.2f} GB" if n >= 1e9 else f"{n / 1e6:.0f} MB"


def release_manifests(out_root: Path) -> list[dict]:
    """Manifests of the variant folders present in the release layout, Nano first, then by name."""
    found = [m for m in (_load_json(p / MANIFEST) for p in sorted(out_root.iterdir()) if p.is_dir()) if m]
    return sorted(found, key=lambda m: (not m["variant"].startswith("nano"), m["variant"]))


def example_variant(manifests: list[dict]) -> str:
    """The variant the model card's examples use: `EXAMPLE_VARIANT` if the release holds it, else the first."""
    names = [m["variant"] for m in manifests]
    return EXAMPLE_VARIANT if EXAMPLE_VARIANT in names else names[0]


def front_matter(manifests: list[dict], languages: list[str], base_model_relation: str) -> str:
    base_models = sorted({m["source_repo"] for m in manifests}, key=lambda r: (not r.endswith("nano"), r))
    lines = ["---", "license: apache-2.0", "base_model:"]
    lines += [f"- {repo}" for repo in base_models]
    if base_model_relation:
        lines.append(f"base_model_relation: {base_model_relation}")
    lines.append("language:")
    lines += [f"- {code}" for code in languages]
    lines += [
        "pipeline_tag: automatic-speech-recognition",
        "library_name: coreml",
        "tags:",
        "- coreml",
        "- core-ml",
        "- apple-silicon",
        "- ios",
        "- iphone",
        "- macos",
        "- neural-engine",
        "- on-device",
        "- speech-recognition",
        "- speech-to-text",
        "- swift",
        "- unofficial",
        "---",
    ]
    return "\n".join(lines) + "\n"


def variant_table(manifests: list[dict], facts: dict) -> str:
    rows = [
        "| Variant | Source model | Size | Recommended for | Measured agreement with the PyTorch reference | Speed, M5 Pro Mac (busy machine, see below) | Peak memory |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    gap = "**not measured yet**"
    for m in manifests:
        f = facts.get(m["variant"], {})
        rows.append(
            f"| `{m['variant']}` | `{m['source_repo']}` | {_human(m['total_size'])} | {f.get('recommended', gap)} | "
            f"{f.get('parity', gap)} | {f.get('speed', gap)} | {f.get('memory', gap)} |"
        )
    return "\n".join(rows)


def file_table(manifests: list[dict]) -> str:
    rows = ["| Variant | AudioEncoder | CrossKV | TextDecoder | Export options recorded in the packages |",
            "| --- | --- | --- | --- | --- |"]
    for m in manifests:
        sizes = {}
        for name in m["models"]:
            prefix = f"{name}.mlmodelc/"
            sizes[name.split("-")[0]] = sum(e["size"] for e in m["files"] if e["path"].startswith(prefix))
        options = []
        for name, meta in m["models"].items():
            opts = {k: v for k, v in meta["export_options"].items()
                    if k not in ("source_repo", "source_revision", "coremltools", "precision", "taps")}
            if opts:
                options.append(f"{name}: " + ", ".join(f"{k}={v}" for k, v in opts.items()))
            else:
                options.append(f"{name}: none recorded")
        # A format-2 variant has no CrossKV model: its decoder does that work.
        cross_kv = _human(sizes["CrossKV"]) if "CrossKV" in sizes else "none"
        rows.append(f"| `{m['variant']}` | {_human(sizes.get('AudioEncoder', 0))} | {cross_kv} | "
                    f"{_human(sizes.get('TextDecoder', 0))} | {'; '.join(options)} |")
    return "\n".join(rows)


def revision_table(manifests: list[dict]) -> str:
    rows = ["| Variant | Source repository | Source revision |", "| --- | --- | --- |"]
    rows += [f"| `{m['variant']}` | [{m['source_repo']}](https://huggingface.co/{m['source_repo']}) | "
             f"`{m['source_revision']}` |" for m in manifests]
    return "\n".join(rows)


def copyright_holder() -> str:
    """The holder named in the repository's LICENSE ("Copyright (c) <year> <holder>")."""
    try:
        text = (REPO_ROOT / "LICENSE").read_text()
    except OSError:
        return "the authors"
    match = re.search(r"Copyright \(c\) (.+)", text)
    return match.group(1).strip() if match else "the authors"


def render(template: str, values: dict[str, str]) -> str:
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    left = sorted(set(re.findall(r"\{\{([A-Z_]+)\}\}", template)))
    if left:
        raise PackagingError(f"template placeholders without a value: {', '.join(left)}")
    return template


def write_repository_files(out_root: Path, repo_id: str, package_url: str, template_dir: Path = TEMPLATE_DIR,
                           base_model_relation: str = "quantized") -> list[str]:
    """README.md, LICENSE and NOTICE at the top of the release layout, from the templates and
    the variant manifests. Returns warnings."""
    warnings = []
    manifests = release_manifests(out_root)
    if not manifests:
        raise PackagingError(f"no packaged variant under {out_root}")
    license_text = (template_dir / "LICENSE-2.0.txt").read_bytes()
    if hashlib.sha256(license_text).hexdigest() != APACHE_2_SHA256:
        raise PackagingError("release/LICENSE-2.0.txt is not the Apache License 2.0 text (SHA-256 differs)")
    (out_root / "LICENSE").write_bytes(license_text)

    facts = _load_json(template_dir / "variants.json").get("variants", {})
    languages: list[str] = []
    for m in manifests:
        config = _load_json(out_root / m["variant"] / "config.json")
        for code in config.get("tokens", {}).get("languages", {}):
            if code not in languages:
                languages.append(code)
    if repo_id == PLACEHOLDER_REPO_ID:
        warnings.append(f"model card uses the placeholder repository id {repo_id}: pass --repo-id")
    if package_url == PLACEHOLDER_PACKAGE_URL:
        warnings.append(f"model card uses the placeholder package URL {package_url}: pass --package-url")
    for m in manifests:
        if m["variant"] not in facts:
            warnings.append(f"release/variants.json has no measured facts for {m['variant']}: its row shows gaps")

    title = "Cohere Transcribe 2 for Core ML (unofficial conversion)"
    values = {
        "TITLE": title,
        "REPO_ID": repo_id,
        "PACKAGE_URL": package_url,
        "COPYRIGHT": copyright_holder(),
        "VARIANT_TABLE": variant_table(manifests, facts),
        "FILE_TABLE": file_table(manifests),
        "REVISION_TABLE": revision_table(manifests),
        "VARIANT_LIST": ", ".join(f"`{m['variant']}`" for m in manifests),
        "FIRST_VARIANT": example_variant(manifests),
        "TOTAL_SIZE": _human(sum(m["total_size"] for m in manifests)),
        "MEASURED_ON": _load_json(template_dir / "variants.json").get("measured_on", "**not recorded**"),
    }
    card = render((template_dir / "model-card.md").read_text(), values)
    (out_root / "README.md").write_text(front_matter(manifests, languages, base_model_relation) + card)
    (out_root / "NOTICE").write_text(render((template_dir / "NOTICE-models.txt").read_text(), values))
    return warnings


# ---------------------------------------------------------------------------------------


def _variant_folders(source_root: Path, names: list[str]) -> list[Path]:
    if names:
        return [source_root / n for n in names]
    return [p for p in sorted(source_root.iterdir()) if (p / "config.json").is_file()]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ctk.package", description=__doc__.split("\n\n")[0])
    parser.add_argument("variants", nargs="*", help="variant folder names under --source (default: all with a config.json)")
    parser.add_argument("--source", type=Path, default=COREML_DIR, help="folder of built variants (default %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="release layout to write (default %(default)s)")
    parser.add_argument("--state", type=Path, default=DEFAULT_STATE, help=argparse.SUPPRESS)
    parser.add_argument("--repo-id", default=PLACEHOLDER_REPO_ID, help="Hugging Face repository id, used in the model card text")
    parser.add_argument("--package-url", default=PLACEHOLDER_PACKAGE_URL, help="URL of the Swift package, used in the model card")
    parser.add_argument("--base-model-relation", default="quantized",
                        help="Hugging Face base_model_relation (default %(default)s; empty to omit)")
    parser.add_argument("--published-checkout", type=Path, metavar="DIR",
                        help="public checkout of the package: record its commit in the manifests, after checking "
                             "that it holds this conversion code and is pushed (needs --package-url)")
    parser.add_argument("--restamp", action="store_true",
                        help="write every manifest anew with the current record of commit and time; no file of a "
                             "variant is recompiled or changed")
    parser.add_argument("--force", action="store_true", help="recompile and rehash everything")
    parser.add_argument("--card-only", action="store_true", help="only rewrite README.md, LICENSE and NOTICE")
    parser.add_argument("--verify", action="store_true", help="check every packaged variant against its manifest")
    args = parser.parse_args(argv)

    if args.verify:
        folders = [args.out / n for n in args.variants] or [p for p in sorted(args.out.iterdir()) if (p / MANIFEST).is_file()]
        problems = []
        for folder in folders:
            found = verify_variant(folder)
            print(f"{folder.name}: {'ok' if not found else f'{len(found)} problems'}")
            for problem in found:
                print(f"  {problem}")
            problems += found
        print(f"verified {len(folders)} variant folders: {'all intact' if not problems else f'{len(problems)} problems'}")
        return 1 if problems else 0

    args.out.mkdir(parents=True, exist_ok=True)
    status = 0
    published = None
    if args.published_checkout is not None:
        if args.package_url == PLACEHOLDER_PACKAGE_URL:
            parser.error("--published-checkout needs --package-url")
        try:
            published = published_code(args.published_checkout, args.package_url)
        except PackagingError as error:
            print(f"ERROR {error}")
            return 1
    if not args.card_only:
        for folder in _variant_folders(args.source, args.variants):
            print(f"{folder.name}:")
            start = time.perf_counter()
            try:
                r = package_variant(folder, args.out, args.state, force=args.force, published=published,
                                    restamp=args.restamp)
            except PackagingError as error:
                print(f"  ERROR {error}")
                status = 1
                continue
            compiled = ", ".join(f"{k} {v:.1f} s" for k, v in r.compiled.items()) or "none"
            print(f"  compiled: {compiled}; reused: {', '.join(r.reused) or 'none'}; hashed {_human(r.hashed_bytes)}; "
                  f"size {_human(r.size_bytes)}; {time.perf_counter() - start:.1f} s")
            for w in r.warnings:
                print(f"  warning: {w}")
    try:
        for w in write_repository_files(args.out, args.repo_id, args.package_url,
                                        base_model_relation=args.base_model_relation):
            print(f"warning: {w}")
    except PackagingError as error:
        print(f"ERROR {error}")
        return 1
    total = sum(m["total_size"] for m in release_manifests(args.out))
    print(f"release layout: {args.out} ({_human(total)} in variant folders)")
    return status


if __name__ == "__main__":
    sys.exit(main())
