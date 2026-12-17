"""Parity dumps of the PyTorch reference: `python -m ctk.dump_reference`.

Writes one folder per case under `work.nosync/parity/<model>/<case>/`, `<case>` being `<sample_id>__<mode>`, with
the files and fields of docs/model-contract.md, section 5. With `--long FILE`, writes
`work.nosync/parity/<model>/longform/<name>/` instead: the waveform and, in `meta.json`, the processor's chunks
(`[start, end)` in samples) with each chunk's prompt, generated ids and text, and the joined text. With
`--manifest M --ids ID[,ID]`, dumps chosen utterances of an evaluation manifest (ctk.eval) the same way, into
`work.nosync/parity/<model>-eval/`, so that `ctk-parity check --parity-dir` can examine a flip stage by stage.

Arrays are `.npy` version 1.0, little-endian float32, C order. `logits.npy` holds the reference's own logits
along its own greedy path (`generate(output_logits=True)`, before any logits processor; the generation config
has none): row `i` is the distribution `token_ids[i]` was the argmax of, which is checked before anything is
written.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from ctk import common  # before transformers: importing it points HF_HOME at the local cache
from ctk import reference

import torch
from transformers.utils import logging as transformers_logging


def save_array(path: Path, array: np.ndarray | torch.Tensor) -> None:
    """Writes float32, little-endian, C-order `.npy` version 1.0."""
    if isinstance(array, torch.Tensor):
        array = array.detach().cpu().numpy()
    np.save(path, np.ascontiguousarray(array, dtype="<f4"), allow_pickle=False)


def check_greedy_path(case: str, token_ids: list[int], logits: torch.Tensor) -> None:
    """Raises unless row `i` of `logits` has its argmax at `token_ids[i]`, for every row."""
    if logits.shape[0] != len(token_ids):
        raise RuntimeError(f"{case}: {logits.shape[0]} rows of logits for {len(token_ids)} tokens")
    argmax = logits.argmax(-1).tolist()
    wrong = [index for index, (top, token) in enumerate(zip(argmax, token_ids)) if top != token]
    if wrong:
        raise RuntimeError(f"{case}: argmax differs from the generated token at rows {wrong}")


def replace_dir(path: Path) -> Path:
    """An empty folder at `path`, so that no file of an earlier dump survives."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
    return path


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def dump_case(processor, model, snapshot: Path, model_name: str, sample: dict, mode: str, out_dir: Path) -> dict:
    """Runs one bundled clip in one mode and writes its folder. Returns its `meta.json` content."""
    case = reference.case_name(sample["sample_id"], mode)
    waveform = reference.load_waveform(processor, snapshot / "tests" / sample["audio"])
    result = reference.transcribe(processor, model, waveform, sample["language"], mode, keep_logits=True)
    if len(result.chunks) != 1:
        raise RuntimeError(f"{case} was cut into {len(result.chunks)} chunks")
    chunk = result.chunks[0]
    check_greedy_path(case, chunk.token_ids, chunk.logits)
    expected = sample["outputs"][mode]
    if chunk.prompt_ids != expected["decoder_prompt_ids"]:
        raise RuntimeError(f"{case}: prompt {chunk.prompt_ids} is not the published one")

    meta = {
        "model": model_name,
        "source_repo": common.repo_id(model_name),
        "revision": snapshot.name,
        "sample_id": sample["sample_id"],
        "language": sample["language"],
        "mode": mode,
        "dither": processor.feature_extractor.dither,
        "num_samples": len(waveform),
        "num_feature_frames": int(chunk.features.shape[0]),
        "num_encoder_frames": int(chunk.encoder_output.shape[0]),
        "prompt_ids": chunk.prompt_ids,
        "token_ids": chunk.token_ids,
        "text": result.text,
        "expected_text": expected["transcript"],
        "matches_expected": result.text == expected["transcript"],
        "versions": reference.versions(),
    }
    folder = replace_dir(out_dir / case)
    save_array(folder / "audio.npy", waveform)
    save_array(folder / "features.npy", chunk.features)
    save_array(folder / "encoder_output.npy", chunk.encoder_output)
    save_array(folder / "logits.npy", chunk.logits)
    write_json(folder / "meta.json", meta)
    return meta


def dump_long(processor, model, snapshot: Path, model_name: str, path: Path, language: str | None, mode: str) -> dict:
    """Transcribes a file of any length chunk by chunk and writes `longform/<stem>/`. Returns its `meta.json`."""
    waveform = reference.load_waveform(processor, path)
    result = reference.transcribe(processor, model, waveform, language, mode)
    meta = {
        "model": model_name,
        "source_repo": common.repo_id(model_name),
        "revision": snapshot.name,
        "audio_file": path.name,
        "language": language,
        "mode": mode,
        "dither": processor.feature_extractor.dither,
        "num_samples": len(waveform),
        "chunks": [
            {
                "start": start,
                "end": end,
                "num_feature_frames": int(chunk.features.shape[0]),
                "num_encoder_frames": int(chunk.encoder_output.shape[0]),
                "prompt_ids": chunk.prompt_ids,
                "token_ids": chunk.token_ids,
                "text": chunk.text,
            }
            for (start, end), chunk in zip(result.bounds, result.chunks)
        ],
        "text": result.text,
        "versions": reference.versions(),
    }
    folder = replace_dir(common.PARITY_DIR / model_name / "longform" / path.stem)
    save_array(folder / "audio.npy", waveform)
    write_json(folder / "meta.json", meta)
    return meta


def dump_utterance(processor, model, snapshot: Path, model_name: str, manifest, utterance: dict,
                   language: str | None, mode: str, out_dir: Path) -> dict:
    """Dumps one evaluation-manifest utterance (ctk.eval) and returns its `meta.json` content.

    An utterance of one chunk gets the full folder of a bundled clip, `<out_dir>/<id>__<mode>/`; a longer one the
    long-form layout, `<out_dir>/longform/<id>__<mode>/` (waveform and chunks only, as `--long` writes it). `<id>`
    is the utterance id with characters other than letters, digits, `.`, `-` and `_` replaced by `_`.
    """
    from ctk.eval.prepare import safe_name

    name = f"{safe_name(utterance['id'])}__{mode}"
    waveform = reference.load_waveform(processor, manifest.audio_path(utterance))
    result = reference.transcribe(processor, model, waveform, language, mode, keep_logits=True)
    meta = {
        "model": model_name,
        "source_repo": common.repo_id(model_name),
        "revision": snapshot.name,
        "manifest": manifest.name,
        "utterance_id": utterance["id"],
        "language": language,
        "mode": mode,
        "dither": processor.feature_extractor.dither,
        "num_samples": len(waveform),
        "text": result.text,
        "versions": reference.versions(),
    }
    if len(result.chunks) == 1:
        chunk = result.chunks[0]
        check_greedy_path(name, chunk.token_ids, chunk.logits)
        meta |= {"num_feature_frames": int(chunk.features.shape[0]),
                 "num_encoder_frames": int(chunk.encoder_output.shape[0]),
                 "prompt_ids": chunk.prompt_ids, "token_ids": chunk.token_ids}
        folder = replace_dir(out_dir / name)
        save_array(folder / "features.npy", chunk.features)
        save_array(folder / "encoder_output.npy", chunk.encoder_output)
        save_array(folder / "logits.npy", chunk.logits)
    else:
        meta["chunks"] = [
            {"start": start, "end": end, "num_feature_frames": int(chunk.features.shape[0]),
             "num_encoder_frames": int(chunk.encoder_output.shape[0]), "prompt_ids": chunk.prompt_ids,
             "token_ids": chunk.token_ids, "text": chunk.text}
            for (start, end), chunk in zip(result.bounds, result.chunks)
        ]
        folder = replace_dir(out_dir / "longform" / name)
    save_array(folder / "audio.npy", waveform)
    write_json(folder / "meta.json", meta)
    return meta


def run_manifest(args: argparse.Namespace, processor, model, snapshot: Path, model_name: str) -> None:
    """Dumps the utterances `--ids` names from `--manifest`, in one mode, with the manifest's languages."""
    from ctk.eval import formats

    manifest = formats.load_manifest(args.manifest)
    by_id = manifest.by_id()
    ids = [i for i in args.ids.split(",") if i] if args.ids else []
    unknown = [i for i in ids if i not in by_id]
    if not ids or unknown:
        raise SystemExit(f"--ids must name utterances of {manifest.name}; unknown: {unknown}" if ids else "--manifest needs --ids")
    out_dir = args.out_dir or common.PARITY_DIR / f"{model_name}-eval"
    for index, utterance_id in enumerate(ids, start=1):
        utterance = by_id[utterance_id]
        language = None if args.detect_language else utterance["language"]
        meta = dump_utterance(processor, model, snapshot, model_name, manifest, utterance, language, args.mode, out_dir)
        chunks = len(meta.get("chunks", [None]))
        print(f"[{index}/{len(ids)}] {utterance_id}: {chunks} chunk(s); text: {meta['text']}")
    print(f"wrote {out_dir}")


def select_cases(samples: list[dict], names: list[str] | None) -> list[tuple[dict, str]]:
    """`(sample, mode)` pairs: the named cases, or every clip in both modes."""
    everything = [(sample, mode) for sample in samples for mode in reference.MODES]
    if names is None:
        return everything
    by_name = {reference.case_name(sample["sample_id"], mode): (sample, mode) for sample, mode in everything}
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise SystemExit(f"unknown cases: {unknown}")
    return [by_name[name] for name in names]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="nano", choices=sorted(common.MODELS))
    parser.add_argument("--device", default="cpu", help="torch device; only the CPU is known to be reliable")
    parser.add_argument("--dither", type=float, help="override the feature extractor's dither; 0 disables it")
    parser.add_argument("--cases", nargs="+", help="<sample_id>__<mode> names (default: all clips, both modes)")
    parser.add_argument("--long", type=Path, help="dump this audio file of any length instead of the clips")
    parser.add_argument("--language", help="language code of --long; omit to let the model detect it")
    parser.add_argument("--mode", default=reference.MODES[0], choices=reference.MODES,
                        help="mode for --long and --manifest")
    parser.add_argument("--manifest", type=Path, help="dump utterances of an evaluation manifest (ctk.eval)")
    parser.add_argument("--ids", help="--manifest: comma-separated utterance ids")
    parser.add_argument("--detect-language", action="store_true", help="--manifest: let the model detect the language")
    parser.add_argument("--out-dir", type=Path, help="--manifest: where to write (default work.nosync/parity/<model>-eval)")
    args = parser.parse_args()

    transformers_logging.disable_progress_bar()
    model_name = common.short_name(args.model)
    processor, model, snapshot = common.load_reference(args.model, args.device)
    if args.dither is not None:
        processor.feature_extractor.dither = args.dither

    if args.manifest is not None:
        run_manifest(args, processor, model, snapshot, model_name)
        return

    if args.long is not None:
        meta = dump_long(processor, model, snapshot, model_name, args.long, args.language, args.mode)
        for index, chunk in enumerate(meta["chunks"]):
            print(f"chunk {index}: [{chunk['start']}, {chunk['end']})  {len(chunk['token_ids'])} tokens")
        print(f"text: {meta['text']}")
        return

    out_dir = common.PARITY_DIR / model_name
    cases = select_cases(reference.load_samples(snapshot), args.cases)
    matches = 0
    for index, (sample, mode) in enumerate(cases, start=1):
        meta = dump_case(processor, model, snapshot, model_name, sample, mode, out_dir)
        matches += meta["matches_expected"]
        print(
            f"[{index:3d}/{len(cases)}] {reference.case_name(sample['sample_id'], mode):42s} "
            f"{meta['num_feature_frames']:5d} frames  {len(meta['token_ids']):3d} tokens  "
            f"{'ok' if meta['matches_expected'] else 'MISMATCH'}"
        )
    print(f"{matches} of {len(cases)} texts equal to the expected transcripts; wrote {out_dir}")


if __name__ == "__main__":
    main()
