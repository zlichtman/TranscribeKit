"""The PyTorch reference, run stage by stage: `python -m ctk.reference`.

Without `--audio`, transcribes the clips bundled with the model snapshot (`tests/samples.json`), compares each
text with the transcripts Cohere published there, and writes `work.nosync/reference/<model>/results.json`.
With `--audio FILE`, transcribes any audio file through the processor's own loading, resampling and chunking.
With `--manifest M --out R [--resume]`, transcribes every utterance of an evaluation manifest the same way and
writes the result file of `ctk.eval.formats` (docs/research/17-evaluation-plan.md, section 6.4), with the
reference's top-two logit gap and runner-up token at every generated step.

The reference is `CohereAsrV2ForConditionalGeneration` in float32 with eager attention and greedy decoding
(docs/model-contract.md). Every chunk goes through the model on its own (batch size 1), which is how the port
runs it.

Conventions: waveforms are mono float32 at the feature extractor's rate (16 kHz); chunk bounds are
`[start, end)` in samples; names ending in `_s` are seconds; feature frames are 10 ms apart and encoder frames
80 ms; "valid" frames are the ones the attention masks mark as audio.
"""

from __future__ import annotations

import argparse
import difflib
import json
import platform
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np

from ctk import common  # before transformers: importing it points HF_HOME at the local cache

import torch
from transformers import BatchFeature
from transformers.audio_utils import load_audio
from transformers.utils import logging as transformers_logging

REFERENCE_DIR = common.WORK_DIR / "reference"

MODES = ("verbatim", "clean")

#: Languages the processor writes without spaces; their texts are compared character by character.
UNSPACED_LANGUAGES = ("ja", "zh")

#: `<|unklang|>`, the last prompt token when the model is to detect the language.
UNKNOWN_LANGUAGE_ID = 21

#: Clips on which the stage-by-stage run is first compared with one `generate` call.
SPLIT_CHECK_CLIPS = 4


@dataclass(frozen=True)
class ChunkRun:
    """One chunk through the encoder and the greedy decoder at batch size 1."""

    prompt_ids: list[int]
    #: What was generated after the prompt, ending with EOS when the model emitted it.
    token_ids: list[int]
    text: str
    #: `[n, 128]`, the valid feature frames.
    features: torch.Tensor
    #: `[s, D]`, the valid encoder frames (after the encoder's final norm).
    encoder_output: torch.Tensor
    #: `[len(token_ids), vocabulary]`: row `i` is what `token_ids[i]` was the argmax of. None unless asked for.
    logits: torch.Tensor | None
    encoder_s: float
    decode_s: float


@dataclass(frozen=True)
class Transcription:
    """A waveform through the reference: the processor's chunks, each decoded on its own."""

    #: `[start, end)` of each chunk in samples of the waveform.
    bounds: list[tuple[int, int]]
    chunks: list[ChunkRun]
    #: The chunk texts as the processor joins them.
    text: str
    #: Seconds in the processor: chunking, features and the prompt, for all chunks together.
    features_s: float


def versions() -> dict[str, str]:
    """Versions of everything that can change a result."""
    packages = ("torch", "transformers", "tokenizers", "numpy", "soundfile", "soxr")
    return {"python": platform.python_version()} | {name: version(name) for name in packages}


def load_samples(snapshot: Path) -> list[dict]:
    """The clips bundled with a model snapshot, with Cohere's expected outputs."""
    with open(snapshot / "tests" / "samples.json", encoding="utf-8") as file:
        return json.load(file)["samples"]


def case_name(sample_id: str, mode: str) -> str:
    """Name of a clip in a transcript mode, as the parity dumps use it."""
    return f"{sample_id}__{mode}"


def load_waveform(processor, path: Path) -> np.ndarray:
    """Decodes a file the way the processor does when it is given a path.

    `apply_transcription_request` calls this same `load_audio` with the feature extractor's rate, so passing
    the returned array instead of the path gives the same features, and the array is there to cut chunks from.
    """
    return load_audio(str(path), sampling_rate=processor.feature_extractor.sampling_rate)


def chunk_bounds(feature_extractor, waveform: np.ndarray) -> list[tuple[int, int]]:
    """`[start, end)` in samples of the chunks the feature extractor cuts `waveform` into.

    Uses the extractor's own splitter, on float32 as the extractor converts it first (the energies, and so the
    cuts, depend on the precision). The splitter returns the whole waveform up to `max_audio_clip_s`, which is
    also what the extractor does with clips short enough to skip it.
    """
    bounds, start = [], 0
    samples = torch.from_numpy(np.ascontiguousarray(waveform, dtype=np.float32))
    for chunk in feature_extractor._split_audio_chunks_energy(samples):
        bounds.append((start, start + len(chunk)))
        start += len(chunk)
    return bounds


def prepare(processor, waveform: np.ndarray, language: str | None, mode: str) -> BatchFeature:
    """Features, masks and decoder prompts: one row per chunk. `language=None` asks the model to detect it."""
    return processor.apply_transcription_request(waveform, language=language, transcript_mode=mode)


def chunk_inputs(model, inputs: BatchFeature, row: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Features `[1, n + 1, 128]`, their mask and the prompt of one row, as a batch of one.

    A row holds its `n` valid frames, then the frame the STFT's centering adds, which the extractor zeroes.
    Rows of a batch of chunks are padded further to the longest chunk; that padding is dropped here, which
    leaves what the processor returns for the chunk alone.
    """
    num_frames = int(inputs["attention_mask"][row].sum())
    features = inputs["input_features"][row : row + 1, : num_frames + 1].to(model.device, model.dtype)
    mask = inputs["attention_mask"][row : row + 1, : num_frames + 1].to(model.device)
    prompt = inputs["decoder_input_ids"][row : row + 1].to(model.device)
    return features, mask, prompt


def run_chunk(processor, model, inputs: BatchFeature, row: int, keep_logits: bool = False) -> ChunkRun:
    """Runs the encoder, then `generate` on its output, for one row of the processor's output."""
    features, mask, prompt = chunk_inputs(model, inputs, row)
    start = time.perf_counter()
    with torch.no_grad():
        encoded = model.model.encoder(features, attention_mask=mask)
    encoder_s = time.perf_counter() - start

    start = time.perf_counter()
    generated = model.generate(
        attention_mask=mask,
        encoder_outputs=encoded,
        decoder_input_ids=prompt,
        output_logits=keep_logits,
        return_dict_in_generate=True,
    )
    decode_s = time.perf_counter() - start

    sequence = generated.sequences[0].tolist()
    num_frames = int(mask.sum())
    num_encoder_frames = int(encoded.attention_mask.sum())
    if num_encoder_frames != common.encoder_frames(num_frames):
        raise RuntimeError(f"{num_encoder_frames} valid encoder frames for {num_frames} feature frames")
    return ChunkRun(
        prompt_ids=prompt[0].tolist(),
        token_ids=sequence[prompt.shape[1] :],
        text=processor.decode(sequence, skip_special_tokens=True),
        features=features[0, :num_frames].cpu(),
        encoder_output=encoded.last_hidden_state[0, :num_encoder_frames].cpu(),
        logits=torch.stack(generated.logits, dim=1)[0].cpu() if keep_logits else None,
        encoder_s=encoder_s,
        decode_s=decode_s,
    )


def transcribe(
    processor, model, waveform: np.ndarray, language: str | None, mode: str, keep_logits: bool = False
) -> Transcription:
    """Transcribes a waveform of any length: the processor chunks it, the model runs chunk by chunk."""
    start = time.perf_counter()
    inputs = prepare(processor, waveform, language, mode)
    features_s = time.perf_counter() - start

    extractor = processor.feature_extractor
    bounds = chunk_bounds(extractor, waveform)
    frames = [(end - start) // extractor.hop_length for start, end in bounds]
    if frames != inputs["attention_mask"].sum(-1).tolist():
        raise RuntimeError(f"chunk bounds {bounds} do not match the processor's rows")

    chunks = [run_chunk(processor, model, inputs, row, keep_logits) for row in range(len(bounds))]
    sequences = [chunk.prompt_ids + chunk.token_ids for chunk in chunks]
    text = processor.decode(sequences, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
    return Transcription(bounds=bounds, chunks=chunks, text=text, features_s=features_s)


def single_call_ids(model, inputs: BatchFeature, row: int) -> list[int]:
    """Token ids after the prompt from one `generate` call on the features, the way the model card runs it."""
    features, mask, prompt = chunk_inputs(model, inputs, row)
    sequence = model.generate(input_features=features, attention_mask=mask, decoder_input_ids=prompt)
    return sequence[0, prompt.shape[1] :].tolist()


def word_diff(expected: str, actual: str, by_character: bool = False, context: int = 3) -> str:
    """The differences between two texts as `[-expected-]{+actual+}`, with a few words around each.

    Texts are compared word by word, or character by character for languages written without spaces.
    """
    old = list(expected) if by_character else expected.split()
    new = list(actual) if by_character else actual.split()
    separator = "" if by_character else " "
    operations = difflib.SequenceMatcher(a=old, b=new, autojunk=False).get_opcodes()
    parts = []
    for index, (tag, old_start, old_end, new_start, new_end) in enumerate(operations):
        if tag == "equal":
            words = old[old_start:old_end]
            head = words[:context] if index > 0 else []
            tail = words[-context:] if index < len(operations) - 1 else []
            if len(head) + len(tail) >= len(words):
                parts.append(separator.join(words))
            else:
                parts.append(separator.join(head + ["…"] + tail))
            continue
        if old_end > old_start:
            parts.append("[-" + separator.join(old[old_start:old_end]) + "-]")
        if new_end > new_start:
            parts.append("{+" + separator.join(new[new_start:new_end]) + "+}")
    return separator.join(parts)


def expected_prompt(published_ids: list[int], detect_language: bool) -> list[int]:
    """The prompt a clip should get: the published one, ending with `<|unklang|>` instead of the language
    when the model detects it (docs/model-contract.md, section 3)."""
    return published_ids[:-1] + [UNKNOWN_LANGUAGE_ID] if detect_language else published_ids


def results_path(model: str, dither: float | None, default_dither: float, detect_language: bool) -> Path:
    """`results.json` for the reference settings; other settings get their own file next to it."""
    name = "results"
    if dither is not None and dither != default_dither:
        name += f".dither-{dither:g}"
    if detect_language:
        name += ".detect-language"
    return REFERENCE_DIR / common.short_name(model) / f"{name}.json"


def check_split_run(processor, model, snapshot: Path, samples: list[dict], language_of, mode: str) -> list[dict]:
    """Confirms on a few clips that encoder-then-generate yields the ids of one `generate` call.

    The stage timings are only meaningful if the split run is the same computation. It also warms up the
    model before anything is timed.
    """
    step = max(1, len(samples) // SPLIT_CHECK_CLIPS)
    checks = []
    for sample in samples[::step][:SPLIT_CHECK_CLIPS]:
        waveform = load_waveform(processor, snapshot / "tests" / sample["audio"])
        inputs = prepare(processor, waveform, language_of(sample), mode)
        split = run_chunk(processor, model, inputs, row=0)
        equal = single_call_ids(model, inputs, row=0) == split.token_ids
        checks.append({"sample_id": sample["sample_id"], "mode": mode, "ids_equal": equal})
        print(f"split run vs one generate call, {sample['sample_id']} [{mode}]: {'same ids' if equal else 'DIFFERENT ids'}")
    if not all(check["ids_equal"] for check in checks):
        raise SystemExit("The split run does not reproduce generate(); stage timings would describe another run.")
    return checks


def print_mismatches(title: str, clips: list[dict], expected_key: str, matches_key: str) -> None:
    """Lists the clips whose text differs from one of the published transcripts, with a word diff."""
    mismatches = [clip for clip in clips if not clip[matches_key]]
    print(f"\n{title}: {len(clips) - len(mismatches)} of {len(clips)} equal")
    for clip in mismatches:
        by_character = clip["sample_language"] in UNSPACED_LANGUAGES
        print(f"  {clip['sample_id']} [{clip['mode']}]")
        print(f"    {word_diff(clip[expected_key], clip['text'], by_character)}")


def run_clips(args: argparse.Namespace) -> None:
    """Transcribes the bundled clips, prints the mismatches and the speed, writes the results file."""
    processor, model, snapshot = common.load_reference(args.model, args.device)
    extractor = processor.feature_extractor
    default_dither = extractor.dither
    if args.dither is not None:
        extractor.dither = args.dither
    samples = load_samples(snapshot)

    def language_of(sample: dict) -> str | None:
        return None if args.detect_language else sample["language"]

    split_checks = check_split_run(processor, model, snapshot, samples, language_of, args.modes[0])

    clips = []
    total = len(samples) * len(args.modes)
    for sample in samples:
        waveform = load_waveform(processor, snapshot / "tests" / sample["audio"])
        for mode in args.modes:
            result = transcribe(processor, model, waveform, language_of(sample), mode)
            if len(result.chunks) != 1:
                raise RuntimeError(f"{sample['sample_id']} was cut into {len(result.chunks)} chunks")
            chunk = result.chunks[0]
            expected = sample["outputs"][mode]
            clip = {
                "sample_id": sample["sample_id"],
                "sample_language": sample["language"],
                "language": language_of(sample),
                "mode": mode,
                "num_samples": len(waveform),
                "duration_s": len(waveform) / extractor.sampling_rate,
                "prompt_ids": chunk.prompt_ids,
                "token_ids": chunk.token_ids,
                "text": result.text,
                "expected_text": expected["transcript"],
                "nemo_text": expected["nemo_transcript"],
                "matches_expected": result.text == expected["transcript"],
                "matches_nemo": result.text == expected["nemo_transcript"],
                "seconds": {"features": result.features_s, "encoder": chunk.encoder_s, "decode": chunk.decode_s},
            }
            if chunk.prompt_ids != expected_prompt(expected["decoder_prompt_ids"], args.detect_language):
                raise RuntimeError(f"{sample['sample_id']} [{mode}]: unexpected prompt {chunk.prompt_ids}")
            clips.append(clip)
            print(
                f"[{len(clips):3d}/{total}] {case_name(sample['sample_id'], mode):42s} {clip['duration_s']:6.2f} s  "
                f"features {result.features_s:6.3f}  encoder {chunk.encoder_s:6.3f}  decode {chunk.decode_s:6.3f}  "
                f"{len(chunk.token_ids):3d} tokens  {'ok' if clip['matches_expected'] else 'MISMATCH'}"
            )

    audio_s = sum(clip["duration_s"] for clip in clips)
    seconds = {stage: sum(clip["seconds"][stage] for clip in clips) for stage in ("features", "encoder", "decode")}
    seconds["total"] = sum(seconds.values())
    summary = {
        "cases": len(clips),
        "matches_expected": sum(clip["matches_expected"] for clip in clips),
        "matches_nemo": sum(clip["matches_nemo"] for clip in clips),
        "audio_s": audio_s,
        "seconds": seconds,
        "audio_seconds_per_second": {stage: audio_s / spent for stage, spent in seconds.items()},
    }

    print_mismatches("Against the expected transcripts (`transcript`)", clips, "expected_text", "matches_expected")
    print_mismatches("Against NeMo's transcripts (`nemo_transcript`)", clips, "nemo_text", "matches_nemo")
    print(f"\nSpeed on {args.device} with {torch.get_num_threads()} threads, {audio_s:.1f} s of audio:")
    for stage, spent in seconds.items():
        print(f"  {stage:8s} {spent:8.2f} s   {audio_s / spent:9.1f} audio seconds per second")

    path = results_path(args.model, args.dither, default_dither, args.detect_language)
    path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": common.short_name(args.model),
        "source_repo": common.repo_id(args.model),
        "revision": snapshot.name,
        "device": args.device,
        "dtype": str(model.dtype).removeprefix("torch."),
        "attn_implementation": model.config._attn_implementation,
        "torch_threads": torch.get_num_threads(),
        "dither": extractor.dither,
        "detect_language": args.detect_language,
        "modes": args.modes,
        "versions": versions(),
        "split_run_checks": split_checks,
        "summary": summary,
        "clips": clips,
    }
    path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"\nWrote {path}")


def run_file(args: argparse.Namespace) -> None:
    """Transcribes one audio file of any length and prints the chunks and the text."""
    processor, model, _ = common.load_reference(args.model, args.device)
    extractor = processor.feature_extractor
    if args.dither is not None:
        extractor.dither = args.dither
    waveform = load_waveform(processor, args.audio)
    result = transcribe(processor, model, waveform, args.language, args.mode)

    rate = extractor.sampling_rate
    print(f"{args.audio}: {len(waveform)} samples, {len(waveform) / rate:.2f} s, {len(result.chunks)} chunk(s)")
    for index, ((start, end), chunk) in enumerate(zip(result.bounds, result.chunks)):
        print(
            f"chunk {index}: samples [{start}, {end})  {start / rate:8.2f} s to {end / rate:8.2f} s  "
            f"{len(chunk.token_ids)} tokens\n  {chunk.text}"
        )
    encoder_s = sum(chunk.encoder_s for chunk in result.chunks)
    decode_s = sum(chunk.decode_s for chunk in result.chunks)
    print(f"seconds: features {result.features_s:.3f}, encoder {encoder_s:.3f}, decode {decode_s:.3f}")
    print(f"text:\n{result.text}")


def margins_and_runners_up(logits: torch.Tensor, token_ids: list[int]) -> tuple[list[float], list[int]]:
    """Per generated step (end-of-text included): the top-1 minus top-2 logit gap, rounded to 1e-4, and the
    runner-up token. Raises unless each step's argmax is the generated token."""
    top = torch.topk(logits.float(), 2, dim=-1)
    if top.indices[:, 0].tolist() != token_ids:
        raise RuntimeError("the logits' argmax is not the generated token at every step")
    gaps = (top.values[:, 0] - top.values[:, 1]).tolist()
    return [round(gap, 4) for gap in gaps], top.indices[:, 1].tolist()


def manifest_header(args: argparse.Namespace, manifest, snapshot: Path, dither: float, load_s: float) -> dict:
    """The result header of a manifest run (docs/research/17-evaluation-plan.md, section 6.4)."""
    from ctk.eval import host

    name = common.short_name(args.model)
    v = versions()
    return {
        "system": {
            "kind": "reference", "variant": f"{name}-reference-fp32", "model": name, "precision": "fp32",
            "source_revision": snapshot.name, "model_dir_digest": None, "units": args.device,
            "runtime": f"transformers {v['transformers']}, torch {v['torch']}, eager attention",
            "torch_threads": torch.get_num_threads(),
        },
        "decoding": {"mode": args.mode, "language": "auto" if args.detect_language else "given", "dither": dither,
                     "max_tokens_per_chunk": None, "guards": "none"},
        "manifest": {"name": manifest.name, "sha256": manifest.sha256},
        "host": host.snapshot(),
        "timing": {"compile_s": 0.0, "load_s": round(load_s, 3), "warmup_s": None},
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "versions": v,
    }


def manifest_result(processor, model, manifest, utterance: dict, language: str | None, mode: str, eos: int) -> dict:
    """One utterance through the reference, as a result line: chunks with token ids (prompt and end-of-text
    excluded), the reference's per-step margins and runners-up, and stage times."""
    from ctk.eval import formats

    path = manifest.audio_path(utterance)
    start = time.perf_counter()
    if "sha256" in utterance and formats.sha256_file(path) != utterance["sha256"]:
        raise RuntimeError(f"{path}: SHA-256 differs from the manifest")
    waveform = load_waveform(processor, path)
    loading_s = time.perf_counter() - start
    if "num_samples" in utterance and len(waveform) != utterance["num_samples"]:
        raise RuntimeError(f"{path}: {len(waveform)} samples decoded, the manifest says {utterance['num_samples']}")
    result = transcribe(processor, model, waveform, language, mode, keep_logits=True)
    chunks = []
    for (chunk_start, chunk_end), chunk in zip(result.bounds, result.chunks):
        margins, runners_up = margins_and_runners_up(chunk.logits, chunk.token_ids)
        ended = bool(chunk.token_ids) and chunk.token_ids[-1] == eos
        chunks.append({"start": chunk_start, "end": chunk_end,
                       "token_ids": chunk.token_ids[:-1] if ended else chunk.token_ids,
                       "ended_with_eos": ended, "margins": margins, "runner_up_ids": runners_up})
    encoder_s = sum(chunk.encoder_s for chunk in result.chunks)
    decoding_s = sum(chunk.decode_s for chunk in result.chunks)
    generated = sum(len(chunk.token_ids) for chunk in result.chunks)
    return {
        "id": utterance["id"], "language": language, "language_detected": None, "text": result.text,
        "chunks": chunks,
        "timing": {"audio_loading_s": loading_s, "features_s": result.features_s, "encoder_s": encoder_s,
                   "crosskv_s": None, "decoding_s": decoding_s, "detokenization_s": None,
                   "total_s": time.perf_counter() - start, "decoder_steps": None, "generated_tokens": generated},
        "memory": {"footprint_bytes": None, "footprint_peak_bytes": peak_rss_bytes()},
        "thermal_state": None, "error": None,
    }


def peak_rss_bytes() -> int:
    """The process's peak resident size (macOS reports `ru_maxrss` in bytes)."""
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run_manifest(args: argparse.Namespace) -> None:
    """Transcribes every utterance of an evaluation manifest into a result file, resuming it if asked.

    Each utterance gets the manifest's language, or `<|unklang|>` with `--detect-language`. A failure is recorded
    in the result's `error` field and the run goes on. Logits are kept per step only to compute the margins.
    """
    from ctk.eval import formats

    if args.out is None:
        raise SystemExit("--manifest needs --out")
    if args.threads:
        torch.set_num_threads(args.threads)
    manifest = formats.load_manifest(args.manifest)
    start = time.perf_counter()
    processor, model, snapshot = common.load_reference(args.model, args.device)
    load_s = time.perf_counter() - start
    extractor = processor.feature_extractor
    if args.dither is not None:
        extractor.dither = args.dither
    writer = formats.ResultWriter(args.out, manifest_header(args, manifest, snapshot, extractor.dither, load_s),
                                  args.resume)
    eos = model.generation_config.eos_token_id
    todo = [u for u in manifest.utterances if u["id"] not in writer.done]
    print(f"{manifest.name}: {len(manifest.utterances)} utterances, {len(writer.done)} already done, {len(todo)} to run")
    run_start, audio_s, errors = time.perf_counter(), 0.0, 0
    for index, utterance in enumerate(todo, start=1):
        language = None if args.detect_language else utterance["language"]
        try:
            record = manifest_result(processor, model, manifest, utterance, language, args.mode, eos)
        except Exception as error:  # recorded per utterance; a run over thousands of files goes on
            errors += 1
            record = {"id": utterance["id"], "language": language, "language_detected": None, "text": "",
                      "chunks": [], "timing": None, "memory": None, "thermal_state": None,
                      "error": f"{type(error).__name__}: {error}"}
        writer.write(record)
        duration = utterance.get("duration_s") or 0.0
        audio_s += duration
        print(f"[{index}/{len(todo)}] {utterance['id']} {duration:.1f} s "
              f"{'ERROR ' + record['error'] if record['error'] else str(sum(len(c['token_ids']) for c in record['chunks'])) + ' tokens'}")
    writer.finish({"utterances": len(todo), "errors": errors, "audio_s": round(audio_s, 3),
                   "wall_s": round(time.perf_counter() - run_start, 3), "footprint_peak_bytes": peak_rss_bytes(),
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print(f"wrote {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", default="nano", choices=sorted(common.MODELS))
    parser.add_argument("--device", default="cpu", help="torch device; only the CPU is known to be reliable")
    parser.add_argument("--dither", type=float, help="override the feature extractor's dither; 0 disables it")
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES, help="for the bundled clips")
    parser.add_argument(
        "--detect-language", action="store_true", help="bundled clips, --manifest: let the model detect the language"
    )
    parser.add_argument("--audio", type=Path, help="transcribe this file instead of the bundled clips")
    parser.add_argument("--language", help="language code of --audio; omit to let the model detect it")
    parser.add_argument("--mode", default=MODES[0], choices=MODES, help="transcript mode for --audio and --manifest")
    parser.add_argument("--manifest", type=Path, help="transcribe an evaluation manifest (ctk.eval) into --out")
    parser.add_argument("--out", type=Path, help="--manifest: the result file (JSON Lines)")
    parser.add_argument("--resume", action="store_true", help="--manifest: continue an existing result file")
    parser.add_argument("--threads", type=int, help="--manifest: torch threads (default: torch's)")
    args = parser.parse_args()

    transformers_logging.disable_progress_bar()
    if args.manifest is not None:
        run_manifest(args)
    elif args.audio is None:
        run_clips(args)
    else:
        run_file(args)


if __name__ == "__main__":
    main()
