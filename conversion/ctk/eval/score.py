"""Error rates of a result file: `python -m ctk.eval.score`.

    python -m ctk.eval.score --selftest
    python -m ctk.eval.score --manifest M --results R --target truth --json S.json [--markdown S.md]
    python -m ctk.eval.score --manifest M --results R --target REFERENCE_RESULTS --json S.json

Scoring follows the Open ASR Leaderboard at commit 5c801ba (docs/research/17-evaluation-plan.md, section 3), with
its normalizers vendored in `ctk.eval.normalizers`:

- System outputs (the hypothesis, and the reference system's transcript when it is the target) first have `(`
  and `)` replaced by spaces, as the leaderboard does for Cohere's models in English and in other languages
  (`run_eval.py` and `run_eval_ml.py`, `remove_brackets`), because its English normalizer deletes bracketed text.
  Ground truth is not changed.
- Both sides are normalized: English with the leaderboard's `EnglishTextNormalizer`, other languages with its
  `MultilingualNormalizer(text, lang=...)`.
- zh, ja and ko are scored by character (CER; Cohere's convention, wider than the leaderboard's zh only):
  whitespace removed, one token per grapheme. Other languages by word, with kaldialign's `merge_compounds=True`,
  and for languages other than English `normalize_compound_pairs` first (the leaderboard's multilingual mode).
- A unit whose normalized ground truth is empty is left out, as the leaderboard drops it when it prepares a set.
- Chunked sets (rows with `parent_id`, Earnings-22) are scored against ground truth per session: the chunk texts
  joined in `chunk_index` order with one space. Against the reference, each chunk is a unit.
- HushBench (`set: hush`, no ground truth text) is scored as the share of clips whose output, after removing
  caption tags such as `[Music]`, `(applause)`, `*noise*` and music symbols, still contains a word.

Against a reference result file, the score adds token identity (Wilson interval) and the flips: for each
utterance whose tokens differ, the first differing step and the reference's top-two logit gap there (its
`margins`), binned. Differences the runtime's guards cause are classified as such; a flip at a gap of at least
`--flip-threshold`, and any other difference, is "unexplained" and listed.

Rates are fractions. Intervals: 95% percentile bootstrap over the manifest's groups (`ctk.eval.stats`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from kaldialign import edit_distance

from ctk import common
from ctk.eval import formats, normalizers, stats

CER_LANGUAGES = ("zh", "ja", "ko")
#: `<|endoftext|>` (docs/model-contract.md, section 3).
EOS_ID = 3
#: Bins of the reference's top-two logit gap at a flip (plan section 3.4).
FLIP_BINS = ((0.0, 0.01, "<0.01"), (0.01, 0.1, "0.01-0.1"), (0.1, 0.3, "0.1-0.3"), (0.3, 0.5, "0.3-0.5"),
             (0.5, float("inf"), ">=0.5"))
DEFAULT_FLIP_THRESHOLD = 0.5
#: Differences the Swift runtime's guards explain (`TranscriptionOptions`); the reference has no guards.
GUARD_KINDS = ("guard: short chunk padded", "guard: repetition stop", "guard: token budget")
#: Chunks shorter than this many samples (1 s at 16 kHz) are padded by the runtime's first guard.
PADDED_LENGTH = 16000

SELFTEST_DIRS = (
    common.WORK_DIR / "experiments" / "evaluation" / "leaderboard_manifests",
    common.WORK_DIR / "eval" / "selftest",
)

_CAPTION_TAGS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*|<[^>]*>|[♩♪♫♬🎵🎶]")


def unit_of(language: str) -> str:
    return "char" if language in CER_LANGUAGES else "word"


def normalized(text: str, language: str, system_output: bool) -> str:
    """`text` as the scorer compares it (see the module documentation)."""
    if system_output:
        text = normalizers.remove_brackets(text)
    return normalizers.normalize(text, language)


def align(reference: str, hypothesis: str, language: str) -> dict:
    """Substitutions, deletions, insertions and reference tokens of one normalized pair
    (the leaderboard's `_align_pair`, with CER for `CER_LANGUAGES`)."""
    if language in CER_LANGUAGES:
        result = edit_distance(normalizers.split_characters(reference), normalizers.split_characters(hypothesis),
                               merge_compounds=False)
    else:
        if language != "en":
            (reference,), (hypothesis,) = normalizers.normalize_compound_pairs([reference], [hypothesis])
        result = edit_distance(tuple(reference.split()), tuple(hypothesis.split()), merge_compounds=True)
    return {"sub": result["sub"], "del": result["del"], "ins": result["ins"], "ref_len": result["ref_len"]}


def has_words(text: str) -> bool:
    """HushBench's rule: the text still holds a word once caption tags and music symbols are removed."""
    return re.search(r"\w", _CAPTION_TAGS.sub(" ", text)) is not None


@dataclass
class Unit:
    """What one error count is computed over: an utterance, or a session of chunks."""

    id: str
    language: str
    stratum: str
    group: str
    target: str
    hypothesis: str
    utterance_ids: list[str]
    counts: dict = field(default_factory=dict)


def stratum_name(manifest: formats.Manifest, language: str) -> str:
    languages = {u["language"] for u in manifest.utterances}
    return f"{manifest.header['set']}/{language}" if len(languages) > 1 else manifest.header["set"]


def joined(texts: list[str]) -> str:
    """Chunk texts of a session joined as the leaderboard joins them (`merge_chunked_manifest`)."""
    return " ".join(stripped for text in texts if (stripped := (text or "").strip()))


def build_units(manifest: formats.Manifest, results: formats.Results, target: formats.Results | None,
                truth_tag: str | None = None) -> list[Unit]:
    """The scoring units of a manifest, with target and hypothesis texts. Hypotheses already have their brackets
    removed per chunk (the leaderboard does so before it joins chunks). With `truth_tag`, the ground truth is the
    utterance's `tags[truth_tag]` instead of `text` (FLEURS: `transcription`, its normalized column)."""

    def truth(u: dict) -> str:
        return u["tags"][truth_tag] if truth_tag else u["text"]

    missing = results.missing(manifest)
    if missing:
        raise SystemExit(f"{results.path}: no result for {len(missing)} of {len(manifest.utterances)} utterances, "
                         f"e.g. {missing[:3]}")
    if target is not None and (missing := target.missing(manifest)):
        raise SystemExit(f"{target.path}: no result for {len(missing)} utterances, e.g. {missing[:3]}")

    def hypothesis(utterance_id: str) -> str:
        return normalizers.remove_brackets(results.results[utterance_id]["text"])

    units, sessions = [], {}
    for u in manifest.utterances:
        stratum = stratum_name(manifest, u["language"])
        group = u.get("group") or u["id"]
        if target is not None:
            text = normalizers.remove_brackets(target.results[u["id"]]["text"])
            units.append(Unit(u["id"], u["language"], stratum, group, text, hypothesis(u["id"]), [u["id"]]))
        elif u.get("parent_id") is not None:
            sessions.setdefault(u["parent_id"], []).append(u)
        else:
            units.append(Unit(u["id"], u["language"], stratum, group, truth(u), hypothesis(u["id"]), [u["id"]]))
    for parent, chunks in sorted(sessions.items()):
        chunks.sort(key=lambda u: u["chunk_index"])
        if [u["chunk_index"] for u in chunks] != list(range(len(chunks))):
            raise SystemExit(f"{manifest.path}: the chunks of {parent} are not numbered 0, 1, 2, ...")
        first = chunks[0]
        units.append(Unit(parent, first["language"], stratum_name(manifest, first["language"]),
                          first.get("group") or parent, truth(first),
                          joined([hypothesis(u["id"]) for u in chunks]), [u["id"] for u in chunks]))
    return units


def count_errors(units: list[Unit], target_is_truth: bool) -> tuple[list[Unit], list[Unit]]:
    """Fills each unit's counts. Returns (scored, excluded): excluded units have an empty normalized target."""
    scored, excluded = [], []
    for unit in units:
        # Brackets are already removed from system outputs; normalization alone is left.
        target = normalizers.normalize(unit.target, unit.language)
        if target_is_truth and not normalizers.is_target_text_in_range(target):
            excluded.append(unit)
            continue
        unit.counts = align(target, normalizers.normalize(unit.hypothesis, unit.language), unit.language)
        scored.append(unit)
    return scored, excluded


def strata_of(units: list[Unit], systems: int = 1, errors_of=None) -> dict[str, stats.Stratum]:
    """Units grouped into `stats.Stratum` objects by stratum name."""
    errors_of = errors_of or (lambda unit: [unit.counts["sub"] + unit.counts["del"] + unit.counts["ins"]])
    by_name: dict[str, list[Unit]] = {}
    for unit in units:
        by_name.setdefault(unit.stratum, []).append(unit)
    return {
        name: stats.Stratum.from_utterances(np.array([errors_of(u) for u in members], dtype=np.float64),
                                            np.array([u.counts["ref_len"] for u in members], dtype=np.float64),
                                            [u.group for u in members])
        for name, members in sorted(by_name.items())
    }


def rate_table(units: list[Unit]) -> tuple[dict, dict]:
    """Per-stratum rates with intervals, and the macro and pooled aggregates."""
    strata = strata_of(units)
    sets = {}
    for name, stratum in strata.items():
        members = [u for u in units if u.stratum == name]
        totals = {key: sum(u.counts[key] for u in members) for key in ("sub", "del", "ins", "ref_len")}
        errors = totals["sub"] + totals["del"] + totals["ins"]
        sets[name] = {"unit": unit_of(members[0].language), "n": len(members), "groups": len(stratum.tokens),
                      "ref_tokens": totals["ref_len"], "sub": totals["sub"], "del": totals["del"],
                      "ins": totals["ins"], "rate": errors / totals["ref_len"] if totals["ref_len"] else None,
                      "ci95": list(stats.rate_interval([stratum])[0])}
    aggregate = {}
    if len(strata) > 1:
        for how in stats.AGGREGATES:
            aggregate[how] = float(stats.aggregate(list(strata.values()), how)[0])
            aggregate[f"{how}_ci95"] = list(stats.rate_interval(list(strata.values()), how)[0])
    return sets, aggregate


def first_difference(ours: dict, reference: dict) -> int | None:
    """First step at which two chunks' generated sequences (end-of-text included) differ, or None if equal."""
    a = ours["token_ids"] + ([EOS_ID] if ours["ended_with_eos"] else [])
    b = reference["token_ids"] + ([EOS_ID] if reference["ended_with_eos"] else [])
    for step, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return step
    return None if len(a) == len(b) else min(len(a), len(b))


def flip_of(utterance_id: str, ours: dict, reference: dict, pads_short_audio: bool = False) -> dict:
    """Where the tokens of one utterance first differ from the reference's, and the reference's gap there.

    `kind` says what the difference is: `flip` (a different token, with the reference's gap), one of the Swift
    runtime's guards (`GUARD_KINDS`: the chunk was padded to 1 s, or the repetition stop or token budget ended it,
    none of which the reference does), `stopped early` without a guard, or different chunking."""
    for index, (a, b) in enumerate(zip(ours["chunks"], reference["chunks"])):
        if (a["start"], a["end"]) != (b["start"], b["end"]):
            return {"id": utterance_id, "chunk": index, "kind": "chunk bounds differ"}
        step = first_difference(a, b)
        if step is None:
            continue
        flip = {"id": utterance_id, "chunk": index, "step": step}
        if pads_short_audio and a["end"] - a["start"] < PADDED_LENGTH:
            flip["kind"] = "guard: short chunk padded"
            return flip
        sequence = a["token_ids"] + ([EOS_ID] if a["ended_with_eos"] else [])
        if step >= len(sequence):
            # Ours stopped without the reference's next token.
            flip["kind"] = ("guard: repetition stop" if a.get("repetition_detected")
                            else "guard: token budget" if a.get("reached_token_limit") else "stopped early")
            return flip
        reference_sequence = b["token_ids"] + ([EOS_ID] if b["ended_with_eos"] else [])
        flip["ours"] = sequence[step]
        flip["reference"] = reference_sequence[step] if step < len(reference_sequence) else None
        margins = b.get("margins")
        if margins is None or step >= len(margins):
            flip["kind"] = "no reference margin"
            return flip
        flip["kind"] = "flip"
        flip["reference_gap"] = margins[step]
        runner_up = b.get("runner_up_ids")
        # The contract's margin (reference logit of its token minus that of ours) equals the top-two gap only when
        # ours is the reference's runner-up; otherwise it is larger, and the gap understates it.
        flip["ours_is_runner_up"] = None if runner_up is None else runner_up[step] == flip["ours"]
        return flip
    return {"id": utterance_id, "kind": "chunk count differs"}


def identity_and_flips(manifest: formats.Manifest, results: formats.Results, target: formats.Results,
                       threshold: float) -> tuple[dict, dict]:
    ids = [u["id"] for u in manifest.utterances]
    language = {u["id"]: u["language"] for u in manifest.utterances}
    pads = "pad short audio on" in str(results.header.get("decoding", {}).get("guards", ""))
    tokens_equal = text_equal = normalized_equal = 0
    flips = []
    for utterance_id in ids:
        ours, reference = results.results[utterance_id], target.results[utterance_id]
        same_tokens = len(ours["chunks"]) == len(reference["chunks"]) and all(
            first_difference(a, b) is None and (a["start"], a["end"]) == (b["start"], b["end"])
            for a, b in zip(ours["chunks"], reference["chunks"]))
        tokens_equal += same_tokens
        text_equal += ours["text"] == reference["text"]
        normalized_equal += (normalized(ours["text"], language[utterance_id], True)
                             == normalized(reference["text"], language[utterance_id], True))
        if not same_tokens:
            flips.append(flip_of(utterance_id, ours, reference, pads))
    bins = {label: 0 for _, _, label in FLIP_BINS}
    for flip in flips:
        if flip["kind"] == "flip":
            bins[next(label for low, high, label in FLIP_BINS if low <= flip["reference_gap"] < high)] += 1
    unexplained = [f for f in flips if f["kind"] not in GUARD_KINDS
                   and (f["kind"] != "flip" or f["reference_gap"] >= threshold)]
    identity = {"n": len(ids), "tokens_equal": tokens_equal, "text_equal": text_equal,
                "normalized_equal": normalized_equal, "rate": tokens_equal / len(ids),
                "rate_ci95": list(stats.wilson(tokens_equal, len(ids)))}
    kinds = {kind: sum(f["kind"] == kind for f in flips) for kind in sorted({f["kind"] for f in flips})}
    return identity, {"threshold": threshold, "bins": bins, "kinds": kinds, "unexplained": unexplained, "all": flips}


def hush_score(manifest: formats.Manifest, results: formats.Results) -> dict:
    with_words = [u["id"] for u in manifest.utterances if has_words(results.results[u["id"]]["text"])]
    n = len(manifest.utterances)
    return {"n": n, "with_words": len(with_words), "rate": len(with_words) / n,
            "rate_ci95": list(stats.wilson(len(with_words), n)), "ids": with_words}


def score(manifest_paths: list[Path], results_paths: list[Path], targets: list[str],
          flip_threshold: float = DEFAULT_FLIP_THRESHOLD, truth_tag: str | None = None) -> dict:
    """The score object of plan section 6.5: one result file per manifest, each against its target (`truth` or a
    reference result file of the same manifest). Several manifests are scored as one aggregate over all their sets
    and languages; identity and flips are summed over them."""
    if not (len(manifest_paths) == len(results_paths) == len(targets)):
        raise SystemExit("give one result file and one target per manifest")
    out = {"type": "score", "manifest": None, "manifest_sha256": [], "results": [str(p) for p in results_paths],
           "system": None, "decoding": None, "target": None, "normalizer": normalizers.NAME, "text_field": [],
           "errors": 0, "excluded": []}
    units, identities, flip_sets = [], [], []
    names = []
    for manifest_path, results_path, target in zip(manifest_paths, results_paths, targets):
        manifest = formats.load_manifest(manifest_path)
        results = formats.load_results(results_path)
        if results.header["manifest"]["sha256"] != manifest.sha256:
            raise SystemExit(f"{results_path} was made from another version of {manifest_path}")
        reference = None if target == "truth" else formats.load_results(Path(target))
        if reference is not None and reference.header["manifest"]["sha256"] != manifest.sha256:
            raise SystemExit(f"{target} was made from another version of {manifest_path}")
        names.append(manifest.name)
        out["manifest_sha256"].append(manifest.sha256)
        out["system"], out["decoding"] = out["system"] or results.header["system"], out["decoding"] or results.header["decoding"]
        out["target"] = "truth" if reference is None else "reference"
        out["text_field"].append(manifest.header.get("source", {}).get("text_field"))
        out["errors"] += sum(1 for r in results.results.values() if r.get("error"))
        if manifest.header["set"] == "hush":
            # No ground-truth text: the share of clips with words, and against the reference identity only.
            if len(manifest_paths) > 1:
                raise SystemExit("score HushBench on its own")
            if reference is None:
                out["hush"] = hush_score(manifest, results)
        else:
            scored, excluded = count_errors(build_units(manifest, results, reference, truth_tag),
                                            target_is_truth=reference is None)
            units += scored
            out["excluded"] += [u.id for u in excluded]
        if reference is not None:
            identity, flips = identity_and_flips(manifest, results, reference, flip_threshold)
            identities.append(identity)
            flip_sets.append(flips)
    out["manifest"] = "+".join(names)
    if units:
        out["sets"], out["aggregate"] = rate_table(units)
    if identities:
        n = sum(i["n"] for i in identities)
        equal = sum(i["tokens_equal"] for i in identities)
        out["identity"] = {"n": n, "tokens_equal": equal, "text_equal": sum(i["text_equal"] for i in identities),
                           "normalized_equal": sum(i["normalized_equal"] for i in identities), "rate": equal / n,
                           "rate_ci95": list(stats.wilson(equal, n))}
        every = [f for flips in flip_sets for f in flips["all"]]
        out["flips"] = {"threshold": flip_threshold,
                        "bins": {label: sum(f["bins"][label] for f in flip_sets) for _, _, label in FLIP_BINS},
                        "kinds": {k: sum(f["kinds"].get(k, 0) for f in flip_sets)
                                  for k in sorted({k for f in flip_sets for k in f["kinds"]})},
                        "unexplained": [f for flips in flip_sets for f in flips["unexplained"]], "all": every}
    return out


def markdown(score_object: dict) -> str:
    """A short Markdown summary of a score object."""
    lines = [f"Score of {score_object['system']['variant']} ({score_object['decoding']['mode']}, language "
             f"{score_object['decoding']['language']}) on {score_object['manifest']} against {score_object['target']}", ""]
    if "hush" in score_object:
        h = score_object["hush"]
        low, high = h["rate_ci95"]
        return "\n".join(lines + [f"Clips with words: {h['with_words']} of {h['n']} = {100 * h['rate']:.1f}% "
                                  f"({100 * low:.1f} to {100 * high:.1f})", ""])
    if "sets" in score_object:
        lines += ["| Set | Unit | n | Tokens | S | D | I | Rate % | 95% interval |", "|---|---|---|---|---|---|---|---|---|"]
    for name, s in score_object.get("sets", {}).items():
        lines.append(f"| {name} | {s['unit']} | {s['n']} | {s['ref_tokens']} | {s['sub']} | {s['del']} | {s['ins']} "
                     f"| {100 * s['rate']:.2f} | {100 * s['ci95'][0]:.2f} to {100 * s['ci95'][1]:.2f} |")
    for how in stats.AGGREGATES:
        if how in score_object.get("aggregate", {}):
            low, high = score_object["aggregate"][f"{how}_ci95"]
            lines.append(f"| **{how}** | | | | | | | {100 * score_object['aggregate'][how]:.2f} "
                         f"| {100 * low:.2f} to {100 * high:.2f} |")
    if "identity" in score_object:
        i, f = score_object["identity"], score_object["flips"]
        lines += ["", f"Token identity: {i['tokens_equal']} of {i['n']} ({100 * i['rate']:.1f}%, 95% "
                      f"{100 * i['rate_ci95'][0]:.1f} to {100 * i['rate_ci95'][1]:.1f}); text equal {i['text_equal']}, "
                      f"normalized text equal {i['normalized_equal']}.",
                  "Flips by the reference's top-two gap: " + ", ".join(f"{k}: {v}" for k, v in f["bins"].items())
                  + f". Kinds: {f['kinds']}. Unexplained (gap >= {f['threshold']}, or neither a flip nor a guard): "
                  + f"{len(f['unexplained'])}."]
        for flip in f["all"]:
            lines.append(f"- {json.dumps(flip, ensure_ascii=False)}")
    return "\n".join(lines) + "\n"


# MARK: self-test against the leaderboard's own score files


def selftest_pairs(folders: tuple[Path, ...]) -> list[tuple[Path, Path, dict]]:
    """(prediction manifest, score file, score) pairs, matched by the score file's `manifest_sha256`."""
    scores = {}
    for folder in folders:
        for path in sorted(folder.rglob("*.score.json")) if folder.exists() else []:
            record = json.loads(path.read_text(encoding="utf-8"))
            scores[record["manifest_sha256"]] = (path, record)
    pairs = []
    for folder in folders:
        for path in sorted(folder.rglob("*.jsonl")) if folder.exists() else []:
            match = scores.get(formats.sha256_file(path))
            if match:
                pairs.append((path, *match))
    return pairs


def leaderboard_counts(rows: list[dict], language: str, multilingual: bool) -> dict:
    """The leaderboard's error counts for one of its prediction manifests (its `score_manifest`)."""
    if rows and "parent_id" in rows[0]:
        sessions: dict[str, list[dict]] = {}
        for row in rows:
            sessions.setdefault(row["parent_id"], []).append(row)
        rows = []
        for parent in sorted(sessions):
            chunks = sorted(sessions[parent], key=lambda r: r["chunk_index"])
            rows.append({"text": chunks[0]["text"], "pred_text": joined([c["pred_text"] for c in chunks])})
    totals = {"sub": 0, "del": 0, "ins": 0, "ref_len": 0}
    for row in rows:
        reference = normalizers.normalize(row["text"], language)
        hypothesis = normalizers.normalize(row["pred_text"], language)
        # The leaderboard's `_align_pair`: CER for zh only; compound pairs only with its multilingual flag.
        if language == "zh":
            counts = edit_distance(normalizers.split_characters(reference), normalizers.split_characters(hypothesis),
                                   merge_compounds=False)
        else:
            if multilingual:
                (reference,), (hypothesis,) = normalizers.normalize_compound_pairs([reference], [hypothesis])
            counts = edit_distance(tuple(reference.split()), tuple(hypothesis.split()), merge_compounds=True)
        for key in totals:
            totals[key] += counts[key]
    return totals


def selftest(folders: tuple[Path, ...] = SELFTEST_DIRS) -> bool:
    pairs = selftest_pairs(folders)
    if not pairs:
        print("no prediction manifest with a matching score file found in " + ", ".join(map(str, folders)))
        return False
    ok = True
    print("| Predictions | Utterances | ins / del / sub (leaderboard) | ours | WER | Equal |\n|---|---|---|---|---|---|")
    for manifest, score_path, expected in pairs:
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        language = expected.get("language", "en")
        totals = leaderboard_counts(rows, language, expected.get("multilingual", False))
        wer = round(100 * (totals["ins"] + totals["del"] + totals["sub"]) / totals["ref_len"], 2)
        equal = all(totals[key] == expected[key] for key in ("ins", "del", "sub")) and wer == expected["wer"]
        ok &= equal
        print(f"| {manifest.name[:90]} | {len(rows)} | {expected['ins']} / {expected['del']} / {expected['sub']} "
              f"| {totals['ins']} / {totals['del']} / {totals['sub']} | {wer} (leaderboard {expected['wer']}) "
              f"| {'yes' if equal else 'NO'} |")
    print(f"\n{sum(1 for _ in pairs)} pairs; {'all reproduced exactly' if ok else 'MISMATCH'}")
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--selftest", action="store_true", help="reproduce the leaderboard's saved scores")
    parser.add_argument("--manifest", type=Path, nargs="+", help="one or more manifests, scored as one aggregate")
    parser.add_argument("--results", type=Path, nargs="+", help="one result file per manifest")
    parser.add_argument("--target", nargs="+", default=["truth"],
                        help="`truth`, or one reference result file per manifest")
    parser.add_argument("--flip-threshold", type=float, default=DEFAULT_FLIP_THRESHOLD,
                        help="reference top-two gap at or above which a flip is unexplained")
    parser.add_argument("--truth-tag", help="score against the utterances' tags[NAME] instead of their text "
                        "(FLEURS: transcription, the normalized column)")
    parser.add_argument("--json", type=Path, help="write the score object here")
    parser.add_argument("--markdown", type=Path, help="write the Markdown summary here")
    args = parser.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.manifest is None or args.results is None:
        parser.error("--manifest and --results are required without --selftest")
    targets = args.target * len(args.manifest) if args.target == ["truth"] else args.target
    result = score(args.manifest, args.results, targets, args.flip_threshold, args.truth_tag)
    if args.truth_tag:
        result["text_field"] = [f"tags.{args.truth_tag}"] * len(args.manifest)
    summary = markdown(result)
    print(summary)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
