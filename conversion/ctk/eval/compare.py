"""Is system B worse than system A on the same utterances? `python -m ctk.eval.compare`.

    python -m ctk.eval.compare --manifest M --a REFERENCE_RESULTS --b VARIANT_RESULTS --target truth --margin 0.10
    python -m ctk.eval.compare --manifest M1 M2 --a A1 A2 --b B1 B2 --margin 0.10    # one aggregate over sets

Both systems are scored against the same target (ground truth, or a third result file per manifest) exactly as
`ctk.eval.score` scores them. Several manifests (with their result files in the same order) are compared as one
aggregate whose strata are all their sets and languages. Per stratum and for the macro and pooled aggregates, it
reports delta = rate(B) - rate(A) in percentage points with its 95% paired-bootstrap interval, a sign-flip
permutation p value, the groups made better and worse, and a verdict (docs/research/17-evaluation-plan.md,
section 3.5): `worse` if the interval lies above 0, `non-inferior` if it lies below the margin, else
`inconclusive`. Per stratum, `worse_after_holm` checks a worse result after Holm correction of the permutation p
values over the strata.

Both rates use A's reference-token counts. With compound merging (languages other than English) B's own count can
differ by a token or two, so B's rate here can differ in the last digit from its own score file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctk.eval import formats, score, stats


def scored_pair(manifest: formats.Manifest, a: formats.Results, b: formats.Results, target: formats.Results | None):
    """The units of A and B, counted against the same target, in the same order."""
    units = []
    for results in (a, b):
        built = score.build_units(manifest, results, target)
        scored, _ = score.count_errors(built, target_is_truth=target is None)
        units.append(scored)
    if [u.id for u in units[0]] != [u.id for u in units[1]]:
        raise SystemExit("the two systems are not scored on the same units")
    return units


def compare(manifest_paths: list[Path], a_paths: list[Path], b_paths: list[Path], targets: list[str],
            margin_pp: float) -> dict:
    if not (len(manifest_paths) == len(a_paths) == len(b_paths) == len(targets)):
        raise SystemExit("give one A, one B and one target per manifest")
    strata, names, a_header, b_header = {}, [], None, None
    for manifest_path, a_path, b_path, target in zip(manifest_paths, a_paths, b_paths, targets):
        manifest = formats.load_manifest(manifest_path)
        a, b = formats.load_results(a_path), formats.load_results(b_path)
        reference = None if target == "truth" else formats.load_results(Path(target))
        for results in (a, b) + ((reference,) if reference else ()):
            if results.header["manifest"]["sha256"] != manifest.sha256:
                raise SystemExit(f"{results.path} was made from another version of {manifest_path}")
        units_a, units_b = scored_pair(manifest, a, b, reference)
        b_by_id = {u.id: u for u in units_b}

        def errors(unit, b_by_id=b_by_id):
            other = b_by_id[unit.id].counts
            return [unit.counts["sub"] + unit.counts["del"] + unit.counts["ins"],
                    other["sub"] + other["del"] + other["ins"]]

        strata |= score.strata_of(units_a, errors_of=errors)
        names.append(manifest.name)
        a_header, b_header = a_header or a.header, b_header or b.header
    margin = margin_pp / 100
    sets = {}
    for name, stratum in strata.items():
        result = stats.paired([stratum], "pooled")
        sets[name] = {**result, "verdict": stats.verdict(result["delta_ci95"], margin)}
    for name, adjusted in zip(sets, stats.holm([s["p_permutation"] for s in sets.values()])):
        sets[name]["p_holm"] = adjusted
        sets[name]["worse_after_holm"] = adjusted < 0.05 and sets[name]["delta"] > 0
    aggregates = {}
    if len(strata) > 1:
        for how in stats.AGGREGATES:
            result = stats.paired(list(strata.values()), how)
            aggregates[how] = {**result, "verdict": stats.verdict(result["delta_ci95"], margin)}
    return {"type": "comparison", "manifest": "+".join(names), "a": [str(p) for p in a_paths],
            "b": [str(p) for p in b_paths], "a_system": a_header["system"], "b_system": b_header["system"],
            "b_decoding": b_header["decoding"],
            "target": "truth" if all(t == "truth" for t in targets) else "reference", "margin": margin,
            "sets": sets, "aggregates": aggregates}


def markdown(comparison: dict) -> str:
    lines = [f"B = {comparison['b_system']['variant']} against A = {comparison['a_system']['variant']} on "
             f"{comparison['manifest']}, target {comparison['target']}, margin {100 * comparison['margin']:.2f} pp", "",
             "| Set | Groups | A % | B % | Delta pp (95% interval) | p (permutation) | Better / worse groups | Verdict |",
             "|---|---|---|---|---|---|---|---|"]
    rows = list(comparison["sets"].items()) + [(f"**{k}**", v) for k, v in comparison["aggregates"].items()]
    for name, c in rows:
        low, high = c["delta_ci95"]
        lines.append(f"| {name} | {c['groups']} | {100 * c['rate_a']:.2f} | {100 * c['rate_b']:.2f} | "
                     f"{100 * c['delta']:+.2f} ({100 * low:+.2f} to {100 * high:+.2f}) | {c['p_permutation']:.3f} | "
                     f"{c['groups_better']} / {c['groups_worse']} | {c['verdict']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--a", type=Path, nargs="+", required=True, help="system A, the baseline (usually the reference)")
    parser.add_argument("--b", type=Path, nargs="+", required=True, help="system B, the one under test")
    parser.add_argument("--target", nargs="+", default=["truth"],
                        help="`truth`, or one result file per manifest whose texts are the target")
    parser.add_argument("--margin", type=float, default=0.10, help="non-inferiority margin in percentage points")
    parser.add_argument("--json", type=Path, help="write the comparison here")
    args = parser.parse_args()
    targets = args.target * len(args.manifest) if args.target == ["truth"] else args.target
    result = compare(args.manifest, args.a, args.b, targets, args.margin)
    print(markdown(result))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
