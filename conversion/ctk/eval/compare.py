"""Is system B worse than system A on the same utterances? `python -m ctk.eval.compare`.

    python -m ctk.eval.compare --manifest M --a REFERENCE_RESULTS --b VARIANT_RESULTS --target truth --margin 0.10

Both result files are scored against the same target (ground truth, or a third result file) exactly as
`ctk.eval.score` scores them. Per set (or language) and for the macro and pooled aggregates, it reports
delta = rate(B) - rate(A) in percentage points with its 95% paired-bootstrap interval, a sign-flip permutation
p value, the groups made better and worse, and a verdict (docs/research/17-evaluation-plan.md, section 3.5):
`worse` if the interval lies above 0, `non-inferior` if it lies below the margin, else `inconclusive`. Per set, a
`worse` verdict is also checked after Holm correction of the permutation p values over the sets.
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


def compare(manifest_path: Path, a_path: Path, b_path: Path, target: str, margin_pp: float) -> dict:
    manifest = formats.load_manifest(manifest_path)
    a, b = formats.load_results(a_path), formats.load_results(b_path)
    reference = None if target == "truth" else formats.load_results(Path(target))
    for results in (a, b) + ((reference,) if reference else ()):
        if results.header["manifest"]["sha256"] != manifest.sha256:
            raise SystemExit(f"{results.path} was made from another version of {manifest_path}")
    units_a, units_b = scored_pair(manifest, a, b, reference)
    b_by_id = {u.id: u for u in units_b}

    def errors(unit):
        other = b_by_id[unit.id].counts
        return [unit.counts["sub"] + unit.counts["del"] + unit.counts["ins"], other["sub"] + other["del"] + other["ins"]]

    strata = score.strata_of(units_a, errors_of=errors)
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
    return {"type": "comparison", "manifest": manifest.name, "a": str(a_path), "b": str(b_path),
            "a_system": a.header["system"], "b_system": b.header["system"], "b_decoding": b.header["decoding"],
            "target": "truth" if reference is None else f"reference:{target}", "margin": margin,
            "sets": sets, "aggregates": aggregates}


def markdown(comparison: dict) -> str:
    lines = [f"B = `{comparison['b']}` against A = `{comparison['a']}`, target {comparison['target']}, "
             f"margin {100 * comparison['margin']:.2f} pp", "",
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
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--a", type=Path, required=True, help="system A, the baseline (usually the reference)")
    parser.add_argument("--b", type=Path, required=True, help="system B, the one under test")
    parser.add_argument("--target", default="truth", help="`truth`, or a result file whose texts are the target")
    parser.add_argument("--margin", type=float, default=0.10, help="non-inferiority margin in percentage points")
    parser.add_argument("--json", type=Path, help="write the comparison here")
    args = parser.parse_args()
    result = compare(args.manifest, args.a, args.b, args.target, args.margin)
    print(markdown(result))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
