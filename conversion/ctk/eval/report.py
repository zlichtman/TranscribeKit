"""Markdown tables from score and comparison files: `python -m ctk.eval.report --scores DIR --out FILE`.

Reads every `*.json` under DIR whose `type` is `score` (from `ctk.eval.score --json`) or `comparison` (from
`ctk.eval.compare --json`) and writes, per manifest: error rates against ground truth with 95% intervals,
agreement with the reference (token identity, error rate against the reference's transcript, flips by the
reference's margin), and the paired comparisons. Rates are printed in percent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def system_label(system: dict, decoding: dict | None = None) -> str:
    label = f"{system['variant']}"
    if system.get("kind") == "swift":
        label += f" ({system['units']})"
    if decoding:
        label += f", {decoding['mode']}, language {decoding['language']}"
    return label


def percent(value: float | None, interval: list | None = None) -> str:
    if value is None:
        return "-"
    text = f"{100 * value:.2f}"
    return text + (f" ({100 * interval[0]:.2f} to {100 * interval[1]:.2f})" if interval else "")


def load(folder: Path) -> tuple[list[dict], list[dict]]:
    scores, comparisons = [], []
    for path in sorted(folder.rglob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("type") == "score":
            scores.append(record)
        elif record.get("type") == "comparison":
            comparisons.append(record)
    return scores, comparisons


def truth_table(scores: list[dict]) -> list[str]:
    hush = [s for s in scores if "hush" in s]
    rated = [s for s in scores if "sets" in s]
    lines = []
    if rated:
        columns = sorted({name for s in rated for name in s["sets"]})
        aggregates = [how for how in ("macro", "pooled") if any(how in s["aggregate"] for s in rated)]
        lines += ["| System | " + " | ".join(columns + aggregates) + " |", "|---" * (len(columns) + len(aggregates) + 1) + "|"]
        for s in sorted(rated, key=lambda s: system_label(s["system"], s["decoding"])):
            cells = [percent(s["sets"][c]["rate"], s["sets"][c]["ci95"]) if c in s["sets"] else "-" for c in columns]
            cells += [percent(s["aggregate"].get(how), s["aggregate"].get(f"{how}_ci95")) for how in aggregates]
            lines.append(f"| {system_label(s['system'], s['decoding'])} | " + " | ".join(cells) + " |")
    if hush:
        lines += ["", "| System | Clips with words | Share % (95% interval) |", "|---|---|---|"]
        for s in hush:
            h = s["hush"]
            lines.append(f"| {system_label(s['system'], s['decoding'])} | {h['with_words']} of {h['n']} | "
                         f"{percent(h['rate'], h['rate_ci95'])} |")
    return lines


def reference_table(scores: list[dict]) -> list[str]:
    lines = ["| System | Token identity | Normalized text equal | Error rate against the reference, macro % | "
             "Flips <0.01 / 0.01-0.1 / 0.1-0.3 / 0.3-0.5 / >=0.5 | Guard differences | Unexplained |",
             "|---|---|---|---|---|---|---|"]
    for s in sorted(scores, key=lambda s: system_label(s["system"], s["decoding"])):
        i, f = s["identity"], s["flips"]
        rate = s.get("aggregate", {}).get("macro")
        if rate is None and s.get("sets"):
            (only,) = s["sets"].values()
            rate = only["rate"]
        lines.append(f"| {system_label(s['system'], s['decoding'])} | {i['tokens_equal']} of {i['n']} "
                     f"({percent(i['rate'], i['rate_ci95'])}) | {i['normalized_equal']} of {i['n']} | {percent(rate)} | "
                     + " / ".join(str(v) for v in f["bins"].values())
                     + f" | {sum(v for k, v in f.get('kinds', {}).items() if k.startswith('guard'))} | {len(f['unexplained'])} |")
    return lines


def comparison_table(comparisons: list[dict]) -> list[str]:
    lines = ["| B against A | Target | Aggregate | Delta pp (95% interval) | p | Verdict at the margin |",
             "|---|---|---|---|---|---|"]
    for c in comparisons:
        label = f"{system_label(c['b_system'], c['b_decoding'])} vs {system_label(c['a_system'])}"
        target = "truth" if c["target"] == "truth" else "reference"
        rows = c["aggregates"] or c["sets"]
        for name, r in rows.items():
            low, high = r["delta_ci95"]
            lines.append(f"| {label} | {target} | {name} | {100 * r['delta']:+.2f} ({100 * low:+.2f} to "
                         f"{100 * high:+.2f}) | {r['p_permutation']:.3f} | {r['verdict']} "
                         f"({100 * c['margin']:.2f} pp) |")
    return lines


def report(folder: Path) -> str:
    scores, comparisons = load(folder)
    out = ["# Evaluation results", "", f"From the score files under `{folder}`. Rates in percent with 95% bootstrap "
           "intervals; character error rate for zh, ja and ko, word error rate otherwise.", ""]
    for manifest in sorted({s["manifest"] for s in scores} | {c["manifest"] for c in comparisons}):
        out += [f"## {manifest}", ""]
        truth = [s for s in scores if s["manifest"] == manifest and s["target"] == "truth"]
        against_reference = [s for s in scores if s["manifest"] == manifest and s["target"] != "truth"]
        mine = [c for c in comparisons if c["manifest"] == manifest]
        if truth:
            out += ["### Against ground truth", ""] + truth_table(truth) + [""]
        if against_reference:
            out += ["### Against the reference", ""] + reference_table(against_reference) + [""]
        if mine:
            out += ["### Paired comparisons", ""] + comparison_table(mine) + [""]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scores", type=Path, required=True, help="folder with score and comparison JSON files")
    parser.add_argument("--out", type=Path, required=True, help="the Markdown file to write")
    args = parser.parse_args()
    text = report(args.scores)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
