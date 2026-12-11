"""Evaluation harness: word error rates against ground truth and against the PyTorch reference.

Specified in docs/research/17-evaluation-plan.md (formats in its section 6); how to run it and the results are in
docs/evaluation.md. Modules: `datasets` (registry of test sets), `prepare` (manifests and audio), `formats`
(manifest and result files, with resume), `score` (error rates, identity, flips), `stats` (bootstrap, paired
tests), `compare` (variant against reference), `report` (Markdown tables). `normalizers` holds the Open ASR
Leaderboard's text normalizers, vendored at a pinned commit.
"""
