"""Confidence intervals and paired tests (docs/research/17-evaluation-plan.md, section 3.5).

Error rates are ratios: errors (substitutions + deletions + insertions) over reference tokens. Utterances are
first summed into groups (speaker, meeting, session, sentence: errors within a group are correlated), and the
bootstrap resamples groups, not utterances. Several sets or languages form an aggregate: `macro` is the unweighted
mean of their rates (how the publishers average), `pooled` is total errors over total tokens; either way the
bootstrap resamples within each set and keeps its size (stratified).

All rates here are fractions (0.034, not 3.4%). Randomness comes from one seeded generator, so results are
reproducible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

SEED = 20261209
REPLICATIONS = 10_000
#: Replications drawn per batch, to bound memory (batch x groups indices).
_BATCH = 500

AGGREGATES = ("macro", "pooled")


@dataclass
class Stratum:
    """One set or language: per-group error counts of one or more systems, and per-group reference tokens."""

    #: `[groups, systems]`.
    errors: np.ndarray
    #: `[groups]`.
    tokens: np.ndarray

    @classmethod
    def from_utterances(cls, errors: np.ndarray, tokens: np.ndarray, groups: list) -> Stratum:
        """Sums per-utterance counts (`errors` `[n]` or `[n, systems]`, `tokens` `[n]`) by group label."""
        errors = np.asarray(errors, dtype=np.float64)
        if errors.ndim == 1:
            errors = errors[:, None]
        _, inverse = np.unique(np.asarray(groups, dtype=object).astype(str), return_inverse=True)
        k = inverse.max() + 1
        summed = np.zeros((k, errors.shape[1]))
        np.add.at(summed, inverse, errors)
        return cls(errors=summed, tokens=np.bincount(inverse, weights=np.asarray(tokens, dtype=np.float64), minlength=k))

    def rates(self) -> np.ndarray:
        """`[systems]`: each system's error rate over the whole stratum."""
        total = self.tokens.sum()
        return self.errors.sum(0) / total if total else np.full(self.errors.shape[1], np.nan)


def aggregate(strata: list[Stratum], how: str) -> np.ndarray:
    """`[systems]`: the macro or pooled rate over strata."""
    if how == "macro":
        return np.mean([s.rates() for s in strata], axis=0)
    if how == "pooled":
        return sum(s.errors.sum(0) for s in strata) / sum(s.tokens.sum() for s in strata)
    raise ValueError(f"unknown aggregate {how!r}")


def bootstrap(strata: list[Stratum], how: str = "macro", replications: int = REPLICATIONS, seed: int = SEED) -> np.ndarray:
    """`[replications, systems]`: the aggregate recomputed on resampled groups, the same draws for every system."""
    rng = np.random.default_rng(seed)
    out = np.empty((replications, strata[0].errors.shape[1]))
    for start in range(0, replications, _BATCH):
        m = min(_BATCH, replications - start)
        errors, tokens = [], []
        for s in strata:
            pick = rng.integers(0, len(s.tokens), size=(m, len(s.tokens)))
            errors.append(s.errors[pick].sum(1))  # [m, systems]
            tokens.append(s.tokens[pick].sum(1))  # [m]
        if how == "macro":
            out[start : start + m] = np.mean([e / t[:, None] for e, t in zip(errors, tokens)], axis=0)
        else:
            out[start : start + m] = sum(errors) / sum(tokens)[:, None]
    return out


def percentile_interval(values: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    low, high = np.quantile(values, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high)


def rate_interval(strata: list[Stratum], how: str = "macro", **kwargs) -> list[tuple[float, float]]:
    """95% percentile-bootstrap interval of each system's aggregate rate."""
    draws = bootstrap(strata, how, **kwargs)
    return [percentile_interval(draws[:, j]) for j in range(draws.shape[1])]


def paired(strata: list[Stratum], how: str = "macro", replications: int = REPLICATIONS, seed: int = SEED) -> dict:
    """Is system B (column 1) worse than system A (column 0) on the same utterances and targets?

    `delta` = rate(B) - rate(A), positive when B is worse, with its 95% paired-bootstrap interval (Bisani and Ney
    2004); `p_permutation`: two-sided sign-flip permutation test on the per-group error differences, each weighted
    as it enters the aggregate; `groups_better`/`groups_worse`: groups where B has fewer/more errors than A.
    """
    if any(s.errors.shape[1] != 2 for s in strata):
        raise ValueError("paired() needs exactly two systems per stratum")
    point = aggregate(strata, how)
    delta = float(point[1] - point[0])
    draws = bootstrap(strata, how, replications, seed)
    low, high = percentile_interval(draws[:, 1] - draws[:, 0])

    differences = np.concatenate([s.errors[:, 1] - s.errors[:, 0] for s in strata])
    if how == "macro":
        weights = np.concatenate([np.full(len(s.tokens), 1 / (len(strata) * s.tokens.sum())) for s in strata])
    else:
        weights = np.full(len(differences), 1 / sum(s.tokens.sum() for s in strata))
    weighted = (differences * weights)[differences != 0]
    if len(weighted):
        rng = np.random.default_rng(seed + 1)
        observed = abs(weighted.sum())
        exceed = 0
        for start in range(0, replications, _BATCH):
            m = min(_BATCH, replications - start)
            signs = rng.choice([-1.0, 1.0], size=(m, len(weighted)))
            exceed += int((np.abs(signs @ weighted) >= observed * (1 - 1e-12)).sum())
        p_permutation = (exceed + 1) / (replications + 1)
    else:
        p_permutation = 1.0
    return {
        "rate_a": float(point[0]),
        "rate_b": float(point[1]),
        "delta": delta,
        "delta_ci95": [low, high],
        "p_permutation": float(p_permutation),
        "groups": int(len(differences)),
        "groups_better": int((differences < 0).sum()),
        "groups_worse": int((differences > 0).sum()),
    }


def verdict(delta_ci95: list[float], margin: float) -> str:
    """`worse` if the interval lies above 0, `non-inferior` if it lies below the margin, else `inconclusive`."""
    low, high = delta_ci95
    if low > 0:
        return "worse"
    if high < margin:
        return "non-inferior"
    return "inconclusive"


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval of a proportion (95% by default)."""
    if n == 0:
        return (math.nan, math.nan)
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def binomial_two_sided(k: int, n: int) -> float:
    """Exact two-sided p of k or fewer successes in n fair trials (doubled tail), as the sign test uses it."""
    if n == 0:
        return 1.0
    k = min(k, n - k)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact McNemar test: two-sided p for discordant counts (only A has the property, only B has it)."""
    return binomial_two_sided(min(only_a, only_b), only_a + only_b)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p values, in the input order."""
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted, running = [0.0] * len(p_values), 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = running
    return adjusted
