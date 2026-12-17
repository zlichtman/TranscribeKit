"""Intervals and paired tests (ctk.eval.stats)."""

import numpy as np
import pytest

from ctk.eval import stats


def test_grouping_sums_by_label():
    stratum = stats.Stratum.from_utterances(np.array([1, 2, 3, 4]), np.array([10, 10, 10, 10]), ["a", "b", "a", "b"])
    assert stratum.errors[:, 0].tolist() == [4, 6]
    assert stratum.tokens.tolist() == [20, 20]
    assert stratum.rates().tolist() == [0.25]


def test_aggregates():
    one = stats.Stratum(errors=np.array([[1.0], [1.0]]), tokens=np.array([10.0, 10.0]))  # 10%
    two = stats.Stratum(errors=np.array([[3.0]]), tokens=np.array([100.0]))  # 3%
    assert stats.aggregate([one, two], "macro")[0] == pytest.approx(0.065)
    assert stats.aggregate([one, two], "pooled")[0] == pytest.approx(5 / 120)


def test_bootstrap_interval_is_reproducible_and_brackets_the_rate():
    rng = np.random.default_rng(0)
    errors, tokens = rng.integers(0, 5, 200), rng.integers(5, 30, 200)
    stratum = stats.Stratum.from_utterances(errors, tokens, list(range(200)))
    (low, high), = stats.rate_interval([stratum])
    rate = errors.sum() / tokens.sum()
    assert low < rate < high
    assert stats.rate_interval([stratum]) == [(low, high)]  # seeded


def test_paired_identical_systems():
    errors = np.array([[2, 2], [0, 0], [5, 5]], dtype=float)
    stratum = stats.Stratum(errors=errors, tokens=np.array([20.0, 20.0, 20.0]))
    result = stats.paired([stratum])
    assert result["delta"] == 0 and result["delta_ci95"] == [0.0, 0.0]
    assert result["p_permutation"] == 1.0
    assert (result["groups_better"], result["groups_worse"]) == (0, 0)
    assert stats.verdict(result["delta_ci95"], 0.001) == "non-inferior"


def test_paired_detects_a_worse_system():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 3, 300).astype(float)
    b = a + rng.integers(1, 3, 300)  # B has one or two more errors in every group
    stratum = stats.Stratum(errors=np.stack([a, b], axis=1), tokens=np.full(300, 20.0))
    result = stats.paired([stratum])
    assert result["delta"] > 0 and result["delta_ci95"][0] > 0
    assert result["p_permutation"] < 0.001
    assert result["groups_worse"] == 300
    assert stats.verdict(result["delta_ci95"], 0.001) == "worse"


def test_verdicts():
    assert stats.verdict([0.0001, 0.002], 0.001) == "worse"
    assert stats.verdict([-0.002, 0.0005], 0.001) == "non-inferior"
    assert stats.verdict([-0.002, 0.003], 0.001) == "inconclusive"


def test_wilson_and_exact_tests():
    low, high = stats.wilson(0, 10)
    assert low == 0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = stats.wilson(27, 28)
    assert low == pytest.approx(0.8235, abs=1e-3) and high == pytest.approx(0.9937, abs=1e-3)
    assert stats.mcnemar_exact(0, 5) == pytest.approx(0.0625)
    assert stats.mcnemar_exact(3, 3) == 1.0
    assert stats.binomial_two_sided(0, 0) == 1.0


def test_holm():
    assert stats.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
