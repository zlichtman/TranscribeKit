"""The subset rule and the dataset registry (ctk.eval.datasets)."""

import hashlib

import pytest

from ctk.eval import datasets


def test_rank_key_is_the_documented_hash():
    expected = hashlib.sha256(b"ctk-eval-v1|ls-clean|4507-16021-0047").hexdigest()
    assert datasets.rank_key("ls-clean", "4507-16021-0047") == expected


def test_selection_is_stable_nested_and_order_free():
    ids = [f"spk{i % 7}-utt{i}" for i in range(500)]
    quick = datasets.select("s", ids, 50)
    release = datasets.select("s", ids, None)
    assert quick == release[:50]  # the quick subset is a prefix of the release order
    assert datasets.select("s", list(reversed(ids)), 50) == quick  # independent of the input order
    assert datasets.select("other-set", ids, 50) != quick  # the set key is part of the hash
    assert quick == sorted(quick, key=lambda i: datasets.rank_key("s", i))


def test_selection_per_stratum():
    ids = [f"{lang}/{n}" for lang in ("en", "de", "zh") for n in range(30)]
    chosen = datasets.select("fleurs14", ids, 5, stratum_of=lambda i: i.split("/")[0])
    assert len(chosen) == 15
    for lang in ("en", "de", "zh"):
        mine = [i for i in chosen if i.startswith(lang)]
        everything = [i for i in ids if i.startswith(lang)]
        assert mine == sorted(everything, key=lambda i: datasets.rank_key("fleurs14", i))[:5]


def test_duplicate_ids_are_refused():
    with pytest.raises(ValueError):
        datasets.select("s", ["a", "a"], 1)


def test_groups():
    spec = datasets.REGISTRY
    assert datasets.group_of(spec["ls-clean"], "4507-16021-0047", {}) == "4507"
    assert datasets.group_of(spec["oasr-ami"], "AMI_IS1009b_H03_FIO089_0023485_0026102", {}) == "IS1009b"
    assert (datasets.group_of(spec["oasr-voxpopuli"], "20181210-0900-PLENARY-en_20181210-22:04:34_4", {})
            == "20181210-0900-PLENARY-en")
    assert datasets.group_of(spec["oasr-monsoon"], "61956435_109_02_110_52", {"speaker_id": "94130244"}) == "94130244"
    assert datasets.group_of(spec["oasr-giga"], "POD1000000005_S0000339", {}) == "POD1000000005"


def test_registry_terms():
    # Sets with non-commercial or unstated terms are described but never fetched this round.
    for key in ("oasr-giga", "oasr-urgent", "oasr-spgi", "ted-lf"):
        assert not datasets.REGISTRY[key].fetch_allowed
    for key in datasets.QUICK_SETS:
        spec = datasets.REGISTRY[key]
        assert spec.fetch_allowed and spec.quick > 0 and len(spec.revision) == 40
    assert len(datasets.FLEURS_LANGUAGES) == 14
