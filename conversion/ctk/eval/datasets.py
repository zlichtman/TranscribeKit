"""The test sets (docs/research/17-evaluation-plan.md, sections 1.2 and 1.3) and the subset rule.

A set is a source on the Hugging Face Hub at a pinned revision, the field holding the ground truth, how its
utterances are grouped for the bootstrap, its language(s), its license and the size of its quick subset.
`fetch_allowed` is False for sets whose terms of use are non-commercial or unstated: the registry describes them,
`ctk.eval.prepare` refuses to read them.

Subset rule (no random-number generator): rank a set's utterances by
`sha256("ctk-eval-v1|" + set_key + "|" + id)` as a hex string and take the first N, per stratum where the set
names one. The ranking is stable across machines and library versions, and the quick subset is a prefix of the
release order.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

SALT = "ctk-eval-v1"

#: FLEURS configurations of the 14 languages, with the language codes the model and the normalizers use.
FLEURS_LANGUAGES = {
    "ar_eg": "ar", "de_de": "de", "el_gr": "el", "en_us": "en", "es_419": "es", "fr_fr": "fr", "it_it": "it",
    "ja_jp": "ja", "ko_kr": "ko", "nl_nl": "nl", "pl_pl": "pl", "pt_br": "pt", "vi_vn": "vi", "cmn_hans_cn": "zh",
}

OASR_REPO = "hf-audio/open-asr-leaderboard"
OASR_REVISION = "de79e57adf9983993bcc72586d7313460825f5eb"


@dataclass(frozen=True)
class DatasetSpec:
    """One test set. `files` are paths in the repository at `revision`."""

    key: str
    #: How `prepare` reads it: "oasr-parquet", "e22-chunked", "fleurs", "hush"; "local" for the bundled clips;
    #: "not-implemented" for sets only described here.
    reader: str
    repo: str
    revision: str
    license: str
    fetch_allowed: bool
    config: str | None = None
    split: str = "test"
    files: tuple[str, ...] = ()
    text_field: str = "text"
    languages: tuple[str, ...] = ("en",)
    #: Quick-tier size: utterances per stratum (FLEURS: per language; E22: sessions; others: whole set).
    quick: int = 0
    #: What the bootstrap resamples (the manifest's `group` field holds the label).
    group: str = "utterance"
    #: Sample rate as shipped; anything else than 16 kHz is resampled by `prepare` with the reference's loader.
    shipped_rate: int = 16000
    #: Extra source facts written into the manifest header.
    extra: dict = field(default_factory=dict)


def _oasr(key: str, config: str, files: tuple[str, ...], license: str, quick: int, group: str,
          fetch_allowed: bool = True, shipped_rate: int = 16000) -> DatasetSpec:
    return DatasetSpec(key=key, reader="oasr-parquet", repo=OASR_REPO, revision=OASR_REVISION, license=license,
                       fetch_allowed=fetch_allowed, config=config, files=files, quick=quick, group=group,
                       shipped_rate=shipped_rate)


REGISTRY: dict[str, DatasetSpec] = {
    spec.key: spec
    for spec in [
        DatasetSpec(key="bundled28", reader="local", repo="CohereLabs/cohere-transcribe-2.0-nano",
                    revision="5c711e69110b7a9759876fe2e1ad4d831ab7bdc8", license="CC-BY-4.0 (FLEURS test clips)",
                    fetch_allowed=False, files=("tests/samples.json",), text_field="reference",
                    languages=tuple(FLEURS_LANGUAGES.values()), group="utterance"),
        _oasr("ls-clean", "librispeech", ("librispeech/test.clean-00000-of-00001.parquet",), "CC-BY-4.0", 250, "speaker"),
        _oasr("ls-other", "librispeech", ("librispeech/test.other-00000-of-00001.parquet",), "CC-BY-4.0", 250, "speaker"),
        _oasr("oasr-ami", "ami_cleaned", tuple(f"ami_cleaned/test-0000{i}-of-00003.parquet" for i in range(3)),
              "CC-BY-4.0", 150, "meeting"),
        _oasr("oasr-voxpopuli", "voxpopuli_cleaned_aa", ("voxpopuli_cleaned_aa/test-00000-of-00001.parquet",), "CC0-1.0",
              100, "session"),
        DatasetSpec(key="oasr-monsoon", reader="oasr-parquet",
                    repo="VoiceArena/MonsoonASR-Open-ASR-leaderboard-en-IN",
                    revision="bc1da7b42ef6e2853123c97bf6d22067e4802d11", license="CC-BY-4.0", fetch_allowed=True,
                    files=tuple(f"data/test-0000{i}-of-00004.parquet" for i in range(4)), quick=150,
                    group="speaker_id", shipped_rate=44100),
        DatasetSpec(key="oasr-e22", reader="e22-chunked", repo="ArtificialAnalysis/Earnings22-Cleaned-AA-chunked",
                    revision="27f7d0056d593231974a752ce03c1e965da69b3f", license="Apache-2.0", fetch_allowed=True,
                    files=("earnings22_cleaned_aa_chunked_v1.jsonl",), text_field="transcript", quick=2,
                    group="session",
                    extra={"text_repo": "ArtificialAnalysis/Earnings22-Cleaned-AA",
                           "text_revision": "5999936ee3d8d3cde160e3c65a8cc6ff5b7c5276",
                           "text_file": "earnings22_cleaned_aa_v1.jsonl", "audio_dir": "audio"}),
        DatasetSpec(key="fleurs14", reader="fleurs", repo="google/fleurs",
                    revision="70bb2e84b976b7e960aa89f1c648e09c59f894dd", license="CC-BY-4.0", fetch_allowed=True,
                    files=tuple(f"data/{c}/test.tsv" for c in FLEURS_LANGUAGES), text_field="raw_transcription",
                    languages=tuple(FLEURS_LANGUAGES.values()), quick=50, group="sentence",
                    extra={"configs": list(FLEURS_LANGUAGES)}),
        DatasetSpec(key="hush", reader="hush", repo="udgamlabs/hush-bench",
                    revision="f8785d3ecf6171def7f113dba555b8a963f6226f", license="CC0-1.0", fetch_allowed=True,
                    files=("clips.csv", "holdout.csv"), text_field="", quick=100, group="category",
                    extra={"headline_categories": ["silence", "noise", "music"]}),
        # Described for completeness; not fetched this round (terms of use, unstated or non-commercial licenses).
        _oasr("oasr-giga", "gigaspeech_cleaned", (), "Apache-2.0 per the ESB table; GigaSpeech terms of use apply",
              150, "recording", fetch_allowed=False),
        _oasr("oasr-urgent", "urgent2024", ("urgent2024/test-00000-of-00001.parquet",), "not stated (UNVERIFIED)",
              150, "utterance", fetch_allowed=False, shipped_rate=22050),
        _oasr("oasr-spgi", "spgispeech", (), "SPGISpeech user agreement (non-commercial)", 0, "recording",
              fetch_allowed=False),
        DatasetSpec(key="ted-lf", reader="not-implemented", repo="distil-whisper/tedlium-long-form",
                    revision="ea3a78479fb5337761f359abcd4e883d2d6e3c5b", license="CC-BY-NC-ND-3.0 (TED-LIUM)",
                    fetch_allowed=False, files=("data/test-00000-of-00001-7a1bb92f62e929b8.parquet",), group="talk"),
    ]
}

#: The quick tier of this round: the sets with a clear permissive license.
QUICK_SETS = ("ls-clean", "ls-other", "fleurs14", "oasr-ami", "oasr-e22", "oasr-monsoon", "oasr-voxpopuli", "hush")


def rank_key(set_key: str, utterance_id: str) -> str:
    """The subset rule's sort key of one utterance."""
    return hashlib.sha256(f"{SALT}|{set_key}|{utterance_id}".encode("utf-8")).hexdigest()


def select(set_key: str, ids: list[str], count: int | None, stratum_of=None) -> list[str]:
    """The first `count` ids by `rank_key` (all of them when `count` is None), per stratum if `stratum_of` maps an
    id to its stratum. Returned in rank order, strata in sorted order."""
    if len(set(ids)) != len(ids):
        raise ValueError(f"{set_key}: duplicate ids")
    strata: dict[str, list[str]] = {}
    for utterance_id in ids:
        strata.setdefault(stratum_of(utterance_id) if stratum_of else "", []).append(utterance_id)
    chosen = []
    for name in sorted(strata):
        ranked = sorted(strata[name], key=lambda i: rank_key(set_key, i))
        chosen.extend(ranked if count is None else ranked[:count])
    return chosen


def group_of(spec: DatasetSpec, utterance_id: str, row: dict) -> str:
    """The bootstrap group of an utterance (plan section 1.3)."""
    rule = spec.group
    if rule == "speaker":  # LibriSpeech "4507-16021-0047": speaker 4507
        return utterance_id.split("-")[0]
    if rule == "meeting":  # AMI "AMI_IS1009b_H03_FIO089_...": meeting IS1009b
        return utterance_id.split("_")[1]
    if rule == "session":  # VoxPopuli "20181210-0900-PLENARY-en_20181210-22:04:34_4": the plenary session,
        # up to the first "_" (the part up to the second "_" names a single speech, almost one per utterance)
        return utterance_id.split("_")[0]
    if rule == "speaker_id":
        return str(row["speaker_id"])
    if rule == "recording":  # GigaSpeech "POD1000000005_S0000339", SPGISpeech "<hash>/159.wav"
        return utterance_id.split("/")[0].split("_")[0]
    if rule == "utterance":
        return utterance_id
    raise ValueError(f"{spec.key}: group rule {rule!r} is set by the reader")
