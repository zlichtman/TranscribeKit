"""The scorer (ctk.eval.score): leaderboard self-test, alignment conventions, chunk merging, identity and flips."""

import pytest

from ctk.eval import formats, score


def test_selftest_reproduces_the_leaderboard():
    if not score.selftest_pairs(score.SELFTEST_DIRS):
        pytest.skip("no saved leaderboard predictions on this machine (work.nosync)")
    assert score.selftest()


def counts(reference, hypothesis, language, system_output=True):
    return score.align(score.normalized(reference, language, False),
                       score.normalized(hypothesis, language, system_output), language)


def test_english_normalization_brackets_and_compounds():
    # Brackets are removed from system output (the leaderboard's remove_brackets), so "(RockTiv, 2002)" is scored;
    # the English normalizer writes number words as digits on both sides.
    assert counts("rocktiv two thousand two", "(RockTiv, 2002).", "en") == {"sub": 0, "del": 0, "ins": 0, "ref_len": 2}
    assert score.normalizers.remove_brackets("a (b, c) d") == "a b, c d"
    # Ground truth keeps its brackets; the normalizer then decides (here it drops a sound tag).
    assert score.normalized("I said (laughs) hello", "en", system_output=False) == "i said hello"
    assert score.normalized("I said (laughs) hello", "en", system_output=True) == "i said laughs hello"
    # merge_compounds: "white paper" against "whitepaper" is no error.
    assert counts("the white paper", "The whitepaper.", "en")["sub"] == 0
    assert counts("Mr. Smith paid $25", "mister smith paid twenty five dollars", "en") == {
        "sub": 0, "del": 0, "ins": 0, "ref_len": 4}


def test_character_error_rate_languages():
    result = counts("我们在北京。", "我们在 北京", "zh")
    assert result == {"sub": 0, "del": 0, "ins": 0, "ref_len": 5}
    assert counts("私は学生です", "私は学生でした", "ja") == {"sub": 1, "del": 0, "ins": 1, "ref_len": 6}
    assert score.unit_of("ko") == "char" and score.unit_of("de") == "word"


def test_multilingual_numbers_and_compound_pairs():
    assert counts("Ich habe fünfundzwanzig Äpfel", "ich habe 25 Äpfel", "de")["sub"] == 0
    # normalize_compound_pairs: a split compound in one side is joined, then counts as no error.
    assert counts("das Krankenhaus", "das Kranken haus", "de") == {"sub": 0, "del": 0, "ins": 0, "ref_len": 2}


def test_hush_rule():
    assert not score.has_words("")
    assert not score.has_words("[Music] (applause) *noise* ♪♪")
    assert score.has_words("Thank you.")
    assert score.has_words("谢谢")


def write_manifest(tmp_path, utterances):
    return formats.write_manifest(tmp_path / "m.jsonl", {"name": "m", "set": "e22", "audio_root": "."}, utterances)


def write_results(tmp_path, name, manifest, texts, chunks=None):
    path = tmp_path / name
    writer = formats.ResultWriter(path, {"system": {"variant": name}, "decoding": {},
                                         "manifest": {"name": "m", "sha256": manifest.sha256}}, resume=False)
    for utterance_id, text in texts.items():
        writer.write({"id": utterance_id, "text": text, "error": None,
                      "chunks": (chunks or {}).get(utterance_id, [{"start": 0, "end": 1, "token_ids": [], "ended_with_eos": True}])})
    writer.finish({})
    return path


def test_chunked_sessions_are_scored_per_session(tmp_path):
    rows = [{"id": f"c{i}", "audio": "x.wav", "language": "en", "text": "one two three four", "group": "s1",
             "parent_id": "s1", "chunk_index": i} for i in range(2)]
    rows.append({"id": "lone", "audio": "y.wav", "language": "en", "text": "", "group": "lone"})
    manifest = write_manifest(tmp_path, rows)
    results = write_results(tmp_path, "r.jsonl", manifest, {"c1": "three four", "c0": " one two ", "lone": "x"})
    scored = score.score([manifest.path], [results], ["truth"])
    assert scored["sets"]["e22"]["n"] == 1  # one session; the utterance with empty ground truth is left out
    assert scored["sets"]["e22"]["rate"] == 0
    assert scored["excluded"] == ["lone"]


def chunk(tokens, eos=True, margins=None, runners_up=None):
    record = {"start": 0, "end": 16000, "token_ids": tokens, "ended_with_eos": eos}
    if margins is not None:
        record |= {"margins": margins, "runner_up_ids": runners_up}
    return record


def test_identity_and_flips(tmp_path):
    rows = [{"id": f"u{i}", "audio": "x.wav", "language": "en", "text": "a b c"} for i in range(4)]
    manifest = write_manifest(tmp_path, rows)
    ref_chunks = {f"u{i}": [chunk([10, 11, 12], margins=[2.0, 0.005, 0.8, 3.0], runners_up=[1, 20, 21, 12])]
                  for i in range(4)}
    reference = write_results(tmp_path, "ref.jsonl", manifest, {f"u{i}": "a b c" for i in range(4)}, ref_chunks)
    ours = {
        "u0": [chunk([10, 11, 12])],  # identical
        "u1": [chunk([10, 20, 12])],  # flip at step 1, gap 0.005, to the runner-up
        "u2": [chunk([10, 11, 21])],  # flip at step 2, gap 0.8: unexplained
        "u3": [chunk([10, 11], eos=False)],  # stopped early without a guard: not explained
    }
    variant = write_results(tmp_path, "var.jsonl", manifest,
                            {"u0": "a b c", "u1": "a x c", "u2": "a b y", "u3": "a b"}, ours)
    scored = score.score([manifest.path], [variant], [str(reference)])
    identity, flips = scored["identity"], scored["flips"]
    assert (identity["tokens_equal"], identity["text_equal"], identity["n"]) == (1, 1, 4)
    assert flips["bins"] == {"<0.01": 1, "0.01-0.1": 0, "0.1-0.3": 0, "0.3-0.5": 0, ">=0.5": 1}
    by_id = {f["id"]: f for f in flips["all"]}
    assert by_id["u1"] == {"id": "u1", "chunk": 0, "step": 1, "ours": 20, "reference": 11, "kind": "flip",
                           "reference_gap": 0.005, "ours_is_runner_up": True}
    assert by_id["u3"]["kind"] == "stopped early"
    assert {f["id"] for f in flips["unexplained"]} == {"u2", "u3"}


def test_first_difference_counts_the_end_of_text_step():
    assert score.first_difference(chunk([1, 2]), chunk([1, 2])) is None
    assert score.first_difference(chunk([1, 2]), chunk([1, 2, 7])) == 2  # ours ended where the reference went on
    assert score.first_difference(chunk([1, 2], eos=False), chunk([1, 2])) == 2


def test_results_must_cover_the_manifest(tmp_path):
    manifest = write_manifest(tmp_path, [{"id": "u1", "audio": "x", "language": "en", "text": "a"},
                                         {"id": "u2", "audio": "y", "language": "en", "text": "b"}])
    results = write_results(tmp_path, "r.jsonl", manifest, {"u1": "a"})
    with pytest.raises(SystemExit, match="no result for 1"):
        score.score([manifest.path], [results], ["truth"])


def test_guard_differences_are_classified():
    reference = {"chunks": [chunk([10, 11, 12], margins=[2.0, 2.0, 2.0, 2.0], runners_up=[1, 1, 1, 1])]}
    stopped = {"chunks": [chunk([10, 11], eos=False) | {"repetition_detected": True}]}
    assert score.flip_of("u", stopped, reference)["kind"] == "guard: repetition stop"
    budget = {"chunks": [chunk([10], eos=False) | {"reached_token_limit": True}]}
    assert score.flip_of("u", budget, reference)["kind"] == "guard: token budget"
    short_reference = {"chunks": [chunk([10, 11]) | {"end": 8000, "margins": [3.0, 3.0, 3.0]}]}
    short_ours = {"chunks": [chunk([10, 20]) | {"end": 8000}]}
    assert score.flip_of("u", short_ours, short_reference, pads_short_audio=True)["kind"] == "guard: short chunk padded"
    assert score.flip_of("u", short_ours, short_reference, pads_short_audio=False)["kind"] == "flip"


def test_several_manifests_form_one_aggregate(tmp_path):
    paths = []
    for name, text, hypothesis in (("a", "the cat sat down", "the cat sat down"), ("b", "red blue", "red")):
        folder = tmp_path / name
        folder.mkdir()
        manifest = formats.write_manifest(folder / "m.jsonl", {"name": name, "set": name, "audio_root": "."},
                                          [{"id": "u", "audio": "x.wav", "language": "en", "text": text}])
        paths.append((manifest.path, write_results(folder, "r.jsonl", manifest, {"u": hypothesis})))
    scored = score.score([p for p, _ in paths], [r for _, r in paths], ["truth", "truth"])
    assert scored["manifest"] == "a+b"
    assert {name: s["rate"] for name, s in scored["sets"].items()} == {"a": 0.0, "b": 0.5}
    assert scored["aggregate"]["macro"] == 0.25
    assert scored["aggregate"]["pooled"] == pytest.approx(1 / 6)
