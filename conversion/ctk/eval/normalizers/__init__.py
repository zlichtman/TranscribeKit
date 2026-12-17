"""The Open ASR Leaderboard's text normalizers, vendored at commit 5c801ba (see NOTICE in this folder).

`normalize(text, language)` is what the leaderboard's scorer applies to both sides of a pair
(`eval_utils._normalize` at that commit): the English normalizer for "en", otherwise the multilingual one with
`lang=language`, built as the leaderboard builds them (`data_utils.py` lines 161-163).
"""

from __future__ import annotations

from .multilingual import MultilingualNormalizer, is_target_text_in_range
from .normalizer import EnglishTextNormalizer
from .scoring_utils import normalize_compound_pairs, remove_brackets, split_characters

#: Names the normalizer in score files: the vendored source and its commit.
NAME = "oasr@5c801ba"

english = EnglishTextNormalizer()
multilingual = MultilingualNormalizer(remove_diacritics=False)


def normalize(text: str, language: str) -> str:
    """`text` normalized for scoring in `language` (an ISO 639-1 code such as "en" or "zh")."""
    if language == "en":
        return english(text)
    return multilingual(text, lang=language)


__all__ = [
    "NAME",
    "is_target_text_in_range",
    "normalize",
    "normalize_compound_pairs",
    "remove_brackets",
    "split_characters",
]
