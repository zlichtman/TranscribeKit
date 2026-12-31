# Vendored from huggingface/open_asr_leaderboard at commit 5c801ba1ea3a71e8fd10cab6d623f44ead7ee95f:
# normalizer/data_utils.py lines 20-141 (is_target_text_in_range, FILLER_WORDS and the
# MultilingualNormalizer class), unchanged. Apache License 2.0, see LICENSE and NOTICE in this folder.
# Only the imports differ: these are the ones the copied lines need, so that the rest of data_utils.py
# (which imports `datasets` and `huggingface_hub`) is not pulled in.
import re

import num2words

from .armenian_normalizer import ArmenianTextNormalizer
from .chinese_normalizer import ChineseTextNormalizer
from .normalizer import BasicMultilingualTextNormalizer




def is_target_text_in_range(ref):
    if ref.strip() == "ignore time segment in scoring":
        return False
    else:
        return ref.strip() != ""


# Language-specific filler words / hesitations, removed when the matching
# lang= is passed to the multilingual normalizer. Multi-word entries are
# supported (matched on whitespace boundaries). Currently empty
FILLER_WORDS = {}


class MultilingualNormalizer(BasicMultilingualTextNormalizer):
    """BasicMultilingualTextNormalizer with optional number normalization.

    Call with just text for standard normalization (backward-compatible).
    Pass lang= to also convert digits to words via num2words and remove
    language-specific filler words (see FILLER_WORDS).
    """

    def __init__(self, remove_diacritics: bool = True):
        super().__init__(remove_diacritics)
        self._language_normalizers = {
            "hy": ArmenianTextNormalizer(),
            "zh": ChineseTextNormalizer(),
        }
        # Pre-compile filler patterns. Each filler word is passed through the
        # base normalization itself, so the pattern matches the normalized
        # text exactly (base normalization may strip punctuation such as "…"
        # or combining marks). Longest-first so that multi-word and longer
        # variants match before their prefixes. Matched on whitespace
        # boundaries ((?<!\S) / (?!\S)) rather than \b, which is unreliable
        # next to combining marks.
        self._filler_patterns = {}
        base_normalize = super().__call__
        for lang, words in FILLER_WORDS.items():
            normalized_words = {base_normalize(w) for w in words}
            normalized_words.discard("")
            self._filler_patterns[lang] = re.compile(
                r"(?<!\S)(?:"
                + "|".join(re.escape(w) for w in sorted(normalized_words, key=len, reverse=True))
                + r")(?!\S)"
            )

    def _remove_fillers(self, text, lang):
        pattern = self._filler_patterns.get(lang)
        if pattern is None:
            return text
        text = pattern.sub("", text)
        return re.sub(r"\s+", " ", text).strip()

    def _normalize_numbers(self, text, lang):
        # Join space-separated thousand groups (e.g. "10 000" -> "10000")
        text = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", text)

        # Convert remaining digit sequences to words
        def _replace(m):
            try:
                return num2words.num2words(int(m.group()), lang=lang)
            except Exception:
                return m.group()

        return re.sub(r"\d+", _replace, text)

    @staticmethod
    def _normalize_vi_numbers(text):
        # Vietnamese conventions, applied before punctuation is stripped: "." groups thousands
        # ("10.000"), "," is the decimal separator ("3,5" -> "3 phẩy 5", leading zeros read as
        # "không"), and "%" is read "phần trăm". Otherwise "3,5%" would become "ba năm" and
        # "1.234.567" would be split into three numbers. Same rule as the Open TTS Leaderboard
        # normalizer (huggingface/open-tts-leaderboard#35).
        text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)

        def _decimal(m):
            frac = m.group(2)
            zeros = len(frac) - len(frac.lstrip("0"))
            return " ".join(
                [m.group(1), "phẩy"] + ["không"] * zeros + ([frac[zeros:]] if frac[zeros:] else [])
            )

        text = re.sub(r"(\d+),(\d+)", _decimal, text)
        return text.replace("%", " phần trăm")

    # Vietnamese has two accepted tone-mark placements for open syllables ending in
    # "oa", "oe", "uy": traditional "hóa", "khỏe", "thủy" and modern "hoá", "khoẻ", "thuỷ".
    # References and models mix both, so the modern form is mapped to the traditional
    # one. Only open syllables are touched ("hoán", "khuyết" keep their marks), and
    # "qu" + "y" is left alone ("quý" is written the same in both styles).
    _VI_TONE_MOVES = [
        ("o", "àáảãạ", "òóỏõọ", "a"),
        ("o", "èéẻẽẹ", "òóỏõọ", "e"),
        ("u", "ỳýỷỹỵ", "ùúủũụ", "y"),
    ]
    _VI_TONE_PATTERNS = [
        (re.compile(r"(?<!q)" + first + "([" + marked + "])(?!\\w)"), dict(zip(marked, moved)), second)
        for first, marked, moved, second in _VI_TONE_MOVES
    ]

    @classmethod
    def _normalize_vi_tone_placement(cls, text):
        for pattern, moved, second in cls._VI_TONE_PATTERNS:
            text = pattern.sub(lambda m: moved[m.group(1)] + second, text)
        return text

    def __call__(self, s, lang=None):
        language_normalizer = self._language_normalizers.get(lang)
        if language_normalizer is not None:
            return language_normalizer(s)

        if lang == "vi":
            s = self._normalize_vi_numbers(s)
        s = super().__call__(s)
        if lang == "vi":
            s = self._normalize_vi_tone_placement(s)
        if lang is not None:
            s = self._remove_fillers(s, lang)
            s = self._normalize_numbers(s, lang)
        return s

