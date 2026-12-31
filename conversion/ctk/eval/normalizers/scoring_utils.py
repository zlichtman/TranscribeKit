# Vendored from huggingface/open_asr_leaderboard at commit 5c801ba1ea3a71e8fd10cab6d623f44ead7ee95f,
# unchanged: normalizer/eval_utils.py lines 73-75 (split_characters) and 112-142
# (normalize_compound_pairs), and transformers/run_eval.py lines 36-46 (remove_brackets).
# Apache License 2.0, see LICENSE and NOTICE in this folder. Only the imports are added.
import re
from difflib import SequenceMatcher

import regex


def split_characters(text: str):
    """Drop all whitespace and return one token per character (grapheme)."""
    return tuple(regex.findall(r"\X", "".join(text.split())))


def normalize_compound_pairs(refs, preds):
    """Align compound word boundaries between ref/pred pairs.

    When a mismatch region has identical characters ignoring whitespace,
    normalize both sides to the joined form.
    """
    new_refs, new_preds = [], []
    for ref_text, pred_text in zip(refs, preds):
        ref_words = ref_text.split()
        pred_words = pred_text.split()

        sm = SequenceMatcher(None, ref_words, pred_words)
        new_rw, new_pw = [], []

        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                new_rw.extend(ref_words[i1:i2])
                new_pw.extend(pred_words[j1:j2])
            else:
                rc = "".join(ref_words[i1:i2])
                pc = "".join(pred_words[j1:j2])
                if rc == pc:
                    new_rw.append(rc)
                    new_pw.append(pc)
                else:
                    new_rw.extend(ref_words[i1:i2])
                    new_pw.extend(pred_words[j1:j2])

        new_refs.append(" ".join(new_rw))
        new_preds.append(" ".join(new_pw))
    return new_refs, new_preds


def remove_brackets(text):
    """
    Remove parentheses from text, replacing them with spaces.

    Some models (e.g. Cohere ASR) output parentheses that would cause the
    normalizer to delete the enclosed text entirely, leading to false
    deletion errors in the predictions.
    """
    text = text.replace("(", " ").replace(")", " ")
    text = re.sub(r"\s+", " ", text)
    return text
