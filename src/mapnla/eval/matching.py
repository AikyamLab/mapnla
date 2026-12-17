"""Whole-word matching of COCO categories with the CHAIR synonym list, and the explanation edit that swaps one category for another."""
import re
from functools import lru_cache

from ..config import DATA

SYNONYMS = DATA / "chair_synonyms.txt"                   # written by scripts/0_prepare_data.py
IRREGULAR = {"man": "men", "woman": "women", "child": "children", "person": "people"}
COMPOUND = {"dog": "hot", "bear": "teddy"}                # "hot dog" is not a dog and "teddy bear" is not a bear


@lru_cache(None)
def _rows():
    return [line.strip().split(", ") for line in open(SYNONYMS)]


@lru_cache(None)
def pattern(category):
    """Case-blind pattern for the category name and every word of its CHAIR synonym rows, with plurals, longest word first."""
    words = {category}
    for row in _rows():
        if category in row:
            words.update(row)
    words |= {IRREGULAR[w] for w in words if w in IRREGULAR}
    guard = "".join(rf"(?<!{COMPOUND[w]} )" for w in sorted(words) if w in COMPOUND)
    return re.compile(r"\b" + guard + r"(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")(?:s|es)?\b", re.I)


def mentions(text, category):
    """True when the text names the category or one of its synonyms as a whole word."""
    return pattern(category).search(text or "") is not None


def edit(text, category, new):
    """The explanation with every mention of `category` replaced by `new`, or None when it has no mention."""
    out, n = pattern(category).subn(new, text or "")
    return out if n and out != text else None
