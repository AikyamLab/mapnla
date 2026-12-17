"""Scores from saved outputs: word-match hits, percentages, bootstrap intervals and steered-answer hits."""
import numpy as np

from ..config import SEED
from .matching import mentions


def hits(texts, words):
    """0/1 per row: the text names its word (a COCO category or one of its synonyms)."""
    return np.array([mentions(t, w) for t, w in zip(texts, words)], float)


def pct(x):
    return 100 * float(np.mean(x)) if len(x) else float("nan")


def ci(x, y=None, n=5000):
    """95% percentile bootstrap interval (in %) of the mean of x, or of the paired difference x - y, resampling rows with a fixed seed."""
    d = np.asarray(x, float) - (0.0 if y is None else np.asarray(y, float))
    m = d[np.random.default_rng(SEED).integers(0, len(d), (n, len(d)))].mean(1)
    return [round(100 * float(v), 2) for v in np.percentile(m, [2.5, 97.5])]


def answer_hits(S, key, words):
    """0/1 per region: the answer under condition `key` ("alpha|condition", or "none" for no steering) of a steering file names
    the region's word. A region without an answer under that condition is a miss."""
    if key == "none":
        return hits(S["no steering"], words)
    x = np.zeros(len(words)); v = S["answers"][key]
    for i, t in zip(v["ids"], v["answers"]):
        x[i] = mentions(t, words[i])
    return x
