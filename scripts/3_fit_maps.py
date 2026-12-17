"""Fit the AV-maps and AR-maps of one VLM in closed form (CPU).

Needs the description activations (1_text_activations.py) of the VLM and of its NLA's model. Fits on the 12,534 training
descriptions, picks lambda by the mean cosine on the 1,386 validation descriptions, and writes maps/<model>/:
  av_L<l>, ar_L<l>             at the aligned layer and the steering layer
  av_L<l>_shuffled, _random    the two null maps, at the aligned layer
The NLA's own model (gemma-3-12b for the Gemma NLA) needs no map at the aligned layer.
"""
import argparse

import numpy as np

from mapnla import store
from mapnla.config import AR_GRID, AV_GRID, DONORS, NLAS
from mapnla.data import vg_regions
from mapnla.maps import ARMap, AVMap, null_maps

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=list(DONORS)); a = ap.parse_args()
d = DONORS[a.model]; nla = NLAS[d.nla]
train, val = ([r["id"] for r in vg_regions(s)] for s in ("train", "val"))
log = {}


def lookup(npz):
    """Activations of one layer as a function of region ids."""
    z = np.load(npz); at = {int(i): n for n, i in enumerate(z["ids"])}
    return lambda key: (lambda ids: z[key][[at[i] for i in ids]].astype(np.float64))


def fit(name_av, name_ar, X, Y, **info):
    """AV-map X -> Y and AR-map Y -> X on the training rows, lambda by mean cosine on the validation rows."""
    av, lam, _ = AVMap.fit(X(train), Y(train), X(val), Y(val), AV_GRID); av.save(store.map_file(a.model, name_av), lam=lam, **info)
    ar, lam_ar, _ = ARMap.fit(Y(train), X(train), Y(val), X(val), AR_GRID); ar.save(store.map_file(a.model, name_ar), lam=lam_ar, **info)
    log[name_av], log[name_ar] = lam, lam_ar
    return av


donor = lookup(store.text_file(a.model))
target = lookup(store.text_file("qwen2.5-7b" if d.nla == "qwen" else "gemma-3-12b"))(f"L{nla.layer}")
for L in sorted({d.steer_layer} | (set() if d.own else {d.layer})):
    av = fit(f"av_L{L}", f"ar_L{L}", donor(f"L{L}"), target, layer=L)
    if L == d.layer:
        X, Y = donor(f"L{L}"), target
        shuffled, random, lam = null_maps(X(train), Y(train), X(val), Y(val), AV_GRID, av)
        shuffled.save(store.map_file(a.model, f"av_L{L}_shuffled"), lam=lam); random.save(store.map_file(a.model, f"av_L{L}_random"))
store.save_json(log, store.path("maps", a.model, "lambdas.json"))
print(a.model, "lambdas:", log)
