"""Steering directions of one VLM at one layer, from edited explanations (GPU).

For each explanation of a COCO region that names the region's category, every mention becomes the replacement object's name.
The AR reconstructs the original and the edited explanation, the AR-map of the same layer maps both into the VLM's space,
and their normalized difference is the direction. A region whose explanation names no category gets no direction.
  --layer <aligned layer>    MapNLA's explanations, and the unaligned NLA's when the VLM shares the NLA's width
  --layer <steering layer>   the explanations through the map at the steering layer (4_explain.py --set steer_layer)
Writes steering/<model>_L<layer>_directions.npz.
"""
import argparse

import numpy as np

from mapnla import store
from mapnla.config import DONORS, NLAS
from mapnla.data import coco_regions
from mapnla.eval.matching import edit
from mapnla.maps import ARMap, RawAR, unit
from mapnla.nla import NLA

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=list(DONORS)); ap.add_argument("--layer", type=int, required=True); a = ap.parse_args()
d, L = DONORS[a.model], a.layer; ar = lambda name: ARMap.load(store.map_file(a.model, name))
if L == d.layer:
    E = store.load_json(store.explanation_file(a.model, "coco"))
    sets = {"unaligned": (E["unaligned"], RawAR())} if d.width == NLAS[d.nla].width else {}
    if not d.own:
        sets["mapnla"] = (E["mapnla"], ar(f"ar_L{L}"))
elif L == d.steer_layer:
    sets = {"text": (store.load_json(store.explanation_file(a.model, "steer_layer"))["text"], ar(f"ar_L{L}"))}
else:
    raise SystemExit(f"--layer must be {a.model}'s aligned layer {d.layer} or steering layer {d.steer_layer}")

cats, regions = coco_regions(); nla = NLA(d.nla); out = {}
for name, (texts, armap) in sets.items():
    idx, edited = [], []
    for i, (t, r) in enumerate(zip(texts, regions)):
        e = edit(t, cats[r["category"]], cats[regions[r["donor"]]["category"]])
        if e is not None:
            idx.append(i); edited.append(e)
    if not idx:
        print(f"{a.model} layer {L} {name}: no explanation names its region's category"); continue
    A = nla.reconstruct([x for i, e in zip(idx, edited) for x in (texts[i], e)], batch=24).astype(np.float32)
    A = np.asarray(armap(A), np.float32).reshape(len(idx), 2, -1)
    out[f"ids_{name}"], out[f"u_{name}"] = np.array(idx), unit(A[:, 1] - A[:, 0]).astype(np.float32)
    print(f"{a.model} layer {L} {name}: {len(idx)} of {len(texts)} regions editable", flush=True)
store.save_npz(store.path("steering", f"{a.model}_L{L}_directions.npz"), **out)
