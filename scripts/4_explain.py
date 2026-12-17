"""Explanations of one VLM's region activations by the frozen AV, through each map (GPU, greedy, 170 tokens).

  --set coco          COCO regions: the unaligned NLA, MapNLA and the two null maps
  --set coco_swap     COCO regions after the object replacement: the unaligned NLA and MapNLA
  --set vg_test       Visual Genome test regions: the unaligned NLA and MapNLA
  --set steer_layer   COCO regions through the map at the steering layer, when it differs from the aligned layer (Gemma VLMs)
For the NLA's own model, the unaligned NLA is MapNLA. Writes explanations/<model>/<set>.json.
"""
import argparse

import numpy as np

from mapnla import store
from mapnla.config import DONORS, EXPLAIN_BATCH, NLAS
from mapnla.maps import AVMap
from mapnla.nla import NLA

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=list(DONORS))
ap.add_argument("--set", required=True, choices=["coco", "coco_swap", "vg_test", "steer_layer"])
a = ap.parse_args(); d = DONORS[a.model]; L = d.layer
av = lambda name: AVMap.load(store.map_file(a.model, name))
unaligned = AVMap.unaligned(d.width, NLAS[d.nla].width)
mapped = {"unaligned": unaligned} if d.own else {"unaligned": unaligned, "mapnla": av(f"av_L{L}")}

if a.set in ("coco", "coco_swap", "steer_layer"):
    R = np.load(store.region_file(a.model, "coco"))
if a.set == "coco":
    jobs = {k: (R[f"orig_L{L}"], m) for k, m in mapped.items()}
    if not d.own:
        jobs.update(shuffled=(R[f"orig_L{L}"], av(f"av_L{L}_shuffled")), random=(R[f"orig_L{L}"], av(f"av_L{L}_random")))
elif a.set == "coco_swap":
    jobs = {k: (R[f"swap_L{L}"], m) for k, m in mapped.items()}
elif a.set == "vg_test":
    X = np.load(store.region_file(a.model, a.set))[f"L{L}"]
    jobs = {k: (X, m) for k, m in mapped.items()}
else:
    S = d.steer_layer
    assert S != L, f"{a.model} steers at its aligned layer; use --set coco"
    jobs = {"text": (R[f"orig_L{S}"], av(f"av_L{S}"))}

nla = NLA(d.nla); out = {}
for name, (X, m) in jobs.items():
    out[name] = nla.explain(X, m, batch=EXPLAIN_BATCH[d.nla])
    store.save_json(out, store.explanation_file(a.model, a.set))
    print(f"{a.model} {a.set} {name}: {len(out[name])} explanations, e.g. {out[name][0][:100]!r}", flush=True)
