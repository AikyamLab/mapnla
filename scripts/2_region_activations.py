"""Region activations of one VLM (GPU).

The VLM reads the unboxed image with the prompt "Describe this image.", and a region's activation is the mean over the image
tokens its box covers.
  --set coco      the 1,560 COCO regions, original and with the object replaced, at the aligned and the steering layer
  --set vg_test   the 500 Visual Genome test regions, at the aligned layer
Writes regions/<model>/<set>.npz.
"""
import argparse
from collections import defaultdict

import numpy as np

from mapnla import store
from mapnla.config import DONORS
from mapnla.data import coco_regions, replaced, vg_image, vg_regions
from mapnla.models import load_vlm

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=list(DONORS)); ap.add_argument("--set", required=True, choices=["coco", "vg_test"])
a = ap.parse_args(); d = DONORS[a.model]; vlm = load_vlm(a.model); out = {}

if a.set == "coco":
    layers = sorted({d.layer, d.steer_layer})
    _, regions = coco_regions(); acc = defaultdict(list)
    for s in range(0, len(regions), 64):                      # 64 regions at a time: the originals, then the replaced images
        part = regions[s:s + 64]; boxes = [r["box"] for r in part]
        for kind, ims in (("orig", [vg_image(r["image_id"]) for r in part]), ("swap", [replaced(r, regions) for r in part])):
            for L, v in vlm.region_activations(ims, boxes, layers)[0].items():
                acc[f"{kind}_L{L}"].append(v)
        print(f"coco {min(s + 64, len(regions))}/{len(regions)}", flush=True)
    out = {k: np.concatenate(v) for k, v in acc.items()}
else:
    rows = vg_regions("test")
    out = {f"L{d.layer}": vlm.region_activations([vg_image(r["image_id"]) for r in rows], [r["box"] for r in rows], [d.layer])[0][d.layer]}
    out["ids"] = np.array([r["id"] for r in rows])
store.save_npz(store.region_file(a.model, a.set), **out)
print(a.model, a.set, {k: v.shape for k, v in out.items()})
