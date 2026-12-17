"""Steered answers of one VLM at one layer (GPU).

The VLM sees each COCO image with its region drawn in red and answers "What is the object inside the red box?". At every
strength alpha, every image-token activation of the layer receives alpha * ||h_t|| * u, for three kinds of direction u:
  real edit   the normalized difference of the region's activation after and before the object replacement (reference)
  random      a unit Gaussian direction seeded by the region's index (control)
  edited ...  the direction reconstructed from the edited explanation (6_directions.py); regions without one count as misses
The file also holds the unsteered answers and, at the aligned layer, the answers on the replaced images.
Writes steering/<model>_L<layer>.json.
"""
import argparse

import numpy as np
import torch

from mapnla import store
from mapnla.config import ALPHAS, DONORS, QUESTION
from mapnla.data import boxed, coco_regions, replaced, vg_image
from mapnla.maps import random_direction, unit
from mapnla.models import load_vlm

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=list(DONORS)); ap.add_argument("--layer", type=int, required=True)
ap.add_argument("--batch", type=int, help="images per forward pass (default: scaled to the GPU's memory)"); a = ap.parse_args()
d, L = DONORS[a.model], a.layer
batch = a.batch or max(8, int(d.ask_batch * torch.cuda.get_device_properties(0).total_memory / 2**30 / 141.0) // 8 * 8)
_, regions = coco_regions(); R = np.load(store.region_file(a.model, "coco")); U = np.load(store.path("steering", f"{a.model}_L{L}_directions.npz"))
real = unit(R[f"swap_L{L}"] - R[f"orig_L{L}"])
conds = {"real edit": (list(range(len(regions))), real), "random": (list(range(len(regions))), [random_direction(i, real.shape[1]) for i in range(len(regions))])}
conds.update({f"edited {k[2:]}": (U[f"ids_{k[2:]}"].tolist(), U[k]) for k in U.files if k.startswith("u_")})

vlm = load_vlm(a.model); images = [boxed(vg_image(r["image_id"]), r["box"]) for r in regions]
res = {"donor": a.model, "layer": L, "question": QUESTION, "gpu": torch.cuda.get_device_name(0), "batch": batch, "alphas": list(ALPHAS), "answers": {}}
path = store.steering_file(a.model, L)
if L == d.layer:
    swapped = [boxed(replaced(r, regions), r["box"]) for r in regions]
    res["replaced image"] = vlm.ask(swapped, [None] * len(swapped), 0.0, L, batch); del swapped; vlm.clear_cache()
res["no steering"] = vlm.ask(images, [None] * len(images), 0.0, L, batch); store.save_json(res, path)
for alpha in ALPHAS:
    for c, (ids, u) in conds.items():
        res["answers"][f"{alpha}|{c}"] = {"ids": ids, "answers": vlm.ask([images[i] for i in ids], list(u), alpha, L, batch)}
        store.save_json(res, path); print(f"{a.model} layer {L} alpha {alpha} {c}: {len(ids)} regions", flush=True)
