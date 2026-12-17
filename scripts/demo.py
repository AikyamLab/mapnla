"""Explain one region of any image with the unaligned NLA and with MapNLA (GPU).

The VLM reads the image with the prompt "Describe this image.". The activation of the box at the aligned layer (of the whole
image without --box) passes through the AV-map, and the frozen AV explains it. Needs the VLM's AV-map: run
1_text_activations.py for the VLM and for its NLA's model, then 3_fit_maps.py (no dataset download).
"""
import argparse
import gc

import torch
from PIL import Image

from mapnla import store
from mapnla.config import DONORS, EXPLAIN_BATCH, NLAS
from mapnla.maps import AVMap
from mapnla.models import load_vlm
from mapnla.nla import NLA

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--image", required=True)
ap.add_argument("--box", type=float, nargs=4, metavar=("X", "Y", "W", "H"), help="region in pixels (default: the whole image)")
ap.add_argument("--model", default="qwen2.5-vl-7b", choices=list(DONORS)); a = ap.parse_args()
d = DONORS[a.model]

maps = {"Unaligned NLA": AVMap.unaligned(d.width, NLAS[d.nla].width)}
if not d.own:                                              # the NLA's own model needs no map
    path = store.map_file(a.model, f"av_L{d.layer}")
    if not path.exists():
        raise SystemExit(f"{path} is missing: run scripts/1_text_activations.py and scripts/3_fit_maps.py for {a.model} first (see README)")
    maps["MapNLA"] = AVMap.load(path)

image = Image.open(a.image).convert("RGB"); vlm = load_vlm(a.model)
box, whole = vlm.region_activations([image], [a.box or (0, 0, *image.size)], [d.layer])
x = (box if a.box else whole)[d.layer]
del vlm; gc.collect(); torch.cuda.empty_cache()            # the VLM leaves the GPU before the NLA loads

nla = NLA(d.nla)
for name, m in maps.items():
    print(f"\n{name}: {nla.explain(x, m, batch=EXPLAIN_BATCH[d.nla])[0]}", flush=True)
