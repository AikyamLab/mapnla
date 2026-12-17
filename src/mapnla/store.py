"""Where every stage reads and writes its files under OUT."""
import json
import os
from pathlib import Path

import numpy as np

from .config import OUT


def path(*parts):
    p = OUT.joinpath(*parts); p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj, p):
    p = Path(p); tmp = p.with_name(f".{p.name}.tmp"); json.dump(obj, open(tmp, "w"), indent=1); os.replace(tmp, p)


def load_json(p):
    return json.load(open(p))


def save_npz(p, **arrays):
    p = Path(p); tmp = p.with_name(f".{p.stem}.tmp.npz"); np.savez(tmp, **arrays); os.replace(tmp, p)


def text_file(model):                        # description activations of one model: ids, L<layer>
    return path("text", f"{model}.npz")


def map_file(donor, name):                   # av_L20.npz, ar_L20.npz, av_L20_shuffled.npz, av_L20_random.npz, ...
    return path("maps", donor, f"{name}.npz")


def region_file(donor, which):               # coco, vg_test
    return path("regions", donor, f"{which}.npz")


def explanation_file(donor, which):          # coco, coco_swap, vg_test, steer_layer
    return path("explanations", donor, f"{which}.json")


def steering_file(donor, layer):
    return path("steering", f"{donor}_L{layer}.json")


def judge_file(task, donor):                 # vg
    return path("judge", f"{task}_{donor}.json")
