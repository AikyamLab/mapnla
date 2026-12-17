"""Activations of the Visual Genome region descriptions read as text (GPU).

The model reads each training, superset and validation description as the user turn of its chat string, and keeps the mean
activation over the description's tokens at each layer a map needs. Run it for a VLM and for the model its NLA was trained
on (qwen2.5-7b for the Qwen NLA, gemma-3-12b for the Gemma NLA). Writes text/<model>.npz.
"""
import argparse
import json

import numpy as np

from mapnla import store
from mapnla.config import DATA, TEXT_MODELS, text_layers
from mapnla.models import text_activations, text_model

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, choices=list(TEXT_MODELS)); a = ap.parse_args()
rows = [r for r in map(json.loads, open(DATA / "vg_regions.jsonl")) if r["train"] >= 0 or r["superset"] >= 0 or r["val"] >= 0]
layers = text_layers(a.model)
model, tok, chat, batch = text_model(a.model)
acts = text_activations(model, tok, [r["phrase"].strip() for r in rows], layers, batch, chat)
store.save_npz(store.text_file(a.model), ids=np.array([r["id"] for r in rows]), **{f"L{L}": v for L, v in acts.items()})
print(f"{a.model}: {len(rows)} descriptions at layers {layers} -> {store.text_file(a.model)}")
