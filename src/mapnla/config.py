"""Paths, models and settings, read from configs/models.yaml and configs/paper.yaml."""
import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"                                                      # index files shipped with the code
OUT = Path(os.environ.get("MAPNLA_OUT", ROOT / "outputs"))                # everything the scripts write
VG_IMAGES = Path(os.environ.get("VG_IMAGES", DATA / "visual_genome"))     # holds VG_100K/ and VG_100K_2/

MODELS = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text())
PAPER = yaml.safe_load((ROOT / "configs" / "paper.yaml").read_text())

PROMPT, QUESTION = PAPER["prompt"], PAPER["question"]
MAX_NEW_TOKENS, ANSWER_TOKENS = PAPER["max_new_tokens"], PAPER["answer_tokens"]
ALPHAS = tuple(PAPER["alphas"])
AV_GRID, AR_GRID = tuple(PAPER["ridge"]["av"]), tuple(PAPER["ridge"]["ar"])
SEED, JUDGE_MODEL = PAPER["seed"], PAPER["judge"]
EXPLAIN_BATCH, TEXT_BATCH = PAPER["batch"]["explain"], PAPER["batch"]["text"]


@dataclass(frozen=True)
class NLA:
    av: str                     # activation verbalizer (HF repo)
    ar: str                     # activation reconstructor (HF repo)
    model: str                  # the model whose activations the NLA was trained on
    layer: int
    width: int


@dataclass(frozen=True)
class Donor:
    hf: str
    family: str                 # qwen2.5-vl | qwen3-vl | gemma-3 | gemma-4
    nla: str                    # key of NLAS
    layer: int                  # aligned layer: the AV-map reads this layer
    width: int
    steer_layer: int            # steering layer
    steer_alpha: float          # steering strength reported in the paper
    pool_batch: int             # images per forward pass when pooling activations
    ask_batch: int              # images per forward pass when asking the VLM on a 141 GB GPU
    own: bool = False           # the NLA's own model: read without a map


NLAS = {k: NLA(**v) for k, v in MODELS["nlas"].items()}
DONORS = {k: Donor(hf=m["id"], family=m["family"], nla=m["nla"], width=m["width"], own=m["id"] == NLAS[m["nla"]].model, **PAPER["vlms"][k])
          for k, m in MODELS["vlms"].items()}
TEXT_MODELS = {"qwen2.5-7b": NLAS["qwen"].model, **{k: d.hf for k, d in DONORS.items()}}   # every model that reads the descriptions


def text_layers(name):
    """Layers at which a model reads the descriptions: the NLA layer for the Qwen NLA's model, the layers a map starts from for a VLM."""
    if name == "qwen2.5-7b":
        return [NLAS["qwen"].layer]
    d = DONORS[name]
    return sorted({d.layer, d.steer_layer})
