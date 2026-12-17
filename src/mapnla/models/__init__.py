"""The seven VLMs behind one interface (base.VLM), and the models that read the region descriptions as text."""
from ..config import DONORS
from .base import VLM, cells_covered
from .text import text_activations, text_model


def load_vlm(name):
    """The VLM `name` (a key of configs/models.yaml) on the GPU in bf16."""
    family = DONORS[name].family
    if family in ("qwen2.5-vl", "qwen3-vl"):
        from .qwen import Qwen as cls
    elif family == "gemma-3":
        from .gemma3 import Gemma3 as cls
    elif family == "gemma-4":
        from .gemma4 import Gemma4 as cls
    else:
        raise ValueError(f"unknown family {family!r} of {name}")
    return cls(name)
