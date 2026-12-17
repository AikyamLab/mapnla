"""Gemma-3."""
import numpy as np
import torch

from .base import VLM

GEMMA3_IMAGE_TOKEN, GEMMA3_GRID = 262144, 16


def gemma3_cells(box, size):
    """Gemma-3 squashes the image to 896 x 896 pixels and pools it into 16 x 16 soft tokens: cells covered at least half,
    else the best-covered cell."""
    x, y, w, h = box; cw, ch = size[0] / GEMMA3_GRID, size[1] / GEMMA3_GRID; idx, cov = [], []
    for r in range(GEMMA3_GRID):
        for c in range(GEMMA3_GRID):
            f = max(0.0, min(x + w, (c + 1) * cw) - max(x, c * cw)) * max(0.0, min(y + h, (r + 1) * ch) - max(y, r * ch)) / (cw * ch)
            cov.append(f)
            if f >= 0.5:
                idx.append(r * GEMMA3_GRID + c)
    return idx or [int(np.argmax(cov))]


class Gemma3(VLM):
    """Gemma-3: 256 soft tokens on a 16 x 16 grid over the image squashed to a square."""
    image_token, forward_kwargs = GEMMA3_IMAGE_TOKEN, {"logits_to_keep": 1}

    def __init__(self, name):
        super().__init__(name)
        from transformers import AutoProcessor, Gemma3ForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(self.spec.hf)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(self.spec.hf, dtype=torch.bfloat16, device_map="cuda").eval()

    def decoder_layers(self):
        return [m for n, m in self.model.named_modules() if n.endswith("language_model.layers")][0]

    def inputs(self, images, text, side):
        """One chat-template call per image, stacked (equal lengths, so no padding is needed)."""
        parts = [self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}],
                                               add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt") for im in images]
        L, pad, out = max(p["input_ids"].shape[1] for p in parts), self.proc.tokenizer.pad_token_id, {}
        for k in parts[0]:
            if k == "pixel_values":
                out[k] = torch.cat([p[k] for p in parts]); continue
            t = torch.full((len(parts), L), pad if k == "input_ids" else 0, dtype=parts[0][k].dtype)
            for b, p in enumerate(parts):
                t[b, L - p[k].shape[1]:] = p[k][0]
            out[k] = t
        return {k: v.to("cuda") for k, v in out.items()}

    def image_positions(self, inp, n, im, box):
        pos = (inp["input_ids"][n] == self.image_token).nonzero().flatten()
        assert len(pos) == GEMMA3_GRID ** 2, len(pos)
        return pos, None if box is None else torch.as_tensor(gemma3_cells(box, im.size), device=pos.device)

    def decode(self, ids):
        return self.proc.batch_decode(ids, skip_special_tokens=True)
