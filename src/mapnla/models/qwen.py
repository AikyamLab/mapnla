"""Qwen2.5-VL and Qwen3-VL."""
import torch

from .base import VLM, cells_covered


class Qwen(VLM):
    """Qwen2.5-VL and Qwen3-VL: 2 x 2 merged patches of 14 (Qwen2.5-VL) or 16 (Qwen3-VL) pixels."""

    def __init__(self, name):
        super().__init__(name)
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, Qwen3VLForConditionalGeneration
        cls = Qwen3VLForConditionalGeneration if self.spec.family == "qwen3-vl" else Qwen2_5_VLForConditionalGeneration
        self.proc = AutoProcessor.from_pretrained(self.spec.hf)
        self.model = cls.from_pretrained(self.spec.hf, dtype=torch.bfloat16, device_map="cuda").eval()
        self.image_token, self.cell = self.model.config.image_token_id, 2 * (16 if self.spec.family == "qwen3-vl" else 14)
        self.cache = {}

    def clear_cache(self):
        self.cache = {}

    def _single(self, im, text):
        key = (id(im), text)                  # one processor call per image, kept with the image so that its id stays unique
        if key not in self.cache:
            t = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}],
                                              tokenize=False, add_generation_prompt=True)
            self.cache[key] = (im, self.proc(text=[t], images=[im], return_tensors="pt"))
        return self.cache[key][1]

    def inputs(self, images, text, side):
        if side == "right":                   # one processor call over the batch, right padding
            self.proc.tokenizer.padding_side = "right"
            texts = [self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}],
                                                   tokenize=False, add_generation_prompt=True) for im in images]
            return self.proc(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
        from transformers import BatchFeature  # left padding built from single-image processor outputs
        parts = [self._single(im, text) for im in images]
        L, pad = max(p["input_ids"].shape[1] for p in parts), self.proc.tokenizer.pad_token_id
        ids = torch.full((len(parts), L), pad, dtype=parts[0]["input_ids"].dtype); att = torch.zeros_like(ids)
        for b, p in enumerate(parts):
            n = p["input_ids"].shape[1]; ids[b, L - n:] = p["input_ids"][0]; att[b, L - n:] = p["attention_mask"][0]
        return BatchFeature({"input_ids": ids, "attention_mask": att, "pixel_values": torch.cat([p["pixel_values"] for p in parts]),
                             "image_grid_thw": torch.cat([p["image_grid_thw"] for p in parts])}).to("cuda")

    def image_positions(self, inp, n, im, box):
        pos = torch.nonzero(inp["input_ids"][n] == self.image_token)[:, 0]
        if box is None:
            return pos, None
        _, gh, gw = [int(x) for x in inp["image_grid_thw"][n]]
        return pos, torch.as_tensor(cells_covered(box, im.size, gh // 2, gw // 2, self.cell), device=pos.device)

    def decode(self, ids):
        return self.proc.batch_decode(ids, skip_special_tokens=True)
