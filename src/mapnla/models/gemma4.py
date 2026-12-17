"""Gemma-4. It needs the transformers build of the gemma4 extra (see README)."""
import torch

from .base import VLM, cells_covered


class Gemma4(VLM):
    """Gemma-4: 16-pixel patches pooled 3 x 3 into 48-pixel cells."""
    forward_kwargs = {"logits_to_keep": 1}

    def __init__(self, name):
        super().__init__(name)
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.proc = AutoProcessor.from_pretrained(self.spec.hf)
        self.model = AutoModelForImageTextToText.from_pretrained(self.spec.hf, dtype=torch.bfloat16, device_map="cuda").eval()
        self.image_token = self.model.config.image_token_id

    def decoder_layers(self):
        return [m for n, m in self.model.named_modules() if n.endswith("language_model.layers")][0]

    def inputs(self, images, text, side):
        self.proc.tokenizer.padding_side = side
        texts = [self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": text}]}],
                                               tokenize=False, add_generation_prompt=True) for im in images]
        return self.proc(text=texts, images=[[im] for im in images], padding=True, return_tensors="pt").to("cuda")

    def image_positions(self, inp, n, im, box):
        P = inp["image_position_ids"][n]; P = P[(P != -1).all(-1)]            # (column, row) of each image token, row-major
        cols, rows = int(P[:, 0].max()) + 1, int(P[:, 1].max()) + 1
        pos = (inp["input_ids"][n] == self.image_token).nonzero().flatten()
        assert len(pos) == rows * cols and ((P[:, 1] * cols + P[:, 0]) == torch.arange(len(P), device=P.device)).all()
        return pos, None if box is None else torch.as_tensor(cells_covered(box, im.size, rows, cols, 48), device=pos.device)

    def decode(self, ids):
        return self.proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
