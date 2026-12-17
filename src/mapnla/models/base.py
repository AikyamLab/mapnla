"""The interface every VLM shares: region activations, and answers under steering.

Layer L is the output of decoder layer L, i.e. hidden_states[L + 1]; layer -1 is the input embeddings (hidden_states[0]).
Steering adds alpha * ||h_t|| * u to every image-token activation h_t of the prompt at that layer."""
import numpy as np
import torch

from ..config import ANSWER_TOKENS, DONORS, PROMPT, QUESTION


def cells_covered(box, size, rows, cols, cell):
    """Token cells (row-major) of a rows x cols grid of `cell`-pixel cells over the resized image that a box (x, y, w, h, original
    pixels) covers at least half. A box that covers no cell by half takes the cell under its centre."""
    rw, rh = cols * cell, rows * cell; sx, sy = rw / size[0], rh / size[1]; x0, y0, bw, bh = box
    bx0, bx1 = max(0.0, x0 * sx), min(float(rw), (x0 + bw) * sx)
    by0, by1 = max(0.0, y0 * sy), min(float(rh), (y0 + bh) * sy)
    c0, c1 = max(0, int(np.floor(bx0 / cell))), min(cols, int(np.ceil(bx1 / cell)))
    r0, r1 = max(0, int(np.floor(by0 / cell))), min(rows, int(np.ceil(by1 / cell)))
    keep = []
    for r in range(r0, r1):
        oy = min(by1, (r + 1) * cell) - max(by0, r * cell)
        for c in range(c0, c1):
            ox = min(bx1, (c + 1) * cell) - max(bx0, c * cell)
            if ox > 0 and oy > 0 and (ox * oy) / (cell * cell) >= 0.5:
                keep.append(r * cols + c)
    if not keep:
        keep = [min(rows - 1, max(0, int((by0 + by1) / 2 // cell))) * cols + min(cols - 1, max(0, int((bx0 + bx1) / 2 // cell)))]
    return sorted(keep)


class VLM:
    """Shared logic: the steering hook and the batched loops over images. A subclass loads the model and defines inputs(),
    image_positions() and decode()."""
    image_token, forward_kwargs = None, {}

    def clear_cache(self):
        pass

    def __init__(self, name):
        self.name, self.spec = name, DONORS.get(name)
        self.steer = None                                    # (layer, alpha, [(positions, u) per row]) during an ask
        self.hooks = {}

    def decoder_layers(self):
        return self.model.model.language_model.layers

    def _apply(self, h, layer):
        s = self.steer
        if s is None or s[0] != layer or h.shape[1] == 1:
            return
        for b, (pos, u) in enumerate(s[2]):
            if pos is not None:
                hb = h[b, pos]
                h[b, pos] = hb + s[1] * hb.norm(dim=-1, keepdim=True) * u.to(hb.dtype)

    def hook(self, layer):
        """Steering hook on the output of decoder layer `layer`, or on the input of layer 0 for layer -1."""
        if layer in self.hooks:
            return
        layers = self.decoder_layers()
        if layer >= 0:
            fn = lambda mod, inp, out, L=layer: self._apply(out[0] if isinstance(out, tuple) else out, L)
            self.hooks[layer] = layers[layer].register_forward_hook(fn)
        else:
            fn = lambda mod, args, kwargs: self._apply(args[0] if args else kwargs["hidden_states"], -1)
            self.hooks[layer] = layers[0].register_forward_pre_hook(fn, with_kwargs=True)

    @torch.no_grad()
    def region_activations(self, images, boxes, layers):
        """{layer: mean over the image tokens each box covers}, {layer: mean over all image tokens}, for unboxed images and PROMPT."""
        box, whole = {L: [] for L in layers}, {L: [] for L in layers}
        B = self.spec.pool_batch
        for s in range(0, len(images), B):
            ims, bxs = images[s:s + B], boxes[s:s + B]
            inp = self.inputs(ims, PROMPT, "right")
            hs = self.model(**inp, output_hidden_states=True, **self.forward_kwargs).hidden_states
            for n, (im, b) in enumerate(zip(ims, bxs)):
                pos = self.image_positions(inp, n, im, None)[0]
                for L in layers:
                    whole[L].append(hs[L + 1][n, pos].float().mean(0).cpu().numpy())
                cells = self.image_positions(inp, n, im, b)[1]
                for L in layers:
                    box[L].append(hs[L + 1][n, pos].float()[cells].mean(0).cpu().numpy())
            del hs
        stack = lambda d: {L: np.stack(v).astype(np.float32) for L, v in d.items()}
        return stack(box), stack(whole)

    @torch.no_grad()
    def ask(self, images, directions, alpha, layer, batch):
        """Greedy answers to QUESTION for boxed images. A direction (unit, VLM width) or None per image steers every image token of `layer`."""
        self.hook(layer); out = []
        for s in range(0, len(images), batch):
            ims, us = images[s:s + batch], directions[s:s + batch]
            inp = self.inputs(ims, QUESTION, "left"); rows = []
            for n, (im, u) in enumerate(zip(ims, us)):
                pos = None if u is None else self.image_positions(inp, n, im, None)[0]
                rows.append((pos, None if u is None else torch.as_tensor(np.asarray(u, np.float32), device=pos.device)))
            self.steer = (layer, float(alpha), rows)
            try:
                g = self.model.generate(**inp, do_sample=False, max_new_tokens=ANSWER_TOKENS)
            finally:
                self.steer = None
            out += [t.strip() for t in self.decode(g[:, inp["input_ids"].shape[1]:])]
        return out
