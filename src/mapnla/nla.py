"""The frozen NLA: the AV turns an activation into an explanation, the AR turns an explanation back into an activation."""
import numpy as np
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from nla_inference import NLACritic, load_nla_config, normalize_activation
except ImportError as e:      # the single-file library of the NLA release, see README
    raise ImportError("nla_inference.py is missing: clone https://github.com/kitft/natural_language_autoencoders "
                      "(commit 1b7f13d) and add it to PYTHONPATH") from e

from .config import MAX_NEW_TOKENS, NLAS


def av_prompt(tok, cfg):
    """Token ids of the released AV prompt and the position of its single injection slot."""
    ids = tok.apply_chat_template([{"role": "user", "content": cfg.actor_prompt_template.format(injection_char=cfg.injection_char)}],
                                  tokenize=True, add_generation_prompt=True)
    mid, left, right = cfg.injection_token_id, cfg.injection_left_neighbor_id, cfg.injection_right_neighbor_id
    p = ids.index(mid)
    assert ids[p - 1] == left and ids[p + 1] == right, "unexpected tokens around the injection slot"
    return ids, p


class NLA:
    """The AV loads on the first explain() call and the AR on the first reconstruct() call."""

    def __init__(self, kind):
        self.spec, self.av, self.critic = NLAS[kind], None, None

    def _load_av(self):
        path = snapshot_download(self.spec.av)
        self.tok = AutoTokenizer.from_pretrained(path)
        self.cfg = load_nla_config(path, self.tok)
        self.av = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda").eval()
        ids, self.slot = av_prompt(self.tok, self.cfg)
        self.prompt = self.av.get_input_embeddings()(torch.tensor(ids, device="cuda")).to(torch.bfloat16)

    @torch.no_grad()
    def explain(self, vectors, avmap, batch, max_new_tokens=MAX_NEW_TOKENS):
        """Greedy explanations of donor activations: unit-normalize, apply the AV-map, inject at the AV's slot."""
        if self.av is None:
            self._load_av()
        v = torch.as_tensor(np.atleast_2d(np.asarray(vectors, np.float32)), device="cuda")
        z = avmap(v / v.norm(dim=1, keepdim=True)); out = []
        for s in range(0, len(z), batch):
            zb = z[s:s + batch]; emb = self.prompt.unsqueeze(0).repeat(len(zb), 1, 1)
            emb[:, self.slot] = normalize_activation(zb, self.cfg.injection_scale).to(torch.bfloat16)
            g = self.av.generate(inputs_embeds=emb, attention_mask=torch.ones(emb.shape[:2], dtype=torch.long, device="cuda"),
                                 do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=self.tok.eos_token_id)
            out += [t.replace("<explanation>", "").replace("</explanation>", "").replace("\n", " ").strip()
                    for t in self.tok.batch_decode(g, skip_special_tokens=True)]
        return out

    @torch.no_grad()
    def reconstruct(self, texts, batch=24):
        """AR outputs [n, d] (float64): the value head at the last token of the AR prompt, right padding."""
        if self.critic is None:
            self.critic = NLACritic(snapshot_download(self.spec.ar), device="cuda", dtype=torch.bfloat16)
        c, tok = self.critic, self.critic.tokenizer
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"; prompts = [c.template.format(explanation=t) for t in texts]; out = []
        for s in range(0, len(prompts), batch):
            enc = tok(prompts[s:s + batch], return_tensors="pt", padding=True, add_special_tokens=True)
            ids, att = enc.input_ids.to(c.device), enc.attention_mask.to(c.device)
            h = c.backbone.model(ids, attention_mask=att, use_cache=False).last_hidden_state
            out.append(c.value_head(h[torch.arange(len(h), device=h.device), att.sum(1) - 1]).float().cpu().numpy())
        return np.concatenate(out).astype(np.float64)
