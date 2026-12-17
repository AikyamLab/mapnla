"""Activations of the region descriptions read as text, by a VLM or by the Qwen NLA's model."""
import numpy as np
import torch

from ..config import DONORS, TEXT_BATCH, TEXT_MODELS

QWEN_CHAT = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n")


@torch.no_grad()
def text_activations(model, tok, texts, layers, batch, chat):
    """Mean activation over the tokens of each text, with the text as the user turn of a fixed chat string (pre, post) and right padding."""
    pre, post = (tok(s, add_special_tokens=False)["input_ids"] for s in chat)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    out = {L: [] for L in layers}
    for s in range(0, len(texts), batch):
        d = [tok(t, add_special_tokens=False)["input_ids"] for t in texts[s:s + batch]]
        seqs = [pre + x + post for x in d]; n = max(map(len, seqs))
        ids = torch.tensor([q + [pad] * (n - len(q)) for q in seqs], device="cuda")
        att = torch.tensor([[1] * len(q) + [0] * (n - len(q)) for q in seqs], device="cuda")
        hs = model(input_ids=ids, attention_mask=att, output_hidden_states=True).hidden_states
        for L in layers:
            out[L] += [hs[L + 1][j, len(pre):len(pre) + len(x)].float().mean(0).cpu().numpy() for j, x in enumerate(d)]
        del hs
    return {L: np.stack(v).astype(np.float32) for L, v in out.items()}


def text_model(name):
    """(model, tokenizer, chat string, batch) of a model that reads the region descriptions as text. Every Qwen model uses the
    Qwen2.5 chat string with its system line; a Gemma model uses its own chat template."""
    from transformers import AutoTokenizer
    from . import load_vlm
    hf = TEXT_MODELS[name]; tok = AutoTokenizer.from_pretrained(hf)
    if name == "qwen2.5-7b":
        from transformers import AutoModelForCausalLM
        return AutoModelForCausalLM.from_pretrained(hf, dtype=torch.bfloat16, device_map="cuda").eval(), tok, QWEN_CHAT, TEXT_BATCH["qwen"]
    vlm = load_vlm(name)
    if DONORS[name].family.startswith("qwen"):
        return vlm.model, tok, QWEN_CHAT, TEXT_BATCH["qwen"]
    chat = tok.apply_chat_template([{"role": "user", "content": "PHRASE"}], tokenize=False, add_generation_prompt=True).split("PHRASE")
    return vlm.model, tok, tuple(chat), TEXT_BATCH["gemma"]

