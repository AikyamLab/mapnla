"""The LLM judge (Claude Haiku 5.5): does an explanation of a Visual Genome test region mention the region's object?"""
import json

from ..config import JUDGE_MODEL

OBJECT_MENTION = (
    "You check whether a piece of text mentions a specific object. You are given OBJECT (a short phrase naming what a boxed image region shows), "
    "a REFERENCE description of that region for context, and a TEXT produced by an interpretability tool. Decide whether the TEXT mentions the object itself, "
    "under its own name, a synonym, a hypernym at the same level (e.g. 'bucket' for 'pail', 'television' for 'T.V.', 'dog' for 'golden retriever'), or an unambiguous "
    "paraphrase. Mentions inside quoted or hypothetical phrases count. A related but different object does not count (e.g. 'tree' for 'hydrant', 'phone' for 'pearls'). "
    "If the OBJECT phrase names no concrete object (e.g. 'picture is taken indoors'), answer no_object. "
    'Respond ONLY with JSON: {"mention": "yes"|"no"|"no_object", "evidence": "<the words in TEXT that mention it, or empty>"}')

def client():
    import anthropic
    return anthropic.Anthropic(max_retries=5)


def call(c, system, user, max_tokens=2048):
    """One judge call with the model's default sampling and low effort. A refusal returns an empty string."""
    r = c.messages.create(model=JUDGE_MODEL, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": user}],
                          output_config={"effort": "low"})
    return "" if r.stop_reason == "refusal" else "".join(b.text for b in r.content if b.type == "text")


def object_mention(c, phrase, reference, text):
    """{"mention": "yes" | "no" | "no_object", "evidence": ...}, or None after three replies without a valid verdict."""
    user = f"OBJECT: {phrase}\nREFERENCE: {reference}\nTEXT: {text}"
    for _ in range(3):
        raw = call(c, OBJECT_MENTION, user)
        try:
            r = json.loads(raw[raw.find("{"): raw.rfind("}") + 1])
        except Exception:
            continue
        if r.get("mention") in ("yes", "no", "no_object"):
            return r
    return None
