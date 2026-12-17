"""Judge with Claude Haiku 5.5 whether each Visual Genome test explanation mentions its region's object (needs ANTHROPIC_API_KEY).

Replies are cached in judge/vg_<model>.jsonl, so an interrupted run resumes. Writes judge/vg_<model>.json.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from mapnla import store
from mapnla.config import DONORS
from mapnla.data import vg_regions, vg_test_references
from mapnla.eval import judge

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, nargs="+", choices=list(DONORS)); ap.add_argument("--workers", type=int, default=16)
a = ap.parse_args()
client = judge.client()
rows, refs = vg_regions("test"), vg_test_references()
assert [r["id"] for r in rows] == [x["id"] for x in refs]


def work(item):
    key, text, i = item
    return key, judge.object_mention(client, rows[i]["phrase"], refs[i]["reference"], text)


for donor in a.model:
    E = store.load_json(store.explanation_file(donor, "vg_test"))
    cache = store.path("judge", f"vg_{donor}.jsonl"); done = {}
    if cache.exists():
        done = {r["key"]: r["reply"] for r in map(json.loads, open(cache))}
    items = [(f"{name}|{i}", t, i) for name, T in E.items() for i, t in enumerate(T) if f"{name}|{i}" not in done]
    with open(cache, "a") as f, ThreadPoolExecutor(a.workers) as ex:
        for key, reply in ex.map(work, items):
            f.write(json.dumps({"key": key, "reply": reply}) + "\n"); f.flush(); done[key] = reply
    store.save_json({name: [done[f"{name}|{i}"] for i in range(len(T))] for name, T in E.items()}, store.judge_file("vg", donor))
    print(f"{donor}: {len(done)} judged explanations -> {store.judge_file('vg', donor)}", flush=True)
