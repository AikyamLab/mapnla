"""The paper's main results from the saved outputs (CPU): object recognition, explanations after an object replacement, and
steering. Writes results/{recognition,replacement,steering}.csv and results/report.txt.

Each VLM with outputs gets its rows. The means over VLMs appear once every VLM they average has outputs.
"""
import argparse
import csv

import numpy as np

from mapnla import store
from mapnla.config import ALPHAS, DONORS
from mapnla.data import coco_regions, vg_test_references
from mapnla.eval.score import answer_hits, ci, hits, pct

argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
cats, regions = coco_regions()
OWN = [cats[r["category"]] for r in regions]                       # the region's category
NEW = [cats[regions[r["donor"]]["category"]] for r in regions]     # the replacement object's category
QWEN = [k for k, d in DONORS.items() if d.nla == "qwen"]
MAPPED = [k for k, d in DONORS.items() if not d.own]
lines = []


def say(*a):
    print(*a); lines.append(" ".join(map(str, a)))


def write_csv(name, header, rows):
    with open(store.path("results", f"{name}.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)


def load(p):
    return store.load_json(p) if p.exists() else None


def mapnla(E):
    """MapNLA's explanations. The NLA's own model needs no map, so its MapNLA row is the unaligned NLA."""
    return E["mapnla"] if "mapnla" in E else E["unaligned"]


def section(title, have, needs):
    """Prints the title and returns True when at least one VLM has outputs. Notes the VLMs whose outputs are missing."""
    if not have:
        say(f"\n{title}: no outputs yet, skipped"); return False
    say(f"\n{title}")
    if len(have) < len(needs):
        say(f"  (no outputs for {', '.join(k for k in needs if k not in have)}: their rows and the means over them are left out)")
    return True


def recognition():
    """Share of explanations that name the region's object: COCO by word match with CHAIR synonyms, Visual Genome by the judge."""
    E = {k: e for k in DONORS if (e := load(store.explanation_file(k, "coco")))}
    if not section("Object recognition (%)", E, list(DONORS)):
        return
    refs = vg_test_references(); keep = [i for i, x in enumerate(refs) if x["has_object"]]
    vg = lambda verdicts: pct([(verdicts[i] or {}).get("mention") == "yes" for i in keep])
    rows, R = [], {}
    for k, e in E.items():
        r = R[k] = {"unaligned": pct(hits(e["unaligned"], OWN)), "mapnla": pct(hits(mapnla(e), OWN))}
        for null in ("shuffled", "random"):
            r[null] = pct(hits(e[null], OWN)) if null in e else float("nan")
        J = load(store.judge_file("vg", k))
        if J:
            r["vg_unaligned"], r["vg_mapnla"] = vg(J["unaligned"]), vg(J.get("mapnla", J["unaligned"]))
        rows.append([k] + [round(r.get(c, float("nan")), 2) for c in ("unaligned", "shuffled", "random", "mapnla", "vg_unaligned", "vg_mapnla")])
        say(f"  {k:16s} COCO unaligned {r['unaligned']:6.2f} shuffled {r['shuffled']:5.2f} random {r['random']:5.2f} MapNLA {r['mapnla']:6.2f}"
            + (f" | VG unaligned {r['vg_unaligned']:6.2f} MapNLA {r['vg_mapnla']:6.2f}" if "vg_mapnla" in r else ""))
    if len(R) == len(DONORS):
        m = {c: float(np.mean([r[c] for r in R.values()])) for c in ("unaligned", "mapnla")}
        say(f"  mean of the seven VLMs: unaligned {m['unaligned']:.2f} -> MapNLA {m['mapnla']:.2f} ({m['mapnla'] - m['unaligned']:+.2f})")
        other = [k for k in MAPPED if k != "qwen2.5-vl-7b"]
        say(f"  unaligned NLA on the five mapped VLMs other than qwen2.5-vl-7b: {np.mean([R[k]['unaligned'] for k in other]):.1f}")
        for fam, ks in (("Qwen", [k for k in other if k in QWEN]), ("Gemma", [k for k in other if k not in QWEN])):
            say(f"  {fam}, unreadable without a map: MapNLA {np.mean([R[k]['mapnla'] for k in ks]):.1f} ({np.mean([R[k]['mapnla'] - R[k]['unaligned'] for k in ks]):+.1f})")
        say("  mapped VLMs: " + ", ".join(f"{c} {np.mean([R[k][c] for k in MAPPED]):.1f}" for c in ("shuffled", "random", "mapnla")))
        if all("vg_mapnla" in R[k] for k in DONORS):
            for fam, ks in (("Qwen", [k for k in MAPPED if k in QWEN]), ("Gemma", [k for k in MAPPED if k not in QWEN])):
                say(f"  VG {fam} mapped VLMs: MapNLA {np.mean([R[k]['vg_mapnla'] for k in ks]):.1f} ({np.mean([R[k]['vg_mapnla'] - R[k]['vg_unaligned'] for k in ks]):+.1f})")
            say(f"  VG mean of the seven VLMs: unaligned {np.mean([R[k]['vg_unaligned'] for k in DONORS]):.2f} -> MapNLA {np.mean([R[k]['vg_mapnla'] for k in DONORS]):.2f}")
    if "qwen2.5-vl-7b" in E:
        e = E["qwen2.5-vl-7b"]; u, mm = hits(e["unaligned"], OWN).astype(bool), hits(e["mapnla"], OWN).astype(bool)
        say(f"  qwen2.5-vl-7b regions named by both {pct(u & mm):.1f}, only MapNLA {pct(mm & ~u):.1f}, only unaligned {pct(u & ~mm):.1f}, neither {pct(~u & ~mm):.1f}")
    write_csv("recognition", ["model", "coco_unaligned", "coco_shuffled", "coco_random", "coco_mapnla", "vg_unaligned", "vg_mapnla"], rows)


def replacement():
    """Share of explanations that name the pasted object, before and after the replacement, split by the VLM's own answer."""
    E, W = {k: load(store.explanation_file(k, "coco")) for k in DONORS}, {k: load(store.explanation_file(k, "coco_swap")) for k in DONORS}
    have = [k for k in DONORS if E[k] and W[k]]
    if not section("Explanations naming the replacement object (%)", have, list(DONORS)):
        return
    rows, R = [], {}
    for k in have:
        x = {"before": hits(mapnla(E[k]), NEW), "after_unaligned": hits(W[k]["unaligned"], NEW), "after_mapnla": hits(mapnla(W[k]), NEW),
             "still_original": hits(mapnla(W[k]), OWN)}
        S = load(store.steering_file(k, DONORS[k].layer))
        if S:
            vlm = hits(S["replaced image"], NEW).astype(bool)
            x["vlm_names_new"], x["vlm_does_not"] = x["after_mapnla"][vlm], x["after_mapnla"][~vlm]
        r = R[k] = {c: pct(v) for c, v in x.items()}
        rows += [[k, c, round(r[c], 2), *ci(v)] for c, v in x.items()]
        say(f"  {k:16s} before {r['before']:5.1f} after: unaligned {r['after_unaligned']:5.1f} MapNLA {r['after_mapnla']:5.1f}, still original {r['still_original']:4.1f}"
            + (f" | VLM names it {r['vlm_names_new']:5.1f} / does not {r['vlm_does_not']:5.1f}" if "vlm_names_new" in r else ""))
    if len(R) == len(DONORS):
        say("  mean of the seven VLMs: " + ", ".join(f"{c} {np.mean([r[c] for r in R.values() if c in r]):.1f}"
                                                    for c in ("before", "after_unaligned", "after_mapnla", "vlm_names_new", "vlm_does_not")))
        for fam, ks in (("Qwen", [k for k in MAPPED if k in QWEN]), ("Gemma", [k for k in MAPPED if k not in QWEN])):
            say(f"  {fam} mapped VLMs: " + ", ".join(f"{c} {np.mean([R[k][c] for k in ks if c in R[k]]):.1f}"
                                                    for c in ("after_mapnla", "after_unaligned", "before", "still_original", "vlm_names_new", "vlm_does_not")))
    write_csv("replacement", ["model", "series", "percent", "ci_lo", "ci_hi"], rows)


def retention(S, alpha):
    """Share of the regions whose unsteered answer names their own category that still name it under a random direction."""
    own = answer_hits(S, "none", OWN).astype(bool)
    return pct(answer_hits(S, f"{alpha}|random", OWN)[own])


def steering_results():
    """Share of regions whose answer names the replacement object, at alpha = 0 and each strength, for each kind of direction."""
    S = {k: s for k, d in DONORS.items() if (s := load(store.steering_file(k, d.steer_layer)))}
    if not section("Regions steered to the intended object (%), alpha = 0, " + ", ".join(map(str, ALPHAS)), S, list(DONORS)):
        return
    rows = []
    for k, s in S.items():
        edited = "edited mapnla" if DONORS[k].layer == s["layer"] else "edited text"
        for cond in (edited, "real edit", "random"):
            c = [pct(answer_hits(s, "none", NEW))] + [pct(answer_hits(s, f"{a}|{cond}", NEW)) for a in ALPHAS]
            for a, key in zip((0.0,) + ALPHAS, ["none"] + [f"{x}|{cond}" for x in ALPHAS]):
                rows.append([k, s["layer"], "edited explanation" if cond.startswith("edited") else cond, a, round(pct(answer_hits(s, key, NEW)), 2), *ci(answer_hits(s, key, NEW))])
            say(f"  {k:16s} layer {s['layer']:2d} {cond:13s} " + " ".join(f"{x:5.1f}" for x in c))
    if all(k in S for k in QWEN):
        q = {a: {c: np.mean([pct(answer_hits(S[k], f"{a}|{c}", NEW)) for k in QWEN]) for c in ("edited mapnla", "real edit", "random")} for a in ALPHAS}
        for a in (0.5, 1.0):
            say(f"  four Qwen VLMs, alpha {a}: edited {q[a]['edited mapnla']:.1f}, real edit {q[a]['real edit']:.1f}, random {q[a]['random']:.2f}")
        same = []
        for k in QWEN:
            ids = S[k]["answers"]["0.5|edited mapnla"]["ids"]
            same.append(pct(answer_hits(S[k], "0.5|edited mapnla", NEW)[ids]) - pct(answer_hits(S[k], "0.5|real edit", NEW)[ids]))
        say(f"  alpha 0.5, regions both directions can edit: edited minus real edit {np.mean(same):.1f} points (qwen2.5-vl-7b {same[0]:.1f})")
        say(f"  random directions at alpha 1 keep {np.mean([retention(S[k], 1.0) for k in QWEN]):.1f}% of the Qwen VLMs' initially correct answers")
    s7 = S.get("qwen2.5-vl-7b")
    if s7 and "1.0|edited unaligned" in s7["answers"]:
        say(f"  qwen2.5-vl-7b alpha 1: unaligned NLA edit {pct(answer_hits(s7, '1.0|edited unaligned', NEW)):.1f} -> MapNLA edit {pct(answer_hits(s7, '1.0|edited mapnla', NEW)):.1f}")
    for k in [k for k in DONORS if DONORS[k].nla == "gemma"]:
        a, s = DONORS[k].steer_alpha, S.get(k)
        if s:
            say(f"  {k} layer {s['layer']} alpha {a}: edited {pct(answer_hits(s, f'{a}|edited text', NEW)):.1f}, real edit {pct(answer_hits(s, f'{a}|real edit', NEW)):.1f}, "
                f"random {pct(answer_hits(s, f'{a}|random', NEW)):.1f} (keeps {retention(s, a):.1f}% of correct answers)")
        A = load(store.steering_file(k, DONORS[k].layer))
        if A:
            say(f"  {k} at its aligned layer {DONORS[k].layer}: real edit at most {max(pct(answer_hits(A, f'{x}|real edit', NEW)) for x in ALPHAS):.1f}")
    write_csv("steering", ["model", "layer", "direction", "alpha", "percent", "ci_lo", "ci_hi"], rows)


for part in (recognition, replacement, steering_results):
    part()
open(store.path("results", "report.txt"), "w").write("\n".join(lines) + "\n")
print(f"\n-> {store.path('results', 'report.txt')}")
