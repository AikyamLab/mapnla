"""Fetch the CHAIR synonym list (Rohrbach et al., 2018) that defines the words of a COCO category, and check that every
Visual Genome image the index files name is under $VG_IMAGES."""
import argparse
import hashlib
import json
import urllib.request

from mapnla.config import DATA, VG_IMAGES
from mapnla.data import coco_regions, vg_image_path
from mapnla.eval.matching import SYNONYMS

CHAIR = "https://raw.githubusercontent.com/LisaAnne/Hallucination/master/data/synonyms.txt"
CHAIR_MD5 = "fdf03d16beb2507696d1b881c958904d"

argparse.ArgumentParser(description=__doc__).parse_args()
if not SYNONYMS.exists():
    SYNONYMS.parent.mkdir(parents=True, exist_ok=True); SYNONYMS.write_bytes(urllib.request.urlopen(CHAIR).read())
assert hashlib.md5(SYNONYMS.read_bytes()).hexdigest() == CHAIR_MD5, f"{SYNONYMS} differs from the list the paper used"
print(f"CHAIR synonyms: {SYNONYMS}")

ids = {json.loads(l)["image_id"] for l in open(DATA / "vg_regions.jsonl")} | {r["image_id"] for r in coco_regions()[1]}
missing = []
for i in sorted(ids):
    try:
        vg_image_path(i)
    except FileNotFoundError:
        missing.append(i)
print(f"Visual Genome: {len(ids) - len(missing)} of {len(ids)} images found under {VG_IMAGES}" + (f"; missing e.g. {missing[:5]}" if missing else ""))
