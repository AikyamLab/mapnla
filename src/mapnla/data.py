"""Index files, images and the two image edits (red box, object replacement)."""
import json
import math

from PIL import Image, ImageDraw

from .config import DATA, VG_IMAGES


def vg_regions(split):
    """Visual Genome regions of one split in their fixed order: train (12,534), superset (26,457), val (1,386) or test (500).
    Each row holds the region id, its image id, its box (x, y, w, h in pixels) and its description."""
    rows = [json.loads(l) for l in open(DATA / "vg_regions.jsonl")]
    return sorted((r for r in rows if r[split] >= 0), key=lambda r: r[split])


def vg_test_references():
    """The 500 test regions in order: the first 300 characters of an LLM-written reference description, and whether the
    description names a concrete object (495 do)."""
    return json.load(open(DATA / "vg_test_references.json"))


def coco_regions():
    """(category names, the 1,560 COCO regions). Each region holds its Visual Genome image id, its box on that image, its
    category index and the index of the region that donates its replacement object."""
    d = json.load(open(DATA / "coco_regions.json"))
    return d["categories"], d["regions"]


def vg_image_path(image_id):
    for part in ("VG_100K", "VG_100K_2"):
        p = VG_IMAGES / part / f"{image_id}.jpg"
        if p.exists():
            return p
    raise FileNotFoundError(f"Visual Genome image {image_id} under {VG_IMAGES}")


def vg_image(image_id):
    return Image.open(vg_image_path(image_id)).convert("RGB")


def boxed(im, box):
    """The image with the region drawn as a red rectangle, as the VLM sees it when asked about the region."""
    im = im.copy(); x, y, w, h = box; lw = max(3, int(0.006 * max(im.size)))
    ImageDraw.Draw(im).rectangle([x, y, x + w, y + h], outline=(255, 0, 0), width=lw)
    return im


def pixel_box(box, size):
    """Smallest integer box covering a float box, clipped to the image."""
    x0, y0 = max(0, math.floor(box[0])), max(0, math.floor(box[1]))
    x1, y1 = min(size[0], math.ceil(box[0] + box[2])), min(size[1], math.ceil(box[1] + box[3]))
    return [x0, y0, x1 - x0, y1 - y0]


def replaced(region, regions):
    """The region's image with the donor region's crop resized (Lanczos) into the box. The box coordinates stay fixed."""
    im, donor = vg_image(region["image_id"]), regions[region["donor"]]
    dim = vg_image(donor["image_id"])
    x, y, w, h = pixel_box(region["box"], im.size); xd, yd, wd, hd = pixel_box(donor["box"], dim.size)
    out = im.copy(); out.paste(dim.crop((xd, yd, xd + wd, yd + hd)).resize((w, h), Image.LANCZOS), (x, y))
    return out
