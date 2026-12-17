# Data

## Index files (in the repository)

| File | Contents |
|---|---|
| `vg_regions.jsonl` | 28,343 Visual Genome regions, one per line: region id, image id, box (x, y, width, height in pixels), description, and the region's position in the training (12,534), superset (26,457), validation (1,386) and test (500) sets, or -1 |
| `vg_test_references.json` | The 500 test regions in order: a reference description of each region (its first 300 characters), and whether the region's description names a concrete object (495 of 500 do) |
| `coco_regions.json` | The 80 COCO category names, and 1,560 COCO regions: Visual Genome image id, box, category index, and the index of the region whose crop replaces the object |

The maps are fitted on the training descriptions and pick lambda on the validation descriptions. Step 1 also reads the superset descriptions, which the paper's data-size study used.

## Downloaded files (not in the repository)

| Path | Contents | Written by |
|---|---|---|
| `chair_synonyms.txt` | The CHAIR synonym list of the COCO categories (Rohrbach et al., 2018), checked by its MD5 sum | `scripts/0_prepare_data.py` |
| `$VG_IMAGES` | Visual Genome v1.2 images, in `VG_100K/` and `VG_100K_2/` (default `data/visual_genome/`) | you, from the Visual Genome website |

The COCO regions use the Visual Genome copies of COCO images, so COCO needs no download. Step 0 reports any image the index files name that is missing under `$VG_IMAGES`.
