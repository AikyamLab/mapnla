#!/bin/bash
# Every step of the paper's main results for the seven VLMs, in order. Run from the repository root.
# PY runs the main environment and PY4 the Gemma-4 environment (see README). Steps 1, 2, 4, 6 and 7 need a GPU, step 5 needs
# ANTHROPIC_API_KEY.
set -euo pipefail
PY=${PY:-python}; PY4=${PY4:-$PY}
ALL="qwen2.5-vl-7b qwen2.5-vl-3b qwen2.5-vl-32b qwen3-vl-8b gemma-3-12b gemma-3-4b gemma-4-12b"
py() { if [ "$1" = gemma-4-12b ]; then $PY4 "${@:2}"; else $PY "${@:2}"; fi; }    # py MODEL script args
layers() { $PY -c "from mapnla.config import DONORS; d = DONORS['$1']; print(*sorted({d.layer, d.steer_layer}))"; }

$PY scripts/0_prepare_data.py
for m in qwen2.5-7b $ALL; do py $m scripts/1_text_activations.py --model $m; done
for m in $ALL; do for s in coco vg_test; do py $m scripts/2_region_activations.py --model $m --set $s; done; done
for m in $ALL; do $PY scripts/3_fit_maps.py --model $m; done
for m in $ALL; do for s in coco coco_swap vg_test; do $PY scripts/4_explain.py --model $m --set $s; done; done
for m in gemma-3-12b gemma-3-4b gemma-4-12b; do $PY scripts/4_explain.py --model $m --set steer_layer; done
$PY scripts/5_judge.py --model $ALL
for m in $ALL; do
  for L in $(layers $m); do
    $PY scripts/6_directions.py --model $m --layer=$L
    py $m scripts/7_steer.py --model $m --layer=$L
  done
done
$PY scripts/8_results.py
