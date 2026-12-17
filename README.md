# Can Natural Language Autoencoders Verbalize Visual Activations?

![Overview of MapNLA (Figure 1 of the paper)](assets/teaser.png)

MapNLA connects a vision-language model (VLM) to a frozen natural language autoencoder (NLA) with two linear maps.
The AV-map sends a VLM activation into the NLA's space, where the NLA's verbalizer explains it in text.
The AR-map sends the NLA's reconstruction of a text back into the VLM's space, so an edited explanation becomes a steering direction.
Both maps are ridge regressions fitted in closed form on 12,534 region descriptions, and neither model is trained.

Project page: https://chirag-agarwall.github.io/mapnla/

## Setup

### Create the environment

The code needs Python 3.10. Create a conda environment, install the package with its pinned dependencies (`pyproject.toml`), and clone the inference code of the released NLAs:

```bash
conda create -n mapnla python=3.10 -y
conda activate mapnla
pip install -e ".[main]"
git clone https://github.com/kitft/natural_language_autoencoders external/nla
git -C external/nla checkout 1b7f13d
```

Gemma-4-12B needs a newer transformers build. Its forward passes (steps 1, 2 and 7 below) run in a second environment:

```bash
conda create -n mapnla-gemma4 python=3.12 -y
conda activate mapnla-gemma4
pip install -e ".[gemma4]"
```

### Use the environment

Activate the environment and set the paths before you run a script:

```bash
conda activate mapnla
export PYTHONPATH=$PWD/external/nla:$PYTHONPATH   # nla_inference.py of the NLA release
export HF_HOME=<cache directory>                  # model weights
export MAPNLA_OUT=<output directory>              # all outputs, default ./outputs
export HF_TOKEN=<Hugging Face token>              # Gemma models only
```

Gemma models are gated on Hugging Face. Accept their license on the model page before you set `HF_TOKEN`. The NLAs (`kitft/nla-qwen2.5-7b-L20-{av,ar}` and `kitft/nla-gemma3-12b-L32-{av,ar}`), the VLMs and `Qwen/Qwen2.5-7B-Instruct` download on first use.

Run all commands from the repository root. The scripts load every model in bf16 on one GPU.

## Explain a region of your own image

The maps are fitted on the region descriptions in `data/`, so the quickstart needs no dataset download. It takes about 15 minutes on one 24 GB GPU:

```bash
python scripts/1_text_activations.py --model qwen2.5-7b      # the descriptions, read by the NLA's model
python scripts/1_text_activations.py --model qwen2.5-vl-7b   # the same descriptions, read by the VLM
python scripts/3_fit_maps.py --model qwen2.5-vl-7b           # the AV-map and AR-map, in closed form (CPU)
python scripts/demo.py --image path/to/image.jpg --box 156 215 90 259   # box as x y width height, in pixels
```

For a box around a girl in a rainbow-colored dress, the demo prints:

```
Unaligned NLA: Mathematical exposition format with numbered definitions and symbols, describing a fictional "fashionable" function in a textbook context.  The phrase "And her dress was $f(x)=x+5$ with the remaining digits colored, and she wore a skirt colored..." suggests a specific numeric expression for the girl's clothing colors, listing her age constraints and color choices with "pink and...".  Final token "red" ends mid-expression ("35+ colored, colored pink and"), part of a parenthetical clause listing her digit choices ("skirt..."), expecting continuation like "a[nd]" or "the remaining digits" or "a[nd] a flexible number."

MapNLA: Formal product description format with a question mark and emoji, suggesting a children's clothing item description with a specific image or character.  The phrase "A little girl in a yellow dress with polka dots and pink skirt" implies a list of attributes ("Mary Jane shoes and rainbow colored"), suggesting a second item name or color detail about the girl's dress or costume.  Final token "pink rainbow" is mid-phrase in an incomplete noun phrase ("Sally wearing pink and pinky red and flannel"), strongly expecting a noun like "dress" or "top" or "s" to complete the clothing description, likely continuing the girl's accessory or color specification.
```

Without `--box` the demo explains the whole image, and `--model` selects another VLM. For a Gemma VLM, run step 1 with `--model gemma-3-12b`, the Gemma NLA's model, instead of `qwen2.5-7b`.

## Reproducing the paper

The experiments read Visual Genome v1.2 images. Set `VG_IMAGES` to the folder that holds `VG_100K/` and `VG_100K_2/`, and run step 0 (see `data/README.md`). The COCO regions use the Visual Genome copies of COCO images, so COCO needs no download.

The commands below use Qwen2.5-VL-7B. For another VLM, replace `qwen2.5-vl-7b` with `qwen2.5-vl-3b`, `qwen2.5-vl-32b`, `qwen3-vl-8b`, `gemma-3-12b`, `gemma-3-4b` or `gemma-4-12b`, and its layers with the ones in `configs/paper.yaml`.

| Step | Command |
|---|---|
| 0. Data | `python scripts/0_prepare_data.py` |
| 1. Description activations | `python scripts/1_text_activations.py --model qwen2.5-vl-7b`, and `--model qwen2.5-7b` for the NLA's model |
| 2. Region activations | `python scripts/2_region_activations.py --model qwen2.5-vl-7b --set coco`, and `--set vg_test` |
| 3. AV-map and AR-map | `python scripts/3_fit_maps.py --model qwen2.5-vl-7b` |
| 4. Explanations | `python scripts/4_explain.py --model qwen2.5-vl-7b --set coco`, and `--set coco_swap`, `--set vg_test` |
| 5. Judge | `python scripts/5_judge.py --model qwen2.5-vl-7b` |
| 6. Steering directions | `python scripts/6_directions.py --model qwen2.5-vl-7b --layer 20` |
| 7. Steered answers | `python scripts/7_steer.py --model qwen2.5-vl-7b --layer 20` |
| 8. Results | `python scripts/8_results.py` |

Steps 1, 2, 4, 6 and 7 run on a GPU, and step 3 on the CPU. Step 5 calls Claude Haiku 5.5 and needs `ANTHROPIC_API_KEY`. Step 8 writes one CSV per result to `outputs/results/`, and `report.txt` with every number. It reports each VLM that has outputs, and the means over VLMs once all of them do:

| Result | Steps | File |
|---|---|---|
| Object recognition, with the shuffled and random null maps | 1-5 | `recognition.csv` |
| Explanations after an object replacement, split by the VLM's answer | 1-4, 6-7 at the aligned layer | `replacement.csv` |
| Steering with edited explanations, against the real edit and random directions | 1-4, 6-7 at the steering layer | `steering.csv` |

The Gemma VLMs steer at an earlier layer than the one the AV-map reads. For them, also run `4_explain.py --set steer_layer`, then steps 6 and 7 at both layers. Gemma-3-12B is the Gemma NLA's own model, so it needs no AV-map. `jobs/reproduce.sh` runs every step for the seven VLMs.

Every step of Qwen2.5-VL-7B fits a 24 GB GPU. The Gemma NLA (steps 4 and 6 of the Gemma VLMs) and Gemma-3-12B need more than 24 GB, and Qwen2.5-VL-32B needs at least 80 GB. Step 7 scales its batch to the GPU's memory, and `--batch` overrides it. Activations and explanations can differ slightly between GPU types and batch sizes. In our checks on 256 COCO regions, a full rerun on another GPU type named the object within 0.4 points of the original run.

`configs/models.yaml` lists the Hugging Face id of every model, and `configs/paper.yaml` records the paper's settings: the aligned and steering layer of each VLM, the decoding lengths, the steering strengths, the ridge grids and the batch sizes.

## Repository layout

```
configs/        model ids (models.yaml) and the paper's settings (paper.yaml)
data/           index files of the regions (see data/README.md)
src/mapnla/
  models/       Qwen2.5-VL, Qwen3-VL, Gemma-3 and Gemma-4 behind one interface, and description activations
  maps.py       ridge fit, AV-map, AR-map and the null maps
  nla.py        the frozen NLA: explanations (AV) and reconstructions (AR)
  data.py       index files, images, the red box and the object replacement
  eval/         category matching, the judge, and scores
scripts/        one script per step, and demo.py
jobs/           reproduce.sh
```

## License

The code is released under the MIT license (see `LICENSE`). The NLA checkpoints and `nla_inference.py` come from the NLA release (Apache-2.0). The CHAIR synonym list comes from Rohrbach et al. (2018). Visual Genome and COCO, and the region index files built from them, remain under their own terms.
