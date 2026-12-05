# GeoDetect: Geometric Adversarial Detection for VLPs

Code for **"GeoDetect: Geometric Adversarial Detection for VLPs"** ([arXiv:2607.14737](https://arxiv.org/abs/2607.14737)) by Afsaneh Hasanebrahimi, Hanxun Huang, Christopher Leckie, James Bailey and Sarah Erfani.

GeoDetect detects adversarial examples in vision-language pre-trained models from the geometry of their embeddings. It scores a query against a batch of clean references with LID, k-NN distance, Mahalanobis distance or KDE, and needs no fine-tuning of the model.

This repository covers one dataset per table:

| Table | Task | Dataset |
|---|---|---|
| 1 | zero-shot classification | CIFAR10 |
| 2 | image-text retrieval | Flickr30k |
| 3 | adaptive attacks (different-distribution) | Flickr30k |

Models: CLIP-CNN (RN50), CLIP-ViT (ViT-B/16), ALBEF and TCL. Attacks: Sep-Attack (`sep_uni`, `sep_multi`) and Co-Attack (`co`).

## Layout

```
extract_scores.py   attack + score extraction (writes one .pt file per run)
evaluate.py         detection; prints Table 1, 2 or 3
geodetect/          scores, detectors, model wrapper, data
attack/             Sep-Attack, Co-Attack, BERT-Attack, adaptive attacks
models/             CLIP, ALBEF / TCL
scripts/  slurm/    one script per table
```

## Installation

```bash
conda create -n geodetect python=3.10 -y && conda activate geodetect
pip install -r requirements.txt
```

## Data and checkpoints

| What | Where |
|---|---|
| CIFAR10 | downloaded automatically |
| Flickr30k images | `data/flickr30k-images/` ([request here](https://shannon.cs.illinois.edu/DenotationGraph/)); test annotations (ALBEF format) are in `data/flickr30k_test.json` |
| CLIP, `bert-base-uncased` | downloaded automatically |
| ALBEF / TCL, fine-tuned on Flickr30k | from the [ALBEF](https://github.com/salesforce/ALBEF) and [TCL](https://github.com/uta-smile/TCL) repositories |

```bash
export ALBEF_CKPT=/path/to/albef_flickr30k.pth
export TCL_CKPT=/path/to/tcl_flickr30k.pth
```

## Reproducing the tables

```bash
bash scripts/table1.sh clip_cnn      # or clip_vit, albef, tcl
bash scripts/table2.sh clip_cnn
bash scripts/table3.sh clip_cnn      # needs the output of table2.sh
sbatch slurm/table.slurm 1 clip_cnn  # the same, with Slurm
```

`FLICKR_ROOT`, `ANN`, `CIFAR_ROOT` and `RESULTS` override the default paths. Scores go to `results/`. An existing file is **never replaced** unless `--overwrite` is given, and `evaluate.py` writes nothing. The fused models need a GPU with about 40 GB at batch size 64.

Table 1 with CLIP-ViT and the fused models takes several hours; `--max-batches` gives a quick test.


## Acknowledgements and license

Built on [Co-Attack](https://github.com/adversarial-for-goodness/Co-Attack), [ALBEF](https://github.com/salesforce/ALBEF), [TCL](https://github.com/uta-smile/TCL) and [CLIP](https://github.com/openai/CLIP). As derived from Co-Attack, the code is released under GPL-3.0 (see `LICENSE`).

## Citation

```bibtex
@article{hasanebrahimi2026geodetect,
  title   = {GeoDetect: Geometric Adversarial Detection for VLPs},
  author  = {Hasanebrahimi, Afsaneh and Huang, Hanxun and Leckie, Christopher and Bailey, James and Erfani, Sarah},
  journal = {arXiv preprint arXiv:2607.14737},
  year    = {2026}
}
```
