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

## Reproduced results

Results from this code, next to the paper. Only settings that this release reproduces (within about 1 AUC point) are listed.

**Table 1 — CIFAR10, CLIP-CNN, Sep-Attack (AUC / FPR95)**

| Method | This code | Paper |
|---|---|---|
| MCM (baseline) | 64.35 / 82.91 | 65.47 / 82.88 |
| LID | 100.00 / 0.00 | 100 / 0 |
| k-NN | 100.00 / 0.00 | 100 / 0 |
| Mahalanobis | 100.00 / 0.00 | 100 / 0 |
| KDE | 100.00 / 0.00 | 100 / 0 |

**Table 2 — Flickr30k (AUC / FPR95)**

| Model | Attack | Method | This code | Paper |
|---|---|---|---|---|
| CLIP-CNN | Sep-uni | LID | 98.37 / 5.53 | 98.45 / 4.52 |
| CLIP-CNN | Sep-uni | k-NN | 99.99 / 0.00 | 99.99 / 0 |
| CLIP-CNN | Co-Attack | LID | 98.95 / 5.03 | 98.90 / 4.52 |
| CLIP-CNN | Co-Attack | k-NN | 99.97 / 0.00 | 99.97 / 0 |
| CLIP-ViT | Sep-uni | LID | 99.51 / 0.50 | 99.37 / 1.51 |
| CLIP-ViT | Sep-uni | k-NN | 100.00 / 0.00 | 100 / 0 |
| CLIP-ViT | Co-Attack | LID | 96.15 / 29.65 | 96.55 / 25.63 |
| CLIP-ViT | Co-Attack | k-NN | 99.64 / 1.01 | 99.59 / 0.50 |
| ALBEF | Sep-uni | LID | 95.31 / 21.24 | 94.99 / 23.83 |
| ALBEF | Sep-uni | k-NN | 99.78 / 1.01 | 99.75 / 1.05 |
| ALBEF | Sep-multi | k-NN | 55.81 / 93.47 | 54.84 / 92.46 |
| ALBEF | Co-Attack | k-NN | 99.74 / 1.01 | 99.88 / 0.50 |
| TCL | Sep-uni | k-NN | 95.94 / 26.13 | 96.10 / 19.60 |

**Table 3 — Flickr30k, adaptive attacks (AUC: non-adaptive → adaptive)**

| Model | Attack | Method | This code | Paper (adaptive) |
|---|---|---|---|---|
| CLIP-CNN | Sep-uni | k-NN | 99.99 → 68.55 | 67.82 |
| CLIP-CNN | Co-Attack | k-NN | 99.97 → 68.33 | 67.32 |
| CLIP-ViT | Sep-uni | k-NN | 100.00 → 61.26 | 61.16 |
| CLIP-ViT | Sep-uni | LID | 99.51 → 33.29 | 31.56 |
| ALBEF | Sep-uni | k-NN | 99.78 → 50.52 | 51.38 |

Attacks start from a random point, so a rerun can differ from these numbers by a small amount.

## Implementation notes

These describe what the code does where the paper leaves it open or differs.

* **LID detector.** A small MLP (24-12-6-1 units, Adam, 30 epochs) on min-max scaled LID features.
* **LID layers.** The layers used are in `evaluate.py:lid_columns`; they differ between models, attacks and tables.
* **k-NN.** k = 10 for all models. The clean counterpart of an adversarial query is in the reference batch in Tables 1 and 2; LID skips the closest reference, k-NN does not.
* **Mahalanobis / KDE.** Fitted on 80% of the clean data, evaluated on the other 20%. The KDE bandwidth is 0.05 (`--kde-bandwidth`). With the default `--class-index paper`, samples are grouped by *batch* index, as in the code behind Table 1; `--class-index label` groups them by class label.
* **MCM.** For fused models the softmax is over the prompts in the batch. The second MCM column is 1 − TPR at 5% FPR.
* **Table 3.** Loss = main − ζ·Metric with ζ = 0.1 (the summed loss, not the selective variant of the appendix). Batch t of the test set is attacked; the clean images that follow it (the last reference may be partial) are the detection reference. CLIP: batch 128, LID detector k = 100. ALBEF / TCL: batch 32, LID detector k = 20. Inside the attack, the metric is computed against the clean versions of the attacked batch, with k = 20 for LID and k = 3 for k-NN (`--attack-knn-k`). The LID detector is trained on the non-adaptive scores and tested on the adaptive ones. Two protocols are available (`--adaptive-protocol`):
  * `paper` (default): clean scores are those of the reference batch. The reference images are not mean/std-normalised, except for k-NN on fused models.
  * `matched`: reference images are normalised like the queries, and the clean queries are the unperturbed versions of the attacked images, scored against the same reference batch.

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
