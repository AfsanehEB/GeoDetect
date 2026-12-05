"""Print Table 1, 2 or 3 from the files written by extract_scores.py (nothing is written).

    python evaluate.py --table 1
"""
import argparse
import os
import warnings

import torch

from geodetect.detect import adaptive_threshold_detector, lid_detector, mcm_detector, threshold_detector
from geodetect.io_utils import result_name

MODELS = ["clip_cnn", "clip_vit", "albef", "tcl"]
ATTACKS = {"clip_cnn": ["sep_uni", "co"], "clip_vit": ["sep_uni", "co"],
           "albef": ["sep_uni", "sep_multi", "co"], "tcl": ["sep_uni", "sep_multi", "co"]}


def lid_columns(table, model, attack):
    """Columns of the saved LID matrix (geodetect.models.LID_LAYERS) used for each table.
    These are the selections behind the reported numbers."""
    if model == "clip_cnn":
        return [2, 3, 5, 7, 8] if table == 2 else [1, 2, 3, 7, 8]
    if model == "clip_vit":
        return [1, 2, 3, 4, 6]
    if attack == "sep_multi":
        return [0, 2, 3, 6]
    return [0, 4, 6, 7] if table == 3 else [0, 2, 6, 7]


def load(args, dataset, model, attack, adaptive=None):
    kind = "matched_scores" if adaptive and args.adaptive_protocol == "matched" else "scores"
    path = os.path.join(args.results_dir, result_name(dataset, model, attack, kind, adaptive))
    return torch.load(path, map_location="cpu") if os.path.exists(path) else None


def line(*cells):
    print("  ".join(f"{c:<10}" if isinstance(c, str) else f"{c:>8.2f}" for c in cells))


def table1(args):
    print("Table 1 (CIFAR10)")
    line("model", "method", "attack", "AUC", "FPR95")
    for model in MODELS:
        for method in ["mcm", "lid", "knn", "mahalanobis", "kde"]:
            for attack in ATTACKS[model]:
                s = load(args, "cifar10", model, attack)
                if s is None:
                    continue
                clean, adv = s[method + "_clean"], s[method + "_adv"]
                if method == "mcm":
                    r = mcm_detector(clean, adv)
                elif method == "lid":
                    r = lid_detector(clean, adv, lid_columns(1, model, attack))
                else:
                    r = threshold_detector(clean, adv, split=method == "knn")
                line(model, method, attack, *r)


def table2(args):
    print("Table 2 (Flickr30k)")
    line("model", "method", "attack", "AUC", "FPR95")
    for model in MODELS:
        for method in ["lid", "knn"]:
            for attack in ATTACKS[model]:
                s = load(args, "flickr30k", model, attack)
                if s is None:
                    continue
                clean, adv = s[method + "_clean"], s[method + "_adv"]
                r = lid_detector(clean, adv, lid_columns(2, model, attack)) if method == "lid" else threshold_detector(clean, adv)
                line(model, method, attack, *r)


def table3(args):
    print(f"Table 3 (Flickr30k, AUC, {args.adaptive_protocol} protocol)")
    line("model", "method", "attack", "N-adap.", "Adap.")
    for method in ["knn", "lid"]:
        for model in MODELS:
            for attack in ATTACKS[model]:
                s, a = load(args, "flickr30k", model, attack), load(args, "flickr30k", model, attack, method)
                if s is None or a is None:
                    continue
                clean, adv, clean_a, adv_a = s[method + "_clean"], s[method + "_adv"], a[method + "_clean"], a[method + "_adv"]
                if method == "knn":
                    plain, adaptive = threshold_detector(clean, adv), adaptive_threshold_detector(clean, adv, clean_a, adv_a)
                else:
                    plain = lid_detector(clean, adv, lid_columns(2, model, attack))
                    adaptive = lid_detector(clean, adv, lid_columns(3, model, attack), clean_a, adv_a)
                line(model, method, attack, plain[0], adaptive[0])


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--table", type=int, choices=[1, 2, 3], required=True)
    p.add_argument("--results-dir", default="results")
    p.add_argument("--adaptive-protocol", choices=["paper", "matched"], default="paper")
    args = p.parse_args()
    {1: table1, 2: table2, 3: table3}[args.table](args)
