"""Generate adversarial examples and save the scores of clean and adversarial samples.

    python extract_scores.py --dataset cifar10   --model clip_cnn --attack sep_uni
    python extract_scores.py --dataset flickr30k --model albef    --attack co --adaptive lid --checkpoint ...

One .pt file (a dict of tensors) is written per run. Existing files are never replaced
unless --overwrite is given.
"""
import argparse
import os
import random
from collections import defaultdict

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from attack import BertAttack, ImageAttacker, MultiModalAttacker
from geodetect.data import CIFAR10_CLASSES, PairDataset
from geodetect.io_utils import check_free, result_name, save_scores
from geodetect.models import LID_LAYERS, NORMALIZE, VLP
from geodetect.scores import ClasswiseKDE, ClasswiseMahalanobis, knn_score, lid_features


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["cifar10", "flickr30k"], required=True)
    p.add_argument("--model", choices=["clip_cnn", "clip_vit", "albef", "tcl"], required=True)
    p.add_argument("--attack", choices=["sep_uni", "sep_multi", "co"], required=True)
    p.add_argument("--adaptive", choices=["knn", "lid"], help="adaptive attack of Table 3 (flickr30k only)")
    p.add_argument("--adaptive-protocol", choices=["paper", "matched"], default="paper",
                   help="reference preprocessing and clean queries, see README")
    p.add_argument("--checkpoint", help="ALBEF / TCL checkpoint")
    p.add_argument("--data-root", default="data", help="CIFAR-10 root, or the folder holding flickr30k-images/")
    p.add_argument("--ann-file", default="data/flickr30k_test.json")
    p.add_argument("--output-dir", default="results")
    p.add_argument("--clip-root", default=None, help="CLIP weight cache (default ~/.cache/clip)")
    p.add_argument("--text-encoder", default="bert-base-uncased")
    p.add_argument("--download", action="store_true", help="download CIFAR-10 into --data-root")
    p.add_argument("--epsilon", type=float, default=8.0, help="in 1/255")
    p.add_argument("--num-iters", type=int, default=10)
    p.add_argument("--alpha", type=float, default=3.0)
    p.add_argument("--zeta", type=float, default=0.1)
    p.add_argument("--attack-knn-k", type=int, default=3,
                   help="neighbours in the k-NN term of the adaptive attack (3 in the code used for the paper)")
    p.add_argument("--kde-bandwidth", type=float, default=0.05)
    p.add_argument("--class-index", choices=["paper", "label"], default="paper",
                   help="how samples are grouped by class for Mahalanobis / KDE, see README")
    p.add_argument("--max-batches", type=int, help="debugging: stop after this many batches")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    if args.attack == "sep_multi" and args.model.startswith("clip"):
        p.error("sep_multi needs a fused model (albef, tcl)")
    if args.adaptive and args.dataset != "flickr30k":
        p.error("the adaptive attacks are evaluated on flickr30k")
    return args


def build_attacker(args, vlp):
    image_attacker = ImageAttacker(args.epsilon / 255.0, NORMALIZE, cls=vlp.fused, adaptive=args.adaptive,
                                   zeta=args.zeta, knn_k=args.attack_knn_k)
    text_attacker = BertAttack(vlp.ref_model, vlp.tokenizer, cls=vlp.fused)
    return MultiModalAttacker(vlp.net, image_attacker, text_attacker, vlp.tokenizer, vlp.max_length)


class Collector:
    def __init__(self):
        self.data = defaultdict(list)

    def add(self, name, clean, adv):
        self.data[name + "_clean"].append(clean.cpu())
        self.data[name + "_adv"].append(adv.cpu())

    def result(self):
        return {k: torch.cat(v) for k, v in self.data.items()}


def attack_batch(args, vlp, attacker, images, texts):
    adv, texts_adv = attacker.run(args.attack, images, texts, num_iters=args.num_iters, alpha=args.alpha)
    return NORMALIZE(adv), texts_adv


def n_batches(args, loader):
    return min(len(loader), args.max_batches or len(loader))


def extract_classification(args, vlp):
    """Table 1. LID, k-NN, MCM: whole test set. Mahalanobis, KDE: fitted on 80% of the
    clean data and scored on the remaining 20%."""
    dataset = torchvision.datasets.CIFAR10(args.data_root, train=False, download=args.download, transform=vlp.transform)
    prompts = [f"a photo of a {c}" for c in CIFAR10_CLASSES]
    attacker, out, layers = build_attacker(args, vlp), Collector(), LID_LAYERS[vlp.name]

    loader = DataLoader(dataset, batch_size=vlp.batch_size, shuffle=True, num_workers=args.num_workers)
    for i, (images, target) in enumerate(tqdm(loader, total=n_batches(args, loader), desc="LID / k-NN / MCM")):
        if images.size(0) < vlp.lid_k or i >= n_batches(args, loader):
            break
        images, texts = images.to(vlp.device), [prompts[t] for t in target]
        adv, texts_adv = attack_batch(args, vlp, attacker, images, texts)
        clean = NORMALIZE(images)
        f_adv, f_clean = vlp.features(adv, texts_adv), vlp.features(clean, texts)
        out.add("lid", lid_features(f_clean, f_clean, layers, vlp.lid_k), lid_features(f_adv, f_clean, layers, vlp.lid_k))
        out.add("knn", knn_score(f_clean["image_feat"], f_clean["image_feat"], query_in_reference=True),
                knn_score(f_adv["image_feat"], f_clean["image_feat"]))
        out.add("mcm", vlp.mcm(clean, texts, prompts), vlp.mcm(adv, texts_adv, prompts))

    n_eval = int(0.2 * len(dataset))
    fit_set, eval_set = random_split(dataset, [len(dataset) - n_eval, n_eval])
    feats, labels, batch_ids = [], [], []
    loader = DataLoader(fit_set, batch_size=128, shuffle=True, num_workers=args.num_workers)
    for i, (images, target) in enumerate(tqdm(loader, total=n_batches(args, loader), desc="fit Mahalanobis / KDE")):
        if i >= n_batches(args, loader):
            break
        feats.append(vlp.image_feat(NORMALIZE(images.to(vlp.device)), [prompts[t] for t in target]).float().cpu())
        labels.append(target)
        batch_ids.append(torch.full_like(target, i))
    feats, labels, batch_ids = torch.cat(feats), torch.cat(labels), torch.cat(batch_ids)
    if args.class_index == "paper":
        index = [batch_ids[labels == c] for c in range(len(prompts))]
    else:
        index = [torch.nonzero(labels == c).squeeze(1) for c in range(len(prompts))]
    mahalanobis = ClasswiseMahalanobis(feats, index)
    kde = ClasswiseKDE(torch.nn.functional.normalize(feats, dim=-1), index, args.kde_bandwidth)

    loader = DataLoader(eval_set, batch_size=vlp.batch_size, shuffle=True, num_workers=args.num_workers)
    for i, (images, target) in enumerate(tqdm(loader, total=n_batches(args, loader), desc="Mahalanobis / KDE")):
        if images.size(0) < vlp.lid_k or i >= n_batches(args, loader):
            break
        images, texts = images.to(vlp.device), [prompts[t] for t in target]
        adv, texts_adv = attack_batch(args, vlp, attacker, images, texts)
        f_clean, f_adv = vlp.image_feat(NORMALIZE(images), texts), vlp.image_feat(adv, texts_adv)
        out.add("mahalanobis", mahalanobis(f_clean), mahalanobis(f_adv))
        out.add("kde", kde(f_clean), kde(f_adv))
    return out.result()


def extract_retrieval(args, vlp):
    """Table 2."""
    dataset = PairDataset(args.ann_file, vlp.transform, args.data_root)
    loader = DataLoader(dataset, batch_size=vlp.batch_size, num_workers=args.num_workers)
    attacker, out, layers = build_attacker(args, vlp), Collector(), LID_LAYERS[vlp.name]
    for i, (images, texts, _) in enumerate(tqdm(loader, total=n_batches(args, loader))):
        if images.size(0) < vlp.lid_k or i >= n_batches(args, loader):
            break
        images, texts = images.to(vlp.device), list(texts)
        adv, texts_adv = attack_batch(args, vlp, attacker, images, texts)
        f_adv, f_clean = vlp.features(adv, texts_adv), vlp.features(NORMALIZE(images), texts)
        # a k-th neighbour besides the sample itself is needed, so a batch of exactly k is skipped
        if images.size(0) > vlp.lid_k:
            out.add("lid", lid_features(f_clean, f_clean, layers, vlp.lid_k), lid_features(f_adv, f_clean, layers, vlp.lid_k))
        out.add("knn", knn_score(f_clean["image_feat"], f_clean["image_feat"], query_in_reference=True),
                knn_score(f_adv["image_feat"], f_clean["image_feat"]))
    return out.result()


def extract_adaptive(args, vlp):
    """Table 3. Batch t (B_g) is attacked; the clean images that follow it in the test
    set (B_d, dataset indices (t+1)B .. (t+2)B-1, the last one may be partial) are the
    detection reference, as in the code used for the paper."""
    if vlp.fused:
        batch_size, lid_k, min_ref = 32, 20, 21
    else:
        # CLIP: LID with k=100; the original scripts skip references smaller than
        # 41 (LID) or 101 (k-NN) images
        batch_size, lid_k = 128, 100
        min_ref = 41 if args.adaptive == "lid" else 101
    dataset = PairDataset(args.ann_file, vlp.transform, args.data_root)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=args.num_workers, drop_last=True)
    attacker, out, layers = build_attacker(args, vlp), Collector(), LID_LAYERS[vlp.name]
    matched = args.adaptive_protocol == "matched"
    # preprocessing of the reference images in the code used for the paper
    raw_reference = not matched and not (vlp.fused and args.adaptive == "knn")
    for i, (images, texts, _) in enumerate(tqdm(loader)):
        if args.max_batches and i >= args.max_batches:
            break
        ref_idx = range((i + 1) * batch_size, min((i + 2) * batch_size, len(dataset)))
        if len(ref_idx) < min_ref:
            break
        ref = [dataset[j] for j in ref_idx]
        ref_images = torch.stack([r[0] for r in ref]).to(vlp.device)
        ref_texts = [r[1] for r in ref]
        images = images.to(vlp.device)
        adv, texts_adv = attack_batch(args, vlp, attacker, images, list(texts))
        f_adv = vlp.features(adv, texts_adv)
        f_ref = vlp.features(ref_images if raw_reference else NORMALIZE(ref_images), ref_texts)
        if matched:
            f_query, in_ref = vlp.features(NORMALIZE(images), list(texts)), False
        else:
            f_query, in_ref = f_ref, True
        if args.adaptive == "lid":
            out.add("lid", lid_features(f_query, f_ref, layers, lid_k), lid_features(f_adv, f_ref, layers, lid_k))
        else:
            out.add("knn", knn_score(f_query["image_feat"], f_ref["image_feat"], query_in_reference=in_ref),
                    knn_score(f_adv["image_feat"], f_ref["image_feat"]))
    return out.result()


def main():
    args = parse_args()
    kind = "scores" if not args.adaptive or args.adaptive_protocol == "paper" else "matched_scores"
    path = os.path.join(args.output_dir, result_name(args.dataset, args.model, args.attack, kind, args.adaptive))
    check_free(path, args.overwrite)   # fail before the expensive part

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    vlp = VLP(args.model, "cuda" if torch.cuda.is_available() else "cpu", args.checkpoint, args.text_encoder, args.clip_root)
    if args.dataset == "cifar10":
        result = extract_classification(args, vlp)
    elif args.adaptive:
        result = extract_adaptive(args, vlp)
    else:
        result = extract_retrieval(args, vlp)
    for k, v in result.items():
        print(f"{k:20s} {tuple(v.shape)}")
    save_scores(path, result, args.overwrite)


if __name__ == "__main__":
    main()
