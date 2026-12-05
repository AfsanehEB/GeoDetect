"""Geometric scores. Every function scores `query` against a clean `reference` batch."""
import numpy as np
import torch


def _sorted_dist(query, reference):
    q, r = torch.flatten(query, start_dim=1), torch.flatten(reference, start_dim=1)
    return torch.sort(torch.cdist(q, r, p=2, compute_mode="use_mm_for_euclid_dist_if_necessary"), dim=1)[0]


def lid_mle(query, reference, k=20):
    """MLE of Local Intrinsic Dimensionality. The closest reference is always skipped
    (the sample itself for clean queries, its clean counterpart for AEs)."""
    a = _sorted_dist(query, reference)
    return -k / torch.sum(torch.log(a[:, 1:k] / a[:, k].view(-1, 1) + 1.e-4), dim=1)


def knn_score(query, reference, k=10, query_in_reference=False):
    """Mean distance to the k nearest references (the query itself is skipped)."""
    a = _sorted_dist(query, reference)
    s = 1 if query_in_reference else 0
    return a[:, s:s + k].mean(dim=1)


def lid_features(output, reference, layers, k):
    """[batch, n_layers] matrix of layer-wise LID values (computed in float32 on CPU,
    as for the paper)."""
    return torch.stack([lid_mle(output[l].cpu().float(), reference[l].cpu().float(), k=k) for l in layers], dim=1)


class ClasswiseMahalanobis:
    """Smallest Mahalanobis distance to the class means (Lee et al., 2018)."""
    def __init__(self, feats, index):
        mean = torch.stack([feats[i].float().mean(dim=0) for i in index])
        self.mean = mean / mean.norm(dim=-1, keepdim=True)
        self.precision = torch.linalg.inv(torch.cov(feats.T.double())).float()

    def __call__(self, x):
        x = x.cpu().float()
        d = [0.5 * torch.einsum("bi,ij,bj->b", x - m, self.precision, x - m) for m in self.mean]
        return torch.stack(d, dim=1).min(dim=1)[0]


class ClasswiseKDE:
    """Negative max class log-density with a Gaussian kernel (higher = more adversarial)."""
    def __init__(self, feats, index, bandwidth):
        from sklearn.neighbors import KernelDensity
        self.kdes = [KernelDensity(kernel="gaussian", bandwidth=bandwidth).fit(feats[i].numpy()) for i in index]

    def __call__(self, x):
        x = torch.nn.functional.normalize(x.cpu().float(), dim=-1).numpy()
        return torch.from_numpy(-np.max([kde.score_samples(x) for kde in self.kdes], axis=0))
