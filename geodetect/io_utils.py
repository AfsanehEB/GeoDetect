import os
import torch


def result_name(dataset, model, attack, kind, adaptive=None):
    return f"{dataset}_{model}_{attack}" + (f"_adaptive-{adaptive}" if adaptive else "") + f"_{kind}.pt"


def check_free(path, overwrite=False):
    if os.path.exists(path) and not overwrite:
        raise FileExistsError(f"{path} already exists; use another --output-dir or pass --overwrite")


def save_scores(path, obj, overwrite=False):
    """Never replaces an existing file unless --overwrite is given."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    check_free(path, overwrite)
    with open(path, "wb" if overwrite else "xb") as f:
        torch.save(obj, f)
    print("saved", path)
