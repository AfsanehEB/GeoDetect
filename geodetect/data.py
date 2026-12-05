import json
import os
import re

from PIL import Image
from torch.utils.data import Dataset

CIFAR10_CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def pre_caption(caption, max_words=30):
    caption = re.sub(r"([,.'!?\"()*#:;~])", "", caption.lower()).replace("-", " ").replace("/", " ")
    caption = caption.replace("<person>", "person")
    caption = re.sub(r"\s{2,}", " ", caption).rstrip("\n").strip(" ")
    return " ".join(caption.split(" ")[:max_words])


class PairDataset(Dataset):
    """Image and its first caption (annotation format of ALBEF)."""

    def __init__(self, ann_file, transform, image_root):
        with open(ann_file) as f:
            ann = json.load(f)
        self.items = [(a["image"], pre_caption(c)) for a in ann for j, c in enumerate(a["caption"]) if j % 5 == 0]
        self.transform, self.image_root = transform, image_root

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        name, text = self.items[i]
        image = Image.open(os.path.join(self.image_root, name)).convert("RGB")
        return self.transform(image), text, i
