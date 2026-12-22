"""Shared pieces for the benchmark: chip lists, dataset, models, metrics.

Run every benchmark script from the repository root (where class_map.json and dataset/ live).
Targets: the fixed split ("train", "val", "test", "probe" in dataset/) or a CV fold ("cv0".."cv4",
which means: test on that fold's chips, train on the other folds' chips in dataset_cv/).
"""
import json
import os
import random

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

CM = json.load(open("class_map.json"))
CLASS_IDS = sorted(int(k) for k in CM["classes"])          # 1..6 in the masks
NAMES = [CM["classes"][str(c)]["name"] for c in CLASS_IDS]
NUM_CLASSES = len(CLASS_IDS)                                # model predicts 0..5  ==  mask 1..6
IGNORE = 255                                                # mask 0 (nodata) -> 255 for the loss


# ---------------------------------------------------------------- chip lists
def chips(target, role):
    """List of (image_path, mask_path, row) for a target.

    target: 'fixed' or 'cv<k>'.  role: 'train' | 'val' | 'test' | 'probe' (fixed) or 'train' | 'test' (cv).
    """
    if target == "fixed":
        ix = pd.read_csv("dataset/chip_index.csv")
        ix = ix[ix.split == role]
        base = lambda f, kind: f"dataset/{role}/{kind}/{f}"
    else:
        k = int(target[2:])
        ix = pd.read_csv("dataset_cv/chip_index.csv")
        if role == "train":
            ix = ix[ix.fold != k]
        elif role == "test":
            ix = ix[ix.fold == k]
        else:
            raise ValueError(f"CV targets have no '{role}' set: tune on the fixed split's val, then train with a fixed schedule")
        base = lambda f, kind: f"dataset_cv/{kind}/{f}"
    # dict rows: itertuples() would rename the digit-prefixed class-count columns
    return [(base(r["file"], "images"), base(r["file"], "masks"), r) for r in ix.to_dict("records")]


def norm_stats():
    s = json.load(open("dataset/norm_stats.json"))
    return np.array(s["mean"], np.float32), np.array(s["std"], np.float32)


# ---------------------------------------------------------------- dataset
class ChipDataset(Dataset):
    """Returns (image float32 [6,H,W] z-scored with train stats, target int64 [H,W] in 0..5 or 255)."""

    def __init__(self, items, augment=False):
        self.items = items
        self.augment = augment
        self.mean, self.std = norm_stats()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        img_p, msk_p, _ = self.items[i]
        with rasterio.open(img_p) as r:
            x = r.read().astype(np.float32)
        with rasterio.open(msk_p) as r:
            m = r.read(1)
        x = (x - self.mean[:, None, None]) / self.std[:, None, None]
        y = np.where(m == 0, IGNORE, m.astype(np.int64) - 1)
        if self.augment:   # geology has no preferred orientation: all 8 dihedral transforms are valid
            k = random.randint(0, 3)
            x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (0, 1))
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))


def balanced_weights(items, power=0.5, cap=20.0):
    """Per-chip sampling weights that favour chips containing rare classes (median-frequency style).

    weight = 1 + sum_c share_of_chip_c * (median_freq / freq_c) ** power, capped.
    """
    cols = [f"{c}_{CM['classes'][str(c)]['name']}_px" for c in CLASS_IDS]
    px = np.array([[r[col] for col in cols] for _, _, r in items], dtype=np.float64)
    freq = px.sum(0) / px.sum()
    factor = (np.median(freq[freq > 0]) / np.maximum(freq, 1e-12)) ** power
    share = px / np.maximum(px.sum(1, keepdims=True), 1)
    return np.minimum(1 + (share * factor).sum(1), cap)


# ---------------------------------------------------------------- models
def build_model(cfg):
    import segmentation_models_pytorch as smp
    arch = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus, "segformer": smp.Segformer}[cfg["arch"]]
    return arch(encoder_name=cfg["encoder"], encoder_weights=cfg.get("encoder_weights"),
                in_channels=len(norm_stats()[0]), classes=NUM_CLASSES)


# ---------------------------------------------------------------- metrics
class Confusion:
    def __init__(self, n=NUM_CLASSES, device="cpu"):
        self.n = n
        self.cm = torch.zeros(n, n, dtype=torch.int64, device=device)

    def update(self, pred, target):
        v = target != IGNORE
        idx = target[v] * self.n + pred[v]
        self.cm += torch.bincount(idx, minlength=self.n * self.n).reshape(self.n, self.n)

    def miou(self):
        cm = self.cm.double()
        tp = cm.diag()
        denom = cm.sum(0) + cm.sum(1) - tp
        present = cm.sum(1) > 0
        iou = torch.where(denom > 0, tp / denom.clamp(min=1), torch.zeros_like(tp))
        return float(iou[present].mean()) if present.any() else 0.0, iou.tolist()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_dir(runs_root, cfg_name, target, seed):
    return os.path.join(runs_root, cfg_name, target, f"seed{seed}")
