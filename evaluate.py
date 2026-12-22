"""Evaluate predicted class maps against the chip masks.

Predictions: one file per chip, same file name as the chip (.tif single band, or .npy), values = class IDs 1-6.
Chips are pasted onto a global canvas by their global position (from chip_index.csv), so pixels shared by
overlapping chips are scored exactly once (first chip wins).

Reports overall accuracy, per-class IoU / precision / recall / F1, and macro mIoU / macro F1.
Macro averages cover every class that occurs in the evaluated chips (a class with no labelled pixels, e.g.
Listwaenite on the fixed test split, is skipped). --exclude IDs leaves classes out of the averages.
--boundary-px r also reports a boundary-tolerant score that ignores labelled pixels within r px of a
boundary between two classes (map-derived labels are imprecise there).

Examples:
  python evaluate.py --split test --pred-dir preds/test
  python evaluate.py --split probe --pred-dir preds/probe
  python evaluate.py --cv-fold 3 --pred-dir preds/cv3 --boundary-px 10 --exclude 2   # main classes only
  python evaluate.py --split test --pred-dir dataset/test/masks    # sanity: masks as predictions -> 1.0
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import maximum_filter

from make_splits import CHIP, CLASSES, NAMES


def load_pred(path_noext):
    for ext in (".tif", ".npy"):
        p = path_noext + ext
        if os.path.exists(p):
            if ext == ".npy":
                return np.load(p)
            with rasterio.open(p) as r:
                return r.read(1)
    raise FileNotFoundError(f"no prediction for {path_noext}(.tif|.npy)")


def mosaic(rows, mask_dir, pred_dir):
    r0, c0 = rows.global_row.min(), rows.global_col.min()
    h, w = rows.global_row.max() - r0 + CHIP, rows.global_col.max() - c0 + CHIP
    lab = np.zeros((h, w), np.uint8)
    pred = np.zeros((h, w), np.uint8)
    done = np.zeros((h, w), bool)
    for _, row in rows.iterrows():
        with rasterio.open(os.path.join(mask_dir, row.file)) as r:
            m = r.read(1)
        p = load_pred(os.path.join(pred_dir, os.path.splitext(row.file)[0]))
        assert p.shape == (CHIP, CHIP), f"{row.file}: prediction shape {p.shape}"
        y, x = row.global_row - r0, row.global_col - c0
        new = ~done[y:y + CHIP, x:x + CHIP]
        lab[y:y + CHIP, x:x + CHIP][new] = m[new]
        pred[y:y + CHIP, x:x + CHIP][new] = p[new]
        done[y:y + CHIP, x:x + CHIP] |= True
    return lab, pred


def near_boundary(lab, r):
    """True where a different (non-nodata) class lies within r px (square window)."""
    present = np.zeros(lab.shape, np.uint8)
    for c in CLASSES:
        present += maximum_filter(lab == c, size=2 * r + 1).astype(np.uint8)
    return present > 1


def metrics(lab, pred, valid, exclude):
    y, p = lab[valid].astype(np.int64), pred[valid].astype(np.int64)
    n = max(CLASSES) + 1
    cm = np.bincount(y * n + np.clip(p, 0, n - 1), minlength=n * n).reshape(n, n)
    out = dict(pixels=int(valid.sum()), overall_accuracy=float(np.trace(cm[1:, 1:]) / max(cm[1:].sum(), 1)),
               per_class={})
    for c in CLASSES:
        tp = cm[c, c]
        fp = cm[:, c].sum() - tp
        fn = cm[c, :].sum() - tp
        support = int(cm[c].sum())
        if support == 0 and fp == 0:
            continue
        iou = tp / max(tp + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        out["per_class"][f"{c}_{NAMES[c]}"] = dict(support=support, iou=float(iou), precision=float(prec),
                                                   recall=float(rec), f1=float(f1))
    main = [v for k, v in out["per_class"].items() if int(k.split("_")[0]) not in exclude and v["support"] > 0]
    out["macro_mIoU"] = float(np.mean([v["iou"] for v in main])) if main else None
    out["macro_F1"] = float(np.mean([v["f1"] for v in main])) if main else None
    out["macro_classes"] = [k for k, v in out["per_class"].items() if int(k.split("_")[0]) not in exclude and v["support"] > 0]
    out["confusion_matrix_rows_true_cols_pred"] = cm.tolist()
    return out


def show(title, m):
    print(f"\n== {title} ==  pixels {m['pixels']:,} | OA {m['overall_accuracy']:.4f} | "
          f"macro mIoU {m['macro_mIoU']:.4f} | macro F1 {m['macro_F1']:.4f}  (over {len(m['macro_classes'])} classes)")
    print(f"  {'class':<16}{'support':>12}{'IoU':>8}{'prec':>8}{'rec':>8}{'F1':>8}")
    for k, v in m["per_class"].items():
        print(f"  {k:<16}{v['support']:>12,}{v['iou']:>8.4f}{v['precision']:>8.4f}{v['recall']:>8.4f}{v['f1']:>8.4f}")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--split", choices=["train", "val", "test", "probe"])
    g.add_argument("--cv-fold", type=int)
    ap.add_argument("--pred-dir", required=True)
    ap.add_argument("--exclude", type=int, nargs="*", default=[],
                    help="class IDs left out of the macro averages (default: none)")
    ap.add_argument("--boundary-px", type=int, default=0)
    ap.add_argument("--out", help="write metrics JSON here")
    a = ap.parse_args()
    if a.split:
        idx = pd.read_csv("dataset/chip_index.csv")
        rows, mask_dir, name = idx[idx.split == a.split], f"dataset/{a.split}/masks", a.split
    else:
        idx = pd.read_csv("dataset_cv/chip_index.csv")
        rows, mask_dir, name = idx[idx.fold == a.cv_fold], "dataset_cv/masks", f"cv fold {a.cv_fold}"
    assert len(rows), "no chips selected"
    lab, pred = mosaic(rows, mask_dir, a.pred_dir)
    res = dict(target=name, exclude_from_macro=a.exclude, strict=metrics(lab, pred, lab > 0, set(a.exclude)))
    show(f"{name}: strict", res["strict"])
    if a.boundary_px:
        nb = near_boundary(lab, a.boundary_px)
        v = (lab > 0) & ~nb
        res["boundary_tolerant"] = dict(boundary_px=a.boundary_px, ignored_px=int(((lab > 0) & nb).sum()),
                                        **metrics(lab, pred, v, set(a.exclude)))
        show(f"{name}: ignoring {a.boundary_px} px around class boundaries "
             f"({res['boundary_tolerant']['ignored_px']:,} px ignored)", res["boundary_tolerant"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2)
        print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
