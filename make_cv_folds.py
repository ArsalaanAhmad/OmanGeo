"""Spatial K-fold cross-validation chips for the QEL + QFL tiles (complements the fixed split in make_splits.py).

The global area (QEL + QFL, overlap counted once) is cut into K vertical strips separated by BUF-px
dead zones. Chips are written once; fold k tests on strip k and trains on all other strips.
Since every strip is BUF px from its neighbours, no train chip is ever within BUF px of a test chip.
Vertical strips are used because classes 3 (Hajar) and 5 (Huqf) occur only in the north:
every strip spans all rows, so each one sees the full north-south range.

There is no val set inside a fold: use the epoch count / hyperparameters chosen on the fixed split's
val set (make_splits.py), then train each fold with that fixed schedule.

Chips include a bottom-flush row that overlaps the previous row; masks are kept full here.
evaluate.py mosaics chips by global position, so overlapping pixels are counted once.

Usage:  python make_cv_folds.py --dry-run
        python make_cv_folds.py
"""
import argparse
import csv
import json
import os

import numpy as np
import rasterio

from make_splits import (BUF, CHIP, CLASSES, GW, H, MAX_NODATA, NAMES, NCLS, load_global_mask, source)

K = 5
# chip columns per strip: 38*512 + 4*256 = 20480 <= GW. The fold 2/3 boundary (global col 11776) cuts the
# single Listwaenite outcrop: ~24k px in fold 2, ~32k px in fold 3, ~6k px lost in the gap. Each of those two
# folds can then be tested on class 2 with the other part of the outcrop in train.
STRIP_CHIPS = [8, 8, 6, 9, 7]
OUT = "dataset_cv"


def strips():
    out, x = [], 0
    for n in STRIP_CHIPS:
        out.append((x, x + n * CHIP))
        x += n * CHIP + BUF
    assert x - BUF <= GW
    return out


def layout(g):
    rows = [j * CHIP for j in range(H // CHIP)] + [H - CHIP]
    folds = {}
    for k, (x0, x1) in enumerate(strips()):
        cs = []
        for r in rows:
            for x in range(x0, x1, CHIP):
                m = g[r:r + CHIP, x:x + CHIP]
                if (m == 0).mean() <= MAX_NODATA:
                    cs.append((r, x))
        folds[k] = cs
    return folds


def verify(folds):
    for a in folds:
        for b in folds:
            if a >= b or not folds[a] or not folds[b]:
                continue
            A, B = np.array(folds[a]), np.array(folds[b])
            dx = np.maximum(B[None, :, 1] - (A[:, None, 1] + CHIP), A[:, None, 1] - (B[None, :, 1] + CHIP))
            dy = np.maximum(B[None, :, 0] - (A[:, None, 0] + CHIP), A[:, None, 0] - (B[None, :, 0] + CHIP))
            gap = np.maximum(dx, dy).min()
            assert gap >= BUF, f"strips {a},{b} closer than {BUF}"
    print(f"  all strips >= {BUF} px apart: OK")


def stats(g, folds):
    rows = []
    for k, cs in folds.items():
        cov = np.zeros(g.shape, bool)
        for r, x in cs:
            cov[r:r + CHIP, x:x + CHIP] = True
        h = np.bincount(g[cov], minlength=NCLS)
        valid = int(h[1:].sum())
        row = dict(fold=k, strip_global_cols=f"{strips()[k][0]}-{strips()[k][1] - 1}", chips=len(cs), unique_valid_px=valid)
        for c in CLASSES:
            row[f"{c}_{NAMES[c]}_px"] = int(h[c])
            row[f"{c}_{NAMES[c]}_pct"] = round(100 * h[c] / max(valid, 1), 3)
        rows.append(row)
    return rows


def write(folds):
    srcs = {t: (rasterio.open(f"{t}_HighRes_Image.tif"), rasterio.open(f"{t}_HighRes_Mask.tif")) for t in ("QEL", "QFL")}
    os.makedirs(f"{OUT}/images", exist_ok=True)
    os.makedirs(f"{OUT}/masks", exist_ok=True)
    index = []
    nb = srcs["QEL"][0].count
    for k, cs in folds.items():
        for c in cs:
            t, win = source(c)
            img, msk = srcs[t]
            a = img.read(window=win)
            m = msk.read(1, window=win).astype(np.uint8)
            name = f"{t}_r{int(win.row_off):05d}_c{int(win.col_off):05d}.tif"
            prof = dict(driver="GTiff", height=CHIP, width=CHIP, crs=img.crs, transform=img.window_transform(win),
                        compress="deflate", tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(f"{OUT}/images/{name}", "w", count=nb, dtype="uint16", predictor=2, **prof) as d:
                d.write(a)
            with rasterio.open(f"{OUT}/masks/{name}", "w", count=1, dtype="uint8", nodata=0, **prof) as d:
                d.write(m, 1)
            cnt = np.bincount(m.ravel(), minlength=NCLS)
            row = dict(fold=k, file=name, tile=t, tile_row=int(win.row_off), tile_col=int(win.col_off),
                       global_row=c[0], global_col=c[1], nodata_px=int(cnt[0]))
            row.update({f"{j}_{NAMES[j]}_px": int(cnt[j]) for j in CLASSES})
            index.append(row)
        print(f"  fold {k}: {len(cs)} chips written")
    for a, b in srcs.values():
        a.close()
        b.close()
    with open(f"{OUT}/chip_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader()
        w.writerows(index)


def figure(g, folds, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    step = 20
    fig, ax = plt.subplots(figsize=(16, 8.5))
    ax.imshow(np.ma.masked_equal(g[::step, ::step], 0), cmap=plt.get_cmap("tab10", 7), vmin=-0.5, vmax=6.5,
              interpolation="nearest")
    cols = plt.get_cmap("Set1")
    for k, cs in folds.items():
        for r, x in cs:
            ax.add_patch(Rectangle((x / step, r / step), CHIP / step, CHIP / step, fill=False, ec=cols(k), lw=0.8))
        x0, x1 = strips()[k]
        ax.text((x0 + x1) / 2 / step, -15, f"fold {k}", ha="center", color=cols(k), fontsize=12, weight="bold")
    ax.set_title(f"{K}-fold spatial CV strips ({BUF}-px gaps between strips)", pad=40)
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    g = load_global_mask()
    folds = layout(g)
    verify(folds)
    rows = stats(g, folds)
    with open(f"{OUT}/fold_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{'fold':<5}{'cols':>13}{'chips':>6}{'valid px':>13} " + " ".join(f"{NAMES[c][:9]:>9}" for c in CLASSES))
    for r in rows:
        print(f"{r['fold']:<5}{r['strip_global_cols']:>13}{r['chips']:>6}{r['unique_valid_px']:>13,} "
              + " ".join(f"{r[f'{c}_{NAMES[c]}_pct']:>8.2f}%" for c in CLASSES))
    print("Listwaenite px per fold:", {r["fold"]: r["2_Listwaenite_px"] for r in rows})
    figure(g, folds, f"{OUT}/cv_layout.png")
    json.dump(dict(K=K, buffer_px=BUF, strips=strips(), folds={k: [list(map(int, c)) for c in v] for k, v in folds.items()}),
              open(f"{OUT}/cv_layout.json", "w"))
    if not args.dry_run:
        del g
        write(folds)
        print("Done.")


if __name__ == "__main__":
    main()
