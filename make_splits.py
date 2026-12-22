"""Build a leakage-free spatial train/val/test/probe split of the QEL + QFL tiles as 512x512 GeoTIFF chips.

Layout (global pixel columns: QEL col = global col, QFL col = global col - 10002; rows are shared):
  train : QEL (all) + QFL cols 978-5361      -> global cols 0-15363
  seam  : QFL cols 5362-5617 (dropped)      -> global cols 15364-15619  (256-px dead zone)
  test  : QFL cols 5618-10979               -> global cols 15620-20981
  probe : the Listwaenite (class 2) chips at the lower-right end of its patch, ~40% of class-2 px
  val   : 3x3-chip spatial blocks inside the train area, stratified to match the train class mix
The QEL/QFL overlap (QEL cols 10002-10979 == QFL cols 0-977) is covered exactly once, inside train.
Every chip of one split is at least BUF px (Chebyshev gap) from every chip of another split.
Train chips that fall inside a buffer are shifted by BUF away from it (they may then overlap
other train chips by up to BUF px); if no shift fits they are dropped.

Usage:  python make_splits.py --dry-run   # layout, stats, figure only
        python make_splits.py             # also writes chips to dataset/
"""
import argparse
import csv
import itertools
import json
import os

import numpy as np
import rasterio
from rasterio.windows import Window

CHIP = 512
BUF = 256
H = 10980                      # tile rows/cols
QFL_OFF = 10002                 # global col of QFL col 0
GW = QFL_OFF + H                # global width = 20982
TRAIN_END = 15364              # exclusive: global cols [0, 15364) are train area
TEST_START = TRAIN_END + BUF   # 15620
MAX_NODATA = 0.5
PROBE_FRAC = 0.40
VAL_FRAC = 0.10
VAL_BLOCK = 3                  # val blocks are VAL_BLOCK x VAL_BLOCK chips
SEED = 0
OUT = "dataset"
CM = json.load(open("class_map.json"))
CLASSES = sorted(int(k) for k in CM["classes"])
NAMES = {int(k): v["name"] for k, v in CM["classes"].items()}
NCLS = max(CLASSES) + 1


def load_global_mask():
    """QEL cols 0-10979 + QFL cols 978-10979 into one (H, GW) uint8 raster."""
    g = np.zeros((H, GW), np.uint8)
    with rasterio.open("QEL_HighRes_Mask.tif") as r:
        g[:, :H] = r.read(1).astype(np.uint8)
    with rasterio.open("QFL_HighRes_Mask.tif") as r:
        g[:, H:] = r.read(1, window=Window(H - QFL_OFF, 0, GW - H, H)).astype(np.uint8)
    return g


def hist(g, c):
    r, x = c
    return np.bincount(g[r:r + CHIP, x:x + CHIP].ravel(), minlength=NCLS)


def gap(a, b):
    """Chebyshev pixel gap between two chips given as (row, col) origins; <0 means overlap."""
    dy = max(b[0] - (a[0] + CHIP), a[0] - (b[0] + CHIP))
    dx = max(b[1] - (a[1] + CHIP), a[1] - (b[1] + CHIP))
    return max(dx, dy)


def rect_gap(c, rect):
    """Gap between chip c and rect (r0, x0, r1, x1) with exclusive ends."""
    r0, x0, r1, x1 = rect
    dy = max(r0 - (c[0] + CHIP), c[0] - r1)
    dx = max(x0 - (c[1] + CHIP), c[1] - x1)
    return max(dx, dy)


def props(h):
    v = h[CLASSES].astype(float)
    return v / v.sum() if v.sum() else v


def source(c):
    """Which tile a chip is read from, and its window in that tile."""
    r, x = c
    if x + CHIP <= H:
        return "QEL", Window(x, r, CHIP, CHIP)
    assert x >= QFL_OFF
    return "QFL", Window(x - QFL_OFF, r, CHIP, CHIP)


def build_layout(g):
    nrow = H // CHIP                                        # 21
    rows = [j * CHIP for j in range(nrow)]
    grid = [(r, i * CHIP) for r in rows for i in range(TRAIN_END // CHIP) if i * CHIP + CHIP <= TRAIN_END]
    test_cols = [TEST_START + k * CHIP for k in range((GW - TEST_START) // CHIP)]
    test = [(r, x) for r in rows for x in test_cols]
    H_ = {c: hist(g, c) for c in grid + test}
    nod = lambda c: H_[c][0] / CHIP ** 2
    test = [c for c in test if nod(c) <= MAX_NODATA]

    # Probe: class-2 chips taken from the lower-right end of the patch until the share is closest to PROBE_FRAC
    c2 = sorted([c for c in grid if H_[c][2] > 0], key=lambda c: -(c[0] + c[1]))
    tot2 = sum(H_[c][2] for c in c2)
    best, acc, probe = None, 0, []
    for k, c in enumerate(c2):
        acc += H_[c][2]
        d = abs(acc / tot2 - PROBE_FRAC)
        if best is None or d < best:
            best, probe = d, c2[:k + 1]
    probe_set = set(probe)

    # Val: candidate VAL_BLOCK x VAL_BLOCK blocks on the chip grid, away from all class-2 chips (+buffer)
    gi = {c: (c[0] // CHIP, c[1] // CHIP) for c in grid}
    by_idx = {v: k for k, v in gi.items()}
    ncol = max(v[1] for v in gi.values()) + 1
    blocks = []
    for bj in range(0, nrow - VAL_BLOCK + 1, VAL_BLOCK):
        for bi in range(0, ncol - VAL_BLOCK + 1, VAL_BLOCK):
            cs = [by_idx[(bj + a, bi + b)] for a in range(VAL_BLOCK) for b in range(VAL_BLOCK)]
            rect = (cs[0][0], cs[0][1], cs[0][0] + VAL_BLOCK * CHIP, cs[0][1] + VAL_BLOCK * CHIP)
            if any(rect_gap(c, rect) < BUF for c in c2):
                continue
            cs = [c for c in cs if nod(c) <= MAX_NODATA]
            if len(cs) < VAL_BLOCK ** 2 - 1:
                continue
            blocks.append((rect, cs, sum(H_[c] for c in cs)))
    usable = [c for c in grid if nod(c) <= MAX_NODATA and c not in probe_set]
    train_p = props(sum(H_[c] for c in usable))
    n_target = VAL_FRAC * len(usable)
    k = max(1, round(n_target / VAL_BLOCK ** 2))
    rng = np.random.default_rng(SEED)
    best = None
    for _ in range(20000):
        # blocks come from a fixed VAL_BLOCK tiling: they either touch or are >= 1536 px apart,
        # so no train sliver can get trapped between two val blocks
        pick = rng.choice(len(blocks), k, replace=False)
        p = props(sum(blocks[i][2] for i in pick))
        keep = [i for i, c in enumerate(CLASSES) if c != 2]   # val intentionally holds no Listwaenite
        score = np.abs(p[keep] - train_p[keep]).sum() + 10 * (p[keep].min() == 0)
        if best is None or score < best[0]:
            best = (score, pick)
    val_blocks = [blocks[i] for i in best[1]]
    val = [c for b in val_blocks for c in b[1]]
    val_rects = [b[0] for b in val_blocks]
    probe_rects = [(c[0], c[1], c[0] + CHIP, c[1] + CHIP) for c in probe]
    forbidden = val_rects + probe_rects

    # Train: remaining grid chips; shift away from buffers when needed
    val_set = set(val)
    train, shifted, dropped = [], 0, 0
    for c in grid:
        if c in val_set or c in probe_set:
            continue
        if any(rect_gap(c, R) < 0 for R in val_rects):   # inside a val block but filtered out for nodata
            continue
        if all(rect_gap(c, R) >= BUF for R in forbidden):
            if nod(c) <= MAX_NODATA:
                train.append(c)
            continue
        placed = None
        for dy, dx in [(-BUF, 0), (BUF, 0), (0, -BUF), (0, BUF), (-BUF, -BUF), (-BUF, BUF), (BUF, -BUF), (BUF, BUF)]:
            n = (c[0] + dy, c[1] + dx)
            if not (0 <= n[0] <= H - CHIP and 0 <= n[1] and n[1] + CHIP <= TRAIN_END):
                continue
            if all(rect_gap(n, R) >= BUF for R in forbidden):
                placed = n
                break
        if placed is None:
            dropped += 1
            continue
        if placed not in H_:
            H_[placed] = hist(g, placed)
        if nod(placed) <= MAX_NODATA and placed not in train:   # two chips can shift onto the same spot
            train.append(placed)
            shifted += 1
    splits = dict(train=train, val=val, test=test, probe=probe)
    edge = add_edge_chips(splits, H_, g, forbidden)
    return splits, H_, dict(
        shifted=shifted, dropped_in_buffer=dropped, val_rects=val_rects, probe_rects=probe_rects,
        class2_total=int(tot2), val_score=float(best[0]), edge_chips=edge)


def add_edge_chips(splits, H_, g, forbidden):
    """The 512 grid leaves the last H % 512 rows (and east test cols) uncovered. Add chips flush with
    the bottom edge (and the east edge for test), overlapping the previous row/col. Only for train is
    that overlap kept as-is; write_chips() sets already-covered pixels to ignore in val/test/probe."""
    last_r, edge_r = (H // CHIP - 1) * CHIP, H - CHIP
    edge_x = GW - CHIP
    added = {}
    for s, cs in splits.items():
        new = [(edge_r, x) for r, x in cs if r == last_r]
        if s == "test":
            rows = sorted({r for r, _ in cs} | {edge_r})
            new += [(r, edge_x) for r in rows]
        keep = []
        for c in new:
            if c in cs or c in keep:
                continue
            if c not in H_:
                H_[c] = hist(g, c)
            if H_[c][0] / CHIP ** 2 > MAX_NODATA:
                continue
            if s == "train" and not all(rect_gap(c, R) >= BUF for R in forbidden):
                continue
            keep.append(c)
        cs.extend(keep)
        added[s] = len(keep)
    return added


def verify(splits):
    names = list(splits)
    for a, b in itertools.combinations(names, 2):
        A = np.array(splits[a]); B = np.array(splits[b])
        if len(A) == 0 or len(B) == 0:
            continue
        dy = np.maximum(B[None, :, 0] - (A[:, None, 0] + CHIP), A[:, None, 0] - (B[None, :, 0] + CHIP))
        dx = np.maximum(B[None, :, 1] - (A[:, None, 1] + CHIP), A[:, None, 1] - (B[None, :, 1] + CHIP))
        m = np.maximum(dx, dy).min()
        print(f"  min gap {a:>5} <-> {b:<5}: {m:>6} px  {'OK' if m >= BUF else 'FAIL'}")
        assert m >= BUF, f"{a}/{b} chips closer than {BUF} px"
    for s, cs in splits.items():
        for r, x in cs:
            assert not (x < TEST_START and x + CHIP > TRAIN_END), f"{s} chip in seam"
            if s != "test":
                assert x + CHIP <= TRAIN_END
            else:
                assert x >= TEST_START
    print("  seam QFL cols 5362-5617 untouched by any chip: OK")


def split_stats(splits, H_, g):
    rows = []
    for s, cs in splits.items():
        hsum = sum((H_[c] for c in cs), np.zeros(NCLS, np.int64))
        cov = np.zeros((H, GW), bool)
        for r, x in cs:
            cov[r:r + CHIP, x:x + CHIP] = True
        uh = np.bincount(g[cov], minlength=NCLS)
        valid = int(uh[1:].sum())
        row = dict(split=s, chips=len(cs), unique_px=int(cov.sum()), unique_valid_px=valid,
                   unique_nodata_pct=round(100 * uh[0] / max(cov.sum(), 1), 2))
        for c in CLASSES:
            row[f"{c}_{NAMES[c]}_px"] = int(uh[c])
            row[f"{c}_{NAMES[c]}_pct"] = round(100 * uh[c] / max(valid, 1), 3)
        row["chip_sum_px_incl_train_overlaps"] = int(hsum.sum())
        rows.append(row)
        del cov
    return rows


def figure(g, splits, info, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    step = 20
    fig, ax = plt.subplots(figsize=(16, 8.5))
    cmap = plt.get_cmap("tab10", 7)
    ax.imshow(np.ma.masked_equal(g[::step, ::step], 0), cmap=cmap, vmin=-0.5, vmax=6.5, interpolation="nearest")
    col = dict(train="white", val="yellow", test="red", probe="magenta")
    for s, cs in splits.items():
        for r, x in cs:
            ax.add_patch(Rectangle((x / step, r / step), CHIP / step, CHIP / step, fill=False,
                                   ec=col[s], lw=0.6 if s == "train" else 1.4))
    ax.axvspan(TRAIN_END / step, TEST_START / step, color="black", alpha=0.6)
    ax.axvline(QFL_OFF / step, color="cyan", ls="--", lw=1)
    ax.axvline(H / step, color="cyan", ls="--", lw=1)
    hs = [Rectangle((0, 0), 1, 1, fc=cmap(c), ec="none") for c in CLASSES]
    hs += [Rectangle((0, 0), 1, 1, fill=False, ec=v, lw=2) for v in col.values()]
    ax.legend(hs, [f"{c} {NAMES[c]}" for c in CLASSES] + list(col), loc="upper center", fontsize=9, ncol=10,
              bbox_to_anchor=(0.5, -0.01), frameon=False)
    ax.set_title("QEL + QFL split layout (cyan dashes = overlap strip, black = 256-px seam)")
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def write_chips(splits):
    srcs = {t: (rasterio.open(f"{t}_HighRes_Image.tif"), rasterio.open(f"{t}_HighRes_Mask.tif")) for t in ("QEL", "QFL")}
    nb = srcs["QEL"][0].count
    s1 = np.zeros(nb); s2 = np.zeros(nb); n = 0
    index = []
    for s, cs in splits.items():
        os.makedirs(f"{OUT}/{s}/images", exist_ok=True)
        os.makedirs(f"{OUT}/{s}/masks", exist_ok=True)
        # eval splits: label each pixel once (edge chips overlap the row/col before them)
        covered = np.zeros((H, GW), bool) if s != "train" else None
        for i, c in enumerate(cs):
            t, win = source(c)
            img, msk = srcs[t]
            a = img.read(window=win)
            m = msk.read(1, window=win).astype(np.uint8)
            dup_px = 0
            if covered is not None:
                cv = covered[c[0]:c[0] + CHIP, c[1]:c[1] + CHIP]
                dup_px = int(cv.sum())
                m[cv] = 0
                cv[:] = True
            tr = img.window_transform(win)
            name = f"{t}_r{int(win.row_off):05d}_c{int(win.col_off):05d}.tif"
            prof = dict(driver="GTiff", height=CHIP, width=CHIP, crs=img.crs, transform=tr,
                        compress="deflate", tiled=True, blockxsize=256, blockysize=256)
            with rasterio.open(f"{OUT}/{s}/images/{name}", "w", count=nb, dtype="uint16", predictor=2, **prof) as d:
                d.write(a)
            with rasterio.open(f"{OUT}/{s}/masks/{name}", "w", count=1, dtype="uint8", nodata=0, **prof) as d:
                d.write(m, 1)
            if s == "train":
                af = a.reshape(nb, -1).astype(np.float64)
                s1 += af.sum(1); s2 += (af ** 2).sum(1); n += af.shape[1]
            cnt = np.bincount(m.ravel(), minlength=NCLS)
            row = dict(split=s, file=name, tile=t, tile_row=int(win.row_off), tile_col=int(win.col_off),
                       global_row=c[0], global_col=c[1], ignored_as_duplicate_px=dup_px, nodata_px=int(cnt[0]))
            row.update({f"{k}_{NAMES[k]}_px": int(cnt[k]) for k in CLASSES})
            index.append(row)
            if (i + 1) % 100 == 0:
                print(f"  {s}: {i + 1}/{len(cs)}")
    for a, b in srcs.values():
        a.close(); b.close()
    mean = s1 / n
    std = np.sqrt(s2 / n - mean ** 2)
    json.dump(dict(computed_on="train chips, all pixels", mean=mean.round(3).tolist(), std=std.round(3).tolist()),
              open(f"{OUT}/norm_stats.json", "w"), indent=2)
    with open(f"{OUT}/chip_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index[0]))
        w.writeheader(); w.writerows(index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    print("Loading masks ...")
    g = load_global_mask()
    splits, H_, info = build_layout(g)
    print(f"Chips: " + ", ".join(f"{k}={len(v)}" for k, v in splits.items()))
    print(f"Train chips shifted out of buffers: {info['shifted']} | dropped (no shift fits): {info['dropped_in_buffer']}")
    print(f"Probe chips (global row, col): {splits['probe']} | val blocks: {len(info['val_rects'])} (score {info['val_score']:.3f})")
    print("Verifying gaps:")
    verify(splits)
    rows = split_stats(splits, H_, g)
    with open(f"{OUT}/split_stats.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    tot_valid = sum(r["unique_valid_px"] for r in rows)
    print(f"\n{'split':<6}{'chips':>6}{'valid px':>13}{'share':>7} " + " ".join(f"{NAMES[c][:9]:>9}" for c in CLASSES))
    for r in rows:
        print(f"{r['split']:<6}{r['chips']:>6}{r['unique_valid_px']:>13,}{100 * r['unique_valid_px'] / tot_valid:>6.1f}% "
              + " ".join(f"{r[f'{c}_{NAMES[c]}_pct']:>8.2f}%" for c in CLASSES))
    c2 = {r["split"]: r["2_Listwaenite_px"] for r in rows}
    print(f"\nListwaenite px per split: {c2} (of {info['class2_total']})")
    figure(g, splits, info, f"{OUT}/split_layout.png")
    print(f"Figure: {OUT}/split_layout.png")
    json.dump({k: [list(map(int, c)) for c in v] for k, v in splits.items()}, open(f"{OUT}/split_layout.json", "w"))
    if not args.dry_run:
        del g
        print("Writing chips ...")
        write_chips(splits)
        print("Done.")


if __name__ == "__main__":
    main()
