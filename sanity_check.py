"""Sanity check for the Oman geology tiles (QEL, QFL).

Reports per tile: shapes/CRS/alignment, tags, class pixel counts and % (named via class_map.json),
per-region breakdown (halves + the QEL/QFL overlap strip), overlap mask agreement,
image band statistics, and what the image contains under mask nodata.
All reads are windowed (row strips) to keep memory low.
"""
import json
import numpy as np
import rasterio
from rasterio.windows import Window

TILES = ["QEL", "QFL"]
STRIP = 1098  # rows per read strip
CM = json.load(open("class_map.json"))
NAMES = {int(k): v["name"] for k, v in CM["classes"].items()}
NODATA = CM["ignore_index"]


def class_counts(path, win):
    """Pixel count per mask value inside a window, read in row strips."""
    counts = {}
    with rasterio.open(path) as r:
        for r0 in range(win.row_off, win.row_off + win.height, STRIP):
            h = min(STRIP, win.row_off + win.height - r0)
            a = r.read(1, window=Window(win.col_off, r0, win.width, h))
            v, c = np.unique(a, return_counts=True)
            for vi, ci in zip(v.astype(int).tolist(), c.tolist()):
                counts[vi] = counts.get(vi, 0) + ci
    return counts


def fmt_counts(counts):
    total = sum(counts.values())
    nod = counts.get(NODATA, 0)
    valid = total - nod
    lines = [f"    nodata: {nod:>11,} px ({100 * nod / total:5.2f}% of window) | valid: {valid:,} px"]
    for c in sorted(NAMES):
        n = counts.get(c, 0)
        pct = 100 * n / valid if valid else 0
        lines.append(f"    {c} {NAMES[c]:<12} {n:>11,} px  {pct:6.2f}%")
    unexpected = sorted(set(counts) - set(NAMES) - {NODATA})
    if unexpected:
        lines.append(f"    !! unexpected mask values: {unexpected}")
    return "\n".join(lines)


def main():
    meta = {}
    for name in TILES:
        with rasterio.open(f"{name}_HighRes_Image.tif") as img, rasterio.open(f"{name}_HighRes_Mask.tif") as msk:
            print(f"=== Tile {name} ===")
            print(f"  Image (bands, H, W): {img.count}, {img.height}, {img.width} | dtype: {img.dtypes[0]} | nodata: {img.nodata}")
            print(f"  Mask  (bands, H, W): {msk.count}, {msk.height}, {msk.width} | dtype: {msk.dtypes[0]} | nodata: {msk.nodata}")
            print(f"  Same shape? {img.shape == msk.shape} | Same CRS? {img.crs == msk.crs} | "
                  f"Same transform? {img.transform == msk.transform}")
            print(f"  CRS: {img.crs} | res: {img.res} | bounds: {tuple(round(b) for b in img.bounds)}")
            print(f"  Mask tags: {msk.tags()} | band 1 tags: {msk.tags(1)} | descriptions: {msk.descriptions}")
            print(f"  Image descriptions: {img.descriptions}\n")
            meta[name] = (img.bounds, img.res[0], img.height, img.width)

    # Overlap between tiles (assumes same row grid, side-by-side in x)
    (b_ee, res, H, W), (b_ef, _, _, _) = meta["QEL"], meta["QFL"]
    ov = int(round((b_ee.right - b_ef.left) / res))
    same_rows = b_ee.top == b_ef.top and b_ee.bottom == b_ef.bottom
    print(f"=== Overlap === QEL right / QFL left overlap: {ov} columns ({ov * res / 1000:.2f} km) | same row grid: {same_rows}")
    if ov > 0 and same_rows:
        diff = agree = both_valid = 0
        with rasterio.open("QEL_HighRes_Mask.tif") as a, rasterio.open("QFL_HighRes_Mask.tif") as b:
            for r0 in range(0, H, STRIP):
                h = min(STRIP, H - r0)
                ma = a.read(1, window=Window(W - ov, r0, ov, h))
                mb = b.read(1, window=Window(0, r0, ov, h))
                diff += int((ma != mb).sum())
                bv = (ma != NODATA) & (mb != NODATA)
                both_valid += int(bv.sum())
                agree += int((ma[bv] == mb[bv]).sum())
        print(f"  Mask pixels differing in overlap: {diff:,} of {ov * H:,} | "
              f"agreement where both labeled: {100 * agree / max(both_valid, 1):.3f}%")
        print("  -> the overlap strip must be counted once and never split across train/test.\n")

    half = W // 2
    regions = {
        "full": Window(0, 0, W, H),
        "top half": Window(0, 0, W, half),
        "bottom half": Window(0, half, W, H - half),
        "left half": Window(0, 0, half, H),
        "right half": Window(half, 0, W - half, H),
    }
    for name in TILES:
        rs = dict(regions)
        rs["overlap strip"] = Window(W - ov, 0, ov, H) if name == "QEL" else Window(0, 0, ov, H)
        print(f"=== Class distribution: {name} (percent of valid pixels) ===")
        for rname, win in rs.items():
            print(f"  [{rname}]")
            print(fmt_counts(class_counts(f"{name}_HighRes_Mask.tif", win)))
        print()

    # Image band stats + what the image holds under mask nodata
    for name in TILES:
        print(f"=== Image bands: {name} ===")
        with rasterio.open(f"{name}_HighRes_Image.tif") as img, rasterio.open(f"{name}_HighRes_Mask.tif") as msk:
            nb = img.count
            mn = np.full(nb, np.inf)
            mx = np.full(nb, -np.inf)
            s = np.zeros(nb)
            s2 = np.zeros(nb)
            n = 0
            zeros_all_bands = under_nod_zero = under_nod_n = 0
            for r0 in range(0, H, STRIP):
                h = min(STRIP, H - r0)
                win = Window(0, r0, W, h)
                a = img.read(window=win).reshape(nb, -1)
                m = msk.read(1, window=win).ravel()
                mn = np.minimum(mn, a.min(1))
                mx = np.maximum(mx, a.max(1))
                af = a.astype(np.float64)
                s += af.sum(1)
                s2 += (af ** 2).sum(1)
                n += a.shape[1]
                allz = (a == 0).all(0)
                zeros_all_bands += int(allz.sum())
                nd = m == NODATA
                under_nod_n += int(nd.sum())
                under_nod_zero += int(allz[nd].sum())
            mean = s / n
            std = np.sqrt(s2 / n - mean ** 2)
            for i in range(nb):
                print(f"  band {i + 1}: min {mn[i]:.0f}  max {mx[i]:.0f}  mean {mean[i]:.1f}  std {std[i]:.1f}")
            print(f"  pixels with all bands == 0: {zeros_all_bands:,}")
            if under_nod_n:
                print(f"  under mask nodata: {under_nod_n:,} px, of which all-zero image: "
                      f"{100 * under_nod_zero / under_nod_n:.1f}% (rest = real imagery, just unlabeled)\n")


if __name__ == "__main__":
    main()
