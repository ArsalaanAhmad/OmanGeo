"""Make the README figures (run from the repository root; needs the full tiles and dataset/).

  python docs/make_readme_figures.py

docs/figures/overview.jpg      Sentinel-2 true colour and labels for the whole study area
docs/figures/sample_chips.jpg  example 512x512 chips (true colour + mask)
"""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from rasterio.enums import Resampling

CM = json.load(open("class_map.json"))
NAMES = {int(k): v["name"] for k, v in CM["classes"].items()}
# 0 = ignore, then classes 1-6
COLORS = ["#d9d9d9", "#1b7837", "#e6550d", "#3182bd", "#9e5fb0", "#8c510a", "#f2e394"]
CMAP = ListedColormap(COLORS)
QFL_OFF, DEC = 10002, 20          # global col offset of QFL; decimation for the overview


def rgb(img):
    """bands (B02,B03,B04,...) DN -> stretched true-colour float image."""
    r = (img[[2, 1, 0]].astype("float32") - 1000) / 10000
    lo, hi = np.percentile(r, [2, 98])
    return np.clip((r - lo) / (hi - lo), 0, 1).transpose(1, 2, 0)


def read_dec(path, bands):
    with rasterio.open(path) as s:
        h, w = s.height // DEC, s.width // DEC
        return s.read(bands, out_shape=(len(bands), h, w), resampling=Resampling.nearest)


def overview():
    qel_i, qfl_i = read_dec("QEL_HighRes_Image.tif", [1, 2, 3]), read_dec("QFL_HighRes_Image.tif", [1, 2, 3])
    qel_m, qfl_m = read_dec("QEL_HighRes_Mask.tif", [1])[0], read_dec("QFL_HighRes_Mask.tif", [1])[0]
    off = QFL_OFF // DEC
    W = off + qfl_i.shape[2]
    img = np.zeros((3, qel_i.shape[1], W), "uint16")
    msk = np.zeros((qel_i.shape[1], W), "uint8")
    img[:, :, off:], msk[:, off:] = qfl_i, qfl_m
    img[:, :, :qel_i.shape[2]], msk[:, :qel_i.shape[2]] = qel_i, qel_m
    fig, ax = plt.subplots(2, 1, figsize=(12, 12.4))
    ax[0].imshow(rgb(img))
    ax[0].set_title("Sentinel-2 L2A true colour (T40QEL + T40QFL, 2025-08-29)")
    ax[1].imshow(msk, cmap=CMAP, vmin=0, vmax=6, interpolation="nearest")
    ax[1].set_title("OmanGeo labels")
    for a in ax:
        a.axvline(off, color="w", lw=0.8, ls="--")
        a.set_xticks([]); a.set_yticks([])
    ax[0].text(off * 0.5, 15, "T40QEL", color="w", ha="center", va="top", fontsize=11, weight="bold")
    ax[0].text(off + (W - off) * 0.5, 15, "T40QFL", color="w", ha="center", va="top", fontsize=11, weight="bold")
    handles = [Patch(color=COLORS[i], label=f"{i} {NAMES[i]}") for i in range(1, 7)]
    handles.append(Patch(color=COLORS[0], label="0 ignore (other units, sea)"))
    ax[1].legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=10)
    fig.tight_layout()
    fig.savefig("docs/figures/overview.jpg", dpi=110, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)


def samples(n=4):
    ix = pd.read_csv("dataset/chip_index.csv")
    ix = ix[ix.split == "test"].copy()
    cls = [c for c in ix.columns if c[0].isdigit() and c.endswith("_px")]
    ix["n_cls"] = (ix[cls] > 5000).sum(axis=1)
    pick = ix.sort_values(["n_cls", "nodata_px"], ascending=[False, True]).iloc[::7].head(n)
    fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 6.6))
    for j, f in enumerate(pick.file):
        with rasterio.open(f"dataset/test/images/{f}") as s:
            im = s.read()
        with rasterio.open(f"dataset/test/masks/{f}") as s:
            m = s.read(1)
        ax[0, j].imshow(rgb(im)); ax[0, j].set_title(f, fontsize=8)
        ax[1, j].imshow(m, cmap=CMAP, vmin=0, vmax=6, interpolation="nearest")
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("image (RGB)"); ax[1, 0].set_ylabel("mask")
    fig.tight_layout()
    fig.savefig("docs/figures/sample_chips.jpg", dpi=100, bbox_inches="tight", pil_kwargs={"quality": 85})
    plt.close(fig)


if __name__ == "__main__":
    overview()
    samples()
    print("wrote docs/figures/overview.jpg, docs/figures/sample_chips.jpg")
