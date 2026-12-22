"""Predict chips with a trained run, then score them with evaluate.py.

  python benchmark/predict.py --run runs/unet_r34/fixed/seed0 --split test
  python benchmark/predict.py --run runs/unet_r34/fixed/seed0 --split probe
  python benchmark/predict.py --run runs/unet_r34/cv3/seed0              # CV run: predicts its own test fold

Uses best.pt if present (fixed split), else last.pt. Writes one GeoTIFF per chip (uint8, class IDs 1-6,
same name as the chip) to <run>/preds/<set>/ and metrics to <run>/metrics_<set>.json.
--tta averages the 8 rotations/flips.
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import rasterio
import torch
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ChipDataset, build_model, chips  # noqa: E402


def dihedral_logits(model, x):
    out = 0
    for k in range(4):
        for flip in (False, True):
            xt = torch.rot90(x, k, (2, 3))
            xt = xt.flip(3) if flip else xt
            y = model(xt).float()
            y = y.flip(3) if flip else y
            out = out + torch.rot90(y, -k, (2, 3)).softmax(1)
    return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", help="fixed-split set: test | probe | val (CV runs ignore this)")
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--boundary-px", type=int, default=10, help="also report the boundary-tolerant score")
    ap.add_argument("--max-chips", type=int)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(f"{a.run}/config.yaml"))
    target = cfg["target"]
    role = a.split or "test"
    if target != "fixed":
        role = "test"
    ck_path = f"{a.run}/best.pt" if os.path.exists(f"{a.run}/best.pt") else f"{a.run}/last.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg["encoder_weights"] = None            # weights come from the checkpoint
    model = build_model(cfg).to(device).eval()
    model.load_state_dict(torch.load(ck_path, map_location=device, weights_only=False)["model"])

    items = chips(target, role)[: a.max_chips]
    out_dir = f"{a.run}/preds/{role}"
    os.makedirs(out_dir, exist_ok=True)
    dl = DataLoader(ChipDataset(items), a.batch_size, num_workers=2)
    amp = device.type == "cuda"
    i = 0
    for x, _ in dl:
        x = x.to(device)
        with torch.autocast(device.type, enabled=amp):
            logits = dihedral_logits(model, x) if a.tta else model(x)
        pred = (logits.argmax(1) + 1).to(torch.uint8).cpu().numpy()      # back to mask IDs 1..6
        for p in pred:
            img_p, msk_p, _ = items[i]
            with rasterio.open(msk_p) as src:
                prof = src.profile
            prof.update(dtype="uint8", count=1, nodata=None, compress="deflate")
            with rasterio.open(os.path.join(out_dir, os.path.basename(msk_p)), "w", **prof) as d:
                d.write(p, 1)
            i += 1
    print(f"Wrote {i} predictions to {out_dir} (checkpoint {os.path.basename(ck_path)})")

    if a.max_chips:
        print("--max-chips set: skipping evaluation (partial predictions)")
        return
    ev = [sys.executable, "evaluate.py", "--pred-dir", out_dir, "--boundary-px", str(a.boundary_px),
          "--out", f"{a.run}/metrics_{role}.json"]
    ev += ["--split", role] if target == "fixed" else ["--cv-fold", target[2:]]
    subprocess.run(ev, check=True)


if __name__ == "__main__":
    main()
