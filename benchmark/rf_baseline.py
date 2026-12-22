"""Spectral-only per-pixel Random Forest baseline (no spatial context).

  python benchmark/rf_baseline.py --target fixed --seed 0            # predicts test (+ probe) and evaluates
  python benchmark/rf_baseline.py --target cv3 --seed 0

Features per pixel: the 6 bands as reflectance ((DN - 1000) / 10000) plus 5 band ratios:
  NDVI (B08,B04), B11/B12 (SWIR: carbonate/clay/Mg-OH), B04/B02 (ferric iron), (B11-B08)/(B11+B08), B12/B08.
Training pixels: up to --per-class random labelled pixels per class from the train chips, spread over every
chip that contains the class (so rare classes are fully represented).
Writes the same layout as train.py/predict.py: runs/rf/<target>/seed<s>/{config.yaml, preds/<set>/, metrics_<set>.json}.
"""
import argparse
import os
import subprocess
import sys
import time

import joblib
import numpy as np
import rasterio
import yaml
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CLASS_IDS, CM, chips, run_dir  # noqa: E402

FEATURES = ["B02", "B03", "B04", "B08", "B11", "B12", "NDVI", "B11/B12", "B04/B02", "NDSI_11_08", "B12/B08"]


def features(img):
    r = (img.astype(np.float32) - 1000.0) / 10000.0          # L2A baseline >= 04.00 offset
    b2, b3, b4, b8, b11, b12 = r
    eps = 1e-6
    f = [b2, b3, b4, b8, b11, b12,
         (b8 - b4) / (b8 + b4 + eps), b11 / (b12 + eps), b4 / (b2 + eps), (b11 - b8) / (b11 + b8 + eps), b12 / (b8 + eps)]
    return np.stack([x.ravel() for x in f], 1)


def sample(items, per_class, rng):
    cols = {c: f"{c}_{CM['classes'][str(c)]['name']}_px" for c in CLASS_IDS}
    n_chips = {c: sum(1 for *_, r in items if r[cols[c]] > 0) for c in CLASS_IDS}
    X, y = [], []
    for img_p, msk_p, r in items:
        with rasterio.open(msk_p) as m:
            mask = m.read(1).ravel()
        want = {c: int(np.ceil(per_class / n_chips[c])) for c in CLASS_IDS if r[cols[c]] > 0}
        if not want:
            continue
        with rasterio.open(img_p) as s:
            F = features(s.read())
        for c, k in want.items():
            idx = np.flatnonzero(mask == c)
            take = rng.choice(idx, min(k, len(idx)), replace=False)
            X.append(F[take]); y.append(np.full(len(take), c, np.uint8))
    return np.concatenate(X), np.concatenate(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="fixed")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--per-class", type=int, default=50000)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--max-chips", type=int, help="debug")
    ap.add_argument("--boundary-px", type=int, default=10)
    a = ap.parse_args()

    out = run_dir(a.runs_root, "rf", a.target, a.seed)
    os.makedirs(out, exist_ok=True)
    cfg = dict(arch="random_forest", features=FEATURES, per_class=a.per_class, trees=a.trees,
               target=a.target, seed=a.seed, config_name="rf")
    yaml.safe_dump(cfg, open(f"{out}/config.yaml", "w"))
    rng = np.random.default_rng(a.seed)

    t = time.time()
    X, y = sample(chips(a.target, "train")[: a.max_chips], a.per_class, rng)
    print(f"training pixels: {len(y):,} | per class: {dict(zip(*np.unique(y, return_counts=True)))}")
    rf = RandomForestClassifier(n_estimators=a.trees, min_samples_leaf=2, n_jobs=-1, random_state=a.seed)
    rf.fit(X, y)
    print(f"fit {time.time() - t:.0f}s | feature importance: "
          + ", ".join(f"{n} {v:.3f}" for n, v in sorted(zip(FEATURES, rf.feature_importances_), key=lambda z: -z[1])))
    joblib.dump(rf, f"{out}/rf.joblib", compress=3)

    roles = ["test", "probe"] if a.target == "fixed" else ["test"]
    for role in roles:
        items = chips(a.target, role)[: a.max_chips]
        pdir = f"{out}/preds/{role}"
        os.makedirs(pdir, exist_ok=True)
        t = time.time()
        for img_p, msk_p, _ in items:
            with rasterio.open(img_p) as s:
                img = s.read()
            pred = rf.predict(features(img)).reshape(img.shape[1:]).astype(np.uint8)
            with rasterio.open(msk_p) as src:
                prof = src.profile
            prof.update(dtype="uint8", count=1, nodata=None, compress="deflate")
            with rasterio.open(os.path.join(pdir, os.path.basename(msk_p)), "w", **prof) as d:
                d.write(pred, 1)
        print(f"{role}: predicted {len(items)} chips in {time.time() - t:.0f}s")
        if a.max_chips:
            continue
        ev = [sys.executable, "evaluate.py", "--pred-dir", pdir, "--boundary-px", str(a.boundary_px),
              "--out", f"{out}/metrics_{role}.json"]
        ev += ["--split", role] if a.target == "fixed" else ["--cv-fold", a.target[2:]]
        subprocess.run(ev, check=True)


if __name__ == "__main__":
    main()
