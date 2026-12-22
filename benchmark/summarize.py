"""Collect every runs/<model>/<target>/seed<s>/metrics_<set>.json into result tables.

  python benchmark/summarize.py               # writes results/*.csv and prints markdown tables

results/all_runs.csv      one row per (model, target, set, seed)
results/fixed_test.csv    fixed split, test set: mean +- std over seeds
results/cv.csv            spatial CV: mean +- std over all fold x seed runs (each fold's test set)
Listwaenite is reported in its own columns (probe set and CV folds 2/3 are the only places it occurs).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

CM = json.load(open("class_map.json"))
CLASSES = [f"{k}_{v['name']}" for k, v in sorted(CM["classes"].items(), key=lambda kv: int(kv[0]))]


def load(runs_root):
    rows = []
    for p in glob.glob(os.path.join(runs_root, "*", "*", "seed*", "metrics_*.json")):
        parts = os.path.normpath(p).split(os.sep)
        model, target, seed = parts[-4], parts[-3], int(parts[-2][4:])
        res = json.load(open(p))
        s = res["strict"]
        row = dict(model=model, target=target, set=os.path.basename(p)[8:-5], seed=seed,
                   OA=s["overall_accuracy"], mIoU=s["macro_mIoU"], mF1=s["macro_F1"],
                   n_classes=len(s["macro_classes"]))
        if "boundary_tolerant" in res:
            row["mIoU_boundary_tol"] = res["boundary_tolerant"]["macro_mIoU"]
        for c in CLASSES:
            pc = s["per_class"].get(c)
            row[f"IoU_{c.split('_', 1)[1]}"] = pc["iou"] if pc and pc["support"] > 0 else np.nan
        for c in CLASSES:
            pc = s["per_class"].get(c)
            row[f"F1_{c.split('_', 1)[1]}"] = pc["f1"] if pc and pc["support"] > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def agg(df, by):
    num = [c for c in df.columns if c not in ("model", "target", "set", "seed", "n_classes")]
    g = df.groupby(by)[num]
    out = g.mean().round(4).astype(str) + " ± " + g.std(ddof=0).round(4).astype(str)
    out.insert(0, "runs", g.size())
    return out.reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    df = load(a.runs_root)
    if df.empty:
        print(f"No metrics found under {a.runs_root}/")
        return
    os.makedirs(a.out, exist_ok=True)
    df.sort_values(["model", "target", "set", "seed"]).to_csv(f"{a.out}/all_runs.csv", index=False)

    fixed = df[(df.target == "fixed") & (df.set == "test")]
    if len(fixed):
        t = agg(fixed, ["model"])
        t.to_csv(f"{a.out}/fixed_test.csv", index=False)
        print("\n## Fixed split, test set (mean ± std over seeds)\n")
        print(t.drop(columns=[c for c in t.columns if "Listwaenite" in c]).to_markdown(index=False))
    probe = df[(df.target == "fixed") & (df.set == "probe")]
    if len(probe):
        print("\n## Fixed split, probe set: Listwaenite IoU\n")
        print(agg(probe, ["model"])[["model", "runs", "IoU_Listwaenite"]].to_markdown(index=False))

    cv = df[df.target.str.startswith("cv")]
    if len(cv):
        folds = cv.groupby("model").target.nunique()
        t = agg(cv, ["model"])
        t.insert(2, "folds", t.model.map(folds))
        t.to_csv(f"{a.out}/cv.csv", index=False)
        print("\n## Spatial 5-fold CV (mean ± std over fold × seed runs)\n")
        print(t.to_markdown(index=False))
        per_fold = cv.groupby(["model", "target"]).mIoU.mean().unstack().round(4)
        per_fold.to_csv(f"{a.out}/cv_per_fold_mIoU.csv")
        print("\n### mIoU per fold\n")
        print(per_fold.to_markdown())
    print(f"\nWrote {a.out}/all_runs.csv and summaries")


if __name__ == "__main__":
    main()
