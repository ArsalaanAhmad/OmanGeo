"""Train a segmentation model on the fixed split or one CV fold.

  python benchmark/train.py --config benchmark/configs/unet_r34.yaml --target fixed --seed 0
  python benchmark/train.py --config benchmark/configs/unet_r34.yaml --target cv3 --seed 0

Writes to <runs-root>/<config name>/<target>/seed<seed>/:
  config.yaml, log.csv, last.pt (every epoch; resumed automatically), best.pt (fixed target: best val mIoU)
On a CV target there is no val set: train for the configured epochs and keep last.pt
(choose epochs on the fixed split first).
Debug: --max-chips 8 --epochs 1 runs a tiny smoke test on CPU.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, WeightedRandomSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (IGNORE, NAMES, NUM_CLASSES, ChipDataset, Confusion, balanced_weights,  # noqa: E402
                    build_model, chips, run_dir, seed_everything)


def dice_loss(logits, target, eps=1.0):
    valid = (target != IGNORE).unsqueeze(1)
    prob = logits.softmax(1) * valid
    onehot = F.one_hot(target.clamp(max=NUM_CLASSES - 1), NUM_CLASSES).permute(0, 3, 1, 2) * valid
    inter = (prob * onehot).sum((0, 2, 3))
    denom = prob.sum((0, 2, 3)) + onehot.sum((0, 2, 3))
    present = onehot.sum((0, 2, 3)) > 0
    dice = (2 * inter + eps) / (denom + eps)
    return (1 - dice[present]).mean() if present.any() else logits.sum() * 0


def loss_fn(cfg):
    def f(logits, target):
        ce = F.cross_entropy(logits, target, ignore_index=IGNORE)
        return ce + dice_loss(logits, target) if cfg["loss"] == "ce_dice" else ce
    return f


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    conf = Confusion(device=device)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=amp):
            pred = model(x).argmax(1)
        conf.update(pred, y)
    return conf.miou()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--target", default="fixed", help="fixed | cv0..cv4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--epochs", type=int, help="override config")
    ap.add_argument("--batch-size", type=int, help="override config")
    ap.add_argument("--max-chips", type=int, help="debug: use only the first N chips per set")
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.config))
    cfg_name = os.path.splitext(os.path.basename(a.config))[0]
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.batch_size:
        cfg["batch_size"] = a.batch_size
    out = run_dir(a.runs_root, cfg_name, a.target, a.seed)
    os.makedirs(out, exist_ok=True)
    yaml.safe_dump(dict(cfg, target=a.target, seed=a.seed, config_name=cfg_name), open(f"{out}/config.yaml", "w"))

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(cfg.get("amp", True)) and device.type == "cuda"
    workers = a.workers if a.workers is not None else cfg.get("num_workers", 4)

    train_items = chips(a.target, "train")[: a.max_chips]
    val_items = chips(a.target, "val")[: a.max_chips] if a.target == "fixed" else []
    train_ds = ChipDataset(train_items, augment=cfg.get("augment", True))
    drop = len(train_ds) > cfg["batch_size"]          # only drop the ragged last batch if there is more than one
    if cfg.get("sampler", "uniform") == "balanced":
        w = balanced_weights(train_items)
        sampler = WeightedRandomSampler(torch.as_tensor(w), num_samples=len(train_items), replacement=True,
                                        generator=torch.Generator().manual_seed(a.seed))
        train_dl = DataLoader(train_ds, cfg["batch_size"], sampler=sampler, num_workers=workers,
                              pin_memory=True, drop_last=drop, persistent_workers=workers > 0)
    else:
        train_dl = DataLoader(train_ds, cfg["batch_size"], shuffle=True, num_workers=workers, pin_memory=True,
                              drop_last=drop, persistent_workers=workers > 0,
                              generator=torch.Generator().manual_seed(a.seed))
    val_dl = DataLoader(ChipDataset(val_items), cfg["batch_size"], num_workers=workers) if val_items else None

    model = build_model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("weight_decay", 1e-4))
    steps = cfg["epochs"] * max(len(train_dl), 1)
    warm = min(cfg.get("warmup_steps", 200), steps // 10 + 1)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, steps) / steps)))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    crit = loss_fn(cfg)

    start, best = 0, -1.0
    if os.path.exists(f"{out}/last.pt"):
        ck = torch.load(f"{out}/last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best = ck["epoch"] + 1, ck["best"]
        torch.set_rng_state(ck["rng"])
        print(f"Resumed from epoch {ck['epoch']} (best val mIoU {best:.4f})")
    if start >= cfg["epochs"]:
        print("Already finished.")
        return

    print(f"{cfg_name} | target {a.target} | seed {a.seed} | device {device} | amp {amp} | "
          f"train chips {len(train_items)} | val chips {len(val_items)} | {len(train_dl)} steps/epoch")
    log_new = not os.path.exists(f"{out}/log.csv")
    with open(f"{out}/log.csv", "a", newline="") as lf:
        log = csv.writer(lf)
        if log_new:
            log.writerow(["epoch", "train_loss", "val_mIoU", "lr", "seconds"] + [f"val_IoU_{n}" for n in NAMES])
        for ep in range(start, cfg["epochs"]):
            model.train()
            t0, tot, n = time.time(), 0.0, 0
            for x, y in train_dl:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device.type, enabled=amp):
                    loss = crit(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                tot += loss.item() * len(x); n += len(x)
            miou, ious = evaluate(model, val_dl, device, amp) if val_dl else (float("nan"), [float("nan")] * NUM_CLASSES)
            secs = time.time() - t0
            log.writerow([ep, tot / max(n, 1), miou, sched.get_last_lr()[0], round(secs, 1)] + ious)
            lf.flush()
            improved = val_dl is not None and miou > best
            if improved:
                best = miou
                torch.save({"model": model.state_dict(), "epoch": ep, "val_mIoU": miou}, f"{out}/best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "scaler": scaler.state_dict(), "epoch": ep, "best": best, "rng": torch.get_rng_state()},
                       f"{out}/last.pt")
            print(f"epoch {ep + 1}/{cfg['epochs']}  loss {tot / max(n, 1):.4f}  val mIoU {miou:.4f}"
                  f"{'  *best*' if improved else ''}  {secs:.0f}s")
    print(f"Done. Run dir: {out}")


if __name__ == "__main__":
    main()
