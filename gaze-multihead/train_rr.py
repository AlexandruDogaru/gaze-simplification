"""
Train a standalone RR (regression-rate) model with its own GPT-2 backbone.

Same data, same backbone class, but only the RR head is supervised.
This isolates whether the head collapse in the two-head model was caused
by shared representations or by the underlying signal being predictable
from the same features.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from copy import deepcopy
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import TwoHeadGazeModel, load_tokenizer
from train import EmtecDataset, collate, load_split, pick_device

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
CKPT_DIR = SCRIPT_DIR / "checkpoints"


def run_epoch(model, loader, optimizer, device, train: bool):
    if train:
        model.train()
    else:
        model.eval()
    bce = nn.BCEWithLogitsLoss(reduction="none")
    loss_sum = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            _, rr_logit = model(batch["input_ids"], batch["attention_mask"])
            rr_mask = (batch["valid_mask"] >= 1).float()
            r_err = bce(rr_logit, batch["rr"])
            loss = (r_err * rr_mask).sum() / rr_mask.sum().clamp(min=1.0)
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        loss_sum += loss.item() * rr_mask.sum().item()
        n += rr_mask.sum().item()
    return loss_sum / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--patience", type=int, default=2)
    args = ap.parse_args()

    CKPT_DIR.mkdir(exist_ok=True)
    device = pick_device()
    print(f"device = {device}")

    stats = json.loads((DATA_DIR / "stats.json").read_text())
    fprt_mean = stats["fprt"]["mean_nonzero"]
    fprt_std = stats["fprt"]["std_nonzero"]

    tokenizer = load_tokenizer()
    train_recs = load_split("train")
    dev_recs = load_split("dev")
    print(f"encoding train ({len(train_recs)}) and dev ({len(dev_recs)})")
    train_ds = EmtecDataset(train_recs, tokenizer, fprt_mean, fprt_std)
    dev_ds = EmtecDataset(dev_recs, tokenizer, fprt_mean, fprt_std)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = TwoHeadGazeModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    best = math.inf
    bad = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, optimizer, device, train=True)
        dv = run_epoch(model, dev_loader, optimizer, device, train=False)
        dt = time.time() - t0
        print(f"epoch {epoch:2d} | {dt:.1f}s | train rr={tr:.4f} | dev rr={dv:.4f}")
        if dv < best - 1e-4:
            best = dv
            torch.save({
                "state_dict": deepcopy(model.state_dict()),
                "fprt_mean": fprt_mean,
                "fprt_std": fprt_std,
            }, CKPT_DIR / "rr_only.pt")
            bad = 0
        else:
            bad += 1
            if bad > args.patience:
                print(f"early stop at epoch {epoch}")
                break
    print(f"best dev rr loss = {best:.4f}")
    print(f"saved to {CKPT_DIR / 'rr_only.pt'}")


if __name__ == "__main__":
    main()
