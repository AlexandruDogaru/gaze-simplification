"""
Train the two-head GPT-2 gaze model on EMTeC.

Token-label alignment: for each text, tokenize with offsets, map each
subword to the parent word by character span, then assign the per-word
FPRT (z-scored) and RR labels to every subword of that word.

Loss = MSE(fprt) + bce_weight * BCE(rr_logit, rr).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model import TwoHeadGazeModel, load_tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
DATA_DIR = SCRIPT_DIR / "data"
CKPT_DIR = SCRIPT_DIR / "checkpoints"


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_split(name: str) -> list[dict]:
    out = []
    with open(DATA_DIR / f"{name}.jsonl") as f:
        for line in f:
            out.append(json.loads(line))
    return out


def encode_text(record: dict, tokenizer, fprt_mean: float, fprt_std: float):
    """Tokenize, align subwords to words by char offsets, build per-token labels."""
    text = " ".join(record["words"])
    fprt = record["fprt"]
    rr = record["rr"]

    # Compute char start/end of each word in the joined text.
    word_starts = []
    word_ends = []
    cursor = 0
    for i, w in enumerate(record["words"]):
        word_starts.append(cursor)
        word_ends.append(cursor + len(w))
        cursor += len(w) + 1  # space

    enc = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        truncation=True,
        max_length=1024,
    )
    input_ids = enc["input_ids"][0]
    attn = enc["attention_mask"][0]
    offsets = enc["offset_mapping"][0].tolist()

    fprt_labels = []
    rr_labels = []
    valid_mask = []  # 0 if this token has no associated word (e.g. leading bos)
    wi = 0
    n_words = len(record["words"])
    for (s, e) in offsets:
        # Advance word pointer while token starts beyond current word end.
        while wi < n_words and s >= word_ends[wi]:
            wi += 1
        if wi >= n_words or e <= word_starts[wi]:
            fprt_labels.append(0.0)
            rr_labels.append(0.0)
            valid_mask.append(0)
            continue
        f_raw = fprt[wi]
        # z-score; if the word was skipped (fprt=0), label as 0 in z-space (mean)
        # and mask out of loss to avoid teaching the head to predict 0 = mean.
        if f_raw > 0:
            f_z = (f_raw - fprt_mean) / fprt_std
            fprt_valid = 1
        else:
            f_z = 0.0
            fprt_valid = 0
        fprt_labels.append(f_z)
        rr_labels.append(rr[wi])
        # We always supervise RR (0 is meaningful: "not regressed to"), but
        # only supervise FPRT on non-skipped words.
        valid_mask.append(1 if fprt_valid else 2)
        # 1 = both losses, 2 = rr only

    return {
        "input_ids": input_ids,
        "attention_mask": attn,
        "fprt": torch.tensor(fprt_labels, dtype=torch.float32),
        "rr": torch.tensor(rr_labels, dtype=torch.float32),
        "valid_mask": torch.tensor(valid_mask, dtype=torch.int64),
    }


class EmtecDataset(Dataset):
    def __init__(self, records, tokenizer, fprt_mean, fprt_std):
        self.examples = [encode_text(r, tokenizer, fprt_mean, fprt_std) for r in records]

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.examples[i]


def collate(batch):
    maxlen = max(len(b["input_ids"]) for b in batch)
    out = {}
    pad_keys = ["input_ids", "attention_mask", "fprt", "rr", "valid_mask"]
    pad_vals = {"input_ids": 50256, "attention_mask": 0, "fprt": 0.0, "rr": 0.0, "valid_mask": 0}
    for k in pad_keys:
        rows = []
        for b in batch:
            t = b[k]
            pad = torch.full((maxlen - len(t),), pad_vals[k], dtype=t.dtype)
            rows.append(torch.cat([t, pad]))
        out[k] = torch.stack(rows)
    return out


def run_epoch(model, loader, optimizer, device, bce_weight: float, train: bool):
    if train:
        model.train()
    else:
        model.eval()
    fprt_loss_sum = 0.0
    rr_loss_sum = 0.0
    fprt_n = 0
    rr_n = 0
    bce = nn.BCEWithLogitsLoss(reduction="none")
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            fprt_pred, rr_logit = model(batch["input_ids"], batch["attention_mask"])
            # FPRT loss only on valid_mask == 1
            fprt_mask = (batch["valid_mask"] == 1).float()
            f_err = (fprt_pred - batch["fprt"]) ** 2
            fprt_loss = (f_err * fprt_mask).sum() / fprt_mask.sum().clamp(min=1.0)
            # RR loss on valid_mask >= 1
            rr_mask = (batch["valid_mask"] >= 1).float()
            r_err = bce(rr_logit, batch["rr"])
            rr_loss = (r_err * rr_mask).sum() / rr_mask.sum().clamp(min=1.0)
            loss = fprt_loss + bce_weight * rr_loss
        if train:
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        fprt_loss_sum += fprt_loss.item() * fprt_mask.sum().item()
        rr_loss_sum += rr_loss.item() * rr_mask.sum().item()
        fprt_n += fprt_mask.sum().item()
        rr_n += rr_mask.sum().item()
    return fprt_loss_sum / max(fprt_n, 1), rr_loss_sum / max(rr_n, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--bce-weight", type=float, default=1.0)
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

    best_total = math.inf
    best_state = None
    bad = 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_f, tr_r = run_epoch(model, train_loader, optimizer, device, args.bce_weight, train=True)
        dv_f, dv_r = run_epoch(model, dev_loader, optimizer, device, args.bce_weight, train=False)
        dt = time.time() - t0
        total = dv_f + args.bce_weight * dv_r
        print(f"epoch {epoch:2d} | {dt:.1f}s | train fprt={tr_f:.4f} rr={tr_r:.4f} | dev fprt={dv_f:.4f} rr={dv_r:.4f} | total={total:.4f}")
        if total < best_total - 1e-4:
            best_total = total
            best_state = deepcopy(model.state_dict())
            bad = 0
            torch.save({
                "state_dict": best_state,
                "fprt_mean": fprt_mean,
                "fprt_std": fprt_std,
                "bce_weight": args.bce_weight,
            }, CKPT_DIR / "two_head.pt")
        else:
            bad += 1
            if bad > args.patience:
                print(f"early stop at epoch {epoch}")
                break

    print(f"best dev total loss = {best_total:.4f}")
    print(f"saved to {CKPT_DIR / 'two_head.pt'}")


if __name__ == "__main__":
    main()
