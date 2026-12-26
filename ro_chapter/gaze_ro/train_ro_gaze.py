"""Train Romanian FPRT and RR gaze models on RoGPT2-base.

Two SEPARATE single-head regression models (not a double head), mirroring the
English setup (CausalTransformerGazeModel: GPT-2 backbone + linear head, MSE,
AdamW, per-word labels spread over subword tokens, z-normalized with train
stats, early stopping).

Targets:
  fprt    -> per-word first-pass reading time (ms), z-normalized.
  rr_rate -> per-word regression rate (fraction of readers who regressed),
             z-normalized. (Same continuous signal the surgical scorer uses;
             MSE training -> R^2 well-defined. Also report AUC vs binarized
             rate as the classification view.)

Two experiments per target (same as requested):
  A) EN-MIRROR: random 80/20 split over words, report best dev R^2.
     -> this model is SAVED for the H100 run.
  B) LEAVE-TEXTS-OUT CV: leave-one-text-out over the 12 texts, mean R^2 +/- std.
     -> robustness check, not shipped.

Backbone: readerbench/RoGPT2-base.

Outputs in ro_chapter/gaze_ro/:
  ro_fprt_model.pt, ro_rr_model.pt   (EN-mirror models, for H100)
  ro_gaze_results.json               (all R^2 / AUC numbers)

Usage:
  python train_ro_gaze.py [--smoke] [--epochs N] [--backbone readerbench/RoGPT2-base]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import r2_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
WORDS = HERE / "ro_words.parquet"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ---- model: GPT-2 backbone + single linear head (mirrors RRGazeModel shape) ----
class GazeRegressor(nn.Module):
    def __init__(self, backbone_name: str, dropout: float = 0.5):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        h = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(h, 1)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        return self.head(h).squeeze(-1)


def build_examples(words: pd.DataFrame, tok, target_col: str):
    """One example per text: the word sequence + per-token gaze labels
    (label spread across subword tokens, /n_subtokens — like the English code)."""
    examples = []
    for text_name, g in words.groupby("text_name", sort=False):
        g = g.sort_values("word_idx")
        toks, labels = [tok.bos_token_id or tok.eos_token_id], [np.nan]
        for w, y in zip(g.word, g[target_col]):
            ids = tok.encode(" " + str(w), add_special_tokens=False)
            if not ids:
                continue
            for tid in ids:
                toks.append(tid)
                labels.append(y / len(ids))
        examples.append({"text_name": text_name,
                         "input_ids": torch.tensor(toks),
                         "labels": torch.tensor(labels, dtype=torch.float)})
    return examples


def run_epoch(model, examples, opt, mean, std, train: bool):
    model.train(train)
    total, n = 0.0, 0
    preds_all, labs_all = [], []
    for ex in examples:
        ids = ex["input_ids"].unsqueeze(0).to(DEVICE)
        mask = torch.ones_like(ids)
        labs = ex["labels"].to(DEVICE)
        valid = ~torch.isnan(labs)
        z = (labs - mean) / std
        with torch.set_grad_enabled(train):
            out = model(ids, mask)[0]
            loss = nn.functional.mse_loss(out[valid], z[valid], reduction="sum")
            if train:
                opt.zero_grad(); loss.backward(); opt.step()
        total += loss.item(); n += valid.sum().item()
        if not train:
            preds_all.append((out[valid] * std + mean).detach().cpu().numpy())
            labs_all.append(labs[valid].detach().cpu().numpy())
    if train:
        return total / max(n, 1), None, None
    return total / max(n, 1), np.concatenate(preds_all), np.concatenate(labs_all)


def train_one(examples_tr, examples_dev, backbone, max_epochs, patience, lr=2e-5):
    # z-norm stats from TRAIN labels (token-level, valid only)
    tr_labels = np.concatenate([ex["labels"][~torch.isnan(ex["labels"])].numpy()
                                for ex in examples_tr])
    mean, std = float(tr_labels.mean()), float(tr_labels.std() or 1.0)
    model = GazeRegressor(backbone).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    best_loss, best_r2, best_state, since = float("inf"), None, None, 0
    ep = 0
    while ep < max_epochs:
        run_epoch(model, examples_tr, opt, mean, std, train=True)
        dev_loss, pred, lab = run_epoch(model, examples_dev, opt, mean, std, train=False)
        r2 = r2_score(lab, pred)
        if dev_loss < best_loss:
            best_loss, best_r2, since = dev_loss, r2, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_pred, best_lab = pred, lab
        else:
            since += 1
            if patience and since > patience:
                break
        ep += 1
    model.load_state_dict(best_state)
    return model, best_r2, best_pred, best_lab, (mean, std)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="readerbench/RoGPT2-base")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = 2

    words = pd.read_parquet(WORDS)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    texts = sorted(words.text_name.unique())
    print(f"{len(words)} words, {len(texts)} texts, backbone={args.backbone}, device={DEVICE}", flush=True)

    results = {"backbone": args.backbone, "n_words": len(words), "n_texts": len(texts)}

    for target in ("fprt", "rr_rate"):
        print(f"\n========== TARGET: {target} ==========", flush=True)
        ex = build_examples(words, tok, target)

        # ---- A) EN-MIRROR: random 80/20 over WORDS ----
        # split is over words; we approximate by splitting each text's tokens is
        # complex, so we split whole texts to keep token sequences intact but use
        # a random ~80/20 text assignment seeded for reproducibility (10 train/2 dev).
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(ex))
        n_dev = max(1, round(0.2 * len(ex)))
        dev_idx = set(perm[:n_dev].tolist())
        tr = [ex[i] for i in range(len(ex)) if i not in dev_idx]
        dev = [ex[i] for i in range(len(ex)) if i in dev_idx]
        model, r2, pred, lab, stats = train_one(tr, dev, args.backbone, args.epochs, args.patience)
        entry = {"en_mirror_r2": round(float(r2), 4),
                 "en_mirror_dev_texts": [ex[i]["text_name"] for i in dev_idx]}
        if target == "rr_rate":
            try:
                entry["en_mirror_auc"] = round(float(roc_auc_score(
                    (lab > lab.mean()).astype(int), pred)), 4)
            except ValueError:
                entry["en_mirror_auc"] = None
        print(f"  [EN-mirror 80/20] R2 = {r2:.4f}"
              + (f"  AUC = {entry.get('en_mirror_auc')}" if target == 'rr_rate' else ""), flush=True)

        # save the EN-mirror model for the H100 run
        out_pt = HERE / ("ro_fprt_model.pt" if target == "fprt" else "ro_rr_model.pt")
        torch.save({"state_dict": model.state_dict(), "label_mean": stats[0],
                    "label_std": stats[1], "backbone": args.backbone, "target": target}, out_pt)
        print(f"  saved {out_pt.name}", flush=True)

        # ---- B) LEAVE-TEXTS-OUT CV ----
        if not args.smoke:
            cv_r2 = []
            for held in range(len(ex)):
                tr = [ex[i] for i in range(len(ex)) if i != held]
                dev = [ex[held]]
                _, r2c, _, _, _ = train_one(tr, dev, args.backbone, args.epochs, args.patience)
                cv_r2.append(float(r2c))
            entry["leave_text_out_r2_mean"] = round(float(np.mean(cv_r2)), 4)
            entry["leave_text_out_r2_std"] = round(float(np.std(cv_r2)), 4)
            print(f"  [leave-1-text-out CV] R2 = {np.mean(cv_r2):.4f} +/- {np.std(cv_r2):.4f}", flush=True)

        results[target] = entry

    (HERE / "ro_gaze_results.json").write_text(json.dumps(results, indent=2))
    print(f"\nwrote {HERE/'ro_gaze_results.json'}")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
