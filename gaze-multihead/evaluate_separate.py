"""
Evaluate the separate-backbone setup: use the two-head model only for FPRT
predictions, the RR-only model for RR predictions, then check whether the
two prediction streams are decorrelated like the ground truth.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score, roc_auc_score
from torch.utils.data import DataLoader

from model import TwoHeadGazeModel, load_tokenizer
from train import EmtecDataset, collate, load_split, pick_device

SCRIPT_DIR = Path(__file__).resolve().parent
CKPT_FPRT = SCRIPT_DIR / "checkpoints" / "two_head.pt"   # use its FPRT head
CKPT_RR = SCRIPT_DIR / "checkpoints" / "rr_only.pt"      # use its RR head


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    m = TwoHeadGazeModel().to(device)
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m, ckpt["fprt_mean"], ckpt["fprt_std"]


def main() -> None:
    device = pick_device()
    print(f"device = {device}")
    fprt_model, fprt_mean, fprt_std = load_model(CKPT_FPRT, device)
    rr_model, _, _ = load_model(CKPT_RR, device)

    tokenizer = load_tokenizer()
    recs = load_split("dev")
    ds = EmtecDataset(recs, tokenizer, fprt_mean, fprt_std)
    loader = DataLoader(ds, batch_size=2, shuffle=False, collate_fn=collate)

    all_fprt_pred = []
    all_fprt_true = []
    all_rr_pred = []
    all_rr_true = []
    text_fprt_pred = []
    text_fprt_true = []
    text_rr_pred = []
    text_rr_true = []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            fprt_pred, _ = fprt_model(batch["input_ids"], batch["attention_mask"])
            _, rr_logit = rr_model(batch["input_ids"], batch["attention_mask"])
        rr_prob = torch.sigmoid(rr_logit)
        for i in range(batch["input_ids"].size(0)):
            mask = batch["valid_mask"][i]
            f_mask = mask == 1
            if f_mask.any():
                fp = fprt_pred[i][f_mask].cpu().numpy()
                ft = batch["fprt"][i][f_mask].cpu().numpy()
                all_fprt_pred.append(fp)
                all_fprt_true.append(ft)
                text_fprt_pred.append(float(fp.mean()))
                text_fprt_true.append(float(ft.mean()))
            r_mask = mask >= 1
            if r_mask.any():
                rp = rr_prob[i][r_mask].cpu().numpy()
                rt = batch["rr"][i][r_mask].cpu().numpy()
                all_rr_pred.append(rp)
                all_rr_true.append(rt)
                text_rr_pred.append(float(rp.mean()))
                text_rr_true.append(float(rt.mean()))

    fprt_pred = np.concatenate(all_fprt_pred)
    fprt_true = np.concatenate(all_fprt_true)
    rr_pred = np.concatenate(all_rr_pred)
    rr_true = np.concatenate(all_rr_true)

    fprt_r2 = r2_score(fprt_true, fprt_pred)
    fprt_pear = pearsonr(fprt_true, fprt_pred)[0]
    rr_pear = pearsonr(rr_true, rr_pred)[0]
    rr_bin = (rr_true > 0).astype(int)
    rr_auc = roc_auc_score(rr_bin, rr_pred)

    text_fprt_pred = np.array(text_fprt_pred)
    text_fprt_true = np.array(text_fprt_true)
    text_rr_pred = np.array(text_rr_pred)
    text_rr_true = np.array(text_rr_true)
    cross_text_true = pearsonr(text_fprt_true, text_rr_true)[0]
    cross_text_pred = pearsonr(text_fprt_pred, text_rr_pred)[0]
    text_fprt_pear = pearsonr(text_fprt_true, text_fprt_pred)[0]
    text_rr_pear = pearsonr(text_rr_true, text_rr_pred)[0]

    print()
    print("=== per-token (dev) ===")
    print(f"FPRT  R2={fprt_r2:+.3f}  Pearson(true,pred)={fprt_pear:+.3f}")
    print(f"RR    AUC={rr_auc:.3f}  Pearson(true,pred)={rr_pear:+.3f}")
    print()
    print("=== per-text (dev, n={}) ===".format(len(text_fprt_pred)))
    print(f"FPRT  Pearson(true,pred) = {text_fprt_pear:+.3f}")
    print(f"RR    Pearson(true,pred) = {text_rr_pear:+.3f}")
    print()
    print("=== head independence ===")
    print(f"true  FPRT x RR  per-text Pearson = {cross_text_true:+.3f}")
    print(f"pred  FPRT x RR  per-text Pearson = {cross_text_pred:+.3f}   (target: close to true)")
    print()
    print("two-head model collapse was: +0.87  (true: +0.30)")
    print(f"separate models:           {cross_text_pred:+.3f}  (true: {cross_text_true:+.3f})")


if __name__ == "__main__":
    main()
