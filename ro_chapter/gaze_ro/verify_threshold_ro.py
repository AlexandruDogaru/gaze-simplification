"""Verify the surgical MIN_RR threshold against REAL Romanian data before the
H100 run.

The surgical rewriter scores each sentence by mean-per-token RR probability
(sum of per-word predicted RR / n_tokens) and rewrites those with score >=
MIN_RR (English default 0.15). The Romanian RR model may produce a different
score range, so 0.15 could select all sentences, none, or the right fraction.

This loads the trained RO RR model (ro_rr_model.pt) and scores sentences from
real translated-Newsela Romanian articles EXACTLY as the surgical pipeline
does, then reports the per-sentence RR distribution and what each candidate
threshold would select — so we pick a Romanian MIN_RR that targets a similar
fraction of sentences as English did (~the hard tail, not everything/nothing).

Usage: python verify_threshold_ro.py [--n-articles 40]
"""
from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

HERE = Path(__file__).resolve().parent
RR_CKPT = HERE / "ro_rr_model.pt"
RO_ART = (Path(__file__).resolve().parents[2] / "translate_test/ro_all")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZȘȚĂÂÎ\"'])")


def split_sentences(text: str) -> list[str]:
    text = text.strip()
    return [s.strip() for s in _SENT.split(text) if s.strip()] if text else []


class GazeRegressor(nn.Module):
    def __init__(self, backbone_name: str, dropout: float = 0.5):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(self.dropout(out.last_hidden_state)).squeeze(-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-articles", type=int, default=40)
    args = ap.parse_args()

    ck = torch.load(RR_CKPT, map_location=DEVICE, weights_only=False)
    tok = AutoTokenizer.from_pretrained(ck["backbone"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = GazeRegressor(ck["backbone"]).to(DEVICE).eval()
    model.load_state_dict(ck["state_dict"])
    mean, std = ck["label_mean"], ck["label_std"]

    @torch.no_grad()
    def sentence_rr(sent: str) -> float:
        """mean-per-token RR prob, mirroring SurgicalRewriter.score_sentences."""
        ids = tok(re.sub(r"\s+", " ", sent).strip(), return_tensors="pt",
                  truncation=True, max_length=256).to(DEVICE)
        z = model(ids["input_ids"], ids["attention_mask"])[0]
        rr = z * std + mean                       # denormalize to RR-rate units
        return float(rr.mean().item())            # mean per token

    # score sentences from v0 (original) RO articles — the surgical input register
    slugs = sorted({Path(f).name.split(".ro.")[0]
                    for f in glob.glob(str(RO_ART / "*.ro.0.txt"))})[: args.n_articles]
    all_scores, per_article_pick = [], {t: [] for t in (0.10, 0.15, 0.20, 0.25, 0.30)}
    n_sents_total = 0
    for slug in slugs:
        text = (RO_ART / f"{slug}.ro.0.txt").read_text(encoding="utf-8")
        sents = split_sentences(text)
        if not sents:
            continue
        scores = [sentence_rr(s) for s in sents]
        all_scores.extend(scores)
        n_sents_total += len(sents)
        for thr in per_article_pick:
            frac = np.mean([s >= thr for s in scores])
            per_article_pick[thr].append(frac)

    arr = np.array(all_scores)
    print(f"=== RO per-sentence RR scores ({len(slugs)} articles, {n_sents_total} sentences) ===")
    print(f"  model: {ck['backbone']}  (RR-rate units; train label mean={mean:.3f})")
    pct = np.percentile(arr, [5, 25, 50, 75, 90, 95])
    print(f"  min={arr.min():.3f} p5={pct[0]:.3f} p25={pct[1]:.3f} median={pct[2]:.3f} "
          f"p75={pct[3]:.3f} p90={pct[4]:.3f} p95={pct[5]:.3f} max={arr.max():.3f}  mean={arr.mean():.3f}")

    print(f"\n=== what each MIN_RR threshold selects ===")
    print(f"  {'thr':>5} {'% sents >= thr':>15} {'avg % sents/article':>22}")
    for thr in sorted(per_article_pick):
        overall = 100 * np.mean(arr >= thr)
        per_art = 100 * np.mean(per_article_pick[thr])
        print(f"  {thr:>5.2f} {overall:>14.0f}% {per_art:>21.0f}%")

    # English reference: min_rr=0.15 selected the harder tail; the surgical pass
    # then clamps to floor_k=2..cap_k=5 sentences per article anyway.
    print("\n=== guidance ===")
    en_default = 0.15
    sel = 100 * np.mean(arr >= en_default)
    print(f"  English default MIN_RR={en_default}: selects {sel:.0f}% of RO sentences.")
    if sel > 80:
        print("  -> TOO LOW for RO: fires on almost everything. Raise MIN_RR.")
        rec = float(np.percentile(arr, 40))
        print(f"     Suggested RO MIN_RR ~ {rec:.2f} (p40; leaves the harder ~60% eligible, "
              f"like a selective floor).")
    elif sel < 15:
        print("  -> TOO HIGH for RO: fires on almost nothing. Lower MIN_RR.")
        rec = float(np.percentile(arr, 70))
        print(f"     Suggested RO MIN_RR ~ {rec:.2f} (p70).")
    else:
        print(f"  -> 0.15 is reasonable for RO ({sel:.0f}% eligible). The floor_k/cap_k "
              f"clamp (2..5 sentences) handles the rest, same as English.")
    print("\n  NOTE: the surgical pass always rewrites floor_k..cap_k (2..5) of the "
          "ELIGIBLE sentences, so MIN_RR mainly protects very-easy articles from "
          "being touched. Pick MIN_RR so easy RO articles have <2 eligible sentences.")


if __name__ == "__main__":
    main()
