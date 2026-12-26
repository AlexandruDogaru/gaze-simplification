"""Romanian gaze scorer — RoGPT2-base FPRT + RR, as two separate single-head
REGRESSION models (ro_fprt_model.pt, ro_rr_model.pt).

Drop-in replacement for the English GazeScorer (same .score(texts) interface:
returns (fprt_sum, rr_sum) per text), but adapted for the Romanian models:

  - Backbone is readerbench/RoGPT2-base (not openai-community/gpt2).
  - BOTH heads are linear REGRESSION heads (trained with MSE on z-normalized
    targets). The English RR head was a logit -> sigmoid; the Romanian RR head
    regresses the rate directly, so we DO NOT apply sigmoid. We denormalize
    each head's output with its stored (label_mean, label_std) back to native
    units (FPRT ms; RR rate 0-1).
  - Each checkpoint stores {state_dict, label_mean, label_std, backbone, target}.

The surgical scorer consumes per-token RR via score(); the RR signal here is the
continuous per-word RR-rate, matching how the model was trained and how the
English RR signal is used (a continuous re-reading score, summed per sentence).
"""
from __future__ import annotations

import re
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

_BACKBONE = "readerbench/RoGPT2-base"


class _GazeRegressor(nn.Module):
    """GPT-2-style backbone + single linear head (matches train_ro_gaze.py)."""

    def __init__(self, backbone_name: str = _BACKBONE, dropout: float = 0.5):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone_name)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(self.dropout(out.last_hidden_state)).squeeze(-1)


def load_tokenizer(name: str = _BACKBONE):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


class GazeScorer:
    """Romanian FPRT + RR scorer. Same interface as the English GazeScorer."""

    def __init__(self, fprt_ckpt: Path, rr_ckpt: Path, device: torch.device):
        self.device = device
        self.tokenizer = load_tokenizer()

        self.fprt_model, self.fprt_mean, self.fprt_std = self._load(fprt_ckpt, device)
        self.rr_model, self.rr_mean, self.rr_std = self._load(rr_ckpt, device)

    @staticmethod
    def _load(ckpt: Path, device):
        state = torch.load(ckpt, map_location=device, weights_only=False)
        backbone = state.get("backbone", _BACKBONE)
        model = _GazeRegressor(backbone).to(device)
        model.load_state_dict(state["state_dict"])
        model.eval()
        return model, float(state["label_mean"]), float(state["label_std"])

    def _encode(self, texts: list[str]):
        texts = [re.sub(r"\s+", " ", t).strip() for t in texts]
        return self.tokenizer(
            texts, padding=True, truncation=True, max_length=256, return_tensors="pt"
        ).to(self.device)

    @torch.no_grad()
    def score(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (sum predicted FPRT, sum predicted RR-rate) per text.

        Scale convention — IMPORTANT, this is what keeps the FPRT beam term from
        overpowering the LM (and matches the English scorer's scale so w_fprt is
        cross-lingually comparable):

          * FPRT is returned Z-SCORED (NOT denormalized to native ms). The
            English paper FPRT model outputs a standardized value (~0), so its
            beam term `w_fprt * fprt` (w_fprt=-2) is ~O(1), comparable to
            `token_logprob` (~-24). If we denormalized RO FPRT to native ms
            (mean~127ms, sum~1500/candidate), `w_fprt=-2` would be ~125x the
            logprob and the beam collapses to gibberish/repetition (verified on
            the RO smoke). So we keep FPRT z-scored to match EN exactly.
          * RR is DENORMALIZED to native rate units, because the surgical
            scorer's MIN_RR threshold (0.22, verified on real RO data) is
            defined in native rate units. Beam search uses RR only when w_rr!=0
            (off in all current arms); surgical depends on this scale.

        No sigmoid (RR is a regressed rate, not a logit).
        """
        enc = self._encode(texts)
        mask = enc["attention_mask"].float()

        # FPRT: keep Z-SCORED (matches the English paper-FPRT scale; see above).
        fprt_z = self.fprt_model(enc["input_ids"], enc["attention_mask"])
        fprt_sum = (fprt_z * mask).sum(dim=1)

        # RR: denormalize to native rate (surgical MIN_RR=0.22 lives in this scale).
        rr_z = self.rr_model(enc["input_ids"], enc["attention_mask"])
        rr = rr_z * self.rr_std + self.rr_mean
        rr_sum = (rr * mask).sum(dim=1)

        return fprt_sum, rr_sum
