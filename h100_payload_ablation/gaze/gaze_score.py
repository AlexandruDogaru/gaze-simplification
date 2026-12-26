"""V3 scorer: PAPER FPRT + our RR, loaded as two separate single-head models.

Why split:
  An earlier joint two-head GPT-2 had its FPRT and RR heads collapse onto
  the same direction (predicted FPRT x RR per-text Pearson = 0.76 vs
  ground-truth 0.30). To recover the FPRT signal cleanly, v3 uses:
    - the paper's CausalTransformerGazeModel for FPRT (one head), and
    - our trained rr_only.pt -- loaded into RRGazeModel and read off the
      rr_head only (the fprt_head exists for checkpoint-load compatibility
      but is discarded at inference).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch

# Paper FPRT model lives in modeling/ at the repo root.
REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from modeling.gaze_models import CausalTransformerGazeModel  # noqa: E402

from .model import RRGazeModel, load_tokenizer


class GazeScorer:
    def __init__(self, fprt_ckpt: Path, rr_ckpt: Path, device: torch.device):
        self.device = device
        self.tokenizer = load_tokenizer()

        # Paper FPRT: GPT-2 + single gaze_head.
        self.fprt_model = CausalTransformerGazeModel.from_pretrained(
            "openai-community/gpt2"
        ).to(device)
        fprt_state = torch.load(fprt_ckpt, map_location=device, weights_only=False)
        if isinstance(fprt_state, dict) and "state_dict" in fprt_state:
            fprt_state = fprt_state["state_dict"]
        self.fprt_model.load_state_dict(fprt_state)
        self.fprt_model.eval()

        # Our RR-only.
        rr_state = torch.load(rr_ckpt, map_location=device, weights_only=False)
        if isinstance(rr_state, dict) and "state_dict" in rr_state:
            rr_state = rr_state["state_dict"]
        self.rr_model = RRGazeModel().to(device)
        self.rr_model.load_state_dict(rr_state)
        self.rr_model.eval()

    def _encode(self, texts: list[str]):
        texts = [re.sub(r"\s+", " ", t).strip() for t in texts]
        return self.tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)

    @torch.no_grad()
    def score(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Sum predicted FPRT (paper) and sum predicted RR-prob (ours).

        Returns two 1-D tensors of length len(texts).
        """
        enc = self._encode(texts)
        mask = enc["attention_mask"].float()

        fprt_out = self.fprt_model(
            enc["input_ids"], attention_mask=enc["attention_mask"]
        )
        fprt_sum = (fprt_out * mask).sum(dim=1)

        # rr_model returns (fprt_pred, rr_logit); fprt_pred from this model
        # is dead-head garbage, we deliberately discard it.
        _, rr_logit = self.rr_model(enc["input_ids"], enc["attention_mask"])
        rr_prob = torch.sigmoid(rr_logit)
        rr_sum = (rr_prob * mask).sum(dim=1)

        return fprt_sum, rr_sum
