"""
Two-head GPT-2 gaze model.

Backbone: openai-community/gpt2 (same as paper).
Head A (fprt): linear -> 1, predicts z-scored FPRT per token.
Head B (rr):   linear -> 1, predicts logit of P(this word ever regressed to).

Token-to-word alignment: we tokenize the joined text and assign each subword
the parent word's label. Loss is averaged over non-pad positions, with
optional masking of the first subword of each word (paper convention is to
read off the last subword; here we use uniform per-token loss, then at
inference time score the last subword of the candidate word).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import GPT2Model, GPT2TokenizerFast


def load_tokenizer(name: str = "openai-community/gpt2") -> GPT2TokenizerFast:
    tok = GPT2TokenizerFast.from_pretrained(name)
    tok.pad_token = tok.eos_token
    return tok


class TwoHeadGazeModel(nn.Module):
    def __init__(self, backbone_name: str = "openai-community/gpt2", dropout: float = 0.5):
        super().__init__()
        self.backbone = GPT2Model.from_pretrained(backbone_name)
        h = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.fprt_head = nn.Linear(h, 1)
        self.rr_head = nn.Linear(h, 1)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        h = self.dropout(out.last_hidden_state)
        fprt = self.fprt_head(h).squeeze(-1)
        rr_logit = self.rr_head(h).squeeze(-1)
        return fprt, rr_logit
