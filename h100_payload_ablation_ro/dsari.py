"""D-SARI, vendored verbatim from the paper's score_dsari.py.

Copied into this payload (rather than imported from h100_payload_v3) so the
ablation scorer is self-contained and runs on any box. The implementation is
byte-identical in behaviour to the released scorer: verified to reproduce
Table 1 on the 200-doc set (baseline 33.31 -> RGSR 33.51 with refs=v4).

D-SARI (Sun, Jin & Wan, EMNLP 2021, "Document-Level Text Simplification:
Dataset, Criteria and Baseline") adapts SARI to whole documents by adding
length penalties:

    LP1 = 1 if O >= R else exp((O - R) / O)            (output too short)
    LP2 = 1 if O <= R else exp((R - O) / max(I - R, 1)) (output too long)
    SLP = exp(-|R_S - O_S| / max(R_S, O_S))             (sentence-count gap)

    D_keep = F_keep * LP2 * SLP
    D_add  = F_add  * LP1
    D_del  = P_del  * LP2
    D-SARI = (D_keep + D_add + D_del) / 3

where I/O/R are word counts of input/output/reference and O_S/R_S sentence
counts. F_keep, P_del, F_add are the standard SARI components (Xu et al.
2016), computed over n-grams n=1..4 on the whole document, single reference.
"""
from __future__ import annotations

import math
import re
from collections import Counter


def toks(text: str) -> list[str]:
    return text.lower().split()


def ngrams(words: list[str], n: int) -> Counter:
    return Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))


def sari_components(src: list[str], out: list[str], ref: list[str]) -> tuple[float, float, float]:
    """(F_keep, P_del, F_add) averaged over n-gram orders 1..4, single ref."""
    keeps, dels, adds = [], [], []
    for n in range(1, 5):
        s, c, r = ngrams(src, n), ngrams(out, n), ngrams(ref, n)

        # KEEP: F1 over n-grams kept by the system that the reference also keeps
        kept = s & c
        kept_good = kept & r
        keepable = s & r
        p1 = sum(kept_good[g] / kept[g] for g in kept_good) / len(kept) if kept else 0.0
        r1 = sum(kept_good[g] / keepable[g] for g in kept_good) / len(keepable) if keepable else 0.0
        keeps.append(2 * p1 * r1 / (p1 + r1) if (p1 + r1) else 0.0)

        # DEL: precision over n-grams deleted by the system that the reference also deletes
        deleted = s - c
        del_good = deleted - r
        dels.append(sum(del_good[g] / deleted[g] for g in del_good) / len(deleted) if deleted else 0.0)

        # ADD: F1 over n-grams newly added by the system that appear in the reference
        added = set(c) - set(s)
        add_good = added & set(r)
        addable = set(r) - set(s)
        p3 = len(add_good) / len(added) if added else 0.0
        r3 = len(add_good) / len(addable) if addable else 0.0
        adds.append(2 * p3 * r3 / (p3 + r3) if (p3 + r3) else 0.0)

    avg = lambda v: sum(v) / len(v)
    return avg(keeps), avg(dels), avg(adds)


def sent_count(text: str) -> int:
    return max(len([s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s.strip()]), 1)


def dsari_doc(src_text: str, out_text: str, ref_text: str) -> dict:
    src, out, ref = toks(src_text), toks(out_text), toks(ref_text)
    f_keep, p_del, f_add = sari_components(src, out, ref)
    i, o, r = len(src), len(out), len(ref)
    o_s, r_s = sent_count(out_text), sent_count(ref_text)
    lp1 = 1.0 if o >= r else math.exp((o - r) / o)
    lp2 = 1.0 if o <= r else math.exp((r - o) / max(i - r, 1))
    slp = math.exp(-abs(r_s - o_s) / max(r_s, o_s))
    d_keep, d_add, d_del = f_keep * lp2 * slp, f_add * lp1, p_del * lp2
    return {
        "dsari": 100 * (d_keep + d_add + d_del) / 3,
        "sari_plain": 100 * (f_keep + p_del + f_add) / 3,
        "d_keep": 100 * d_keep, "d_del": 100 * d_del, "d_add": 100 * d_add,
        "lp1": lp1, "lp2": lp2, "slp": slp,
    }
