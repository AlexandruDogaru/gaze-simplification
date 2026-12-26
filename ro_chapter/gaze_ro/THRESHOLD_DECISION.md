# Surgical MIN_RR threshold: Romanian vs English

**Decision: the Romanian H100 run uses `MIN_RR = 0.22`, NOT the English 0.15.**
Verified against real Romanian data with `verify_threshold_ro.py` before the run.

## Why a threshold exists

The surgical rewriter scores each sentence by its **mean-per-token RR
probability** (sum of predicted per-word RR ÷ token count) and only considers
sentences with score `>= MIN_RR` for rewriting (`_pick_targets` in
`gaze/surgical.py`). This is a *floor* that protects very-easy articles from
being disturbed. (The pass then rewrites `floor_k=2 .. cap_k=5` of the eligible
sentences.)

The score's numeric range depends entirely on the RR model's output
distribution — which is **language- and model-specific**. So a threshold tuned
on the English RR model does not transfer.

## English

- RR model: GPT-2 (`rr_only.pt`), trained on EMTeC (tens of thousands of words).
- `MIN_RR = 0.15` — selected the harder tail of sentences (English RR-prob
  values spread widely enough that 0.15 is a meaningful floor).

## Romanian (measured)

`verify_threshold_ro.py` ran the trained RO RR model (`ro_rr_model.pt`,
RoGPT2-base) over **1,414 sentences from 40 real translated-Newsela RO articles**,
scoring each sentence exactly as the surgical pipeline does.

RO per-sentence RR scores are **tightly clustered** (the model's narrow output
range — a consequence of training on only 12 texts / 711 word types; it does not
spread predictions widely):

| stat | value |
|---|---|
| min | 0.125 |
| p5 | 0.188 |
| p25 | 0.209 |
| median | 0.223 |
| p75 | 0.237 |
| p90 | 0.251 |
| p95 | 0.260 |
| max | 0.305 |
| mean | 0.223 |

What each threshold selects (fraction of RO sentences eligible):

| MIN_RR | % RO sentences ≥ thr |
|---|---|
| 0.10 | 100% |
| **0.15 (English default)** | **100%  ← fires on EVERYTHING** |
| 0.20 | 86% |
| 0.22 (chosen) | ~60% (p40) |
| 0.25 | 10% |
| 0.30 | 0% |

## The finding (worth a thesis sentence)

**Porting the English `MIN_RR=0.15` to Romanian would be a bug:** it selects
100% of RO sentences, so the floor does nothing — every article (including easy
ones) would be treated as maximally hard. The RO scores only become selective in
the narrow band **0.20–0.25**.

`MIN_RR = 0.22` (the RO p40) reproduces the *intent* of the English 0.15: leave
the harder ~60% of sentences eligible while excluding the easiest, so the
floor_k/cap_k clamp picks the genuinely-hardest 2–5 per article and easy
articles can fall below the floor.

**General lesson:** the RR score distribution is language- and model-specific, so
the surgical threshold must be **recalibrated per language** — you cannot reuse
the English value. (The same logic would apply to FPRT weighting if a per-language
FPRT floor were used.)

## How to re-verify / re-tune

```
python ro_chapter/gaze_ro/verify_threshold_ro.py --n-articles 40
```
Pick MIN_RR ≈ the value where ~40–60% of sentences remain eligible (currently
0.22). If the RO RR model is retrained (more data, different backbone), RERUN
this — the right threshold moves with the model's output distribution.

Set in the bundle: `ro_chapter/h100_payload_ro/run_on_h100.sh` → `MIN_RR=0.22`.
