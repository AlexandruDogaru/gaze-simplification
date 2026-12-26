# Romanian gaze training data — scale caveat (READ THIS when interpreting R²)

> **Superseded by `DATASET_COMPARISON.md`** — that file has the EXACT counts
> verified against the `int_nov17/` MultiplEYE-RO experiment package (12 texts,
> 1,166 word tokens, **711 word types**), plus the obtained R²/AUC results. This
> file's numbers are correct on tokens; see the comparison doc for the
> token-vs-type distinction and the full side-by-side.


The single most important thing to understand about the Romanian FPRT/RR models:
**they are trained on far less data than the English ones, so their R² will be
lower and noisier — and that is inherent to the data, not a modeling bug.**

## What the model learns from

Both models learn a mapping `word-in-context → gaze label` (FPRT = first-pass
reading time; RR = per-word regression rate). The number of **distinct (word,
label) training items** is what limits learning — NOT the number of reader-rows.

## Romanian (this chapter)

Source: `gaze-guided-generation-own/corrected_sorted.csv` (MultiplEYE-RO).

| quantity | value |
|---|---|
| reader-word rows (raw) | **607,328** |
| participants (readers) | 95 |
| **distinct texts** | **12** (`Arg_PISACowsMilk`, `Lit_MagicMountain`, …) |
| words per text (avg) | ~97 (range 75–117) |
| **distinct words with a gaze label** | **1,166** ← the real training-set size |

The 607k rows collapse to **1,166 learnable items**: the same word read by 95
people is still one word with one *averaged* label. The 95 readers improve the
*reliability* of each label (averaging cancels per-reader noise), but add **zero
new words to learn from**. Readers buy label *quality*, not *quantity*.

After per-word aggregation: FPRT mean 172 ms (sd 64), RR-rate mean 0.265 (sd
0.097, range 0–0.85).

## English (EMTeC — what the paper trained on)

Source: EMTeC corpus (Bolliger et al. 2025, the corpus the EACL-2026 paper used;
download scripts in `gaze-guided-text-generation/emtec/`, data not vendored here).

| quantity | value |
|---|---|
| readers | 107 L1-English speakers |
| stimulus texts | ~2,800 LM-generated text segments |
| **distinct words with a gaze label** | **tens of thousands** (order 10⁴–10⁵) |

The paper's FPRT model reaches **R² = 0.355** on a held-out split with this
volume (per `gaze-guided-text-generation/CLAUDE.md`).

## The comparison, in one line

Romanian has ~**1,166** training words across **12** texts; English (EMTeC) has
**tens of thousands** across ~**2,800** texts — roughly a **40–50× difference**
in distinct training items, and ~**230×** fewer texts. With so few texts, the
model sees very little *contextual variety*, which is what a GPT-2-style model
relies on to generalize.

## Consequences (what to expect / report honestly)

1. **Lower, noisier R²** than English is expected — not a failure. A modest or
   even near-zero held-out R² on 12 texts is consistent with the data being
   tiny, not with the method being wrong.
2. **The leave-texts-out CV** (one of our two experiments) is the honest
   generalization number but will be especially noisy: each fold trains on 11
   texts and tests on 1, and 12 texts is too few for a stable estimate.
3. **The EN-mirror random-80/20-over-words split** gives the apples-to-apples
   number vs English, but is *optimistic*: words from the same 12 texts appear
   in both train and test (the model has seen the surrounding context). Same
   caveat applies to the English number, so the comparison is still fair.
4. **This is a fundamental limit of available RO eye-tracking data**, not
   something more compute or a bigger backbone fixes. The honest framing for the
   thesis: "we replicate the English gaze-model training on the available
   Romanian eye-tracking data (MultiplEYE, 12 texts), acknowledging the ~40×
   smaller training set; the cross-lingual question is whether the *method* (RR-
   guided surgical rewriting) transfers, given a necessarily weaker RO gaze
   signal."

## Why we proceed anyway

The surgical method needs a *directional* per-word RR signal (which sentences are
re-read more), not a perfectly calibrated one. Even a noisy RR model can rank
sentences usefully. The RO experiment tests whether that holds — and the R²
numbers (reported in `ro_gaze_results.json`) quantify exactly how much weaker the
RO signal is, which is itself a finding worth stating.
