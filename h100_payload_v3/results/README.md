> **Working notes from June 2026, partly superseded.** The final numbers score against
> Newsela v4 and are in `scorecard_means.csv` / `scorecard_paired.csv`. Document-level LENS
> is invalid here (512-token truncation). Some scripts, CSVs and plots named below are
> earlier variants that are not in this release.

# v3 results — arms, files, scoring conventions

## Arms

All v3 arms use Llama-3.2-3B as the base model with the same simplification prompt (target reader: 7–9 years old). Variations are in how gaze signals are applied during decoding.

| arm filename slug | short label | gaze application | notes |
|---|---|---|---|
| `llama3b-simple-baseline-wf0-wr0-gate0-beam8.jsonl` | base wf0/g0 | none — plain prompt | the naive Llama-3B baseline |
| `llama3b-simple-baseline-wf0-wr0-gate0-beam8_clean.jsonl` | base wf0/g0 (clean) | none | byte-identical to the previous file; keep one, drop the other |
| `llama3b-simple-baseline-wfm2-wr0-gate0-beam8.jsonl` | base wfm2/g0 | FPRT scoring weight only (no surgical rewriter, no gate) | underperforms the plain baseline on every metric — ablation showing FPRT-on-scoring alone is harmful |
| `llama3b-simple-surgical-draft_wf0-wr0-gate0_surg-window1-tf0.2-fk2-ck5-mr0.15-it1-beam8.jsonl` | surg wf0/g0 | surgical rewriter, no FPRT scoring, no gate | aggressive-simplification arm |
| `llama3b-simple-surgical-draft_wfm2-wr0-gate1_surg-window1-tf0.2-fk2-ck5-mr0.15-it1-beam8.jsonl` | surg wfm2/g1 | full pipeline: surgical + FPRT scoring + entropy gate | does not beat surg-only on most metrics |
| `llama3b-presurgical-pre-window1-tf0.2-fk2-ck8-mr0.15-it1_phase2_minimal-wfm2-wr0-gate1-beam8.jsonl` | pre wfm2/g1 | pre-editing pass before generation (phase2_minimal) | high-fidelity arm: best BERTScore + SARI of the v3 arms, low simplification |

200 Newsela articles per arm.

## Upper-bound baseline: Nemotron-Ultra

- **Model**: `nemotron-3-ultra:cloud` (Nemotron-Ultra, ~550B) called through Ollama Cloud (`nemotron_client.py:13`).
- **Prompt**: same target reader (7–9 years old) — see `nemotron_client.py:15`.
- **Outputs**: `simplification_eval_nemotron/outputs/generated/<slug>.en.nemotron.txt` (828 articles; we score the 200 that overlap with the v3 slug set).
- **Role here**: frontier-model **upper bound**, not a competitor. v3 arms are at the 3B scale; Nemotron sets the ceiling for what a much larger model achieves on the same prompt and articles.

## Scoring scripts

| script | what it produces |
|---|---|
| `score_lgbm.py` | `lgbm_grades.csv` — ReaderBench LGBM reading-grade prediction per output (ref-independent) |
| `score_sari_lens.py` | `sari_lens.csv` — SARI + LENS for v3 arms, **strategy A** (closest-2 refs) |
| `score_sari_lens_fixedv2v3.py` | `sari_lens_fixedv2v3.csv` — same metrics, **strategy B** (fixed v2+v3 refs) |
| `score_nemotron_on_v3_slugs.py` | `nemotron_lgbm_grades.csv`, `nemotron_sari_lens.csv` — Nemotron, strategy A |
| `score_nemotron_fixedv2v3.py` | `nemotron_sari_lens_fixedv2v3.csv` — Nemotron, strategy B |
| `score_bertscore_vs_source.py` | `bertscore_vs_source.csv` — BERTScore F1 of output vs v0 source (meaning preservation) for all arms + Nemotron |

## SARI / LENS reference choice

Newsela articles ship in 5 versions: v0 (original, ~grade 12) and v1–v4 (progressively simpler). SARI and LENS require references; the choice of which references to use materially changes the scores.

We report **both** of the following strategies, in separate CSVs and separate plots (no `_fixedv2v3` suffix vs. `_fixedv2v3` suffix):

### Strategy A — closest-2 (`sari_lens.csv`, `nemotron_sari_lens.csv`)
For each output, pick the 2 references whose human-rated grade level is closest to the LGBM-predicted grade of the output. Inherited from the Nemotron evaluation convention (`simplification_eval_nemotron/phase2_score.py`).

- Pro: adapts to where each system's outputs actually land.
- Con: introduces a **per-arm selection bias**. Nemotron simplifies hard → gets compared to v3+v4 (easy). v3 baselines undershoot → get compared to v1+v2 (still hard). The same arm is judged against different yardsticks.

### Strategy B — fixed v2+v3 (`sari_lens_fixedv2v3.csv`, `nemotron_sari_lens_fixedv2v3.csv`)
Always score against Newsela v2 (≈grade 6–8) and v3 (≈grade 4–6), regardless of where the output lands. v2+v3 brackets the 7–9-year-old target the prompt specifies, so every arm is judged against the reading level the prompt actually requested.

- Pro: removes the selection-bias confound. Apples-to-apples across arms.
- Con: penalizes arms whose outputs are far from the v2+v3 grade range.

### Which to read in the thesis

Use **strategy B as the primary numbers** (it's the fair comparison). Report strategy A as a robustness check — the LENS ranking is identical across both strategies, which is a stability claim worth making.

LGBM grade and BERTScore-vs-source are ref-independent, so they are the same under both strategies.

## Plots

Strategy-A plots (no suffix) and strategy-B plots (`_fixedv2v3` suffix) coexist in this directory.

Per-arm boxplots: `boxplot_{sari,lens,lgbm_delta,lgbm_gen}.png`, `boxplots_combined.png`.
Vs Nemotron: `boxplots_vs_nemotron_full[_fixedv2v3].png`, `quality_simplification_pareto[_fixedv2v3].png`, `tradeoff_lens_vs_delta_full[_fixedv2v3].png`, `relative_vs_nemotron_full[_fixedv2v3].png`, `per_grade_bucket[_fixedv2v3].png`.
Paired ablation (surgical − baseline): `matched_paired_diff[_fixedv2v3].png`.

`plot_boxes.py`, `plot_vs_nemotron_v2.py`, `plot_vs_nemotron_strategyB.py` regenerate these.

`thesis_story.png` (from `plot_thesis_story.py`) is the headline figure: Pareto panel + paired-difference panels vs the plain baseline.

## Trustworthiness audit (2026-06-10)

Verified on these CSVs/JSONLs (all paired per slug, n=200, Wilcoxon signed-rank):

- **surg vs base**: grade Δ −2.24 (dz=−1.21, p≈7e-32, 185/200 wins), LENS +6.60 (p≈2e-16, 150/200), SARI −0.24 (small but significant), BERTScore −0.008. surg outputs have *zero* degeneration (5-gram repetition) and ~same length as base. The surg arm is literally the base draft + RR-targeted window rewrites → clean causal isolation of the RR signal.
- **FPRT is harmful** (base+FPRT vs base): worse on every metric. Mechanism: w_FPRT=−2 destabilizes 3B decoding — 24/200 outputs degenerate into repetition loops (vs 1/200 base). **Robust**: excluding those 24 slugs, FPRT still loses (SARI −0.78, LENS −11.4, grade +2.11, all p<1e-7). Present as ablation finding.
- **pre arm**: 36/200 outputs truncated mid-sentence (hit MAX_LEN=800 at median 450 words) — fidelity arm only.

### LENS validity caveat (document-level scoring)

LENS is sentence-level-trained (SimpEval) with a 512-token RoBERTa window; we feed whole articles (v0 ≈900 words). Consequences:
1. Scores leave the calibrated range (surg p95 = 110 > 100).
2. The source and refs are truncated to roughly their first ~380 words. Arms whose outputs cover the *whole* article (Nemotron tail-coverage 0.21, pre 0.31 vs ~0.11 for the 3B arms) get penalized for content LENS cannot see: pooled lens~tail_recall ρ=−0.34; within-Nemotron ρ=−0.35 (and +0.25 for head-grounded fraction).

→ LENS is **fair within the 3B arms** (same lead-heavy coverage profile) but **not comparable** for Nemotron/pre. Nemotron's LENS 49 is a truncation artifact, not low quality. Do not read Nemotron or pre LENS as quality. Cross-scale quality claims should rest on SARI (n-gram, no truncation), LGBM grade, and BERTScore.

Minor: `nemotron_lgbm_grades.csv` labels the config `nemotron-70b` but the model is Nemotron-Ultra (~550B) — fix label before publishing.

### Sentence-aligned LENS (`lens_sentence_aligned.csv`, from `score_lens_sentence_aligned.py`)

Attempted fix for the truncation artifact: every output sentence scored as a
(closest source sentence, output sentence, closest ref sentence) triple, mean over
sentences × refs (v2, v3). ~60k triples, MPS, ~20 min.

Result: base 49.8 > surg 47.0 > surg+FPRT 46.1 > base+FPRT 45.7 > pre 31.6 > Nemotron 25.5.
Nemotron does NOT recover, and surg−base flips to −2.85 (p=5e-7).

Diagnosis: NOT alignment failure (Nemotron aligns best, F1 0.41 vs 0.33 base). It is a
**sentence-length prior**: pooled LENS-sent by words-per-sentence is an inverted U —
≤8 w → 13.6, 12–18 w → ~46, >22 w → 27.8; within-Nemotron ρ(LENS, wps) = +0.59.
Nemotron writes 8.6-word sentences (appropriate for the 7–9-year-old target!) and is
crushed for it; pre writes long near-copies and is crushed from the other side; surgical
splits sentences (12.7 vs 14.6 wps) and pays a mild penalty vs base.

**Conclusion: LENS cannot fairly score document-level simplification at any granularity.**
Doc-level LENS has the truncation bias; sentence-level LENS has a SimpEval sentence-length
prior that punishes exactly the short-sentence style strong simplifiers use. The two
variants even disagree on surg vs base (+6.6 vs −2.85). Treat LENS as a metric-validity
finding in the thesis, not as the quality criterion. Quality claims should rest on
BERTScore (tie), SARI (tie), and ideally a human / LLM-judge pairwise evaluation.
