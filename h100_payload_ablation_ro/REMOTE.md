# Romanian selection ablation — H100 run instructions

The Romanian counterpart of `h100_payload_ablation`. Same question: *is the
gain from the gaze signal, or just from rewriting ~20% of sentences a second
time?* Same design: every arm starts from the **same stored RO drafts**, uses
the **same Romanian rewrite prompt**, the **same ±1 window**, and the same
sentence budget. Only the selection criterion changes.

## Arms

| arm | selection criterion |
|---|---|
| `rr` | mean-per-token predicted regression rate (ours, RO model) |
| `random` | random sentences, same budget |
| `freq` | lowest mean Zipf word frequency (`wordfreq`, lang=ro) |
| `fprt` | predicted first-pass reading time (RO model) |
| `surprisal` | highest mean RoGPT2 token surprisal |
| `fkgl` | highest per-sentence FKGL (RO vowels/diacritics) |
| `length` | longest sentence |
| `whole_draft` | none — LM revises the whole draft (RO prompt) |

Plus `draft` (zero rewrites), reconstructed by the scorer: 9 rows total.

## What differs from the English payload

- **Models**: `models/ro_rr_model.pt`, `ro_fprt_model.pt` — RoGPT2-base
  backbone, single regression head, `{state_dict, label_mean, label_std}`.
  The RO `GazeScorer` denormalizes RR to native rate units and keeps FPRT
  z-scored (see its docstring); it is a drop-in for the English one.
- **`--min-rr` default is 0.22** (EN: 0.15), the RO-calibrated abstention
  floor. See the caveat below.
- **Prompts** are Romanian, including a RO whole-draft prompt.
- **Surprisal** uses `readerbench/RoGPT2-base`, not GPT-2.
- **`freq`** uses `wordfreq` lang=ro (4.8% OOV on these drafts — fine).
- **Word/syllable regexes** include `ăâîșț` and the cedilla variants.
- **References** are `{slug}.ro.{0,4}.txt`; `--lang ro` is the default.

## Files

```
run_ablation.py          one arm; reads drafts, rewrites, writes JSONL
sentence_selectors.py    selection strategies (NOT selectors.py — that name
                         shadows a stdlib module imported by subprocess)
score_ablation.py        D-SARI + FKGL + length ratio + paired Wilcoxon
dsari.py                 D-SARI, vendored from the paper's score_dsari.py
score_grade_ablation.py  RO predicted-grade table (runs on the MAC)
run_all.sh               runs every arm, then scores
drafts/drafts_ro_200.jsonl  the 200 stored RO drafts
refs/                    RO v0 + v4 for those 200 slugs (2.7 MB)
gaze/, models/           RO gaze scorer + the two RO checkpoints
```

## Setup on the box

```bash
pip install torch transformers wordfreq pandas scipy
python -c "from wordfreq import zipf_frequency; print(zipf_frequency('și','ro'))"
```

`readerbench/RoGPT2-base` is pulled from HF on first use (needed by both the
gaze scorer and the surprisal arm) — do it once while you have network.

References travel with the payload in `refs/`; nothing else to set up.

## Run

```bash
# 1. pilot: 25 docs — check the direction first
./run_all.sh pilot

# 2. full: 200 docs x 8 arms
./run_all.sh full
```

Resumable: re-issuing the same command skips slugs already in the output.

Single arm:

```bash
python run_ablation.py --selector freq --drafts drafts/drafts_ro_200.jsonl \
    --out-dir results
```

## Scoring

D-SARI + FKGL (pure Python, runs anywhere):

```bash
python score_ablation.py --results results --lang ro \
    --out results/ablation_table.csv | tee results/ablation_report.txt
```

Predicted grade — **on the Mac**, in the ReaderBench venv, from the eval dir
(the RO `readme` word2vec resolves relative to cwd):

```bash
cd simplification_eval_nemotron
readerbench/.venv/bin/python \
    h100_payload_ablation_ro/score_grade_ablation.py \
    --results /path/to/results
```

Read the **vs RANDOM** block: that is the comparison the reviewers asked for.

## Validated before shipping

- RO `rr` selector reproduces the RO run's stored `mean_rr_per_iter` /
  `max_rr_per_iter` **exactly** (6/6 docs checked).
- All 7 selectors run on Romanian and pick genuinely different sentences.
- Budgets match across arms (97/97 over 40 docs at `--min-rr 0`).
- RO D-SARI works against `refs/`: baseline 31.99 → surgical 32.78.
- RO grade predictor works (easy text 2.24, hard text 7.59).
- All 8 arms smoke-tested end to end.

## Two caveats

**1. `--min-rr 0.22` is not budget-matched.** The floor makes `rr` abstain on
sub-threshold sentences; no other arm has one (0.22 is meaningless on the
Zipf/FKGL scales). Over the 200 drafts, `rr` rewrites **488** sentences vs
**496** for every other arm — 1.6% fewer, from 6 documents. This is the
deployed RO configuration and the default here, but if a reviewer challenges
the comparison, rerun just that arm budget-matched:

```bash
python run_ablation.py --selector rr --min-rr 0 --out-dir results
```

The filename encodes the config, so both can coexist.

**2. The stored RO drafts differ from the RO baseline file** for 140/200
slugs (the two runs used different decode settings; EN had 9/200). Harmless
here — every arm reads the same `drafts_ro_200.jsonl` — but quote arm A from
the scorer's reconstructed `draft` row, not from
`llama3b-simple-baseline-*.jsonl`.

## Expectation

The RO RR model is weak: **R² = 0.12** (EN: 0.31), AUC 0.65, trained on 12
MultiplEYE texts. The English ablation, with a 2.5x stronger RR model, found
**no** selector beat random on D-SARI, FKGL or predicted grade. The RO run is
therefore most likely to confirm that null cross-lingually rather than
overturn it — which is still worth having, since a cross-lingual negative is
a stronger claim than a single-language one.
