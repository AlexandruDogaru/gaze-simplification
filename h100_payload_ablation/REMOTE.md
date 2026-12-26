# Selection ablation — H100 run instructions

Answers the reviewers' central objection: *is RGSR's gain from the gaze
signal, or just from rewriting ~20% of sentences a second time?*

Every arm starts from the **same stored drafts**, uses the **same rewrite
prompt**, the **same ±1 window expansion**, and rewrites the **same number of
sentences**. Only the sentence-selection criterion changes.

## Arms

| arm | selection criterion | answers |
|---|---|---|
| `rr` | mean-per-token predicted regression rate (ours) | the method |
| `random` | random sentences, same budget | "does *any* second pass help?" (R1, R3) |
| `freq` | lowest mean Zipf word frequency | word-frequency control; non-gaze localizer |
| `fprt` | predicted first-pass reading time | is it gaze, or specifically *regressions*? |
| `surprisal` | highest mean GPT-2 token surprisal | LM-based difficulty localizer (R1, R3) |
| `fkgl` | highest per-sentence Flesch-Kincaid grade | readability-based localizer (R1) |
| `length` | longest sentence | cheapest possible localizer (R1) |
| `whole_draft` | none — LM revises the entire draft unguided | R2's "give the baseline two chances" |

Plus `draft` (zero rewrites), reconstructed automatically by the scorer.
That is 8 generated arms + the draft = 9 rows in the final table.

## Files

```
run_ablation.py         one arm; reads drafts, rewrites, writes JSONL
sentence_selectors.py   the selection strategies  (NOT selectors.py — that
                        name shadows a stdlib module imported by subprocess)
score_ablation.py       D-SARI + FKGL + length ratio + paired Wilcoxon
dsari.py                D-SARI, vendored from the paper's score_dsari.py
score_grade_ablation.py predicted-grade table (runs on the MAC, not the box)
run_all.sh              runs every arm, then scores
drafts/drafts_200.jsonl the 200 stored drafts (slug + draft_text)
refs/                   Newsela v0 + v4 for those 200 slugs (2.4 MB)
gaze/, modeling/        gaze scorer, copied from h100_payload_v3
models/*.pt             rr_only.pt + trf_gaze_model.pt (475 MB each)
```

## Setup on the box

```bash
pip install torch transformers wordfreq pandas scipy
# only if you pass --bertscore to the scorer:
pip install bert-score
```

`wordfreq` downloads a small data bundle on first use — do it once while
you still have network:

```bash
python -c "from wordfreq import zipf_frequency; print(zipf_frequency('the','en'))"
```

**Newsela references: nothing to do.** The 400 files the scorer needs
(`{slug}.en.0.txt` source + `{slug}.en.4.txt` reference, for the 200 slugs)
ship with this payload in `refs/`, and `score_ablation.py` defaults to them.

Only override this if you want a different reference version:

```bash
python score_ablation.py --results results --refs 3,4 --art-dir /path/to/en_all
```

`refs/` holds v0 and v4 only, so `--refs` other than `4` needs `--art-dir`
pointing at a full `en_all` corpus.

## Run

```bash
# 1. pilot: 25 docs, ~10 min. CHECK THE DIRECTION BEFORE THE FULL RUN.
./run_all.sh pilot

# 2. full: 200 docs x 8 arms
./run_all.sh full
```

Both are **resumable** — re-running the same command skips slugs already
present in the output JSONL, so just reissue it after an interruption.

Single arm, if you want to redo just one:

```bash
python run_ablation.py --selector freq --drafts drafts/drafts_200.jsonl \
    --out-dir results
```

Scoring only (after generation):

```bash
python score_ablation.py --results results --out results/ablation_table.csv
# add --bertscore for faithfulness-vs-draft (needs GPU, slower)
```

## Predicted grade (run this on the Mac, not the box)

D-SARI barely moves across arms, and the paper's headline effect is a
*predicted grade* drop, so report that metric too. It needs ReaderBench +
LightGBM, which live on the Mac, and it scores the JSONLs you copy back:

```bash
cd simplification_eval_nemotron
readerbench/.venv/bin/python \
    h100_payload_ablation/score_grade_ablation.py \
    --results /path/to/results_pilot
```

The cwd matters (`resources/en/models/coca` is resolved relative to it) and
so does the venv — the main `.venv` has no ReaderBench. ~0.1-0.3 s/doc after
a ~10 s load, so 9 arms x 200 docs is about an hour unattended.

## Reading the output

`score_ablation.py` prints two blocks of paired Wilcoxon tests:

- **vs `draft`** — does a second pass help at all?
- **vs `random`** — *does the selector matter?* **This is the row the
  reviewers asked for.** If `rr − random` is positive and significant, the
  localization claim holds. If it is ~0, the honest conclusion is that the
  gain came from the second pass, not from gaze.

## Validated before shipping

- The RR selector reproduces the released run's stored `mean_rr_per_iter` /
  `max_rr_per_iter` **exactly** (bit-for-bit on the first 6 docs).
- `score_ablation.py` with default `--refs 4` reproduces the paper's Table 1:
  baseline **33.31** → RGSR **33.51**.
- All arms select an identical number of sentences per document
  (157 across the first 40 docs, zero per-doc disagreement).
- `random` is seeded per slug, so it is deterministic across runs, resumes
  and pilot/full subsets.
- The payload is **self-contained**: scoring was verified from a copy with no
  access to `h100_payload_v3` and no Mac paths remain in the code.

## Known wrinkle

For 9 of the 200 slugs the stored `draft_text` differs slightly from
`llama3b-simple-baseline-wf0-wr0-gate0-beam8.jsonl` (partial re-run at some
point). It does not affect the ablation — every arm reads the same
`drafts_200.jsonl` — but if you quote an arm-A number next to this table,
take it from the `draft` row the scorer reconstructs, not from the old
baseline file.
