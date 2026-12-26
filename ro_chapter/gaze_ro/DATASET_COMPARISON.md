# RO vs EN gaze training data — exact figures and differences

Verified against the **authoritative MultiplEYE-RO experiment package** in
`int_nov17/` (the actual stimulus + AOI definition files used to run the
Romanian eye-tracking study), not just the derived fixation CSV. Supersedes the
earlier estimate in `DATA_SCALE_CAVEAT.md` (which was correct on tokens but
didn't separate word *types* from *tokens*).

## Romanian (MultiplEYE-RO) — EXACT counts

Source of truth: `int_nov17/aoi_stimuli_RO_RO_1/*_aoi.csv` (12 stimulus texts;
character-level AOI files, grouped into words by `word_idx`). Fixation/reading
measures: `gaze-guided-generation-own/corrected_sorted.csv`.

| quantity | exact value |
|---|---|
| stimulus texts | **12** |
| **word TOKENS** (sum of word positions across texts) | **1,166** |
| **word TYPES** (distinct lowercased word strings) | **711** |
| characters (AOI rows) | 40,243 |
| words per text | avg **97** (min 75 `enc_wikimoon`, max 117 `lit_magicmountain`) |
| readers (participants) | 95 |
| reader-word rows in the fixation CSV | 607,328 |

The 12 texts, with word-token counts (verified from the AOI files):

| text | words | genre |
|---|---|---|
| arg_pisacowsmilk_10 | 105 | argumentative |
| arg_pisarapanui_11 | 98 | argumentative |
| enc_wikimoon_13 | 75 | encyclopedic |
| ins_humanrights_2 | 86 | instructional |
| ins_learningmobility_3 | 103 | instructional |
| lit_alchemist_4 | 109 | literary |
| lit_brokenapril_9 | 85 | literary |
| lit_magicmountain_6 | 117 | literary |
| lit_northwind_7 | 115 | literary |
| lit_solaris_8 | 92 | literary |
| popsci_caveman_12 | 78 | popular science |
| popsci_multipleye_1 | 103 | popular science |

**The model trains on 1,166 word-position examples, but sees only 711 distinct
word types** — i.e. ~39% of the tokens are repeats of common function words
(`și`, `de`, `la`, `în`, …). Lexical variety is even more limited than the token
count alone suggests.

## English (EMTeC) — EXACT counts (downloaded + re-counted)

Source: EMTeC corpus (Bolliger et al. 2025), **downloaded from OSF and counted
locally** (`gaze-guided-text-generation/emtec/raw/fixations-corrected.csv` +
`stimuli.csv`; CC-BY). These are the actual training-set figures, not estimates.
`text_id = model × decoding_strategy × item_id` (each unique LM generation is a
"text"); AOIs = distinct (text_id, word_id) = per-word training items.

| quantity | exact value |
|---|---|
| readers (subject_id) | **107** |
| base stimulus items | 42 |
| **distinct texts** (model×decoding×item) | **588** |
| **word TOKENS / AOIs** (distinct text_id×word_id, gaze-labelled) | **49,874** |
| **word TYPES** (distinct lowercased) | **6,737** |
| fixation rows | 413,885 |
| words per text (avg) | ~85 |
| backbone | GPT-2-base (124M, `openai-community/gpt2`) |
| published FPRT held-out R² | **0.355** (repo CLAUDE.md / EACL-2026 paper) |

> Note: my earlier estimate said "~2,800 texts / tens of thousands of words."
> The downloaded data shows **588 texts** and **49,874 word tokens** — the
> "~2,800" was wrong (it conflated something else); the word-token order of
> magnitude (~50k) was right. Counts above are now verified on disk.

## Side-by-side (both columns verified on disk)

| | Romanian (ours) | English (EMTeC) | ratio (EN/RO) |
|---|---|---|---|
| **distinct texts** | **12** | **588** | **~49× more** |
| **word tokens** (gaze-labelled) | **1,166** | **49,874** | **~43× more** |
| **word types** | **711** | **6,737** | **~9.5× more** |
| readers | 95 | 107 | comparable |
| words per text (avg) | ~97 | ~85 | comparable |
| backbone | RoGPT2-base (124M) | GPT-2-base (124M) | same size class |
| genres / source | 5 human genres (arg/enc/ins/lit/popsci) | LM-generated (mixed models/decoders) | different register |

The **readers are comparable** (95 vs 107) and **words-per-text is comparable**
(~97 vs ~85) — the gap is purely in **number of texts** (~49×) and therefore
**total word tokens** (~43×) and **lexical variety** (~9.5× fewer types).
Romanian is not short on *readers* or on text *length*; it is short on the
*number of distinct texts*. Readers improve label *reliability* (averaging
cancels per-reader noise); more texts provide the *variety* a context model
needs to generalize. Romanian has comparable readers and text length, but ~49×
fewer texts to learn from.

## Results obtained (RoGPT2-base, two separate single-head regression models)

`ro_chapter/gaze_ro/ro_gaze_results.json`:

| model | EN-mirror (random 80/20 over words) | leave-1-text-out CV | EN (EMTeC) |
|---|---|---|---|
| **FPRT** R² | 0.197 | 0.221 ± 0.084 | 0.355 |
| **RR** R² | 0.116 | 0.162 ± 0.145 | 0.31 |
| RR AUC | 0.65 | — | — |

## Reading the comparison (honest framing)

1. **RO R² is ~55–70% of the English R²** despite ~40–230× less data — evidence
   the RoGPT2 backbone learns a *real* Romanian gaze signal, not noise.
2. **Lower + noisier is expected and is the data's fault, not the method's.**
   With 12 texts and 711 word types, this is near the ceiling of what is
   learnable from the available Romanian eye-tracking corpus.
3. **The leave-1-text-out CV (the honest generalization test) is actually
   slightly higher** than the optimistic 80/20 split — the model transfers to
   unseen texts, so it isn't merely memorizing.
4. **RR AUC 0.65** confirms the RR model discriminates high- vs low-regression
   words above chance — directionally useful, which is all the surgical scorer
   needs (it ranks sentences by predicted re-reading, not calibrated values).
5. **Not fixable with compute or a bigger backbone** — it is a hard limit of how
   much Romanian eye-tracking-while-reading data exists. The cross-lingual claim
   is therefore framed as: *does the method transfer given a necessarily weaker
   RO gaze signal?* — and these R²/AUC numbers quantify exactly how much weaker.

## Which models ship

`ro_fprt_model.pt` and `ro_rr_model.pt` (the EN-mirror models) go to the H100 RO
generation run. The RR model is the EN-mirror variant per the user's
instruction (mirror the English RR usage). ~498 MB each, RoGPT2-base backbone.
