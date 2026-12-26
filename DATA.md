# Data and weights not included

Paths are relative to the repository root. `.gitignore` already covers them.

## Licensed text: request it, do not commit it

| what | where it goes |
|---|---|
| Newsela Article Corpus, 2016-01-29 release ([request access](https://newsela.com/data)) | `newsela_article_corpus_2016-01-29/` |
| English articles with 5 levels, `<slug>.en.<0-4>.txt` | `newsela_exploration/splits_with_5v/en_all/` |
| Romanian machine translations, `<slug>.ro.<0-4>.txt` | `newsela_exploration/splits_with_5v/ro_all/` and `translate_test/ro_all/` |
| English sources for generation (`*.en.0.txt`) | `h100_payload_v3/newsela_sources/` |
| Romanian sources for generation (`*.ro.0.txt`) | `ro_chapter/h100_payload_ro/ro_sources/` |
| Ablation v0 and v4 files for the 200 slugs | `h100_payload_ablation/refs/`, `h100_payload_ablation_ro/refs/` |
| Ablation drafts (`slug`, `draft_text`) | `h100_payload_ablation/drafts/drafts_200.jsonl`, `h100_payload_ablation_ro/drafts/drafts_ro_200.jsonl` |

Model outputs are withheld because they are derived from Newsela articles and the raw files
also embed the full source. `generation_metadata/` keeps every other field: settings,
selected sentences, gaze scores, word counts and judge verdicts. Scoring scripts need the
full JSONL files, placed one level up in the `results/` or `outputs/` folder.

## Eye-tracking data

| what | where it goes |
|---|---|
| EMTeC `fixations-corrected.csv` (https://osf.io/download/w3gan/) and `stimuli.csv` (https://osf.io/download/vgp9a/) | `gaze-multihead/emtec/raw/` |
| MultiplEYE Romanian reader-word data (ask the data owners) | `gaze-guided-generation-own/corrected_sorted.csv` |

## Gaze checkpoints (about 475 MB each, above GitHub's 100 MB file limit)

| file | SHA-256 | used by |
|---|---|---|
| `trf_gaze_model.pt` (EN FPRT, from the EACL 2026 paper) | `9069c3b739dc1145633ecdb6622720a6de01d726b3450903d1e801c1c5651cec` | EN pipeline, EN ablation |
| `rr_only.pt` (EN RR, `gaze-multihead/train_rr.py`) | `0b76159f41078a8c186951e3645cd276a88061ff1ecb6aef59519bdc7d249da7` | EN pipeline, EN ablation |
| `ro_fprt_model.pt` (`ro_chapter/gaze_ro/train_ro_gaze.py`) | `8b5529cbbd66e5661989ad246ce17133e166e778c08460e99c9e72ffffd82dbc` | RO pipeline, RO ablation |
| `ro_rr_model.pt` (same script) | `6ec9ebdab2c4e311baf08c798734e81e293618f179836eefe242badf4b16a982` | RO pipeline, RO ablation |

Pipelines read them from `<pipeline>/gaze-guided-text-generation/models/`, the ablations from
`<ablation>/models/`.

## Other downloads

- **ReaderBench**: clone https://github.com/readerbench/ReaderBench at commit
  `5ba36e5a905764c0f02bf9f8f37f3cf238276a65` into `readerbench/ReaderBench/`. Its language
  resources go in `resources/` under the folder a script runs from.
- **BERT_wiki** (sentence aligner used by Agg-LENS): `h100_payload_v3/BERT_wiki/`.
