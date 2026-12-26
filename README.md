# Gaze-guided text simplification (English and Romanian)

This is the code for my dissertation, *Aligning Language Models with Human Reading Behavior
in Romanian*, for the Master's degree in Artificial Intelligence at the Faculty of Mathematics
and Computer Science, University of Bucharest (UniBuc), 2026.

Code and results for document simplification guided by predicted reading behaviour.
A model drafts a simplification, a gaze model finds the sentences readers would most
likely regress to (regression rate, RR), and the LM rewrites a window around them
("RR-surgical"). It is compared with steering decoding by first-pass reading time (FPRT).

This release has code, per-article metrics and figures. It has **no** corpus text, model
outputs, eye-tracking data or weights. See [`DATA.md`](DATA.md).

## Read this first: status of the findings

1. **RR-surgical beats the plain 3B draft on automatic metrics** (EN and RO, 200 articles each).
2. **The matched-budget ablation (September 2026, newest result) does not support the claim
   that RR selection causes the gain.** Rewriting the same number of *randomly* chosen
   sentences does as well. D-SARI, RR minus random: EN +0.018 (p=0.60), RO +0.030 (p=0.65).
   Predicted grade: EN +0.001 (p=0.98), RO +0.468 (p=0.025, i.e. RR is *worse*).
   The gain comes from the localized second pass.
3. **FPRT-guided decoding hurts** output quality on most metrics in both languages.
4. The LLM judge also preferred the baseline over RR-surgical in English.

Good next questions: which selector, if any, beats random at equal budget; whether gaze
helps with a better RO gaze model; and how to stop the 3B rewriter from losing specifics.

## Main results

English, Newsela v4 reference (`h100_payload_v3/results/scorecard_means.csv`). Lower grade
change and FKGL mean simpler; higher is better elsewhere.

| system | grade change | FKGL | D-SARI | Agg-LENS | BERTScore vs source |
|---|---:|---:|---:|---:|---:|
| baseline | -3.44 | 6.00 | 33.31 | -34.40 | 0.854 |
| FPRT decoding | -1.40 | 6.01 | 32.75 | -48.63 | 0.839 |
| **RR-surgical** | -5.68 | 5.25 | 33.51 | -36.06 | 0.845 |
| RR-surgical + FPRT | -4.39 | 4.76 | 32.92 | -48.63 | 0.834 |
| pre-surgical + FPRT | -1.41 | 8.12 | 32.48 | -22.61 | 0.874 |
| Nemotron, full prompt | -8.73 | 4.96 | 36.80 | -11.65 | 0.872 |

Romanian (`ro_chapter/eval_ro/outputs/ro_scorecard_means.csv`).

| system | grade change | FKGL-RO | D-SARI | SARI | BERTScore vs source |
|---|---:|---:|---:|---:|---:|
| A baseline | -0.87 | 16.08 | 31.99 | 36.17 | 0.832 |
| B FPRT decoding | -3.70 | 17.54 | 30.70 | 33.79 | 0.701 |
| **C RR-surgical** | -3.72 | 13.57 | 32.78 | 36.87 | 0.800 |
| D RR-surgical + FPRT | -5.12 | 14.68 | 31.89 | 35.57 | 0.742 |
| E pre-surgical + FPRT | -2.00 | 14.72 | 32.29 | 36.16 | 0.819 |

**Arm letters differ between files.** The tables above use the reporting letters. In
`run_on_h100.sh` and `REMOTE.md`, B is pre-surgical + FPRT and E is FPRT decoding.
File names state the settings: `wfm2` = FPRT weight -2, `gate1` = entropy gate 1.0.

## Layout

Folder names match the original workspace because scripts refer to each other by path.

| folder | contents |
|---|---|
| `h100_payload_v3/` | **English pipeline.** Generation, scoring, LLM judges, figures |
| `ro_chapter/` | **Romanian pipeline.** `h100_payload_ro` (generation), `gaze_ro` (gaze training), `nemotron_ro`, `eval_ro`, `regressions` |
| `h100_payload_ablation/`, `h100_payload_ablation_ro/` | **Sentence-selector ablation**, 8 arms plus the draft |
| `gaze-multihead/` | English RR gaze model training (`train_rr.py`) |
| `simplification_eval_nemotron/` | Nemotron client and the grade predictors |
| `newsela_exploration/`, `readerbench/` | Grade-regression experiments and feature extraction |
| `translate_test/`, `prepare_inputs.py` | Romanian translation and input preparation |
| `architecture_diagrams/` | Diagrams of the five variants |

The core method is `gaze/surgical.py`, `gaze/beam_search.py` and `gaze/gaze_score.py`
inside each pipeline.

## Preparing the data

With the Newsela corpus in place, everything else can be rebuilt:

```bash
python newsela_exploration/explore.py              # articles with 5 levels -> en_all
pip install googletrans==4.0.2
python translate_test/translate_newsela_full.py    # Romanian translations (resumable)
cp -R translate_test/ro_all newsela_exploration/splits_with_5v/ro_all
python prepare_inputs.py sources                   # inputs for both pipelines
python prepare_inputs.py ablation                  # ablation inputs, after both pipelines ran
```

Google Translate changes over time, so new translations will differ from the ones used here.

## Running

Put the files listed in `DATA.md` in place first. Generation needs a CUDA GPU and access
to the gated `meta-llama/Llama-3.2-3B-Instruct`. Nemotron and the judges use Ollama.

```bash
pip install -r h100_payload_v3/gaze-guided-text-generation/requirements-remote.txt

cd h100_payload_v3 && ./run_on_h100.sh smoke              # English, 5 articles
cd ro_chapter/h100_payload_ro && ./run_on_h100.sh smoke   # Romanian, 5 articles
cd h100_payload_ablation && ./run_all.sh pilot            # selector ablation, 25 articles
```

Each `REMOTE.md` has full instructions. Use `run` (200 articles) for the reported
experiments. The English script also launches a guarded arm F, which was only probed and
never scored.

Grade prediction and ReaderBench scripts need a separate environment at `readerbench/.venv`
(`readerbench/requirements-eval.txt`).

## Training the regression-rate (RR) predictors

The eye-tracking data must be in place first (`DATA.md`).

```bash
# English: GPT-2 on EMTeC
cd gaze-multihead
python build_dataset.py        # writes data/{train,dev}.jsonl and data/stats.json
python train_rr.py             # writes checkpoints/rr_only.pt

# Romanian: RoGPT2 on MultiplEYE, trains both FPRT and RR models
cd ro_chapter/gaze_ro
python prepare_ro_gaze.py      # writes ro_words.parquet
python train_ro_gaze.py        # writes ro_fprt_model.pt and ro_rr_model.pt
python verify_threshold_ro.py  # recheck MIN_RR after retraining
```

Copy the checkpoints to the `models/` folders listed in `DATA.md`. Besides the pipeline
requirements, this needs `scipy` and `pyarrow`. `train_ro_gaze.py` picks MPS or CPU only; add
CUDA to its `DEVICE` line to use an NVIDIA GPU. `train.py` trains the earlier two-head model;
`train_rr.py` reuses its data loader, and `evaluate_separate.py` needs its `two_head.pt`.
The English FPRT model comes from the EACL 2026 paper's repository and is not trained here.

## Known gaps

- The one-off script that wrote `lgbm_grades_ro.csv` and `lgbm_grades_nem_ro.csv` was not kept.
  `h100_payload_ablation_ro/score_grade_ablation.py` grades Romanian outputs with the
  `lgbm_grade_level_ro_nolemi` model and is the starting point for redoing it.
- Absolute paths were made repo-relative for this release. Scripts were syntax-checked, but
  the pipeline was **not** re-run afterwards. Start with `smoke`.
- Romanian texts are machine-translated Newsela, with grades inherited from the English originals.
- The Romanian gaze models were trained on only 12 texts (leave-one-text-out R2 of 0.22 for
  FPRT and 0.16 for RR).

## License and citation

Free to use, share and adapt for research and other non-commercial purposes, **as long as you
cite this work**, under [CC BY-NC 4.0](LICENSE). Cite the repository:

```bibtex
@misc{gaze_simplification_2026,
  title        = {Gaze-guided text simplification (English and Romanian)},
  author       = {Dogaru, Alexandru},
  year         = {2026},
  note         = {Code for the Master's dissertation ``Aligning Language Models with Human Reading Behavior in Romanian'', University of Bucharest},
  howpublished = {\url{https://github.com/AlexandruDogaru/gaze-simplification}}
}
```

Code taken from the project credited below stays under its MIT license. The license does not
cover the Newsela, EMTeC or MultiplEYE data, which have their own terms.

## Contact

Alexandru Dogaru, <alexandru.dogaru0222@gmail.com>

## Credits

`gaze-guided-text-generation/` builds on the MIT-licensed code for
[Controlling Reading Ease with Gaze-Guided Text Generation](https://doi.org/10.18653/v1/2026.eacl-long.107)
(EACL 2026); see `THIRD_PARTY_LICENSE_gaze-guided-text-generation.txt`.
