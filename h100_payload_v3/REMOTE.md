# v3 payload

Like h100_payload_surgical, except the FPRT signal comes from the PAPER's
trained checkpoint (`models/trf_gaze_model.pt`) instead of our two-head
model. RR signal still comes from our `models/rr_only.pt`.

## Why

Our two-head GPT-2 (trained jointly to predict FPRT and RR) had its FPRT
and RR heads collapse onto the same direction at the per-text level
(predicted Pearson 0.76 vs ground truth 0.30). Reverting the FPRT path to
the paper's checkpoint restores a clean, validated FPRT signal while
keeping our RR head for the surgical scorer.

The only file that changes vs `h100_payload_surgical/` is
`gaze-guided-text-generation/gaze/gaze_score.py` (was
`twohead/gaze_score.py` in the prior payload). Everything else (beam
search, surgical rewriter, drivers) is identical.

## 4 arms (run by `./run_on_h100.sh smoke|run|full`)

A. **baseline**: plain Llama-3.2-3B-Instruct + `simple` prompt. No gaze, no surgical.
B. **presurgical**: RR-surgical on the source article (`simplify` style),
   then Llama with `minimal` prompt + paper FPRT gated at entropy 1.0.
C. **surgical-on-baseline + simplify**: plain Llama draft (`simple`
   prompt), then RR-targeted surgical rewrite. No FPRT.
D. **surgical-on-gated + simplify**: Llama draft with `simple` prompt +
   paper FPRT gated at 1.0, then RR-targeted surgical rewrite.
E. **paper FPRT, ungated, no surgical**: directional FPRT ablation.
F. **guarded surgical**: identical to arm C, plus a per-window *fidelity
   guard*. After the LM rewrites a window, BERTScore F1 (rescaled) of the
   rewrite vs. the draft window it replaced is computed; if < `GUARD_THRESHOLD`
   (default 0.40, tuned offline via `probe_guard_threshold.py` — catches clear
   distortions ~0.14 while keeping faithful merges/rewordings ~0.47-0.78, ~4%
   revert rate) the window reverts to the draft. Targets the rewrite
   distortions a 3B model introduces (e.g. "Harriet Tubman" -> "a special
   lady") that the GLM-5.1 judge flagged but no automatic metric caught.
   Output JSONL carries `guard_threshold`, `n_windows_total`,
   `n_windows_reverted`, `guard_scores` for analysis. Tune via
   `GUARD_THRESHOLD=0.5 ./run_on_h100.sh ...`. Needs `bert-score` (added to
   requirements-remote.txt).

Outputs in `stories/output-v3/`.

## Deploy

```bash
# Mac:
tar -czhf gaze-experiment-v3.tar.gz -C h100_payload_v3 .
scp gaze-experiment-v3.tar.gz user@h100-host:~/
ssh user@h100-host
mkdir -p ~/gaze-experiment-v3
tar -xzf ~/gaze-experiment-v3.tar.gz -C ~/gaze-experiment-v3
cd ~/gaze-experiment-v3
# Reuse the venv from a previous payload:
ln -sf ~/gaze-experiment-twohead/gaze-guided-text-generation/.venv gaze-guided-text-generation/.venv
source gaze-guided-text-generation/.venv/bin/activate
./run_on_h100.sh smoke
```

## Knobs (override via env)

```
W_FPRT=-2.0
W_RR_DRAFT=0.0
ENTROPY_THRESHOLD=1.0       # lower than before (was 2.0) -> gaze fires more often
TOP_FRAC=0.20
FLOOR_K=2
CAP_K=5                     # surgical on draft
PRE_CAP_K=8                 # surgical on source (longer text)
MIN_RR=0.15
MAX_ITERS=1
SURG_MODE=window
WINDOW_RADIUS=1
BEAM=8
MAX_LEN=800
```

The runner is NOT resumable across full runs at this point (one JSONL per
arm; per-arm resumption inherited from the drivers themselves).
