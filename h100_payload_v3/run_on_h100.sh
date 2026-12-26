#!/usr/bin/env bash
# v3: 4 arms using PAPER FPRT (trf_gaze_model.pt) + our RR (rr_only.pt).
#
#   A. baseline      : plain Llama + simple prompt, no gaze, no surgical.
#   B. presurgical   : surgical-on-source (RR-targeted, simplify), then
#                      Llama with MINIMAL prompt + paper FPRT gated at 1.0.
#   C. surgical-on-baseline + simplify : plain LM draft (simple prompt),
#                      then RR-targeted surgical rewrite (simplify style).
#                      NO FPRT anywhere.
#   D. surgical-on-gated + simplify    : Llama draft with simple prompt +
#                      paper FPRT gated at 1.0, then RR-targeted surgical
#                      rewrite (simplify style).
#
# Outputs land in stories/output-v3/.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/gaze-guided-text-generation"

MODE="${1:-smoke}"
LIMIT="${LIMIT:-200}"
BEAM="${BEAM:-8}"
MAX_LEN="${MAX_LEN:-800}"
GPU="${GPU:-0}"

# FPRT parameters used in arms B and D (paper FPRT, lower gate than before).
W_FPRT="${W_FPRT:--2.0}"
W_RR_DRAFT="${W_RR_DRAFT:-0.0}"
ENTROPY_THRESHOLD="${ENTROPY_THRESHOLD:-1.0}"

# Surgical parameters (shared across arms B, C, D).
TOP_FRAC="${TOP_FRAC:-0.20}"
FLOOR_K="${FLOOR_K:-2}"
CAP_K="${CAP_K:-5}"
PRE_CAP_K="${PRE_CAP_K:-8}"      # source is ~30 sentences
MIN_RR="${MIN_RR:-0.15}"
MAX_ITERS="${MAX_ITERS:-1}"
SURG_MODE="${SURG_MODE:-window}"
WINDOW_RADIUS="${WINDOW_RADIUS:-1}"
GUARD_THRESHOLD="${GUARD_THRESHOLD:-0.40}"   # arm F: revert window rewrites below this BERTScore F1 vs draft
                                             # 0.40 chosen via probe_guard_threshold.py: reverts the clear
                                             # distortions (e.g. Tubman 'special lady' ~0.14) while keeping
                                             # faithful merges/rewordings/splits (~0.47-0.78). ~4% revert rate.

case "$MODE" in
  smoke)
    SLUG_ARGS=(--slugs $(head -5 "$HERE/stories_1000.txt"))
    ;;
  run)
    SUBSET="$HERE/slugs_first${LIMIT}.txt"
    head -n "$LIMIT" "$HERE/stories_1000.txt" > "$SUBSET"
    SLUG_ARGS=(--slugs-file "$SUBSET")
    ;;
  full)
    SLUG_ARGS=(--slugs-file "$HERE/stories_1000.txt")
    ;;
  *)
    echo "usage: $0 [smoke|run|full]" >&2
    echo "  FPRT env: W_FPRT=-2.0 W_RR_DRAFT=0.0 ENTROPY_THRESHOLD=1.0" >&2
    echo "  surg env: TOP_FRAC=0.20 FLOOR_K=2 CAP_K=5 PRE_CAP_K=8 MIN_RR=0.15 MAX_ITERS=1" >&2
    echo "  guard env: GUARD_THRESHOLD=0.40 (arm F)" >&2
    echo "  general:  LIMIT=200 BEAM=8 MAX_LEN=800 GPU=0" >&2
    exit 2
    ;;
esac

OUT_DIR="$HERE/gaze-guided-text-generation/stories/output-v3"
mkdir -p "$OUT_DIR"

echo "[launcher] v3 mode=$MODE beam=$BEAM max_len=$MAX_LEN gpu=$GPU"
echo "[launcher] FPRT (arms B,D): wf=$W_FPRT wr=$W_RR_DRAFT gate=$ENTROPY_THRESHOLD"
echo "[launcher] surgical: mode=$SURG_MODE radius=$WINDOW_RADIUS top_frac=$TOP_FRAC floor=$FLOOR_K cap=$CAP_K min_rr=$MIN_RR iters=$MAX_ITERS"

# ---------------------------------------------------------------- A: baseline
echo
echo "[A] baseline: plain LM + simple prompt"
python generate_simplification_baseline.py \
  "${SLUG_ARGS[@]}" \
  --prompt simple \
  --beam-size "$BEAM" \
  --max-length "$MAX_LEN" \
  --gpu "$GPU" \
  --configs=0,0,0 \
  --art-dir "$HERE/newsela_sources" \
  --out-dir "$OUT_DIR"

# ---------------------------------------------------------------- B: presurgical + gated paper FPRT
echo
echo "[B] presurgical (simplify) -> Llama minimal prompt + paper FPRT gated $ENTROPY_THRESHOLD"
python generate_simplification_pre.py \
  "${SLUG_ARGS[@]}" \
  --prompt minimal \
  --beam-size "$BEAM" \
  --max-length "$MAX_LEN" \
  --gpu "$GPU" \
  --w-fprt "$W_FPRT" \
  --w-rr "$W_RR_DRAFT" \
  --entropy-threshold "$ENTROPY_THRESHOLD" \
  --top-frac "$TOP_FRAC" \
  --floor-k "$FLOOR_K" \
  --cap-k "$PRE_CAP_K" \
  --min-rr "$MIN_RR" \
  --max-iters "$MAX_ITERS" \
  --mode "$SURG_MODE" \
  --window-radius "$WINDOW_RADIUS" \
  --art-dir "$HERE/newsela_sources" \
  --out-dir "$OUT_DIR"

# ---------------------------------------------------------------- C: surgical-on-baseline + simplify (no FPRT)
echo
echo "[C] plain LM draft -> RR-surgical (simplify), no FPRT"
python generate_simplification_surgical.py \
  "${SLUG_ARGS[@]}" \
  --prompt simple \
  --beam-size "$BEAM" \
  --max-length "$MAX_LEN" \
  --gpu "$GPU" \
  --w-fprt 0.0 \
  --w-rr 0.0 \
  --entropy-threshold 0.0 \
  --top-frac "$TOP_FRAC" \
  --floor-k "$FLOOR_K" \
  --cap-k "$CAP_K" \
  --min-rr "$MIN_RR" \
  --max-iters "$MAX_ITERS" \
  --mode "$SURG_MODE" \
  --window-radius "$WINDOW_RADIUS" \
  --art-dir "$HERE/newsela_sources" \
  --out-dir "$OUT_DIR"

# ---------------------------------------------------------------- F: guarded surgical (= C + fidelity guard)
echo
echo "[F] plain LM draft -> RR-surgical + fidelity guard (BERTScore>=$GUARD_THRESHOLD), no FPRT"
python generate_simplification_surgical.py \
  "${SLUG_ARGS[@]}" \
  --prompt simple \
  --beam-size "$BEAM" \
  --max-length "$MAX_LEN" \
  --gpu "$GPU" \
  --w-fprt 0.0 \
  --w-rr 0.0 \
  --entropy-threshold 0.0 \
  --top-frac "$TOP_FRAC" \
  --floor-k "$FLOOR_K" \
  --cap-k "$CAP_K" \
  --min-rr "$MIN_RR" \
  --max-iters "$MAX_ITERS" \
  --mode "$SURG_MODE" \
  --window-radius "$WINDOW_RADIUS" \
  --guard-threshold "$GUARD_THRESHOLD" \
  --art-dir "$HERE/newsela_sources" \
  --out-dir "$OUT_DIR"

# ---------------------------------------------------------------- D: surgical-on-gated + simplify
echo
echo "[D] gated paper FPRT draft -> RR-surgical (simplify)"
python generate_simplification_surgical.py \
  "${SLUG_ARGS[@]}" \
  --prompt simple \
  --beam-size "$BEAM" \
  --max-length "$MAX_LEN" \
  --gpu "$GPU" \
  --w-fprt "$W_FPRT" \
  --w-rr "$W_RR_DRAFT" \
  --entropy-threshold "$ENTROPY_THRESHOLD" \
  --top-frac "$TOP_FRAC" \
  --floor-k "$FLOOR_K" \
  --cap-k "$CAP_K" \
  --min-rr "$MIN_RR" \
  --max-iters "$MAX_ITERS" \
  --mode "$SURG_MODE" \
  --window-radius "$WINDOW_RADIUS" \
  --art-dir "$HERE/newsela_sources" \
  --out-dir "$OUT_DIR"

# ---------------------------------------------------------------- E: paper FPRT, ungated, no surgical
echo
echo "[E] paper FPRT (w=$W_FPRT, no gate) + simple prompt, no surgical"
python generate_simplification_baseline.py \
  "${SLUG_ARGS[@]}" \
  --prompt simple \
  --beam-size "$BEAM" \
  --max-length "$MAX_LEN" \
  --gpu "$GPU" \
  --configs="$W_FPRT,0,0" \
  --art-dir "$HERE/newsela_sources" \
  --out-dir "$OUT_DIR"

echo
echo "[launcher] Done. JSONLs in $OUT_DIR:"
ls -la "$OUT_DIR"/*.jsonl 2>/dev/null

echo
echo "[launcher] Directional scoring:"
python score_smoke.py "$OUT_DIR"/*.jsonl
