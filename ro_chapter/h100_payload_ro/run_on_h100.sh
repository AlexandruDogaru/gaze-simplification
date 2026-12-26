#!/usr/bin/env bash
# Romanian H100 run — Llama-3.2-3B + RoGPT2-base gaze models (FPRT + RR),
# mirroring h100_payload_v3 but for Romanian (translated-Newsela articles).
#
#   A. baseline      : plain Llama + simple RO prompt, no gaze, no surgical.
#   B. presurgical   : RR-surgical on the RO source, then Llama MINIMAL RO
#                      prompt + RoGPT2 FPRT gated.
#   C. surgical-on-baseline + simplify : plain Llama draft (simple RO prompt),
#                      then RR-targeted surgical rewrite. NO FPRT.
#   D. surgical-on-gated + simplify    : Llama draft + gated FPRT, then RR
#                      surgical rewrite.
#   E. FPRT ungated, no surgical (directional ablation).
#
# Arms A–E only (1:1 with what the EN experiment actually scored). EN arm F
# (guarded surgical / BERTScore fidelity guard) was probe-only, never a scored
# arm — so it is dropped here too. See the note above the [launcher] Done line.
#
# NOTE: the Nemotron RO arm runs LOCALLY via Ollama (see ../../ — not here).
#
# Key Romanian-specific differences vs the English v3 run:
#   * BEAM=4 for ALL arms (was 8 in EN). For the FPRT arms (B,D,E) this means
#     FPRT re-ranks over 4 beam candidates instead of 8 — a deliberate, internally
#     consistent speed choice; the RO run is not compared head-to-head with the
#     EN beam=8 numbers. For C,F (gaze off) beam is pure LM quality.
#   * MIN_RR=0.22 (was 0.15 in EN). VERIFIED on real RO data: EN's 0.15 selects
#     100% of RO sentences (the RO RR model's scores cluster tightly, mean ~0.22).
#     See ../gaze_ro/THRESHOLD_DECISION.md.
#   * gaze models are RoGPT2-base (ro_fprt_model.pt / ro_rr_model.pt) loaded by
#     the RO-adapted gaze/gaze_score.py (regression heads, no sigmoid on RR).
#   * articles are <slug>.ro.0.txt in ro_sources/.

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE/gaze-guided-text-generation"

MODE="${1:-smoke}"
LIMIT="${LIMIT:-200}"
BEAM="${BEAM:-4}"                  # <-- 4 for all arms (RO)
MAX_LEN="${MAX_LEN:-800}"
GPU="${GPU:-0}"
LM="${LM:-meta-llama/Llama-3.2-3B-Instruct}"

# FPRT params (arms B, D, E)
W_FPRT="${W_FPRT:--2.0}"
W_RR_DRAFT="${W_RR_DRAFT:-0.0}"
ENTROPY_THRESHOLD="${ENTROPY_THRESHOLD:-1.0}"

# Surgical params (arms B, C, D, F)
TOP_FRAC="${TOP_FRAC:-0.20}"
FLOOR_K="${FLOOR_K:-2}"
CAP_K="${CAP_K:-5}"
PRE_CAP_K="${PRE_CAP_K:-8}"
MIN_RR="${MIN_RR:-0.22}"          # <-- recalibrated for RO (was 0.15 EN)
MAX_ITERS="${MAX_ITERS:-1}"
SURG_MODE="${SURG_MODE:-window}"
WINDOW_RADIUS="${WINDOW_RADIUS:-1}"
GUARD_THRESHOLD="${GUARD_THRESHOLD:-0.40}"   # arm F fidelity guard

ART="$HERE/ro_sources"

# SLUG LIST = the SAME 200 articles as the English v3 run (ro_slugs_en200.txt),
# so the cross-lingual comparison is on identical content. 'run' and 'full' both
# use those 200; 'smoke' takes the first 5 of them.
case "$MODE" in
  smoke) SLUG_ARGS=(--slugs $(head -5 "$HERE/ro_slugs_en200.txt")) ;;
  run)   SLUG_ARGS=(--slugs-file "$HERE/ro_slugs_en200.txt") ;;
  full)  SLUG_ARGS=(--slugs-file "$HERE/ro_slugs_en200.txt") ;;
  *)
    echo "usage: $0 [smoke|run|full]" >&2
    echo "  RO defaults: BEAM=4 MIN_RR=0.22 (verified)  FPRT W_FPRT=-2 gate=1.0" >&2
    echo "  Nemotron RO arm runs LOCALLY via Ollama, not here." >&2
    exit 2 ;;
esac

OUT_DIR="$HERE/gaze-guided-text-generation/stories/output-ro"
mkdir -p "$OUT_DIR"
echo "[launcher] RO mode=$MODE beam=$BEAM max_len=$MAX_LEN gpu=$GPU min_rr=$MIN_RR lm=$LM"

common=(--language-model "$LM" --beam-size "$BEAM" --max-length "$MAX_LEN" --gpu "$GPU"
        --art-dir "$ART" --out-dir "$OUT_DIR")
surg=(--top-frac "$TOP_FRAC" --floor-k "$FLOOR_K" --cap-k "$CAP_K" --min-rr "$MIN_RR"
      --max-iters "$MAX_ITERS" --mode "$SURG_MODE" --window-radius "$WINDOW_RADIUS")

# ---------------------------------------------------------- A: baseline
echo; echo "[A] baseline: plain Llama + simple RO prompt"
python generate_simplification_baseline.py "${SLUG_ARGS[@]}" --prompt simple \
  "${common[@]}" --configs="0,0,0"

# ---------------------------------------------------------- B: presurgical
echo; echo "[B] presurgical -> Llama minimal RO prompt + gated FPRT"
python generate_simplification_pre.py "${SLUG_ARGS[@]}" --prompt minimal \
  "${common[@]}" --w-fprt "$W_FPRT" --w-rr "$W_RR_DRAFT" --entropy-threshold "$ENTROPY_THRESHOLD" \
  "${surg[@]/--cap-k $CAP_K/--cap-k $PRE_CAP_K}"

# ---------------------------------------------------------- C: surgical, no FPRT
echo; echo "[C] plain Llama draft -> RR-surgical (no FPRT)"
python generate_simplification_surgical.py "${SLUG_ARGS[@]}" --prompt simple \
  "${common[@]}" --w-fprt 0.0 --w-rr 0.0 --entropy-threshold 0.0 "${surg[@]}"

# ---------------------------------------------------------- D: surgical-on-gated
echo; echo "[D] gated FPRT draft -> RR-surgical"
python generate_simplification_surgical.py "${SLUG_ARGS[@]}" --prompt simple \
  "${common[@]}" --w-fprt "$W_FPRT" --w-rr "$W_RR_DRAFT" --entropy-threshold "$ENTROPY_THRESHOLD" \
  "${surg[@]}"

# ---------------------------------------------------------- E: FPRT ungated, no surgical
echo; echo "[E] FPRT (w=$W_FPRT, no gate) + simple prompt, no surgical"
python generate_simplification_baseline.py "${SLUG_ARGS[@]}" --prompt simple \
  "${common[@]}" --configs="$W_FPRT,0,0"

# NOTE: arm F (guarded surgical / BERTScore fidelity guard) is INTENTIONALLY
# DROPPED for Romanian. In English it was never run as a full scored arm — only
# probe-tuned offline (probe_guard_threshold.py / probe_guard_band.py), which
# concluded the BERTScore-vs-draft guard can't cleanly separate "de-specified"
# from "restructured" (0.40 catches ~0 distortions, 0.60 over-reverts). So EN's
# scorecard has arms A–E + Nemotron, NOT F. Running RO arm F would have no EN
# counterpart to compare against, breaking 1:1 cross-lingual parity. The guard
# code stays in the bundle (generate_simplification_surgical.py --guard-threshold)
# if you ever want to re-probe it; it's just not part of the scored RO run.

echo; echo "[launcher] Done. RO JSONLs in $OUT_DIR:"
ls -la "$OUT_DIR"/*.jsonl 2>/dev/null
