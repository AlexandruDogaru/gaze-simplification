# Romanian H100 payload

Cross-lingual replication of the v3 RR-surgical experiment, in Romanian.
Llama-3.2-3B-Instruct + **RoGPT2-base** gaze models (FPRT + RR, two separate
single-head regression models), on the **same 200 articles** as the English v3
run (`ro_slugs_en200.txt`), translated to Romanian.

## Arms (run by `./run_on_h100.sh smoke|run|full`)

Arms A–E (the arms English v3 actually **scored**):
A baseline · B presurgical · C surgical(no FPRT) · D surgical-on-gated ·
E FPRT-ungated.

EN arm F (guarded-surgical / BERTScore fidelity guard) is **dropped** here: in
English it was only probe-tuned offline, never run as a scored arm, so running it
in RO would have no EN counterpart. The guard code stays in the bundle
(`--guard-threshold`) for re-probing, but it's not in the scored run.

**The Nemotron RO arm runs LOCALLY via Ollama, not here** (`ro_chapter/nemotron_ro/`,
`gen_nemotron_rr_surgical_ro.py`) — simple-prompt baseline + RR-surgical, mirroring
the EN headroom experiment.

## Romanian-specific differences from English v3 (all deliberate, verified)

| knob | English v3 | Romanian | why |
|---|---|---|---|
| gaze backbone | GPT-2 (EN) | **RoGPT2-base** | Romanian-native |
| FPRT/RR checkpoints | trf_gaze_model.pt / rr_only.pt | **ro_fprt_model.pt / ro_rr_model.pt** | trained on MultiplEYE-RO |
| RR head | logit + sigmoid | **regression, NO sigmoid** | RO model regresses the rate directly |
| BEAM | 8 | **4** (all arms) | speed; FPRT re-ranks over 4 candidates (consistent within RO) |
| MIN_RR | 0.15 | **0.22** | VERIFIED: EN 0.15 selects 100% of RO sentences (see `../gaze_ro/THRESHOLD_DECISION.md`) |
| articles | `*.en.0.txt` | `*.ro.0.txt` in `ro_sources/` | translated Newsela |
| prompts | English | **all 6 translated to Romanian** | LM must read RO instructions |
| slugs | 1000-story list | **the same 200 as EN v3** (`ro_slugs_en200.txt`) | apples-to-apples cross-lingual |

The RO-adapted scorer is `gaze-guided-text-generation/gaze/gaze_score.py`
(loads RoGPT2 GazeRegressor, denormalizes both heads via stored mean/std).

## Deploy

```bash
# Mac (-h dereferences any symlinks):
tar -czhf gaze-experiment-ro.tar.gz -C ro_chapter/h100_payload_ro .
scp gaze-experiment-ro.tar.gz user@h100-host:~/
ssh user@h100-host
mkdir -p ~/gaze-experiment-ro && tar -xzf ~/gaze-experiment-ro.tar.gz -C ~/gaze-experiment-ro
cd ~/gaze-experiment-ro
# reuse a venv from a previous payload, or:
pip install -r gaze-guided-text-generation/requirements-remote.txt
# RoGPT2-base downloads from HF on first run (readerbench/RoGPT2-base).
# Llama-3.2-3B is GATED on HF — log in first:
huggingface-cli login      # paste your HF token (needs Llama-3 access granted)

./run_on_h100.sh smoke     # 5 articles, arms A–E — RUN THIS FIRST
```

**ALWAYS smoke first**, then inspect the output before the 200-run. The smoke
catches HF auth, RoGPT2 download, the RO gaze scorer loading on CUDA (only tested
on CPU/MPS locally), and — most importantly — **whether the model's Romanian is
acceptable**.

### Model choice (COMPUTE-CONSTRAINED — keep it small)

The run is compute/time-bound, so **do NOT use a 7B Romanian model** (RoLlama2/
RoMistral/RoGemma are all 7B → ~2.3× slower). Stay ≤3B. Two candidates, both
≤3B — **smoke BOTH and compare** before committing the 200-run:

```bash
# 1) Llama-3.2-3B (default; SAME model as the English experiment → cleanest
#    directional replication, but English-first so Romanian may be weak):
./run_on_h100.sh smoke

# 2) Gemma-2-2B (SMALLER than Llama-3.2-3B → faster, and notably stronger
#    multilingual/Romanian):
LM=google/gemma-2-2b-it ./run_on_h100.sh smoke

# compare the Romanian quality of the two baselines:
for m in llama3b google_gemma; do echo "== $m =="; \
  python3 -c "import json,glob; f=glob.glob('gaze-guided-text-generation/stories/output-ro/*baseline*beam4*.jsonl'); print(json.loads(open(f[0]).readline())['output_text'][:400])"; done
```

Pick by: (a) is the Romanian natural / not drifting to English? (b) speed.
- Llama-3B Romanian **good enough** → keep it (best replication of English).
- Llama-3B **bad**, Gemma-2-2B better → `LM=google/gemma-2-2b-it ./run_on_h100.sh run`
  (and note the model differs from English in the write-up — acceptable since the
  claim is *directional* replication, not magnitude; see `BEAM_DECISION.md`).

> NOTE: there is no well-maintained Romanian-finetuned instruct model at the 3B
> scale — the RO ecosystem (OpenLLM-Ro) standardized on 7B, which the compute
> budget rules out. Gemma-2-2B (multilingual, not RO-finetuned) is the
> better-Romanian-without-going-bigger option.

Outputs land in `gaze-guided-text-generation/stories/output-ro/` (one JSONL per
arm). Copy back to the Mac for scoring with the RO eval stack (ReaderBench-RO
grade / LEMI / FKGL-RO, D-SARI/SARI/Agg-LENS vs RO Newsela refs).

## Knobs (override via env)

```
BEAM=4  MIN_RR=0.22  W_FPRT=-2.0  ENTROPY_THRESHOLD=1.0
TOP_FRAC=0.20  FLOOR_K=2  CAP_K=5  PRE_CAP_K=8  GUARD_THRESHOLD=0.40
LIMIT=200  MAX_LEN=800  GPU=0  LM=meta-llama/Llama-3.2-3B-Instruct
```

> If you retrain the RO RR model, **rerun `../gaze_ro/verify_threshold_ro.py`**
> and update MIN_RR — the right floor moves with the model's output distribution.
