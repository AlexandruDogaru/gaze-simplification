# Beam-width decision for the Romanian run

**Decision: BEAM=4 for all arms.** Justified below — it is not merely a speed
preference; it follows from what comparison is actually valid.

## How beam interacts with each arm (from the code)

Beam search re-ranks candidates by `token_logprob + w_fprt·fprt + w_rr·rr`.

- **Arms C, F** (`w_fprt=0, w_rr=0`): gaze terms vanish → plain beam search.
  Beam width affects only raw LM fluency.
- **Arms B, D, E** (`w_fprt=-2`): FPRT re-ranks. Beam width = how many candidates
  FPRT chooses among, so it is part of the treatment mechanism, not just quality.

## Why beam=4 everywhere is correct (not just convenient)

The tempting worry: "changing beam 8→4 weakens the FPRT arms / breaks comparison
with English." But a strict **cross-lingual magnitude comparison was never
valid**, for reasons independent of beam:

1. **Different gaze models.** EN = GPT-2 on EMTeC (~50k labelled words, FPRT
   R²≈0.355). RO = RoGPT2-base on MultiplEYE (~1,166 words / 12 texts, FPRT
   R²≈0.20). Different backbone, ~43× less data, different signal quality.
2. **Different texts.** RO is Google-translated Newsela; EN is native.
3. **Different RR threshold.** Already 0.15 (EN) vs 0.22 (RO) — and it *had* to
   change (EN's 0.15 selects 100% of RO sentences).

Matching beam=8 would fix *one* of these four differences while three remain, so
"RO magnitude == EN magnitude" is not a claim the experiment can support no
matter what beam is chosen.

**Therefore the only valid comparison is WITHIN Romanian** — RR-surgical vs the
RO baseline, all arms sharing identical settings. For that, beam=4 everywhere is
exactly right: it keeps the within-RO comparison clean and fair, and the speed
win (~2× vs beam=8) is free because there is no cross-language magnitude claim to
protect.

## How to frame it in the thesis

The cross-lingual chapter tests **directional replication**, not numeric
equivalence:

> "We replicate the RR-surgical method in Romanian — same architecture, same
> pipeline — and test whether the *finding* holds: does RR-targeted surgical
> rewriting improve simplification over the Romanian baseline, as it did in
> English? We do not compare absolute magnitudes across languages: the gaze
> models are trained on different corpora (EMTeC vs MultiplEYE, ~43× different
> size), the texts are translated, and the RR threshold is recalibrated — so the
> cross-lingual question is one of directional replication."

This turns beam=4, the recalibrated threshold, the translated texts, and the
different gaze data from "limitations" into a deliberately-scoped claim.

## If you later DO want a magnitude comparison

You'd need to control all four factors (match beam, match RR-model quality, use
native RO text, match the threshold derivation) — which isn't achievable with
the available RO gaze data. So the directional-replication framing is not a
fallback; it's the only honest claim the data supports.
