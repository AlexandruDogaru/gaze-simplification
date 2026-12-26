"""Agg-LENS (Maddela & Alva-Manchego, NAACL 2025) for the v3 arms + Nemotron.

Faithful port of the official implementation
(cardiffnlp/document-simplification, metrics/agg_metric_graph.py):
  1. sentence-tokenize complex C (v0), simplification S, reference R
  2. score sentence pairs with the BERT_wiki aligner (Jiang et al. 2020);
     edges (c_i,s_j) and (c_i,r_k) where P(aligned) > 0.5
  3. BFS connected components seeded from c/s nodes; runs of consecutive
     unaligned singletons of the same type are merged
  4. per component: concat c/s/r sentences -> LENS(src, mt, [ref]);
     document score = mean over components; multi-ref -> max over refs
Adaptations: MPS instead of cuda:0, direct tokenizer call instead of the
removed glue_convert_examples_to_features (same model, same max_length=128,
P(aligned) = softmax(logits)[0] as in the original label order).

Usage: python3 score_agglens.py [--smoke N] [--refs 2,3]
Writes results/agglens_fixedv2v3.csv (or v-suffix matching --refs).
"""
from __future__ import annotations

import csv
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = (Path(__file__).resolve().parents[1] / "h100_payload_v3")
RES = ROOT / "results"
ART = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all")
NEM = (Path(__file__).resolve().parents[1] / "simplification_eval_nemotron/outputs/generated")
BERT_PATH = ROOT / "BERT_wiki"
REFS = tuple(int(v) for v in (sys.argv[sys.argv.index("--refs") + 1] if "--refs" in sys.argv else "2,3").split(","))
OUT = RES / f"agglens_nemrr_v{'v'.join(str(v) for v in REFS)}.csv"
CKPT = RES / f"agglens_nemrr_triples_v{'v'.join(str(v) for v in REFS)}.jsonl"
THRESHOLD = 0.5
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def sent_tokenize(text: str) -> list[str]:
    import nltk
    try:
        return nltk.sent_tokenize(text)
    except LookupError:
        nltk.download("punkt", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        return nltk.sent_tokenize(text)


class Aligner:
    def __init__(self) -> None:
        from transformers import BertForSequenceClassification, BertTokenizerFast
        self.tok = BertTokenizerFast.from_pretrained(str(BERT_PATH), do_lower_case=True)
        self.model = BertForSequenceClassification.from_pretrained(str(BERT_PATH)).to(DEVICE).eval()

    @torch.no_grad()
    def pair_scores(self, pairs: list[tuple[str, str]], batch_size: int = 64) -> list[float]:
        """P(aligned) per (text_a, text_b) pair."""
        out: list[float] = []
        for i in range(0, len(pairs), batch_size):
            chunk = pairs[i:i + batch_size]
            enc = self.tok([a for a, _ in chunk], [b for _, b in chunk],
                           max_length=128, truncation=True, padding=True, return_tensors="pt").to(DEVICE)
            logits = self.model(**enc).logits.float().cpu()
            probs = torch.softmax(logits, dim=-1)[:, 0]
            out.extend(probs.tolist())
            del enc, logits, probs
            if DEVICE == "mps":
                torch.mps.empty_cache()  # prevent allocator blowup on long articles
        return out

    def matrix(self, rows: list[str], cols: list[str]) -> np.ndarray:
        scores = self.pair_scores([(r, c) for r in rows for c in cols])
        return np.array(scores).reshape((len(rows), len(cols)))


def construct_graph(adj: dict, matrix: np.ndarray, label_row: str, label_col: str) -> None:
    m, n = matrix.shape
    for i in range(m):
        x = label_row + str(i)
        for j in range(n):
            y = label_col + str(j)
            adj.setdefault(x, [])
            adj.setdefault(y, [])
            if matrix[i][j] > THRESHOLD:
                adj[x].append(y)
                adj[y].append(x)


def bfs(adj: dict) -> list[set]:
    groups, visited = [], set()
    for key in adj:
        if key not in visited and (key.startswith("s") or key.startswith("c")):
            queue, group = [key], set()
            while queue:
                node = queue.pop()
                visited.add(node)
                group.add(node)
                for child in adj.get(node, []):
                    if child not in visited:
                        queue.append(child)
            groups.append(group)
    return groups


def merge_node_groups(groups: list[set]) -> list[set]:
    singles, merged = [], []
    for g in groups:
        (merged if len(g) > 1 else singles).append(g)
    for start in ("c", "s", "r"):
        runs = sorted((int(list(g)[0][1:]), int(list(g)[0][1:]) + 1)
                      for g in singles if list(g)[0].startswith(start))
        while len(runs) > 1:
            if runs[0][1] == runs[1][0]:
                node = runs.pop(0)
                runs[0] = (node[0], runs[0][1])
            else:
                node = runs.pop(0)
                merged.append({start + str(i) for i in range(node[0], node[1])})
        if len(runs) == 1:
            node = runs.pop(0)
            merged.append({start + str(i) for i in range(node[0], node[1])})
    return merged


def components(csents, ssents, rsents, cs_mat, cr_mat) -> list[tuple[str, str, str]]:
    adj: dict = {}
    construct_graph(adj, cr_mat, "c", "r")
    construct_graph(adj, cs_mat, "c", "s")
    triples = []
    for group in merge_node_groups(bfs(adj)):
        if any(g.startswith("s") or g.startswith("c") for g in group):
            ci = sorted(int(n[1:]) for n in group if n.startswith("c"))
            si = sorted(int(n[1:]) for n in group if n.startswith("s"))
            ri = sorted(int(n[1:]) for n in group if n.startswith("r"))
            triples.append((" ".join(csents[i] for i in ci),
                            " ".join(ssents[i] for i in si),
                            " ".join(rsents[i] for i in ri)))
    return triples


def arm_of(name: str) -> str:
    if "nemotron" in name:
        return "NEM"
    if "presurgical" in name:
        return "pre"
    if "gate1_surg" in name:
        return "surg_fprt"
    if "gate0_surg" in name:
        return "surg"
    if "wfm2" in name:
        return "base_fprt"
    return "base"


def main() -> None:
    limit = int(sys.argv[sys.argv.index("--smoke") + 1]) if "--smoke" in sys.argv else None

    outs: dict[tuple[str, str], str] = {}
    ARM_FILES = {
        "nem_simple": RES / "nemotron-simple-baseline.jsonl",
        "nem_simple_rr": RES / "nemotron-simple-surgical-rr.jsonl",
    }
    for arm, f in ARM_FILES.items():
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                outs[(arm, r["slug"])] = r["output_text"]
    slugs = sorted({s for a, s in outs if a == "nem_simple"})
    if limit:
        slugs = slugs[:limit]

    arms = sorted({a for a, _ in outs})

    # phase 1+2: alignment + graph -> component triples (checkpointed per slug)
    all_triples: list[dict] = []  # {arm, slug, ref_v, src, mt, ref}
    done_slugs: set[str] = set()
    if CKPT.exists():
        for line in CKPT.read_text().splitlines():
            if line.strip():
                t = json.loads(line)
                all_triples.append(t)
                done_slugs.add(t["slug"])
        print(f"resuming: {len(done_slugs)} slugs already aligned "
              f"({len(all_triples)} components)", flush=True)

    aligner = Aligner() if len(done_slugs) < len(slugs) else None
    ckpt_f = open(CKPT, "a")
    t0 = time.time()
    for k, slug in enumerate(slugs, 1):
        if slug in done_slugs:
            continue
        try:
            c_text = (ART / f"{slug}.en.0.txt").read_text().strip().replace("\n", " ")
            refs = {v: (ART / f"{slug}.en.{v}.txt").read_text().strip().replace("\n", " ")
                    for v in REFS}
        except FileNotFoundError:
            continue
        csents = sent_tokenize(c_text)
        rsents = {v: sent_tokenize(t) for v, t in refs.items()}
        cr = {v: aligner.matrix(csents, rs) for v, rs in rsents.items()}
        slug_triples = []
        for arm in arms:
            if (arm, slug) not in outs:
                continue
            ssents = sent_tokenize(outs[(arm, slug)].replace("\n", " "))
            cs = aligner.matrix(csents, ssents)
            for v in REFS:
                for src, mt, ref in components(csents, ssents, rsents[v], cs, cr[v]):
                    slug_triples.append({"arm": arm, "slug": slug, "ref_v": v,
                                         "src": src.lower(), "mt": mt.lower(), "ref": ref.lower()})
        for t in slug_triples:
            ckpt_f.write(json.dumps(t) + "\n")
        ckpt_f.flush()
        all_triples.extend(slug_triples)
        if DEVICE == "mps":
            torch.mps.empty_cache()  # MPS allocator grows unboundedly otherwise
        el = time.time() - t0
        print(f"  aligned {k}/{len(slugs)} {slug} ({el:.0f}s elapsed, "
              f"{len(all_triples)} components)", flush=True)

    print(f"alignment done: {len(all_triples)} components", flush=True)

    # phase 3: one batched LENS pass
    from lens import LENS, download_model
    model = LENS(download_model("davidheineman/lens"), rescale=True)
    pred = model.model.predict(
        [{"src": t["src"], "mt": t["mt"], "ref": t["ref"]} for t in all_triples],
        batch_size=32, devices=[0] if DEVICE == "mps" else None,
        accelerator="mps" if DEVICE == "mps" else "auto",
        num_workers=0, progress_bar=True,
    )
    for t, s in zip(all_triples, pred.scores):
        t["score"] = s * 100

    # aggregate: mean over components per (arm, slug, ref), then max over refs
    agg: dict[tuple[str, str, int], list[float]] = {}
    for t in all_triples:
        agg.setdefault((t["arm"], t["slug"], t["ref_v"]), []).append(t["score"])
    final: dict[tuple[str, str], dict] = {}
    for (arm, slug, v), scores in agg.items():
        d = final.setdefault((arm, slug), {})
        d[f"agglens_v{v}"] = sum(scores) / len(scores)
        d[f"ncomp_v{v}"] = len(scores)
    with open(OUT, "w", newline="") as f:
        cols = ["arm", "slug", "agglens"] + [f"agglens_v{v}" for v in REFS] + [f"ncomp_v{v}" for v in REFS]
        w = csv.writer(f)
        w.writerow(cols)
        for (arm, slug), d in sorted(final.items()):
            per_ref = [d.get(f"agglens_v{v}", float("nan")) for v in REFS]
            w.writerow([arm, slug, max(per_ref)] + per_ref + [d.get(f"ncomp_v{v}") for v in REFS])
    print(f"wrote {OUT}")

    import pandas as pd
    from scipy import stats
    df = pd.read_csv(OUT)
    print(df.groupby("arm").agglens.mean().round(2).sort_values(ascending=False))
    wide = df.pivot(index="slug", columns="arm", values="agglens")
    if "nem_simple" in wide and "nem_simple_rr" in wide:
        d = (wide["nem_simple_rr"] - wide["nem_simple"]).dropna()
        print(f"paired nem_simple_rr - nem_simple (draft): Δ={d.mean():+6.2f}  "
              f"wins={(d > 0).sum()}/{len(d)}  p={stats.wilcoxon(d).pvalue:.1e}")


if __name__ == "__main__":
    main()
