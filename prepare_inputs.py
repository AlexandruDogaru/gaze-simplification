"""Build pipeline and ablation inputs from the corpus and generated results.

Run from anywhere, after the corpus folders in DATA.md are in place:
  python prepare_inputs.py sources   # v0 articles for the EN and RO pipelines
  python prepare_inputs.py ablation  # drafts + v0/v4 refs, after the pipelines ran

The outputs contain licensed text and are git-ignored.
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "newsela_exploration/splits_with_5v"
SOURCES = {
    "en": ROOT / "h100_payload_v3/newsela_sources",
    "ro": ROOT / "ro_chapter/h100_payload_ro/ro_sources",
}
# RR-surgical arm without FPRT: its draft_text is what the ablation rewrites.
ABLATION = {
    "en": ("h100_payload_v3/results/llama3b-simple-surgical-draft_wf0-wr0-gate0_surg"
           "-window1-tf0.2-fk2-ck5-mr0.15-it1-beam8.jsonl",
           "h100_payload_ablation", "drafts_200.jsonl"),
    "ro": ("ro_chapter/h100_payload_ro/results/llama3b-simple-surgical-draft_wf0-wr0-gate0_surg"
           "-window1-tf0.2-fk2-ck5-mr0.22-it1-beam4.jsonl",
           "h100_payload_ablation_ro", "drafts_ro_200.jsonl"),
}


def sources():
    for lang, dest in SOURCES.items():
        dest.mkdir(parents=True, exist_ok=True)
        files = sorted((CORPUS / f"{lang}_all").glob(f"*.{lang}.0.txt"))
        for f in files:
            shutil.copyfile(f, dest / f.name)
        print(f"{lang}: {len(files)} sources -> {dest.relative_to(ROOT)}")


def ablation():
    for lang, (results, folder, name) in ABLATION.items():
        lines = (ROOT / results).read_text(encoding="utf-8").splitlines()
        rows = [json.loads(line) for line in lines if line.strip()]
        out = ROOT / folder / "drafts" / name
        refs = ROOT / folder / "refs"
        out.parent.mkdir(parents=True, exist_ok=True)
        refs.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({"slug": r["slug"], "draft_text": r["draft_text"]},
                                    ensure_ascii=False) + "\n")
                for v in (0, 4):
                    fname = f"{r['slug']}.{lang}.{v}.txt"
                    shutil.copyfile(CORPUS / f"{lang}_all" / fname, refs / fname)
        print(f"{lang}: {len(rows)} drafts -> {out.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["sources", "ablation"])
    {"sources": sources, "ablation": ablation}[ap.parse_args().what]()
