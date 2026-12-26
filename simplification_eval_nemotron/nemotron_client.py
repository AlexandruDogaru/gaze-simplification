"""Minimal Ollama client for nemotron-3-ultra:cloud, returning the simplified text only.

Discards the internal `thinking` field — we only need the visible response.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from textwrap import dedent

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "nemotron-3-ultra:cloud"

SIMPLIFY_PROMPT = dedent("""\
    You are an editor at Newsela. You rewrite real news articles so a young child (around 7-9 years old) can read them on their own. Your job is to produce a shorter, simpler version of the article below — still a real news article, same story, same angle, but genuinely easier and shorter.

    A Newsela "easy" version is roughly HALF the length of the original. Aim for that. Do not rephrase line-by-line — actively cut.

    What to cut:
    - Background context, history, and "why this matters" passages that aren't essential to the main event.
    - Secondary sources, extra examples, and quotes from people other than the main one or two figures.
    - Asides, parentheticals, and explanatory clauses that a child wouldn't need.
    - Repetition: if a fact appears twice, say it once.

    What to keep:
    - The lead: who, what, where, when.
    - Every named entity (people, places, organizations), dates, and numbers in the parts you keep.
    - At least one direct quotation from the main subject, lightly edited if it contains jargon.
    - The central angle of the story — don't change what the article is about.

    How to write:
    - Use short sentences. One idea per sentence. Aim for 12 words or fewer most of the time.
    - Use everyday words. Replace any word a 7-year-old wouldn't know.
    - Use simple subject-verb-object structures. Avoid embedded clauses, semicolons, and complex punctuation.
    - Keep it as flowing news prose with short paragraphs. No bullet points, headers, or summaries.

    Output ONLY the rewritten article. No preamble, no commentary, no meta-text.

    ARTICLE:
    \"\"\"
    {article}
    \"\"\"
    """)


def simplify(article: str, temperature: float = 0.2, max_tokens: int = 4096, timeout: int = 600) -> dict:
    """Send the article to Nemotron-Ultra, return {'output': str, 'raw': dict}.

    `output` is the visible content (no `thinking`). `raw` keeps the full response
    for logging/debugging (token counts, thinking length, finish reason).
    """
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": SIMPLIFY_PROMPT.format(article=article)}],
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        # Re-raise with the status code easily inspectable as `.code`.
        raise

    msg = raw.get("message", {})
    content = (msg.get("content") or "").strip()
    return {
        "output": content,
        "raw": raw,
        "thinking_chars": len(msg.get("thinking") or ""),
        "done_reason": raw.get("done_reason"),
        "eval_count": raw.get("eval_count"),
        "prompt_eval_count": raw.get("prompt_eval_count"),
    }


if __name__ == "__main__":
    from pathlib import Path
    art = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/en_all/10dollarbill-woman.en.0.txt")
    text = art.read_text(encoding="utf-8").strip()
    print(f"Source v0: {len(text)} chars, {len(text.split())} words. Calling Nemotron-Ultra...")
    r = simplify(text)
    print(f"\ndone_reason={r['done_reason']}  thinking={r['thinking_chars']} chars  "
          f"prompt_tokens={r['prompt_eval_count']}  out_tokens={r['eval_count']}")
    print(f"Output: {len(r['output'])} chars, {len(r['output'].split())} words")
    print("\n--- OUTPUT (first 500 chars) ---")
    print(r["output"][:500])
