"""Romanian Nemotron client — translated Newsela-editor prompt.

Same Ollama Cloud backend (nemotron-3-ultra:cloud) and HTTP shape as the English
client, but the system prompt is in Romanian so instructions and source share
the language. Output is also in Romanian.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from textwrap import dedent

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "nemotron-3-ultra:cloud"

# Romanian translation of the locked English prompt. Same structure, same
# editorial intent, same output constraints — just in Romanian so the model
# reasons and writes in the target language without code-switching.
SIMPLIFY_PROMPT = dedent("""\
    Ești editor la Newsela. Rescrii articole de știri reale astfel încât un copil mic (între 7 și 9 ani) să le poată citi singur. Sarcina ta este să produci o versiune mai scurtă și mai simplă a articolului de mai jos — în continuare un articol de știri real, aceeași poveste, același unghi, dar autentic mai ușor și mai scurt.

    O versiune Newsela „simplă" are aproximativ JUMĂTATE din lungimea originalului. Țintește acolo. Nu reformula propoziție cu propoziție — taie activ.

    Ce să tai:
    - Contextul, istoricul și pasajele „de ce contează" care nu sunt esențiale pentru evenimentul principal.
    - Surse secundare, exemple suplimentare și citate de la alți oameni decât figura principală sau primele două.
    - Paranteze, parantezări și propoziții explicative pe care un copil nu ar avea nevoie să le citească.
    - Repetiții: dacă un fapt apare de două ori, spune-l o singură dată.

    Ce să păstrezi:
    - Lead-ul: cine, ce, unde, când.
    - Toate entitățile nominale (persoane, locuri, organizații), datele și numerele din părțile pe care le păstrezi.
    - Cel puțin un citat direct de la subiectul principal, editat ușor dacă conține jargon.
    - Unghiul central al poveștii — nu schimba despre ce este articolul.

    Cum să scrii:
    - Folosește propoziții scurte. O idee per propoziție. Țintește 12 cuvinte sau mai puțin de cele mai multe ori.
    - Folosește cuvinte simple, de zi cu zi. Înlocuiește orice cuvânt pe care un copil de 7 ani nu l-ar ști.
    - Folosește structuri simple subiect-verb-complement. Evită propozițiile subordonate, punctul și virgula și punctuația complexă.
    - Păstrează formatul de proză fluentă de știri, cu paragrafe scurte. Fără liste cu marcatori, titluri sau rezumate.

    Scrie DOAR articolul rescris. Fără introducere, fără comentarii, fără meta-text.

    ARTICOLUL:
    \"\"\"
    {article}
    \"\"\"
    """)


def simplify(article: str, temperature: float = 0.2, max_tokens: int = 4096, timeout: int = 600) -> dict:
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
    except urllib.error.HTTPError:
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
    art = (Path(__file__).resolve().parents[1] / "newsela_exploration/splits_with_5v/ro_all/10dollarbill-woman.ro.0.txt")
    text = art.read_text(encoding="utf-8").strip()
    print(f"Source RO v0: {len(text)} chars, {len(text.split())} words. Calling Nemotron-Ultra...")
    r = simplify(text)
    print(f"\ndone_reason={r['done_reason']}  thinking={r['thinking_chars']} chars  "
          f"prompt_tokens={r['prompt_eval_count']}  out_tokens={r['eval_count']}")
    print(f"Output: {len(r['output'])} chars, {len(r['output'].split())} words")
    print("\n--- OUTPUT (first 500 chars) ---")
    print(r["output"][:500])
