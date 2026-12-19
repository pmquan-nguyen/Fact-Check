"""The readable answer: a template by default, or Qwen3 8B through Ollama (milestone v3).

The LLM never decides the label. It sees only the verdict and the cited evidence windows,
must put [n] after every claim, and may not add outside facts. The backend then removes
any [n] that is not in the citation list; if nothing usable is left, the template is used.
"""
from __future__ import annotations

import json
import re

import httpx

from backend.config import settings

_MARK = re.compile(r"\[(\d+)\]")
_THINK = re.compile(r"<think>.*?</think>", re.S)


def clip(text: str, n: int = 280) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


def check_citations(text: str, valid: set[int]) -> str:
    """Drop every [n] whose n is not a real citation number, then tidy spaces."""
    text = _MARK.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text)
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


T = {
    "en": {
        "TRUE": "The evidence supports this hypothesis {m}.",
        "FALSE": "The evidence contradicts this hypothesis {m}.",
        "quote": "{domain} says: “{ev}” [{n}].",
        "also_s": "{domain} also supports it [{n}].",
        "also_c": "{domain} contradicts it [{n}].",
        "disagree": "The sources disagree, so the answer is Not Given.",
        "side_s": "{domain} supports it [{n}].",
        "side_c": "{domain} contradicts it [{n}].",
        "none": "No decisive evidence was found for this hypothesis, so the answer is Not Given.",
        "close": "The closest pages that were checked neither clearly support nor contradict it.",
        "nopage": "Web search returned no usable page.",
    },
    "vi": {
        "TRUE": "Bằng chứng ủng hộ giả thuyết này {m}.",
        "FALSE": "Bằng chứng mâu thuẫn với giả thuyết này {m}.",
        "quote": "{domain} viết: “{ev}” [{n}].",
        "also_s": "{domain} cũng ủng hộ [{n}].",
        "also_c": "{domain} lại mâu thuẫn [{n}].",
        "disagree": "Các nguồn mâu thuẫn nhau, nên kết luận là Not Given.",
        "side_s": "{domain} ủng hộ [{n}].",
        "side_c": "{domain} mâu thuẫn [{n}].",
        "none": "Không tìm thấy bằng chứng quyết định cho giả thuyết này, nên kết luận là Not Given.",
        "close": "Các trang gần nhất đã đọc không ủng hộ cũng không bác bỏ rõ ràng.",
        "nopage": "Tìm kiếm web không trả về trang nào dùng được.",
    },
}


def template(answer: str, reason: str, citations: list[dict], checked: list[dict], lang: str) -> str:
    t = T["vi" if lang == "vi" else "en"]
    if answer in ("TRUE", "FALSE"):
        stance = "SUPPORTS" if answer == "TRUE" else "CONTRADICTS"
        main = [c for c in citations if c["stance"] == stance]
        other = [c for c in citations if c["stance"] != stance]
        top = main[0]
        out = [t[answer].format(m="".join(f"[{c['n']}]" for c in main[:3])),
               t["quote"].format(domain=top["domain"], ev=clip(top["evidence"]), n=top["n"])]
        if len(main) > 1:
            out.append(t["also_s" if answer == "TRUE" else "also_c"].format(domain=main[1]["domain"], n=main[1]["n"]))
        if other:
            out.append(t["also_c" if answer == "TRUE" else "also_s"].format(domain=other[0]["domain"], n=other[0]["n"]))
        return " ".join(out[:4])
    if reason == "sources_disagree" and citations:
        out = [t["disagree"]]
        for stance, key in (("SUPPORTS", "side_s"), ("CONTRADICTS", "side_c")):
            c = next((c for c in citations if c["stance"] == stance), None)
            if c:
                out.append(t[key].format(domain=c["domain"], n=c["n"]))
        return " ".join(out)
    return " ".join([t["none"], t["close"] if checked else t["nopage"]])


PROMPT = """You write the short answer of a fact-checking tool. The verdict is already decided; do not change it.
Hypothesis: {hypothesis}
Verdict: {verdict} ({reason})
Evidence (the only facts you may use):
{evidence}

Write 2 to 4 sentences in {language}. State the verdict first. End every factual sentence with the
citation numbers it relies on, like [1] or [1][2]. Use only the numbered evidence above, add no other
facts, and do not invent citation numbers. Output only the answer text."""

LABEL = {"TRUE": "True", "FALSE": "False", "NOT_GIVEN": "Not Given"}


async def ollama_answer(client: httpx.AsyncClient, hypothesis: str, answer: str, reason: str,
                        citations: list[dict], lang: str) -> str | None:
    if not citations:
        return None
    evidence = "\n".join(f"[{c['n']}] ({c['domain']}, {c['stance'].lower()}) {clip(c['evidence'], 600)}"
                         for c in citations)
    prompt = PROMPT.format(hypothesis=hypothesis, verdict=LABEL[answer], reason=reason.replace("_", " "),
                           evidence=evidence, language="Vietnamese" if lang == "vi" else "English")
    try:
        r = await client.post(f"{settings.ollama_url}/api/chat", timeout=60.0, json={
            "model": settings.ollama_model, "stream": False, "think": False,
            "options": {"temperature": 0.2, "num_ctx": 8192},
            "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = r.json().get("message", {}).get("content", "")
    except (httpx.HTTPError, json.JSONDecodeError, KeyError):
        return None
    text = check_citations(_THINK.sub("", text), {c["n"] for c in citations})
    if not _MARK.search(text):
        return None       # an answer with no valid citation is not allowed
    return text


async def ollama_queries(client: httpx.AsyncClient, hypothesis: str, lang: str) -> list[str]:
    """1 to 2 search variants that keep the key entities and numbers."""
    prompt = (f"Write 2 short web search queries ({'Vietnamese' if lang == 'vi' else 'English'}) to check "
              f"this claim. Keep every name, place, date and number. One query per line, nothing else.\n"
              f"Claim: {hypothesis}")
    try:
        r = await client.post(f"{settings.ollama_url}/api/chat", timeout=30.0, json={
            "model": settings.ollama_model, "stream": False, "think": False,
            "options": {"temperature": 0.2},
            "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = _THINK.sub("", r.json().get("message", {}).get("content", ""))
    except (httpx.HTTPError, json.JSONDecodeError, KeyError):
        return []
    lines = [re.sub(r"^[\s\-*\d.)\"']+|[\"']+$", "", ln).strip() for ln in text.splitlines()]
    return [ln for ln in lines if 3 <= len(ln) <= 200][:2]
