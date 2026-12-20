"""Split page text into 1 to 3 sentence windows (spec: Retrieval step 5).

Every window must fit in `max_tokens` together with the claim, because the ViFactCheck
encoders read at most 256 tokens. Reranking every window of 8 long pages would blow the
15 s budget, so a cheap word-overlap prefilter keeps the most promising windows
(at most `per_page` per page and `max_candidates` overall) before the reranker sees them.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_EN_SPLIT = re.compile(r"(?<=[.!?…])[\"”’)\]]*\s+(?=[\"“‘(\[]?[A-Z0-9À-Ỹ])")
_ABBREV = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|e\.g|i\.e|U\.S|No|Jr|Sr|Inc|Ltd|Co|TP|TS|PGS|GS|ThS)\.$")


@dataclass
class Window:
    page: int        # index into the page list
    text: str
    start: int       # first sentence index in the page


def approx_tokens(text: str) -> int:
    """Rough subword count when no tokenizer is given (about 1.4 pieces per word)."""
    return int(len(text.split()) * 1.4) + 1


_END = re.compile(r"[.!?…:;]['\"”’)\]]*$")


def _is_heading(line: str) -> bool:
    return not _END.search(line) and len(line.split()) <= 12


def split_sentences(text: str, lang: str) -> list[str]:
    # A short line with no closing punctuation is a heading or a link ("Hà Nội của người
    # miền Nam"), not a statement: the verifiers score such titles as Supported.
    paras = [p.strip() for p in re.split(r"\n+", text)
             if p.strip() and not _is_heading(p.strip())]
    out: list[str] = []
    for p in paras:
        sents: list[str] | None = None
        if lang == "vi":
            try:
                from underthesea import sent_tokenize
                sents = sent_tokenize(p)
            except Exception:   # underthesea missing or failing: regex fallback
                sents = None
        if sents is None:
            sents = []
            for piece in _EN_SPLIT.split(p):
                if sents and _ABBREV.search(sents[-1]):
                    sents[-1] = f"{sents[-1]} {piece}"
                else:
                    sents.append(piece)
        # Questions ("Hà Nội thuộc miền nào?") are headings or FAQ prompts, not evidence:
        # the verifiers read them as contradicting any claim with the same words.
        out.extend(s.strip() for s in sents
                   if len(s.strip()) >= 15 and not s.strip().rstrip("\"”’)]").endswith("?"))
    return out


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 1 or w.isdigit()}


def overlap(claim_words: set[str], text: str) -> float:
    w = _words(text)
    if not w or not claim_words:
        return 0.0
    return len(claim_words & w) / (len(claim_words) ** 0.5 * len(w) ** 0.25)


def make_windows(claim: str, texts: list[str], lang: str,
                 count_tokens: Callable[[str], int] = approx_tokens,
                 max_tokens: int = 256, per_page: int = 12,
                 max_candidates: int = 64) -> list[Window]:
    claim_tokens = count_tokens(claim)
    cw = _words(claim)
    chosen: list[tuple[float, Window]] = []
    for pi, text in enumerate(texts):
        sents = split_sentences(text, lang)
        seen: set[str] = set()
        cands: list[tuple[float, Window]] = []
        for i in range(len(sents)):
            for size in (1, 2, 3):
                if i + size > len(sents):
                    break
                win = " ".join(sents[i:i + size])
                if win in seen:
                    continue
                if claim_tokens + count_tokens(win) + 3 > max_tokens:
                    break          # longer windows from this start only get longer
                seen.add(win)
                # Small bonus for context so a 2-3 sentence window can beat its own core.
                score = overlap(cw, win) * (1 + 0.05 * (size - 1))
                cands.append((score, Window(pi, win, i)))
        cands.sort(key=lambda t: t[0], reverse=True)
        chosen.extend(cands[:per_page])
    chosen.sort(key=lambda t: t[0], reverse=True)
    return [w for _, w in chosen[:max_candidates]]
