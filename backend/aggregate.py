r"""Verdict aggregation (spec: Verdict aggregation).

Each window i has reranker relevance r_i (0..1), source weight c_i (1.0 allowlisted,
0.7 other) and verifier probabilities p_i(S), p_i(R), p_i(N).

    S = max_i r_i c_i p_i(S)        R = max_i r_i c_i p_i(R)

| Condition                         | Answer                                     |
|-----------------------------------|--------------------------------------------|
| S >= tau and S - R >= delta       | TRUE  (supported_by_evidence)              |
| R >= tau and R - S >= delta       | FALSE (contradicted_by_evidence)           |
| max(S, R) >= tau, gap under delta | NOT_GIVEN (sources_disagree, both cited)   |
| neither reaches tau               | NOT_GIVEN (no_decisive_evidence)           |

The spec's third row says "S >= tau and R >= tau"; this code also sends the case
"one side >= tau, the other just under it, gap under delta" there, because neither of
the first two rows applies and the evidence is split rather than missing.

Confidence = the winning score (S, R, or 1 - max(S, R) for NOT_GIVEN). max, not mean:
one clear sentence from a good source is enough, and unrelated sentences must not
water it down.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class ScoredWindow:
    url: str
    title: str
    domain: str
    published: str
    retrieved_at: str
    text: str
    relevance: float
    source_weight: float
    probs: dict            # {"S": p, "R": p, "N": p}

    @property
    def ws(self) -> float:
        return self.relevance * self.source_weight * self.probs["S"]

    @property
    def wr(self) -> float:
        return self.relevance * self.source_weight * self.probs["R"]


@dataclass
class Verdict:
    answer: str
    reason: str
    confidence: float
    S: float
    R: float
    citations: list[dict] = field(default_factory=list)
    checked_not_decisive: list[dict] = field(default_factory=list)


_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def _numbers(text: str) -> set[str]:
    return {n.replace(".", "").replace(",", "") for n in _NUM.findall(text)}


def ground_numbers(claim: str, evidence: str, probs: dict) -> dict:
    """A window can only support a claim if it states every number in the claim.

    The ViFactCheck models give Supported to passages that share the topic but not the
    figure ("Bác Hồ mất năm 1965" vs a passage with no year). Without the number the
    window says nothing about it, so its Supported share moves to Not Given. Refuted is
    left alone: "mất ngày 2/9/1969" does contradict 1965.
    """
    missing = _numbers(claim) - _numbers(evidence)
    if not missing or probs["S"] <= 0:
        return probs
    return {"S": 0.0, "R": probs["R"], "N": probs["N"] + probs["S"]}


def _scores(w: ScoredWindow) -> dict:
    return {k: round(float(w.probs[k]), 4) for k in ("S", "R", "N")}


def _citation(n: int, w: ScoredWindow, stance: str) -> dict:
    return {"n": n, "url": w.url, "title": w.title, "domain": w.domain,
            "published": w.published, "retrieved_at": w.retrieved_at, "evidence": w.text,
            "stance": stance, "scores": _scores(w), "relevance": round(w.relevance, 4),
            "weight": round(w.ws if stance == "SUPPORTS" else w.wr, 4)}


def decide(S: float, R: float, tau: float, delta: float) -> tuple[str, str, float]:
    if S >= tau and S - R >= delta:
        return "TRUE", "supported_by_evidence", S
    if R >= tau and R - S >= delta:
        return "FALSE", "contradicted_by_evidence", R
    if max(S, R) >= tau:
        return "NOT_GIVEN", "sources_disagree", 1 - max(S, R)
    return "NOT_GIVEN", "no_decisive_evidence", 1 - max(S, R)


def aggregate(windows: list[ScoredWindow], tau: float = 0.6, delta: float = 0.15,
              max_sources: int = 5) -> Verdict:
    S = max((w.ws for w in windows), default=0.0)
    R = max((w.wr for w in windows), default=0.0)
    answer, reason, conf = decide(S, R, tau, delta)

    # Decisive windows: weighted score for their own stance reaches tau.
    picks: list[tuple[float, ScoredWindow, str]] = []
    for w in windows:
        if w.ws >= tau and w.ws >= w.wr:
            picks.append((w.ws, w, "SUPPORTS"))
        elif w.wr >= tau and w.wr > w.ws:
            picks.append((w.wr, w, "CONTRADICTS"))
    if reason == "sources_disagree":
        # Cite the strongest window on each side, even if one side is just under tau.
        for stance, key in (("SUPPORTS", "ws"), ("CONTRADICTS", "wr")):
            if not any(s == stance for _, _, s in picks) and windows:
                best = max(windows, key=lambda w: getattr(w, key))
                if getattr(best, key) > 0:
                    picks.append((getattr(best, key), best, stance))

    lead = {"TRUE": "SUPPORTS", "FALSE": "CONTRADICTS"}.get(answer)
    picks.sort(key=lambda t: (t[2] != lead, -t[0]))

    citations: list[dict] = []
    used: set[tuple[str, str]] = set()
    sources: list[str] = []
    for _, w, stance in picks:
        if (w.url, stance) in used:
            continue                  # best window per (source, stance) only
        if w.url not in sources:
            if len(sources) >= max_sources:
                continue
            sources.append(w.url)
        used.add((w.url, stance))
        citations.append(_citation(len(citations) + 1, w, stance))

    # True/False must cite a source for the winning side; without one it is Not Given.
    if lead and not any(c["stance"] == lead for c in citations):
        answer, reason, conf = "NOT_GIVEN", "no_decisive_evidence", 1 - max(S, R)

    cited_urls = {c["url"] for c in citations}
    rest: dict[str, ScoredWindow] = {}
    for w in sorted(windows, key=lambda w: w.relevance, reverse=True):
        if w.url not in cited_urls and w.url not in rest:
            rest[w.url] = w
    checked = [{"url": w.url, "title": w.title, "domain": w.domain, "published": w.published,
                "evidence": w.text, "scores": _scores(w), "relevance": round(w.relevance, 4)}
               for w in list(rest.values())[:max_sources]]
    return Verdict(answer, reason, round(conf, 4), round(S, 4), round(R, 4), citations, checked)
