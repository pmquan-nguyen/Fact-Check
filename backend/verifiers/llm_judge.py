"""LLM judge: Qwen3 8B (through Ollama) reads one evidence window and labels the claim.

The small ViFactCheck classifiers are close to chance on real Vietnamese web windows
(eval/probe_vi_web.jsonl, docs/LOCAL_MODELS.md): they miss "miền Bắc" vs "miền Nam" and
read a matching date as a contradiction. An instruction-tuned LLM reads the passage as
text, so it is tried here as the verifier. It still only labels windows; the verdict
comes from the same aggregation (relevance x source weight x p) as before.

The answer is constrained to a JSON object by Ollama's structured output, with
temperature 0, so the same window always gets the same label. When Ollama returns
token log-probabilities, p(S), p(R), p(N) come from the label token; otherwise the
chosen label gets `confident` and the other two share the rest.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor

import httpx

from backend.config import settings

LABELS = {"SUPPORTED": "S", "REFUTED": "R", "NOT_ENOUGH_INFO": "N"}

SYSTEM = (
    "You check claims against one evidence passage. Use ONLY the passage, not your own "
    "knowledge.\n"
    "SUPPORTED: the passage states the claim is true (paraphrase counts; every number, "
    "date, place and name in the claim must match the passage).\n"
    "REFUTED: the passage states something that cannot be true at the same time as the "
    "claim (a different place, date, number, or the opposite fact about the same subject).\n"
    "NOT_ENOUGH_INFO: the passage is about something else, only asks a question, or does "
    "not say enough to decide.\n"
    "The claim and passage may be Vietnamese or English. Reply with JSON only: first "
    "passage_says, one short sentence on what the passage states about the claim's subject, "
    "then label."
)

# "passage_says" comes first so the model states what the passage says about the claim's
# subject before it picks a label: a one-line reason instead of slow thinking mode.
SCHEMA = {
    "type": "object",
    "properties": {
        "passage_says": {"type": "string", "maxLength": 200},
        "label": {"type": "string", "enum": list(LABELS)},
    },
    "required": ["passage_says", "label"],
}


class LLMJudge:
    def __init__(self, model: str | None = None, url: str | None = None,
                 timeout: float = 60.0, workers: int = 4, confident: float = 0.9,
                 think: bool = False):
        self.model_id = model or settings.ollama_model
        self.url = (url or settings.ollama_url).rstrip("/")
        self.timeout = timeout
        self.workers = workers
        self.confident = confident
        self.think = think
        self.client = httpx.Client(timeout=timeout)

    def _one(self, claim: str, evidence: str) -> dict:
        body = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Claim: {claim}\n\nPassage: {evidence}"},
            ],
            "format": SCHEMA,
            "stream": False,
            "think": self.think,
            "logprobs": True,
            "top_logprobs": 5,
            "options": {"temperature": 0, "num_ctx": 2048},
        }
        r = self.client.post(f"{self.url}/api/chat", json=body)
        r.raise_for_status()
        data = r.json()
        label = LABELS.get(json.loads(data["message"]["content"]).get("label"), "N")
        return self._probs(label, data.get("logprobs"))

    def _probs(self, label: str, logprobs) -> dict:
        """p from the first token that starts a label name, when log-probs are given."""
        if logprobs:
            for tok in logprobs:
                alts = tok.get("top_logprobs") or []
                found: dict[str, float] = {}
                for alt in alts:
                    t = alt.get("token", "").strip().strip('"').upper()
                    for name, k in LABELS.items():
                        if t and name.startswith(t) and k not in found:
                            found[k] = math.exp(alt.get("logprob", -99))
                if len(found) >= 2 or (found and label in found):
                    total = sum(found.values())
                    p = {k: found.get(k, 0.0) / total for k in ("S", "R", "N")}
                    if max(p, key=p.get) == label:
                        return p
                    break
        rest = (1 - self.confident) / 2
        return {k: self.confident if k == label else rest for k in ("S", "R", "N")}

    def predict(self, claims: list[str], evidences: list[str]) -> list[dict]:
        with ThreadPoolExecutor(self.workers) as ex:
            return list(ex.map(self._one, claims, evidences))
