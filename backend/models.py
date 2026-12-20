"""Loads the local models once and hands them to the pipeline.

FACTCHECK_MODELS=real (default) loads the Hugging Face checkpoints from the local cache.
FACTCHECK_MODELS=stub uses tiny word-overlap fakes so the UI, API and tests run without
torch or any download. Stub verdicts are NOT fact-checks: the UI shows a warning banner.
"""
from __future__ import annotations

import re
import threading

from backend.chunk import approx_tokens
from backend.config import settings

EN_MINICHECK = "lytang/MiniCheck-Flan-T5-Large"
EN_NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
RERANKER = "BAAI/bge-reranker-v2-m3"


class RealModels:
    kind = "real"

    def __init__(self, vi_model: str = settings.vi_model):
        self.vi_model = vi_model
        self._vi = self._en = self._rr = self._judge = None
        self._load_lock = threading.Lock()
        self.infer_lock = threading.Lock()   # one forward pass at a time on the GPU

    def verifier(self, lang: str):
        with self._load_lock:
            if lang == "vi":
                if self._vi is None:
                    from backend.verifiers.vi_vifactcheck import load_vi_verifier
                    self._vi = load_vi_verifier(self.vi_model)
                return self._vi
            if self._en is None:
                from backend.verifiers.en_minicheck_nli import EnglishVerifier
                self._en = EnglishVerifier()
            return self._en

    def judge(self):
        """Deep verification: Qwen3 in thinking mode through Ollama (nothing to load here)."""
        with self._load_lock:
            if self._judge is None:
                from backend.verifiers.llm_judge import LLMJudge
                self._judge = LLMJudge(model=settings.judge_model, think=True,
                                       workers=settings.deep_windows, timeout=240)
            return self._judge

    def reranker(self):
        with self._load_lock:
            if self._rr is None:
                from backend.rerank import Reranker
                self._rr = Reranker()
            return self._rr

    def count_tokens(self, lang: str):
        v = self.verifier(lang)
        if hasattr(v, "count_tokens"):   # ViEnsemble: longest count over its tokenizers
            return v.count_tokens
        tok = getattr(v, "tokenizer", None)
        if tok is None:   # EnglishVerifier has two tokenizers; DeBERTa's is the stricter count
            tok = self.verifier(lang).nli.tokenizer
        return lambda text: len(tok(text, add_special_tokens=False)["input_ids"])

    def max_tokens(self, lang: str) -> int:
        return settings.max_window_tokens   # spec: claim + window under 256 tokens, both languages

    def names(self, lang: str) -> dict[str, str]:
        v = self.vi_model if lang == "vi" else f"{EN_MINICHECK} + {EN_NLI}"
        return {"verifier": v.replace("BaoNhan/", "").replace(",", " + "), "reranker": RERANKER.split("/")[-1]}

    def loaded(self) -> dict[str, bool]:
        return {"vi_verifier": self._vi is not None, "en_verifier": self._en is not None,
                "reranker": self._rr is not None}

    def preload(self) -> None:
        self.verifier("vi"), self.verifier("en"), self.reranker()


# --------------------------------------------------------------------------- stubs
_NEG = re.compile(r"\b(không|chưa|chẳng|not|no|never|isn't|wasn't|aren't|false)\b", re.I)


def _words(t: str) -> set[str]:
    return set(re.findall(r"\w+", t.lower()))


def _nums(t: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)*", t))


class _StubVerifier:
    def predict(self, claims: list[str], evidences: list[str]) -> list[dict]:
        out = []
        for c, e in zip(claims, evidences):
            cw, ew = _words(c), _words(e)
            cover = len(cw & ew) / max(1, len(cw))
            clash = bool(_nums(c) and _nums(e) and not (_nums(c) & _nums(e)))
            neg = bool(_NEG.search(c)) != bool(_NEG.search(e))
            if cover >= 0.6 and (clash or neg):
                out.append({"S": 0.05, "R": 0.9, "N": 0.05})
            elif cover >= 0.6:
                out.append({"S": 0.9, "R": 0.05, "N": 0.05})
            else:
                out.append({"S": 0.1, "R": 0.1, "N": 0.8})
        return out


class _StubReranker:
    def score(self, claim: str, windows: list[str]) -> list[float]:
        cw = _words(claim)
        return [min(1.0, 0.2 + len(cw & _words(w)) / max(1, len(cw))) for w in windows]


class StubModels:
    kind = "stub"

    def __init__(self):
        self.infer_lock = threading.Lock()
        self._v, self._r = _StubVerifier(), _StubReranker()

    def verifier(self, lang: str):
        return self._v

    def reranker(self):
        return self._r

    def judge(self):
        return self._v

    def count_tokens(self, lang: str):
        return approx_tokens

    def max_tokens(self, lang: str) -> int:
        return settings.max_window_tokens

    def names(self, lang: str) -> dict[str, str]:
        return {"verifier": "stub (word overlap, not a real model)", "reranker": "stub"}

    def loaded(self) -> dict[str, bool]:
        return {"vi_verifier": True, "en_verifier": True, "reranker": True}

    def preload(self) -> None:
        pass


def make_models():
    return StubModels() if settings.models == "stub" else RealModels()
