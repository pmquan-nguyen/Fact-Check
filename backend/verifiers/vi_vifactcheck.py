"""Vietnamese verifier: a ViFactCheck GE checkpoint -> p(S), p(R), p(N) per (claim, evidence).

The BaoNhan/*-ViFactCheck-GE checkpoints take raw (not word-segmented) Vietnamese,
claim first and evidence second, max 256 tokens. A PhoBERT-based checkpoint would
need underthesea word segmentation first: set word_segment=True for those.
"""
from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.device import get_device, get_dtype
from backend.labels import index_map

DEFAULT_MODEL = "BaoNhan/cafebert-ViFactCheck-GE"  # best single checkpoint, see docs/LOCAL_MODELS.md
# Default for the site: the mean of cafebert and velectra. Each one alone flips some
# multi-sentence contradictions to Supported (eval/probe_vi_long.jsonl); their mean does not.
DEFAULT_ENSEMBLE = ("BaoNhan/cafebert-ViFactCheck-GE", "BaoNhan/velectra-base-ViFactCheck-GE")


class ViFactCheckVerifier:
    def __init__(self, model_id: str = DEFAULT_MODEL, max_length: int = 256,
                 batch_size: int = 16, word_segment: bool = False, half: bool = True):
        self.model_id = model_id
        self.max_length = max_length
        self.batch_size = batch_size
        self.word_segment = word_segment
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=get_dtype(self.device, half)
        ).to(self.device).eval()
        self.idx = index_map(self.model.config.id2label)

    def _prep(self, text: str) -> str:
        if not self.word_segment:
            return text
        from underthesea import word_tokenize
        return word_tokenize(text, format="text")

    @torch.inference_mode()
    def predict(self, claims: list[str], evidences: list[str]) -> list[dict]:
        out: list[dict] = []
        for i in range(0, len(claims), self.batch_size):
            c = [self._prep(x) for x in claims[i:i + self.batch_size]]
            e = [self._prep(x) for x in evidences[i:i + self.batch_size]]
            enc = self.tokenizer(c, e, truncation="only_second", max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            probs = self.model(**enc).logits.float().softmax(-1).cpu()
            for p in probs:
                out.append({k: float(p[j]) for k, j in self.idx.items()})
        return out


class ViEnsemble:
    """Mean of p(S), p(R), p(N) over several ViFactCheck checkpoints."""

    def __init__(self, model_ids=DEFAULT_ENSEMBLE, **kw):
        self.members = [ViFactCheckVerifier(m, **kw) for m in model_ids]
        self.model_id = " + ".join(m.model_id for m in self.members)
        self.device = self.members[0].device

    def count_tokens(self, text: str) -> int:
        """Longest count over the members' tokenizers, so every member fits in max_length."""
        return max(len(m.tokenizer(text, add_special_tokens=False)["input_ids"]) for m in self.members)

    def predict(self, claims: list[str], evidences: list[str]) -> list[dict]:
        runs = [m.predict(claims, evidences) for m in self.members]
        return [{k: sum(r[i][k] for r in runs) / len(runs) for k in ("S", "R", "N")}
                for i in range(len(claims))]


def load_vi_verifier(spec: str):
    """spec: one model id, or several joined by commas (averaged)."""
    ids = [s.strip() for s in spec.split(",") if s.strip()]
    return ViFactCheckVerifier(ids[0]) if len(ids) == 1 else ViEnsemble(ids)
