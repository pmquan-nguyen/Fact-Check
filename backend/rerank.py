"""Evidence reranker: BAAI/bge-reranker-v2-m3 scores (claim, sentence window) relevance in 0..1."""
from __future__ import annotations

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from backend.device import get_device, get_dtype

RERANKER = "BAAI/bge-reranker-v2-m3"


class Reranker:
    def __init__(self, model_id: str = RERANKER, max_length: int = 512,
                 batch_size: int = 16, half: bool = True):
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=get_dtype(self.device, half)
        ).to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size

    @torch.inference_mode()
    def score(self, claim: str, windows: list[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(windows), self.batch_size):
            chunk = windows[i:i + self.batch_size]
            enc = self.tokenizer([claim] * len(chunk), chunk, truncation=True,
                                 max_length=self.max_length, padding=True,
                                 return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.view(-1).float()
            out.extend(torch.sigmoid(logits).cpu().tolist())
        return out

    def top_k(self, claim: str, windows: list[str], k: int = 8) -> list[tuple[int, float]]:
        scores = self.score(claim, windows)
        return sorted(enumerate(scores), key=lambda t: t[1], reverse=True)[:k]
