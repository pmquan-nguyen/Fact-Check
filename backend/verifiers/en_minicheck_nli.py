"""English verifier: MiniCheck-Flan-T5-Large gives p(S); DeBERTa NLI splits the rest into R vs N.

p(S) = MiniCheck support probability
p(R) = (1 - p(S)) * contradiction / (contradiction + neutral)   from DeBERTa
p(N) = (1 - p(S)) * neutral       / (contradiction + neutral)

MiniCheck is called the same way as its reference code (github.com/Liyan06/MiniCheck):
input "predict: {doc}</s>{claim}", one decoder step from token 0, softmax over
vocab ids [3, 209] = [unsupported, supported].
"""
from __future__ import annotations

import torch
from transformers import (AutoModelForSeq2SeqLM, AutoModelForSequenceClassification,
                          AutoTokenizer)

from backend.device import get_device, get_dtype
from backend.labels import index_map

MINICHECK = "lytang/MiniCheck-Flan-T5-Large"
NLI = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"


class MiniCheck:
    def __init__(self, model_id: str = MINICHECK, max_length: int = 512,
                 batch_size: int = 8, half: bool = False):
        # T5 is prone to fp16 overflow, so it defaults to fp32 (~3 GB); try half=True and
        # compare with the smoke test before switching.
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_id, dtype=get_dtype(self.device, half)
        ).to(self.device).eval()
        self.max_length, self.batch_size = max_length, batch_size

    @torch.inference_mode()
    def p_support(self, claims: list[str], docs: list[str]) -> list[float]:
        eos = self.tokenizer.eos_token
        out: list[float] = []
        for i in range(0, len(claims), self.batch_size):
            texts = [f"predict: {d}{eos}{c}" for d, c in
                     zip(docs[i:i + self.batch_size], claims[i:i + self.batch_size])]
            enc = self.tokenizer(texts, max_length=self.max_length, truncation=True,
                                 padding=True, return_tensors="pt").to(self.device)
            dec = torch.zeros((enc["input_ids"].size(0), 1), dtype=torch.long, device=self.device)
            logits = self.model(**enc, decoder_input_ids=dec).logits[:, 0, :]
            probs = logits[:, [3, 209]].float().softmax(-1)[:, 1].cpu()
            out.extend(float(p) for p in probs)
        return out


class DebertaNLI:
    def __init__(self, model_id: str = NLI, max_length: int = 512,
                 batch_size: int = 16, half: bool = True):
        self.device = get_device()
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_id, dtype=get_dtype(self.device, half)
        ).to(self.device).eval()
        self.idx = index_map(self.model.config.id2label)  # entailment->S, contradiction->R, neutral->N
        self.max_length, self.batch_size = max_length, batch_size

    @torch.inference_mode()
    def predict(self, claims: list[str], evidences: list[str]) -> list[dict]:
        out: list[dict] = []
        for i in range(0, len(claims), self.batch_size):
            # NLI order: premise (evidence) first, hypothesis (claim) second.
            enc = self.tokenizer(evidences[i:i + self.batch_size], claims[i:i + self.batch_size],
                                 truncation="only_first", max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            probs = self.model(**enc).logits.float().softmax(-1).cpu()
            for p in probs:
                out.append({k: float(p[j]) for k, j in self.idx.items()})
        return out


class EnglishVerifier:
    def __init__(self, minicheck: MiniCheck | None = None, nli: DebertaNLI | None = None):
        self.minicheck = minicheck or MiniCheck()
        self.nli = nli or DebertaNLI()

    def predict(self, claims: list[str], evidences: list[str]) -> list[dict]:
        ps = self.minicheck.p_support(claims, evidences)
        nli = self.nli.predict(claims, evidences)
        out = []
        for p_s, d in zip(ps, nli):
            rest = 1.0 - p_s
            denom = d["R"] + d["N"] or 1e-9
            out.append({"S": p_s, "R": rest * d["R"] / denom, "N": rest * d["N"] / denom,
                        "nli": d})
        return out
