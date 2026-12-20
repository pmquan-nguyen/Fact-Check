"""Request and response shapes for the API (spec: API specification)."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Answer = Literal["TRUE", "FALSE", "NOT_GIVEN"]
Reason = Literal["supported_by_evidence", "contradicted_by_evidence",
                 "no_decisive_evidence", "sources_disagree"]
Stance = Literal["SUPPORTS", "CONTRADICTS"]


class VerifyRequest(BaseModel):
    hypothesis: str = Field(..., description="The claim to check, 5 to 500 characters")
    language: Literal["auto", "vi", "en"] = "auto"
    max_sources: int = Field(5, ge=3, le=10)
    explain_with_llm: bool = False
    deep: bool = Field(False, description="Deep verification: Qwen3 (thinking) judges the top 3 windows")

    @field_validator("hypothesis")
    @classmethod
    def _length(cls, v: str) -> str:
        v = " ".join(v.split())
        if not 5 <= len(v) <= 500:
            raise ValueError("hypothesis must be 5 to 500 characters")
        return v


class Scores(BaseModel):
    S: float
    R: float
    N: float


class Citation(BaseModel):
    n: int
    url: str
    title: str
    domain: str
    published: str          # ISO date, or "unknown"
    retrieved_at: str
    evidence: str           # the exact window text the verifier scored
    stance: Stance
    scores: Scores
    relevance: float
    weight: float           # r * c * p(stance), the number the decision rule compared


class Checked(BaseModel):
    url: str
    title: str
    domain: str
    published: str
    evidence: str
    scores: Scores
    relevance: float


class VerifyResult(BaseModel):
    id: str
    created_at: str
    hypothesis: str
    language: Literal["vi", "en"]
    answer: Answer
    reason: Reason
    confidence: float
    S: float
    R: float
    explanation: str              # in `language`, the hypothesis' language
    explanations: dict[str, str] = {}   # {"vi": ..., "en": ...}, for the language switch
    citations: list[Citation]
    checked_not_decisive: list[Checked]
    queries: list[str]
    models: dict[str, str]
    thresholds: dict[str, float]
    timing_ms: dict[str, int]
    warnings: list[str] = []
    warnings_by_lang: dict[str, list[str]] = {}


class FeedbackRequest(BaseModel):
    check_id: str
    agree: bool
    note: str | None = Field(None, max_length=1000)
