"""Settings, read once from environment variables (all optional).

    SEARXNG_URL     http://localhost:8888      self-hosted SearXNG (docker-compose.yml)
    OLLAMA_URL      http://localhost:11434     native Ollama app, only for the optional writer
    OLLAMA_MODEL    qwen3:8b                   writer
    JUDGE_MODEL     qwen3:4b                   deep verification (thinking mode)
    FACTCHECK_DB    data/factcheck.sqlite      history, page cache, feedback
    FACTCHECK_MODELS real | stub               stub = keyword-overlap fakes, for UI work and tests
    VI_MODEL        BaoNhan/cafebert-ViFactCheck-GE,BaoNhan/velectra-base-ViFactCheck-GE
                                               one id, or several joined by commas (averaged)
    TAU, DELTA      0.6, 0.15                  decision thresholds (spec: tune on dev split)
    CORS_ORIGINS    http://localhost:3000      comma separated, for the Next.js dev server
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# Established news, government and reference sites get source weight 1.0; others 0.7.
# A domain matches itself and its subdomains (en.wikipedia.org matches wikipedia.org).
ALLOWLIST = (
    # Vietnamese news and government
    "vnexpress.net", "tuoitre.vn", "thanhnien.vn", "chinhphu.vn", "baochinhphu.vn",
    "vietnamnet.vn", "dantri.com.vn", "nhandan.vn", "vtv.vn", "vov.vn", "laodong.vn",
    "tienphong.vn", "zingnews.vn", "znews.vn", "vietnamplus.vn", "qdnd.vn", "gso.gov.vn",
    # Reference and international news
    "wikipedia.org", "britannica.com", "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk",
    "nature.com", "who.int", "un.org", "worldbank.org", "nasa.gov", "nih.gov", "cdc.gov",
)


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    searxng_url: str = os.getenv("SEARXNG_URL", "http://localhost:8888").rstrip("/")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "qwen3:8b")
    judge_model: str = os.getenv("JUDGE_MODEL", "qwen3:4b")
    deep_windows: int = 3         # windows the deep judge reads (about 25 s each on an M5)
    db_path: Path = Path(os.getenv("FACTCHECK_DB", "data/factcheck.sqlite"))
    models: str = os.getenv("FACTCHECK_MODELS", "real").lower()
    vi_model: str = os.getenv(
        "VI_MODEL", "BaoNhan/cafebert-ViFactCheck-GE,BaoNhan/velectra-base-ViFactCheck-GE")
    tau: float = _float("TAU", 0.6)
    delta: float = _float("DELTA", 0.15)
    allowlist_weight: float = 1.0
    other_weight: float = 0.7
    results_per_query: int = 10
    max_pages: int = 8            # pages fetched per check (raised to max_sources if larger)
    fetch_timeout: float = 5.0    # seconds per page
    top_windows: int = 8          # windows sent to the verifier after reranking
    max_window_tokens: int = 256  # claim + window, the ViFactCheck encoders' limit
    cache_hours: float = 24.0
    user_agent: str = "FactCheckLocal/0.1 (+local research tool)"
    allowlist: tuple[str, ...] = ALLOWLIST
    cors_origins: tuple[str, ...] = field(default_factory=lambda: tuple(
        o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()))


settings = Settings()
