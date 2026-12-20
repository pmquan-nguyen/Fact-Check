"""One check, end to end (spec: System architecture).

hypothesis -> language ID -> queries -> SearXNG -> fetch + extract -> sentence windows
-> rerank (top 8) -> verifier (vi: ViFactCheck, en: MiniCheck + DeBERTa) -> aggregate
-> explanation (template or Qwen3) -> stored result.

`emit(event, data)` is awaited for stream events: stage, source_found. The caller sends
the final `result` (or `error`).
"""
from __future__ import annotations

import asyncio
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

import httpx

from backend import writer
from backend.aggregate import ScoredWindow, aggregate, ground_numbers
from backend.chunk import make_windows
from backend.config import settings
from backend.db import Store
from backend.fetch import Fetcher
from backend.schemas import VerifyRequest
from backend.search import build_queries, search, source_weight

Emit = Callable[[str, dict], Awaitable[None]]

_VI_CHARS = re.compile(r"[ăâđêôơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]", re.I)


class PipelineError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code, self.message = code, message


def detect_language(text: str) -> str:
    try:
        from backend.langid import detect
        return detect(text)
    except ImportError:   # lingua not installed: Vietnamese letters are a strong signal
        return "vi" if _VI_CHARS.search(text) else "en"


def new_id() -> str:
    return f"chk_{int(time.time() * 1000):x}{secrets.token_hex(3)}"


def _year_warning(hypothesis: str, citations: list[dict], lang: str) -> str | None:
    years = [int(y) for y in re.findall(r"\b(19\d\d|20\d\d)\b", hypothesis)]
    dated = [c["published"][:4] for c in citations if c["published"][:4].isdigit()]
    if years and citations and len(dated) == len(citations) and all(int(y) < max(years) for y in dated):
        return ("Mọi nguồn đều cũ hơn mốc thời gian trong giả thuyết." if lang == "vi"
                else "Every source is older than the date in the hypothesis.")
    return None


class Pipeline:
    def __init__(self, models, store: Store, client: httpx.AsyncClient):
        self.models, self.store, self.client = models, store, client

    async def _infer(self, fn, *args):
        def run():
            with self.models.infer_lock:
                return fn(*args)
        return await asyncio.to_thread(run)

    async def run(self, req: VerifyRequest, emit: Emit) -> dict:
        t0 = time.perf_counter()
        timing: dict[str, int] = {}
        lang = req.language if req.language in ("vi", "en") else detect_language(req.hypothesis)

        # 1-3. queries and search
        await emit("stage", {"stage": "searching"})
        llm_q = await writer.ollama_queries(self.client, req.hypothesis, lang) if req.explain_with_llm else []
        queries = build_queries(req.hypothesis, lang, llm_q)
        limit = max(settings.max_pages, req.max_sources)
        try:
            hits = await search(self.client, queries, lang, limit)
        except httpx.HTTPError as e:
            raise PipelineError("search_unavailable",
                                f"SearXNG at {settings.searxng_url} did not answer ({type(e).__name__}). "
                                "Start it with: docker compose up -d") from e
        timing["search"] = int((time.perf_counter() - t0) * 1000)

        # 4. fetch and extract
        await emit("stage", {"stage": "reading"})
        t = time.perf_counter()
        pages = await Fetcher(self.store, self.client).fetch_all(hits)
        for p in pages:
            await emit("source_found", {"url": p.url, "title": p.title})
        timing["fetch"] = int((time.perf_counter() - t) * 1000)

        # 5-6. windows, rerank, verify
        await emit("stage", {"stage": "verifying"})
        t = time.perf_counter()
        scored: list[ScoredWindow] = []
        if pages:
            count = await asyncio.to_thread(self.models.count_tokens, lang)
            windows = make_windows(req.hypothesis, [p.text for p in pages], lang,
                                   count_tokens=count, max_tokens=self.models.max_tokens(lang))
            if windows:
                rel = await self._infer(self.models.reranker().score, req.hypothesis,
                                        [w.text for w in windows])
                top = sorted(zip(windows, rel), key=lambda t: t[1], reverse=True)[: settings.top_windows]
                claims = [req.hypothesis] * len(top)
                if req.deep:
                    # Deep verification: the LLM reasons over the few most relevant windows.
                    # It runs in Ollama, so it does not take the GPU lock of the encoders.
                    top = top[: settings.deep_windows]
                    try:
                        probs = await asyncio.to_thread(self.models.judge().predict, claims[: len(top)],
                                                        [w.text for w, _ in top])
                    except httpx.HTTPError as e:
                        raise PipelineError(
                            "judge_unavailable",
                            f"Deep verification needs the Ollama app running with {settings.judge_model} "
                            f"pulled (ollama pull {settings.judge_model}). ({type(e).__name__})") from e
                else:
                    verifier = await asyncio.to_thread(self.models.verifier, lang)
                    probs = await self._infer(verifier.predict, claims, [w.text for w, _ in top])
                for (w, r), p in zip(top, probs):
                    p = ground_numbers(req.hypothesis, w.text, p)
                    pg = pages[w.page]
                    scored.append(ScoredWindow(pg.url, pg.title, pg.domain, pg.published,
                                               pg.retrieved_at, w.text, float(r),
                                               source_weight(pg.domain),
                                               {k: float(p[k]) for k in ("S", "R", "N")}))
        v = aggregate(scored, settings.tau, settings.delta, req.max_sources)
        timing["verify"] = int((time.perf_counter() - t) * 1000)

        # 7. explanation
        await emit("stage", {"stage": "writing"})
        t = time.perf_counter()
        explanation, writer_name = None, "template"
        if req.explain_with_llm:
            explanation = await writer.ollama_answer(self.client, req.hypothesis, v.answer,
                                                     v.reason, v.citations, lang)
            if explanation:
                writer_name = settings.ollama_model
        if not explanation:
            explanation = writer.template(v.answer, v.reason, v.citations, v.checked_not_decisive, lang)
        timing["write"] = int((time.perf_counter() - t) * 1000)
        timing["total"] = int((time.perf_counter() - t0) * 1000)

        warnings = []
        if self.models.kind == "stub":
            warnings.append("Stub models are on (FACTCHECK_MODELS=stub): this verdict is a placeholder, not a fact-check.")
        if not hits:
            warnings.append("Web search returned no results.")
        elif not pages:
            warnings.append("No search result could be read (blocked, paywalled or timed out).")
        yw = _year_warning(req.hypothesis, v.citations, lang)
        if yw:
            warnings.append(yw)

        result = {
            "id": new_id(),
            "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "hypothesis": req.hypothesis, "language": lang,
            "answer": v.answer, "reason": v.reason, "confidence": v.confidence,
            "S": v.S, "R": v.R, "explanation": explanation,
            "citations": v.citations, "checked_not_decisive": v.checked_not_decisive,
            "queries": queries,
            "models": {**self.models.names(lang), "writer": writer_name,
                       **({"verifier": f"{settings.judge_model} (thinking, top {settings.deep_windows})"}
                          if req.deep and self.models.kind == "real" else {})},
            "thresholds": {"tau": settings.tau, "delta": settings.delta},
            "timing_ms": timing, "warnings": warnings,
        }
        self.store.save_check(result)
        return result
