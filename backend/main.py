"""FastAPI app (spec: API specification).

    uvicorn backend.main:app --port 8000

POST /api/verify          check a hypothesis; Server-Sent Events by default, JSON with ?stream=false
GET  /api/history         past checks, newest first
GET  /api/history/{id}    one stored result
POST /api/feedback        agree / disagree with a result
GET  /api/health          models, SearXNG and Ollama status

If frontend/out exists (built with `npm run build` in frontend/), the website is served at /.
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

from backend.config import settings
from backend.db import Store
from backend.models import make_models
from backend.pipeline import Pipeline, PipelineError
from backend.schemas import FeedbackRequest, VerifyRequest

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "out"


def _preload(models, state: dict) -> None:
    try:
        models.preload()
    except Exception as e:  # shown by /api/health; the first check retries the load
        state["error"] = f"{type(e).__name__}: {e}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.store = getattr(app.state, "store", None) or Store(settings.db_path)
    app.state.models = getattr(app.state, "models", None) or make_models()
    app.state.client = getattr(app.state, "client", None) or httpx.AsyncClient(
        headers={"User-Agent": settings.user_agent},
        limits=httpx.Limits(max_connections=16))
    app.state.preload = {"error": None}
    if os.getenv("PRELOAD", "1") == "1":
        threading.Thread(target=_preload, args=(app.state.models, app.state.preload), daemon=True).start()
    app.state.pipeline = Pipeline(app.state.models, app.state.store, app.state.client)
    yield
    await app.state.client.aclose()


app = FastAPI(title="Fact-Check (local)", version="1.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins),
                   allow_methods=["GET", "POST"], allow_headers=["*"])


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@app.post("/api/verify")
async def verify(req: VerifyRequest, request: Request, stream: bool = Query(True)):
    pipe: Pipeline = request.app.state.pipeline
    if not stream:
        try:
            return await pipe.run(req, _noop)
        except PipelineError as e:
            return JSONResponse({"error": {"code": e.code, "message": e.message}}, status_code=503)

    queue: asyncio.Queue = asyncio.Queue()

    async def emit(event: str, data: dict) -> None:
        await queue.put((event, data))

    async def work():
        try:
            result = await pipe.run(req, emit)
            await queue.put(("result", result))
        except PipelineError as e:
            await queue.put(("error", {"code": e.code, "message": e.message}))
        except Exception as e:  # never leave the stream hanging
            await queue.put(("error", {"code": "internal", "message": f"{type(e).__name__}: {e}"}))
        finally:
            await queue.put(None)

    async def events():
        task = asyncio.create_task(work())
        try:
            while (item := await queue.get()) is not None:
                event, data = item
                yield {"event": event, "data": json.dumps(data, ensure_ascii=False)}
        finally:
            if not task.done():
                task.cancel()

    return EventSourceResponse(events())


async def _noop(event: str, data: dict) -> None:
    return None


@app.get("/api/history")
async def history(request: Request, limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0)):
    return {"items": request.app.state.store.list_checks(limit, offset)}


@app.get("/api/history/{check_id}")
async def history_item(check_id: str, request: Request):
    result = request.app.state.store.get_check(check_id)
    if result is None:
        raise HTTPException(404, "no check with this id")
    result["feedback"] = request.app.state.store.feedback_for(check_id)
    return result


@app.post("/api/feedback")
async def feedback(fb: FeedbackRequest, request: Request):
    store: Store = request.app.state.store
    if store.get_check(fb.check_id) is None:
        raise HTTPException(404, "no check with this id")
    fid = store.add_feedback(fb.check_id, fb.agree, fb.note, _now())
    return {"ok": True, "id": fid}


@app.get("/api/health")
async def health(request: Request):
    client: httpx.AsyncClient = request.app.state.client
    models = request.app.state.models

    async def probe(url: str) -> tuple[bool, dict | None]:
        try:
            r = await client.get(url, timeout=2.0)
            return r.status_code < 400, (r.json() if "json" in r.headers.get("content-type", "") else None)
        except (httpx.HTTPError, ValueError):
            return False, None

    searx_ok, _ = await probe(f"{settings.searxng_url}/healthz")
    ollama_ok, tags = await probe(f"{settings.ollama_url}/api/tags")
    names = [m.get("name") for m in (tags or {}).get("models", [])]
    return {
        "models": {"mode": models.kind, "loaded": models.loaded(),
                   "vi_verifier": models.names("vi")["verifier"],
                   "en_verifier": models.names("en")["verifier"],
                   "load_error": request.app.state.preload["error"]},
        "searxng": {"url": settings.searxng_url, "ok": searx_ok},
        "ollama": {"url": settings.ollama_url, "ok": ollama_ok, "model": settings.ollama_model,
                   "model_pulled": settings.ollama_model in names,
                   "judge_model": settings.judge_model,
                   "judge_pulled": settings.judge_model in names},
        "thresholds": {"tau": settings.tau, "delta": settings.delta},
    }


if FRONTEND.is_dir():
    app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
