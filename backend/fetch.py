"""Fetch pages and extract main text + publish date (spec: Retrieval step 4).

Up to `max_pages` pages in parallel, 5 s timeout each, robots.txt respected, 24 h cache
in SQLite keyed by URL hash. Pages whose extracted text is too short (paywalls, cookie
walls, JS-only sites) are skipped.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from backend.config import settings
from backend.db import Store
from backend.search import SearchHit

MIN_TEXT_CHARS = 200


@dataclass
class Page:
    url: str
    title: str
    domain: str
    published: str          # ISO date or "unknown"
    text: str
    retrieved_at: str       # ISO time (UTC)
    allowlisted: bool
    from_cache: bool = False


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def extract(html: str, url: str) -> tuple[str, str | None, str | None]:
    """(text, title, published date) with trafilatura; empty text when nothing usable."""
    import trafilatura

    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=False,
                               favor_precision=True) or ""
    try:
        meta = trafilatura.extract_metadata(html, default_url=url)
    except Exception:   # htmldate raises on malformed dates (e.g. a +99:00 offset): keep the text
        meta = None
    title = getattr(meta, "title", None) if meta else None
    date = getattr(meta, "date", None) if meta else None
    return text, title, date


class Fetcher:
    def __init__(self, store: Store, client: httpx.AsyncClient):
        self.store = store
        self.client = client
        self._robots: dict[str, RobotFileParser | None] = {}

    async def _allowed(self, url: str) -> bool:
        p = urlsplit(url)
        base = f"{p.scheme}://{p.netloc}"
        if base not in self._robots:
            rp: RobotFileParser | None = RobotFileParser()
            try:
                r = await self.client.get(base + "/robots.txt", timeout=settings.fetch_timeout)
                if r.status_code >= 400:
                    rp = None          # no robots.txt (or unreadable): allowed
                else:
                    rp.parse(r.text.splitlines())
            except httpx.HTTPError:
                rp = None
            self._robots[base] = rp
        rp = self._robots[base]
        return True if rp is None else rp.can_fetch(settings.user_agent, url)

    async def fetch_one(self, hit: SearchHit) -> Page | None:
        cached = self.store.get_page(hit.url, settings.cache_hours * 3600)
        if cached is not None:
            if len(cached["text"] or "") < MIN_TEXT_CHARS:
                return None
            return Page(hit.url, cached["title"] or hit.title, hit.domain,
                        cached["published"] or "unknown", cached["text"],
                        _iso(cached["fetched_at"]), hit.allowlisted, from_cache=True)
        if not await self._allowed(hit.url):
            return None
        try:
            r = await self.client.get(hit.url, timeout=settings.fetch_timeout, follow_redirects=True)
            r.raise_for_status()
        except httpx.HTTPError:
            return None
        if "html" not in r.headers.get("content-type", "html"):
            return None
        try:
            text, title, date = await asyncio.to_thread(extract, r.text, str(r.url))
        except Exception:   # one unreadable page must not fail the whole check
            return None
        now = time.time()
        published = date or (hit.published or "")[:10] or None
        # Cache misses too (empty text), so a paywalled page is not refetched within 24 h.
        self.store.put_page(hit.url, title or hit.title, published, text, now)
        if len(text) < MIN_TEXT_CHARS:
            return None
        return Page(hit.url, title or hit.title, hit.domain, published or "unknown", text,
                    _iso(now), hit.allowlisted)

    async def fetch_all(self, hits: list[SearchHit]) -> list[Page]:
        self.store.prune_pages(settings.cache_hours * 3600)
        pages = await asyncio.gather(*(self.fetch_one(h) for h in hits))
        return [p for p in pages if p is not None]
