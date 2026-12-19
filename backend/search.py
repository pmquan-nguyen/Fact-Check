"""Query building, SearXNG search and domain priority (spec: Retrieval steps 1 to 3)."""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx

from backend.config import settings

VI_STOP = set("""
là của và các những một có được cho với trong trên tại từ đã đang sẽ này đó khi thì mà
không hay hoặc nhưng vì nên rằng về theo như người năm ra vào đến lại cũng rất nhiều
""".split())
EN_STOP = set("""
a an the is are was were be been being of and or but to in on at by for with from that this
these those it its as into than then there their they he she his her we our you your not no
do does did has have had will would can could should may might about over under more most
""".split())


@dataclass
class SearchHit:
    url: str
    title: str
    snippet: str
    published: str | None
    rank: int        # best rank over all queries, 0 = first
    domain: str
    allowlisted: bool


def domain_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def is_allowlisted(domain: str, allowlist=None) -> bool:
    allow = settings.allowlist if allowlist is None else allowlist
    return any(domain == d or domain.endswith("." + d) for d in allow)


def source_weight(domain: str) -> float:
    return settings.allowlist_weight if is_allowlisted(domain) else settings.other_weight


def normalize_url(url: str) -> str:
    """Drop the fragment and a trailing slash so the same page is not fetched twice."""
    p = urlsplit(url)
    path = p.path.rstrip("/") or "/"
    return urlunsplit((p.scheme.lower(), (p.hostname or "").lower(), path, p.query, ""))


def keyword_query(hypothesis: str, lang: str) -> str:
    """Keep entities and numbers, drop stopwords and punctuation."""
    stop = VI_STOP if lang == "vi" else EN_STOP
    words = re.findall(r"[\w][\w.,%-]*[\w%]|\w", hypothesis, flags=re.UNICODE)
    kept = [w for w in words if w.lower() not in stop]
    return " ".join(kept)


def build_queries(hypothesis: str, lang: str, llm_variants: list[str] | None = None) -> list[str]:
    """The hypothesis as given, plus 1 to 2 variants (from the LLM if on, else keywords)."""
    queries = [hypothesis]
    variants = llm_variants or [keyword_query(hypothesis, lang)]
    for v in variants:
        v = " ".join(v.split())
        if v and v.lower() not in {q.lower() for q in queries}:
            queries.append(v)
        if len(queries) == 3:
            break
    return queries


async def searxng(client: httpx.AsyncClient, query: str, lang: str) -> list[dict]:
    r = await client.get(f"{settings.searxng_url}/search",
                         params={"q": query, "format": "json", "language": lang},
                         timeout=10.0)
    r.raise_for_status()
    return r.json().get("results", [])[: settings.results_per_query]


async def search(client: httpx.AsyncClient, queries: list[str], lang: str,
                 limit: int) -> list[SearchHit]:
    """Run every query, merge by URL, put allowlisted domains first, keep `limit` pages."""
    hits: dict[str, SearchHit] = {}
    for q in queries:
        for rank, res in enumerate(await searxng(client, q, lang)):
            url = res.get("url") or ""
            if not url.startswith(("http://", "https://")):
                continue
            key = normalize_url(url)
            dom = domain_of(url)
            if key in hits:
                hits[key].rank = min(hits[key].rank, rank)
                continue
            hits[key] = SearchHit(url=url, title=res.get("title") or dom,
                                  snippet=res.get("content") or "",
                                  published=res.get("publishedDate"), rank=rank,
                                  domain=dom, allowlisted=is_allowlisted(dom))
    ordered = sorted(hits.values(), key=lambda h: (not h.allowlisted, h.rank))
    return ordered[:limit]
