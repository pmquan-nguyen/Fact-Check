"""End to end through the API with stub models and a fake web (no network, no torch)."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import main
from backend.config import settings
from backend.db import Store
from backend.models import StubModels


def page(title, *paras):
    body = "".join(f"<p>{p}</p>" for p in paras)
    return (f"<html><head><title>{title}</title><meta property='article:published_time' "
            f"content='2025-03-02'></head><body><article><h1>{title}</h1>{body}</article></body></html>")


FILLER = ("Bài viết này tổng hợp nhiều thông tin về lịch sử, văn hóa và địa lý của đất nước "
          "qua các thời kỳ khác nhau, kèm theo số liệu từ các cơ quan thống kê. ")
PAGES = {
    "https://chinhphu.vn/thu-do": page("Thủ đô Hà Nội", FILLER,
        "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam.", FILLER),
    "https://blog.example.com/hn": page("Du lịch", FILLER, "Phở Hà Nội rất ngon và nổi tiếng.", FILLER),
    "https://blocked.example.org/secret": page("Blocked", FILLER, "Hà Nội là thủ đô của Việt Nam.", FILLER),
}


def handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if url.startswith(settings.searxng_url + "/search"):
        results = [{"url": u, "title": u.split("/")[2], "content": ""} for u in PAGES]
        return httpx.Response(200, json={"results": results})
    if url.startswith(settings.searxng_url + "/healthz"):
        return httpx.Response(200, text="OK")
    if url.endswith("/robots.txt"):
        if "blocked.example.org" in url:
            return httpx.Response(200, text="User-agent: *\nDisallow: /")
        return httpx.Response(404)
    if url in PAGES:
        return httpx.Response(200, text=PAGES[url], headers={"content-type": "text/html; charset=utf-8"})
    return httpx.Response(503)


@pytest.fixture
def client():
    main.app.state.store = Store(":memory:")
    main.app.state.models = StubModels()
    main.app.state.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with TestClient(main.app) as c:
        yield c
    for k in ("store", "models", "client"):
        setattr(main.app.state, k, None)


def sse(text):
    events, ev = [], None
    for line in text.splitlines():
        if line.startswith("event:"):
            ev = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            events.append((ev, json.loads(line.split(":", 1)[1].strip())))
    return events


def test_verify_stream_true_with_citation(client):
    r = client.post("/api/verify", json={"hypothesis": "Hà Nội là thủ đô của Việt Nam"})
    assert r.status_code == 200
    events = sse(r.text)
    stages = [d["stage"] for e, d in events if e == "stage"]
    assert stages == ["searching", "reading", "verifying", "writing"]
    found = [d["url"] for e, d in events if e == "source_found"]
    assert "https://blocked.example.org/secret" not in found          # robots.txt respected
    res = events[-1][1]
    assert events[-1][0] == "result"
    assert res["language"] == "vi" and res["answer"] == "TRUE"
    c = res["citations"][0]
    assert c["domain"] == "chinhphu.vn" and c["stance"] == "SUPPORTS"
    assert "thủ đô" in c["evidence"] and c["published"] == "2025-03-02"
    assert "[1]" in res["explanation"]
    assert any("Stub models" in w for w in res["warnings_by_lang"]["en"])
    assert any("mô hình giả" in w for w in res["warnings"])

    # stored in history, and feedback can be attached
    items = client.get("/api/history").json()["items"]
    assert items[0]["id"] == res["id"]
    assert client.post("/api/feedback", json={"check_id": res["id"], "agree": False, "note": "x"}).json()["ok"]
    stored = client.get(f"/api/history/{res['id']}").json()
    assert stored["answer"] == "TRUE" and stored["feedback"][0]["agree"] == 0


def test_verify_json_false_and_not_given(client):
    r = client.post("/api/verify?stream=false",
                    json={"hypothesis": "Hà Nội không phải là thủ đô của Việt Nam", "language": "vi"})
    assert r.json()["answer"] == "FALSE"
    r = client.post("/api/verify?stream=false", json={"hypothesis": "Sao Hỏa có 3 mặt trăng lớn"})
    body = r.json()
    assert body["answer"] == "NOT_GIVEN" and body["citations"] == []
    assert body["checked_not_decisive"], "closest pages are still listed"


def test_validation_and_errors(client):
    assert client.post("/api/verify", json={"hypothesis": "abc"}).status_code == 422
    assert client.post("/api/verify", json={"hypothesis": "valid one", "max_sources": 11}).status_code == 422
    assert client.get("/api/history/chk_missing").status_code == 404
    assert client.post("/api/feedback", json={"check_id": "nope", "agree": True}).status_code == 404


def test_search_down_gives_error_event(client):
    main.app.state.pipeline.client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(502)))
    events = sse(client.post("/api/verify", json={"hypothesis": "Hà Nội là thủ đô"}).text)
    assert events[-1][0] == "error" and events[-1][1]["code"] == "search_unavailable"


def test_health(client):
    h = client.get("/api/health").json()
    assert h["models"]["mode"] == "stub" and h["searxng"]["ok"] is True
    assert h["ollama"]["ok"] is False


def test_deep_mode_reads_only_the_top_windows(client):
    from backend.config import settings
    body = client.post("/api/verify?stream=false", json={
        "hypothesis": "Hà Nội không phải là thủ đô của Việt Nam", "language": "vi", "deep": True}).json()
    assert body["answer"] == "FALSE"
    assert len(body["citations"]) + len(body["checked_not_decisive"]) <= settings.deep_windows


def test_answer_is_written_in_both_languages(client):
    body = client.post("/api/verify?stream=false", json={
        "hypothesis": "Hà Nội là thủ đô của Việt Nam", "language": "vi"}).json()
    ex = body["explanations"]
    assert set(ex) == {"vi", "en"} and ex["vi"] == body["explanation"]
    assert ex["vi"].startswith("Bằng chứng") and ex["en"].startswith("The evidence")
    assert "[1]" in ex["en"]
    w = body["warnings_by_lang"]
    assert w["vi"] == body["warnings"] and any("Stub models" in x for x in w["en"])
