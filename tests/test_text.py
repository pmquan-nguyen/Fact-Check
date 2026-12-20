from backend.chunk import approx_tokens, make_windows, split_sentences
from backend.search import build_queries, domain_of, is_allowlisted, keyword_query, normalize_url
from backend.writer import check_citations, template


def test_split_sentences_en_keeps_abbreviations():
    s = split_sentences("Dr. Smith lives in Paris. He was born in 1970! Is that right?", "en")
    assert s[0].startswith("Dr. Smith lives in Paris.")
    assert len(s) == 2


def test_windows_respect_token_limit_and_overlap():
    text = " ".join(f"Sentence number {i} talks about Hanoi and the capital city of Vietnam." for i in range(30))
    ws = make_windows("Hanoi is the capital of Vietnam", [text, "Nothing related here at all, only cooking tips."],
                      "en", max_tokens=40)
    assert ws, "expected windows"
    assert all(approx_tokens("Hanoi is the capital of Vietnam") + approx_tokens(w.text) + 3 <= 40 for w in ws)
    assert ws[0].page == 0                        # the matching page ranks first
    assert sum(w.page == 0 for w in ws) <= 12     # per-page cap


def test_queries_and_domains():
    q = build_queries("Hà Nội là thủ đô của Việt Nam", "vi")
    assert q[0] == "Hà Nội là thủ đô của Việt Nam" and "là" not in q[1].split()
    assert keyword_query("The tower is 330 m tall", "en") == "tower 330 m tall"
    assert build_queries("x y", "en", ["Hanoi capital", "Hanoi capital", "c"])[1:] == ["Hanoi capital", "c"]
    assert domain_of("https://www.vnexpress.net/a") == "vnexpress.net"
    assert is_allowlisted("en.wikipedia.org") and not is_allowlisted("notwikipedia.org")
    assert normalize_url("https://A.vn/x/#frag") == "https://a.vn/x"


def test_citation_check_removes_unknown_numbers():
    assert check_citations("True [1][3]. Also [2] .", {1, 2}) == "True [1]. Also [2]."


def test_template_has_markers_for_every_fact():
    cites = [{"n": 1, "domain": "a.vn", "evidence": "Hà Nội là thủ đô.", "stance": "SUPPORTS"},
             {"n": 2, "domain": "b.vn", "evidence": "x", "stance": "CONTRADICTS"}]
    t = template("TRUE", "supported_by_evidence", cites, [], "vi")
    assert "[1]" in t and "[2]" in t and t.startswith("Bằng chứng ủng hộ")
    t = template("NOT_GIVEN", "no_decisive_evidence", [], [], "en")
    assert "Not Given" in t and "[" not in t


def test_page_cache_expires_and_prunes():
    import time
    from backend.db import Store
    st = Store(":memory:")
    st.put_page("https://a.vn/x", "t", None, "text", fetched_at=time.time() - 25 * 3600)
    st.put_page("https://b.vn/y", "t", None, "text")
    assert st.get_page("https://a.vn/x", 24 * 3600) is None
    assert st.prune_pages(24 * 3600) == 1
    assert st.get_page("https://b.vn/y", 24 * 3600)["text"] == "text"


def test_headings_and_questions_are_not_evidence():
    s = split_sentences("Hà Nội của người miền Nam\nHà Nội thuộc miền nào?\nHà Nội nằm ở miền Bắc, Việt Nam.", "vi")
    assert s == ["Hà Nội nằm ở miền Bắc, Việt Nam."]
