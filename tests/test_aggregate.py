from backend.aggregate import ScoredWindow, aggregate, decide


def win(url, S, R, N=None, r=1.0, c=1.0, text="evidence"):
    N = max(0.0, 1 - S - R) if N is None else N
    return ScoredWindow(url, "t", url.split("/")[2], "2025-01-01", "2026-12-19T00:00:00Z",
                        text, r, c, {"S": S, "R": R, "N": N})


def test_decision_table():
    assert decide(0.9, 0.1, 0.6, 0.15)[:2] == ("TRUE", "supported_by_evidence")
    assert decide(0.1, 0.9, 0.6, 0.15)[:2] == ("FALSE", "contradicted_by_evidence")
    assert decide(0.8, 0.7, 0.6, 0.15)[:2] == ("NOT_GIVEN", "sources_disagree")
    assert decide(0.5, 0.4, 0.6, 0.15)[:2] == ("NOT_GIVEN", "no_decisive_evidence")
    # one side over tau, the other just under, gap under delta -> disagree, not True
    assert decide(0.65, 0.55, 0.6, 0.15)[:2] == ("NOT_GIVEN", "sources_disagree")


def test_confidence_is_winning_score():
    assert decide(0.9, 0.1, 0.6, 0.15)[2] == 0.9
    assert abs(decide(0.3, 0.2, 0.6, 0.15)[2] - 0.7) < 1e-9


def test_true_cites_supporting_window_and_uses_max_not_mean():
    ws = [win("https://a.vn/1", 0.95, 0.01)] + [win(f"https://b.vn/{i}", 0.05, 0.05, 0.9) for i in range(6)]
    v = aggregate(ws)
    assert v.answer == "TRUE" and v.confidence == 0.95
    assert [c["stance"] for c in v.citations] == ["SUPPORTS"]
    assert v.citations[0]["n"] == 1 and v.citations[0]["url"] == "https://a.vn/1"
    assert all(c["url"] != "https://a.vn/1" for c in v.checked_not_decisive)


def test_relevance_and_source_weight_scale_scores():
    # p(S)=0.9 but low relevance and a non-allowlisted source: 0.9*0.8*0.7 = 0.504 < tau
    v = aggregate([win("https://x.com/1", 0.9, 0.05, r=0.8, c=0.7)])
    assert v.answer == "NOT_GIVEN" and v.reason == "no_decisive_evidence"
    assert v.citations == [] and len(v.checked_not_decisive) == 1


def test_false_and_disagree_cite_both_sides():
    v = aggregate([win("https://a.vn/1", 0.02, 0.95)])
    assert v.answer == "FALSE" and v.citations[0]["stance"] == "CONTRADICTS"
    v = aggregate([win("https://a.vn/1", 0.9, 0.05), win("https://b.vn/1", 0.05, 0.85)])
    assert (v.answer, v.reason) == ("NOT_GIVEN", "sources_disagree")
    assert {c["stance"] for c in v.citations} == {"SUPPORTS", "CONTRADICTS"}


def test_no_windows_is_not_given():
    v = aggregate([])
    assert (v.answer, v.reason, v.citations) == ("NOT_GIVEN", "no_decisive_evidence", [])


def test_max_sources_caps_distinct_sources_and_dedupes():
    ws = [win(f"https://s{i}.vn/x", 0.9 - i * 0.01, 0.01) for i in range(8)]
    ws.append(win("https://s0.vn/x", 0.85, 0.01, text="second window, same page"))
    v = aggregate(ws, max_sources=3)
    assert len(v.citations) == 3
    assert len({c["url"] for c in v.citations}) == 3
    assert [c["n"] for c in v.citations] == [1, 2, 3]


def test_support_needs_the_claims_numbers():
    from backend.aggregate import ground_numbers
    p = {"S": 0.97, "R": 0.02, "N": 0.01}
    assert ground_numbers("Bác Hồ mất năm 1965", "Hồ Chí Minh để lại di chúc.", p)["S"] == 0.0
    assert ground_numbers("Đỉnh cao 3.143 mét", "cao 3143 m", p) == p
    assert ground_numbers("Hà Nội là thủ đô", "Hà Nội là thủ đô.", p) == p
