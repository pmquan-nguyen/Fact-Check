"""Load every local model and run a few (claim, evidence) pairs. No web access needed.

    HF_HUB_OFFLINE=1 python -m scripts.smoke_test
    HF_HUB_OFFLINE=1 python -m scripts.smoke_test --only vi
"""
import argparse
import time

import psutil

from backend.device import get_device, sync

VI = [
    ("Hà Nội là thủ đô của Việt Nam.",
     "Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam.", "S"),
    ("Hà Nội là thủ đô của Việt Nam.",
     "Thành phố Hồ Chí Minh là thành phố lớn nhất Việt Nam, còn thủ đô là Huế.", "R"),
    ("Hà Nội có 10 triệu dân vào năm 2020.",
     "Hà Nội nổi tiếng với phở và hồ Hoàn Kiếm.", "N"),
]
EN = [
    ("The Eiffel Tower is in Paris.",
     "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.", "S"),
    ("The Eiffel Tower is in Berlin.",
     "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.", "R"),
    ("The Eiffel Tower was painted blue in 2020.",
     "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.", "N"),
]


def rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


def timed(label, fn):
    t = time.perf_counter()
    r = fn()
    sync(get_device())
    print(f"  {label}: {time.perf_counter() - t:.2f}s  (process RSS {rss_gb():.1f} GB)")
    return r


def show(rows, preds):
    ok = 0
    for (claim, ev, gold), p in zip(rows, preds):
        pred = max(("S", "R", "N"), key=lambda k: p[k])
        ok += pred == gold
        print(f"    [{'ok' if pred == gold else 'XX'}] gold={gold} pred={pred} "
              f"S={p['S']:.2f} R={p['R']:.2f} N={p['N']:.2f} | {claim}")
    print(f"    {ok}/{len(rows)} correct")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["vi", "en", "rerank", "langid"])
    ap.add_argument("--vi-model", default=None)
    args = ap.parse_args()
    print(f"device: {get_device()}")

    if args.only in (None, "langid"):
        from backend.langid import detect
        print("langid:", detect(VI[0][0]), detect(EN[0][0]))

    if args.only in (None, "vi"):
        from backend.verifiers.vi_vifactcheck import DEFAULT_MODEL, ViFactCheckVerifier
        print("Vietnamese verifier")
        v = timed("load", lambda: ViFactCheckVerifier(args.vi_model or DEFAULT_MODEL))
        print(f"  model: {v.model_id}  id2label: {v.model.config.id2label}")
        preds = timed("predict x3", lambda: v.predict([r[0] for r in VI], [r[1] for r in VI]))
        show(VI, preds)

    if args.only in (None, "en"):
        from backend.verifiers.en_minicheck_nli import EnglishVerifier
        print("English verifier (MiniCheck + DeBERTa NLI)")
        v = timed("load", EnglishVerifier)
        preds = timed("predict x3", lambda: v.predict([r[0] for r in EN], [r[1] for r in EN]))
        show(EN, preds)

    if args.only in (None, "rerank"):
        from backend.rerank import Reranker
        print("Reranker")
        r = timed("load", Reranker)
        windows = [VI[0][1], VI[2][1], EN[0][1]]
        scores = timed("score x3", lambda: r.score(VI[0][0], windows))
        for w, s in zip(windows, scores):
            print(f"    {s:.3f}  {w}")


if __name__ == "__main__":
    main()
