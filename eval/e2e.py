"""End-to-end evaluation through the running site (spec: Evaluation plan, rows 4 to 6).

    ./run.sh                     # in another terminal
    python -m eval.e2e           # reads eval/e2e_claims.jsonl

eval/e2e_claims.jsonl is a 10-claim STARTER set; the spec's target set is 50 vi + 50 en
claims with known answers. Add lines in the same format:
    {"hypothesis": "...", "language": "vi" | "en", "answer": "TRUE" | "FALSE" | "NOT_GIVEN"}

Prints verdict accuracy and p50/p95 latency, and writes:
    eval/results/e2e_<time>.json          every result, thresholds and model names
    eval/results/e2e_<time>_citations.csv one row per cited window, with an empty
                                          `really_supports` column to fill in by hand
                                          (citation precision = share of 1s)
"""
import argparse
import csv
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", default="eval/e2e_claims.jsonl")
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--llm", action="store_true", help="also write answers with Ollama")
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.claims).read_text(encoding="utf-8").splitlines() if l.strip()]
    results, secs = [], []
    with httpx.Client(timeout=120) as client:
        for i, row in enumerate(rows, 1):
            t = time.perf_counter()
            r = client.post(f"{args.api}/api/verify", params={"stream": "false"}, json={
                "hypothesis": row["hypothesis"], "language": row.get("language", "auto"),
                "max_sources": 5, "explain_with_llm": args.llm})
            secs.append(time.perf_counter() - t)
            res = r.json()
            if "error" in res:
                raise SystemExit(f"API error: {res['error']['message']}")
            ok = res["answer"] == row["answer"]
            print(f"[{i}/{len(rows)}] {'ok' if ok else 'XX'} gold={row['answer']} pred={res['answer']} "
                  f"({res['reason']}, {secs[-1]:.1f}s) {row['hypothesis']}")
            results.append({"gold": row["answer"], **res})

    acc = sum(r["gold"] == r["answer"] for r in results) / len(results)
    p50 = statistics.median(secs)
    p95 = sorted(secs)[max(0, int(round(0.95 * len(secs))) - 1)]
    print(f"\nverdict accuracy {acc:.3f} (n={len(results)})   latency p50 {p50:.1f}s  p95 {p95:.1f}s")
    for lang in ("vi", "en"):
        sub = [r for r in results if r["language"] == lang]
        if sub:
            print(f"  {lang}: {sum(r['gold'] == r['answer'] for r in sub)}/{len(sub)}")

    out = Path("eval/results")
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    (out / f"e2e_{stamp}.json").write_text(json.dumps({
        "n": len(results), "accuracy": acc, "latency_p50_s": p50, "latency_p95_s": p95,
        "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(out / f"e2e_{stamp}_citations.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["check_id", "hypothesis", "answer", "n", "stance", "url", "evidence", "really_supports"])
        for r in results:
            for c in r["citations"]:
                w.writerow([r["id"], r["hypothesis"], r["answer"], c["n"], c["stance"], c["url"], c["evidence"], ""])
    print(f"wrote {out}/e2e_{stamp}.json and e2e_{stamp}_citations.csv")


if __name__ == "__main__":
    main()
