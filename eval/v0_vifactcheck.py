"""v0: score ViFactCheck GE checkpoints on (Statement, Evidence) pairs and report macro-F1.

    HF_HUB_OFFLINE=1 python -m eval.v0_vifactcheck                      # default checkpoint
    HF_HUB_OFFLINE=1 python -m eval.v0_vifactcheck --models BaoNhan/cafebert-ViFactCheck-GE
    python -m eval.v0_vifactcheck --split dev --limit 200               # quick run

Caveat: the BaoNhan cards report a 5,785/723/724 re-split, while tranthaihoa/vifactcheck
ships 5,062/723/1,447. Some HF-test rows may be in a checkpoint's training data, so treat
the numbers as a ranking signal and confirm on your own hand-checked set.
Results go to eval/results/.
"""
import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from sklearn.metrics import classification_report, f1_score

from backend.verifiers.vi_vifactcheck import DEFAULT_MODEL, ViFactCheckVerifier

GOLD = {0: "S", 1: "R", 2: "N"}  # dataset card: 0 Supported, 1 Refuted, 2 NEI


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[DEFAULT_MODEL])
    ap.add_argument("--split", default="test", choices=["train", "dev", "test", "probe", "probe_long", "probe_web"],
                    help="probe = eval/probe_vi.jsonl (short pairs), probe_long = 2-sentence "
                         "evidence, probe_web = real windows the live site retrieved")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.split.startswith("probe"):
        name = {"probe": "probe_vi", "probe_long": "probe_vi_long", "probe_web": "probe_vi_web"}[args.split]
        rows = [json.loads(line) for line in Path(f"eval/{name}.jsonl").read_text().splitlines() if line]
        claims, evid, gold = ([r[k] for r in rows] for k in ("claim", "evidence", "label"))
    else:
        ds = load_dataset("tranthaihoa/vifactcheck", split=args.split)
        if args.limit:
            ds = ds.select(range(min(args.limit, len(ds))))
        claims, evid = list(ds["Statement"]), list(ds["Evidence"])
        gold = [GOLD[int(x)] for x in ds["labels"]]

    out_dir = Path("eval/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    for mid in args.models:
        v = ViFactCheckVerifier(mid)
        t = time.perf_counter()
        probs = v.predict(claims, evid)
        secs = time.perf_counter() - t
        pred = [max(("S", "R", "N"), key=lambda k: p[k]) for p in probs]
        f1 = f1_score(gold, pred, average="macro")
        print(f"{mid}: macro-F1={f1:.4f}  n={len(gold)}  {secs:.1f}s "
              f"({1000 * secs / len(gold):.1f} ms/pair)")
        print(classification_report(gold, pred, digits=4))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        (out_dir / f"vi_{mid.split('/')[-1]}_{args.split}_{stamp}.json").write_text(json.dumps({
            "model": mid, "split": args.split, "n": len(gold), "macro_f1": f1,
            "seconds": secs, "device": str(v.device),
            "predictions": [{"gold": g, "pred": p, "probs": pr} for g, p, pr in zip(gold, pred, probs)],
        }, ensure_ascii=False, indent=1))
        del v


if __name__ == "__main__":
    main()
