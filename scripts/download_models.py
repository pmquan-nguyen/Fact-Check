"""One-time download of every local model the spec uses into the HF cache.

Usage:
    python scripts/download_models.py            # all verifier models
    python scripts/download_models.py --vi-all   # also every ViFactCheck GE candidate

After this, run the app with HF_HUB_OFFLINE=1 so nothing is fetched at inference time.
"""
import argparse
import time
import os

# The Xet transfer backend stalled at 0 bytes on this Mac; plain HTTP is reliable.
# Set HF_HUB_DISABLE_XET=0 to try Xet again.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import snapshot_download  # noqa: E402

CORE = {
    "vi_verifier": "BaoNhan/cafebert-ViFactCheck-GE",
    "vi_verifier_2": "BaoNhan/velectra-base-ViFactCheck-GE",   # averaged with cafebert
    "en_minicheck": "lytang/MiniCheck-Flan-T5-Large",
    "en_nli": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
    "reranker": "BAAI/bge-reranker-v2-m3",
}

# Other GE (gold-evidence) checkpoints to compare by macro-F1 in v0.
VI_CANDIDATES = [
    "BaoNhan/bn-newsbert-ViFactCheck-GE",
    "BaoNhan/xlm-roberta-base-ViFactCheck-GE",
    "BaoNhan/vibert-base-cased-ViFactCheck-GE",
    "BaoNhan/wikibert-ViFactCheck-GE",
    "BaoNhan/distilbert-multilingual-ViFactCheck-GE",
]

WEIGHTS = ("model.safetensors", "pytorch_model.bin", "model.safetensors.index.json")

# Skip training checkpoints, ONNX copies, images and per-seed artifacts.
IGNORE = ["*.onnx", "onnx/*", "*.png", "*.jpg", "artifacts/*", "training_args.bin",
          "*.msgpack", "*.h5", "*.ot", "flax_model*", "tf_model*"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vi-all", action="store_true", help="also fetch all ViFactCheck GE candidates")
    args = ap.parse_args()

    repos = list(CORE.values()) + (VI_CANDIDATES if args.vi_all else [])
    for repo in repos:
        print(f"-> {repo}", flush=True)
        for attempt in range(1, 6):
            try:
                path = snapshot_download(repo, ignore_patterns=IGNORE)
                if not any(os.path.exists(os.path.join(path, w)) for w in WEIGHTS):
                    raise OSError("weights file missing after download")
                break
            except Exception as e:  # network drops: partial files resume on retry
                print(f"   attempt {attempt} failed: {type(e).__name__}; retrying in 15 s", flush=True)
                time.sleep(15)
        else:
            raise SystemExit(f"could not download {repo}; rerun the script to resume")
        print(f"   {path}", flush=True)
    print("done")


if __name__ == "__main__":
    main()
