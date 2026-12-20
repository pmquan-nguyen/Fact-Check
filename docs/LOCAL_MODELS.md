# Run the local models first (milestone v0)

This is milestone **v0** of the spec *"Fact-check website spec: VietFactCheck + small English
verifier"* (19 Dec 2026): load the verifier models on the MacBook Pro M5 (24 GB), run them
on (claim, evidence) pairs, and measure them. The website (search, aggregation, API, UI) is
built on top of these classes; see the [README](../README.md) for how to run it.

## 0. What gets loaded

| Role | Hugging Face id | Loaded by | dtype on MPS | Output |
|---|---|---|---|---|
| Vietnamese verifier | `BaoNhan/cafebert-ViFactCheck-GE` + `BaoNhan/velectra-base-ViFactCheck-GE`, averaged (§5) | `backend/verifiers/vi_vifactcheck.py` | fp16 | p(S), p(R), p(N) |
| English verifier, main | `lytang/MiniCheck-Flan-T5-Large` | `backend/verifiers/en_minicheck_nli.py` (`MiniCheck`) | **fp32** (T5 overflows in fp16) | p(supported) |
| English verifier, R vs N | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` | same file (`DebertaNLI`) | fp16 | entailment / neutral / contradiction |
| Evidence reranker | `BAAI/bge-reranker-v2-m3` | `backend/rerank.py` | fp16 | relevance 0..1 |
| Language ID | lingua-py (VI/EN only) | `backend/langid.py` | – | `vi` / `en` |
| Answer writer (v3, optional) | `qwen3:8b` | Ollama | Q4 | not needed for v0 |

Facts checked on the model cards (Dec 2026):

- **ViFactCheck GE checkpoints** (`BaoNhan/*-ViFactCheck-GE`) are XLM-R-family encoders.
  `id2label = {0: supported, 1: refuted, 2: not_enough_information}`, input is **raw
  Vietnamese** (no word segmentation), claim first and evidence second, max 256 tokens.
  Each card publishes one seed; its held-out macro-F1 is in the table in §5.
- **Dataset** `tranthaihoa/vifactcheck`: columns `Statement`, `Evidence`, `Context`,
  `labels` (0 = Supported, 1 = Refuted, 2 = NEI); splits 5,062 / 723 / 1,447.
  The BaoNhan cards used their own 5,785 / 723 / 724 re-split, drawn from all three HF
  splits (their test set has 495 HF-train, 72 HF-dev and 157 HF-test rows), so most HF
  dev/test rows were likely in their training data. HF scores rank checkpoints fairly
  (same split for all), but the absolute numbers are inflated: see §5.
- **MiniCheck** needs no `minicheck` pip package (that one pins CUDA-era deps). The loader
  reproduces its reference call: input `"predict: {doc}</s>{claim}"`, one decoder step from
  token 0, softmax over vocab ids `[3, 209]` = [unsupported, supported].
- **DeBERTa NLI** `id2label = {0: entailment, 1: neutral, 2: contradiction}`; premise
  (evidence) goes first, hypothesis (claim) second. Labels are always read from
  `config.id2label`, never hard-coded.

## 1. One-time setup

Prerequisites: Homebrew, [uv](https://docs.astral.sh/uv/), ~8 GB free disk for the core
models (+~4 GB with every Vietnamese candidate).

```bash
cd ~/Fact-Check
```

The spec pins Python 3.11 (the system `python3` is 3.14, too new for some wheels):

```bash
uv venv --python 3.11 .venv
```

```bash
source .venv/bin/activate
```

```bash
uv pip install -r requirements-models.txt
```

Check that PyTorch sees the M5 GPU (should print `True`):

```bash
python -c "import torch; print(torch.__version__, torch.backends.mps.is_available())"
```

## 2. Download the models (needs internet once)

Core set (Vietnamese default, MiniCheck, DeBERTa, reranker; ~5 GB):

```bash
python scripts/download_models.py
```

Add `--vi-all` to also fetch the other ViFactCheck GE candidates for comparison:

```bash
python scripts/download_models.py --vi-all
```

The script turns off the Hugging Face Xet transfer backend (it stalled at 0 bytes on this
Mac), retries each model 5 times, and checks that the weights file really exists. If the
network drops, just rerun it: finished files are skipped and partial ones resume.

Files land in `~/.cache/huggingface/hub`. From here on, run everything **offline** so
inference never touches the network:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

## 3. Smoke test: load every model and classify a few pairs

```bash
python -m scripts.smoke_test
```

It prints the device (`mps`), load time, per-call time, process memory, and for each
hand-written pair the gold label, prediction and S/R/N probabilities. One part at a time:

```bash
python -m scripts.smoke_test --only vi
```

```bash
python -m scripts.smoke_test --only en
```

```bash
python -m scripts.smoke_test --only rerank
```

What was measured on this M5 with the first candidate, `bn-newsbert-ViFactCheck-GE`:

- Loads in ~1.4 s, ~1.7 GB process memory; fp16 on MPS gives the same probabilities as fp32 on CPU.
- On 150 rows of the ViFactCheck dev split it got 139 right (92.7%), so the loader, pair
  order (claim first) and label mapping are correct.
- It **gets the first hand-written pair wrong**: "Hà Nội là thủ đô của Việt Nam" against a
  plain paraphrase comes out Refuted at ~100%. That is the "confidently wrong" risk in the
  spec: the model fits news-style evidence and is brittle on short paraphrases. It is why
  v0 compares checkpoints and v1 aggregates several windows and sources. The chosen
  default, cafebert, gets this pair right (§5).

English verifier (MiniCheck fp32 + DeBERTa fp16): 3/3 hand-written pairs right
(S 0.96 / R 0.99 / N 0.99), ~1 s for the first call. Reranker: 0.996 for the matching
window, 0.095 for an off-topic one, ~0.02 s per 3 windows when warm. The ViFactCheck eval
runs at ~10 ms per pair (dev, 150 rows: macro-F1 0.929).

Try another Vietnamese checkpoint:

```bash
python -m scripts.smoke_test --only vi --vi-model BaoNhan/velectra-base-ViFactCheck-GE
```

Force CPU to compare speed or rule out an MPS issue:

```bash
DEVICE=cpu python -m scripts.smoke_test --only en
```

## 4. Use the models from Python

```python
from backend.verifiers.vi_vifactcheck import ViFactCheckVerifier
from backend.verifiers.en_minicheck_nli import EnglishVerifier
from backend.rerank import Reranker
from backend.langid import detect

vi = ViFactCheckVerifier()                 # cafebert; or ViFactCheckVerifier("BaoNhan/velectra-base-ViFactCheck-GE")
vi.predict(["Hà Nội là thủ đô của Việt Nam."],
           ["Hà Nội là thủ đô của nước Cộng hòa xã hội chủ nghĩa Việt Nam."])
# -> [{'S': 0.9..., 'R': ..., 'N': ...}]

en = EnglishVerifier()                     # MiniCheck p(S); DeBERTa splits 1-p(S) into R and N
en.predict(["The Eiffel Tower is in Berlin."], ["The Eiffel Tower is in Paris, France."])

rr = Reranker()
rr.top_k("claim", ["window 1", "window 2", "..."], k=8)   # [(index, relevance 0..1), ...]

detect("Hà Nội là thủ đô")                 # 'vi'
```

Every verifier returns the same shape, `{'S', 'R', 'N'}`, so the v1 aggregator
(`S = max r·c·p(S)`, `R = max r·c·p(R)`, τ = 0.6, δ = 0.15) can treat both languages alike.

## 5. v0 evaluation: pick the Vietnamese checkpoint by macro-F1

Quick check on 200 dev pairs:

```bash
python -m eval.v0_vifactcheck --split dev --limit 200
```

Full comparison (`--split dev`, `test` or `probe`; needs `download_models.py --vi-all`):

```bash
python -m eval.v0_vifactcheck --split probe --models BaoNhan/cafebert-ViFactCheck-GE BaoNhan/velectra-base-ViFactCheck-GE BaoNhan/bn-newsbert-ViFactCheck-GE
```

Each run prints macro-F1 plus a per-label report and writes predictions, model id, split
and timing to `eval/results/` (git-ignored). The winner is `DEFAULT_MODEL` in
`backend/verifiers/vi_vifactcheck.py`.

`--split probe` reads `eval/probe_vi.jsonl`: 24 hand-written pairs (8 per label) with
short, web-style evidence, the kind the pipeline will feed the verifier. It is out of
domain for every checkpoint, so it shows what the HF splits can't: robustness to
paraphrase. 24 pairs is small, so read it as a sanity check, not a benchmark.

### Results (M5, fp16 on MPS, 19 Dec 2026)

| Checkpoint | Card held-out test F1 (published seed) | Probe F1 (24) | HF dev F1 (723) | HF test F1 (1,447) | ms / pair |
|---|---|---|---|---|---|
| **cafebert** | **0.892** | **0.958** | 0.947 | 0.952 | 9.2 |
| velectra-base | 0.862 | **0.958** | **0.949** | **0.956** | 2.8 |
| bn-newsbert | 0.860 | 0.691 | 0.923 | 0.936 | 9.1 |
| vibert-base-cased | 0.748 | 0.665 | 0.860 | 0.881 | 3.6 |
| wikibert | 0.784 | 0.648 | 0.850 | 0.880 | 2.8 |
| xlm-roberta-base | 0.785 | 0.431 | 0.795 | 0.824 | 2.9 |
| distilbert-multilingual | 0.735 | 0.429 | 0.755 | 0.781 | 1.6 |

- **Best single model: cafebert.** It has the best clean held-out score on its card (0.892) and ties
  for best on the probe. The site now averages it with velectra; see "Ensemble" below. The HF dev/test numbers are ~0.06 higher than the card's held-out
  numbers for every model, which fits the training-overlap problem above.
- **velectra-base** is a close second and ~3× faster. With 8 windows per claim, both cost
  under 0.1 s, far inside the 15 s budget, so speed doesn't decide it. It is the fallback
  if memory gets tight, or a second opinion for an ensemble later.
- **bn-newsbert** looks strong on the HF splits but drops to 0.69 on the probe: it calls 5
  of 8 true paraphrases False. Short web evidence is what v1 produces, so it is not used.
- **Both leaders miss the same probe pair:** "Đỉnh Fansipan cao hơn 3.000 mét" vs evidence
  "3.143 mét" comes out Refuted. Numeric comparisons are a weak spot. The spec already
  leaves numbers in tables out of v1; consider a "numbers" note in the About page too.


### Ensemble

**Default: the mean of cafebert and velectra.** A live check of "Hà Nội ở miền Nam" (19 Dec 2026)
showed that a single model can flip a contradiction to Supported when the evidence runs to two
sentences: cafebert reads "Hà Nội nằm ở miền Bắc … Cụ thể, …" as supporting "miền Nam" at 1.00.
A second probe, [`eval/probe_vi_long.jsonl`](../eval/probe_vi_long.jsonl) (20 hand-written pairs with
2-sentence evidence and swapped places, months or directions), tests this:

| Verifier | Probe F1 (24) | Long-evidence probe F1 (20) | HF dev F1 (723) |
|---|---|---|---|
| cafebert | 0.958 | 0.917 | 0.947 |
| velectra-base | 0.958 | 0.891 | 0.949 |
| bn-newsbert | 0.691 | 0.774 | 0.923 |
| **cafebert + velectra (mean)** | **0.958** | **0.958** | **0.964** |
| all three (mean) | 0.958 | 0.958 | 0.955 |

The mean of the two is best on all three sets and adds about 3 ms per pair. `VI_MODEL` takes one
model id or several joined by commas. Both probes were written by hand and are small, so read them
as sanity checks.

### Real web evidence (20 Dec 2026)

[`eval/probe_vi_web.jsonl`](../eval/probe_vi_web.jsonl) holds 42 windows the live site actually
retrieved for "Hà Nội ở miền Nam / Bắc", "Bác Hồ mất năm 1965 / 1969", the Hanoi-capital and
Hạ Long claims, labelled by hand (each window paired with a true and a false claim where it can be).

| Verifier | Probe (24) | Long (20) | **Web (42)** | HF dev (723) | ms / pair |
|---|---|---|---|---|---|
| cafebert | 0.958 | 0.917 | 0.442 | 0.947 | 8.8 |
| velectra-base | 0.958 | 0.891 | 0.473 | 0.949 | 2.7 |
| mDeBERTa-v3-base XNLI | 0.915 | 0.844 | 0.554 | 0.777 | 45.8 |
| **cafebert + velectra (default)** | 0.958 | 0.958 | 0.485 | 0.964 | 11.5 |
| velectra + mDeBERTa | 1.000 | 0.958 | 0.542 | 0.960 | 48.5 |

Every model is close to chance on real web windows. All of them, mDeBERTa included, read
"Hà Nội nằm ở miền Bắc …" as supporting "Hà Nội ở miền Nam", and several read the true death
date "2/9/1969" as refuting "mất năm 1969". mDeBERTa's small gain on the web set is 4 to 6 rows
of 42, while it is 5× slower and far weaker on ViFactCheck, so it was not added. Small
encoder classifiers do not reliably check Vietnamese web text.

**LLM judge** ([`backend/verifiers/llm_judge.py`](../backend/verifiers/llm_judge.py)): Qwen3 4B
through Ollama labels each window, temperature 0, JSON output with a one-line reason first.
Without thinking it scores 0.740 on the web set (1.5 s per window); in thinking mode 0.970
(41/42, about 27 s per window). The site offers thinking mode on the top 3 windows as
"Deep verification" (`"deep": true`). Qwen3 8B was not measured: its download kept failing.


## 6. Optional now, needed in v3: Ollama + Qwen3 8B

Install the **native** Mac app, not Docker (Docker on macOS has no GPU access):

```bash
brew install --cask ollama
```

Open Ollama once from Applications so the server starts, then:

```bash
ollama pull qwen3:8b
```

```bash
ollama run qwen3:8b "Trả lời bằng một câu: Hà Nội là thủ đô của nước nào?"
```

The backend will call it at `http://localhost:11434`. It only writes the explanation; it
never decides the verdict.

## 7. Memory and troubleshooting

Expected resident memory with every verifier loaded: about 6–7 GB (MiniCheck in fp32 is
~3 GB; the rest are fp16), plus ~6 GB for Qwen3 8B when Ollama is running. That is within the
spec's ~10–11 GB budget plus headroom on 24 GB.

| Symptom | Fix |
|---|---|
| `mps.is_available()` is False | Use the arm64 Python from uv/Homebrew, not an x86 (Rosetta) one: `python -c "import platform; print(platform.machine())"` must print `arm64`. |
| An op is not implemented on MPS | `export PYTORCH_ENABLE_MPS_FALLBACK=1` (runs that op on CPU). |
| NaN or all-equal MiniCheck scores | Keep `MiniCheck(half=False)` (fp32). Only switch to fp16 if the smoke test still gets the same labels. |
| `OSError ... offline mode` | The model was not downloaded: unset `HF_HUB_OFFLINE`, run `scripts/download_models.py`, set it again. |
| A PhoBERT-based checkpoint gives junk | It needs word-segmented input: `ViFactCheckVerifier(model_id, word_segment=True)`. |
| `Could not find DebertaV2ForSequenceClassification` | torch ≥ 2.16 removed `torch.jit.script`, which transformers 4.x DeBERTa code uses. Use `transformers>=5` (pinned in `requirements-models.txt`). |
| SentencePiece / tokenizer errors | `uv pip install sentencepiece protobuf tiktoken` |

## Next

v1 and v2 (SearXNG search, fetch + extract, sentence windows, aggregation, FastAPI with SSE,
Next.js site, history and feedback) and the optional v3 answer writer are now in the repo;
the [README](../README.md) explains how to run them. What is left is v4: the 100-claim
end-to-end set, citation precision and threshold tuning (`python -m eval.e2e`).
