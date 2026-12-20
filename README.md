# Fact-Check: local hypothesis verification for Vietnamese and English

Type a hypothesis. The site searches the web, reads the pages, and answers **True**, **False**
or **Not Given**, with the exact sentences it used as citations. Every model runs on your own
computer: a ViFactCheck classifier for Vietnamese, and two English verifiers under 1B parameters.
No paid API is used, and search goes through a self-hosted SearXNG.

Designed for a MacBook Pro M5 with 24 GB RAM, as a mini project next to the VinUni UROP
project *VietFact*.

```
"Hà Nội là thủ đô của Việt Nam"
      │  language ID ─► vi
      ▼
  SearXNG web search ─► fetch + extract (trafilatura) ─► 1–3 sentence windows
      ▼
  bge-reranker-v2-m3 keeps the 8 most relevant windows
      ▼
  verifier per window ─► p(Supported), p(Refuted), p(NEI)
      │   vi: ViFactCheck (mean of cafebert + velectra-base GE)
      │   en: MiniCheck-Flan-T5-Large + DeBERTa-v3-large NLI
      ▼
  aggregate (max, weighted by relevance and source) ─► TRUE / FALSE / NOT_GIVEN + citations [n]
```

## Contents

1. [Quick start](#quick-start)
2. [How it works](#how-it-works)
3. [Dataset](#dataset)
4. [Models and why each was chosen](#models-and-why-each-was-chosen)
5. [Results so far](#results-so-far)
6. [Using the site and the API](#using-the-site-and-the-api)
7. [Evaluation](#evaluation)
8. [Project structure](#project-structure)
9. [Limitations](#limitations)
10. [Status and roadmap](#status-and-roadmap)
11. [References](#references)

## Quick start

**You need:** macOS on Apple Silicon, [Homebrew](https://brew.sh), about 8 GB of free disk, and
internet once for the downloads. Install three tools if you don't have them yet:

```bash
brew install uv node
```

```bash
brew install --cask docker
```

Open Docker Desktop once so it is running. Then, in a terminal:

```bash
git clone https://github.com/pmquan-nguyen/Fact-Check.git
```

```bash
cd Fact-Check
```

```bash
./setup.sh
```

`setup.sh` does everything once: a Python 3.11 environment in `.venv`, the Python packages, the
four Hugging Face models (~5 GB, into `~/.cache/huggingface`), the website build, and the SearXNG
search container. If the network drops, run it again: finished steps are skipped and downloads resume.

Start the site:

```bash
./run.sh
```

Open **http://localhost:8000**. The models load in the background when the server starts, so the
first check can take longer. From then on the models run **offline** (`HF_HUB_OFFLINE=1`): only
web search and page fetching use the network.

**Stop the site.** Three things can be running, and each stops on its own:

1. **The website and models** (uvicorn on port 8000). In the terminal where `./run.sh` runs, press
   **Ctrl+C**. This frees the memory the models were using. If you closed that terminal and the
   port is still taken, find and stop the process:

   ```bash
   lsof -ti tcp:8000 | xargs kill
   ```

2. **SearXNG** (the Docker container on port 8888). `./run.sh` starts it but Ctrl+C does not stop
   it, and it starts again with Docker Desktop. Stop it from the `Fact-Check` folder:

   ```bash
   docker compose stop
   ```

   `docker compose down` also removes the container (`./run.sh` recreates it next time). You can
   then quit Docker Desktop from its menu-bar icon.

3. **Ollama** (only if you installed it). Unload Qwen3 8B to free its ~6 GB, or quit the Ollama
   app from its menu-bar icon to stop the server too:

   ```bash
   ollama stop qwen3:8b
   ```

If you ran the frontend dev server (`npm run dev`, port 3000), press Ctrl+C in its terminal as well.
To start again later, just run `./run.sh`; setup is not needed again.

**Optional: readable answers from Qwen3 8B.** Install the native Ollama app (not Docker, which
has no GPU access on macOS), pull the model, then tick "Write the answer with Qwen3 8B" on the page:

```bash
brew install --cask ollama
```

```bash
ollama pull qwen3:8b
```

**Try the interface without the models.** `./run.sh --stub` swaps the verifiers for a word-overlap
fake so you can click through the site. Its verdicts are placeholders, and the page says so.

**Other systems.** Linux and Windows (WSL) should work on CPU with `DEVICE=cpu ./run.sh`, after
running the steps in `setup.sh` by hand. Only the Mac path is scripted.

## How it works

The user gives only a hypothesis; there is no statement or passage to paste. Each check runs
these stages, and the page shows them live:

1. **Language.** [lingua-py](https://github.com/pemistahl/lingua-py) decides `vi` or `en`. A toggle overrides it.
2. **Search.** The hypothesis plus one keyword variant (or two variants written by Qwen3, if it is on)
   go to SearXNG's JSON API, 10 results per query. Established news, government and reference sites
   (vnexpress.net, tuoitre.vn, chinhphu.vn, wikipedia.org, reuters.com and others in `backend/config.py`)
   are fetched first.
3. **Read.** Up to 8 pages in parallel, 5 s timeout each, `robots.txt` respected. trafilatura extracts
   the main text and the publish date. Pages are cached for 24 h by URL hash, then deleted.
4. **Windows.** Text is split into sentences (underthesea for Vietnamese) and into windows of 1 to 3
   sentences that fit in 256 tokens together with the hypothesis, the limit of the ViFactCheck encoders.
   A cheap word-overlap filter keeps the most promising 64 windows so reranking stays fast.
5. **Rerank.** `bge-reranker-v2-m3` scores those windows for relevance; the top 8 go to the verifier.
6. **Verify.** Each window gets p(S), p(R), p(N) (Supported, Refuted, Not Enough Info).
7. **Aggregate.** Each window is weighted by its relevance *r* (0–1) and its source *c*
   (1.0 for the allowlist, 0.7 otherwise):

   $$S = \max_i\ r_i\,c_i\,p_i(S) \qquad R = \max_i\ r_i\,c_i\,p_i(R)$$

   | Condition (τ = 0.6, δ = 0.15) | Answer |
   |---|---|
   | S ≥ τ and S − R ≥ δ | **True**, supported by evidence |
   | R ≥ τ and R − S ≥ δ | **False**, contradicted by evidence |
   | the larger of S, R ≥ τ, but the gap is under δ | **Not Given**, sources disagree (both sides cited) |
   | neither reaches τ | **Not Given**, no decisive evidence |

   **What each symbol means**

   | Symbol | Meaning | Where it comes from |
   |---|---|---|
   | *i* | One evidence window (1–3 sentences from one page). Up to 8 per check. | stage 4–5 |
   | *rᵢ* | **Relevance**: how much window *i* is about the hypothesis, 0 (unrelated) to 1 (on topic). It says nothing about true or false. | `bge-reranker-v2-m3` |
   | *cᵢ* | **Source weight**: 1.0 if the page's domain is on the allowlist of established sites, 0.7 for any other site. | `ALLOWLIST` in `backend/config.py` |
   | *pᵢ(S)*, *pᵢ(R)*, *pᵢ(N)* | The verifier's probabilities that window *i* **S**upports, **R**efutes, or gives **N**ot enough info about the hypothesis. They add up to 1. | stage 6 |
   | *rᵢ cᵢ pᵢ(S)* | The window's **weighted support**: a strong "Supported" only counts fully if the window is on topic *and* from a trusted site. | product of the three |
   | **S** | The strongest weighted support among all windows (the max over *i*). | `aggregate.py` |
   | **R** | The strongest weighted refutation among all windows. | `aggregate.py` |
   | τ (tau) | **Threshold**: how strong S or R must be to count as decisive. Default 0.6 (`TAU`). | `config.py` |
   | δ (delta) | **Margin**: how far the winner must be ahead of the other side. Default 0.15 (`DELTA`). | `config.py` |

   Multiplying means every factor must be high. A window the verifier is 95% sure of
   (*p*(S) = 0.95) but that is barely on topic (*r* = 0.3) only gives 0.3 × 1.0 × 0.95 = 0.29,
   well under τ. The same certainty from a little-known blog with perfect relevance gives
   1 × 0.7 × 0.95 = 0.67, just over τ; so a non-allowlisted source needs *r · p* ≥ 0.86 to decide alone.

   **A worked example.** Hypothesis: "Hà Nội là thủ đô của Việt Nam".

   | Window | Source | *r* | *c* | *p*(S) | *p*(R) | *r·c·p*(S) | *r·c·p*(R) |
   |---|---|---|---|---|---|---|---|
   | 1 | vnexpress.net (allowlist) | 0.90 | 1.0 | 0.85 | 0.10 | **0.765** | 0.090 |
   | 2 | a personal blog | 0.80 | 0.7 | 0.05 | 0.90 | 0.028 | **0.504** |
   | 3 | wikipedia.org (allowlist) | 0.40 | 1.0 | 0.70 | 0.10 | 0.280 | 0.040 |

   S = max(0.765, 0.028, 0.280) = 0.765 and R = max(0.090, 0.504, 0.040) = 0.504. S ≥ 0.6, and
   S − R = 0.261 ≥ 0.15, so the answer is **True** with confidence 0.765, citing window 1.
   If the blog had been on the allowlist (*c* = 1.0), R would be 0.72: both sides over τ and only
   0.045 apart, so the answer would become **Not Given (sources disagree)** and both windows would be cited.

   The max, not the mean, is deliberate: one clear sentence from a good source is enough, and many
   unrelated sentences must not water it down (the mean of window 1 with five off-topic windows at
   0.05 would be 0.17, under τ). Confidence is the winning score (S, R, or 1 − max(S, R)).

   **Number check.** Before weighting, a window that does not state every number in the hypothesis
   (a year, a height, a count) has its *p*(S) moved to *p*(N): a page about Hồ Chí Minh with no
   year cannot support "mất năm 1965". *p*(R) is kept, since a different year does refute it
   (`ground_numbers` in `backend/aggregate.py`).
8. **Answer.** A template, or Qwen3 8B, writes 2–4 sentences ending in citation markers like `[1]`.
   The language model only sees the verdict and the cited windows and never decides the label. The
   backend removes any `[n]` that is not a real citation.

**Citation rules.** A source gets a number only if one of its windows was scored by the verifier,
and the highlighted text is that exact window, not a paraphrase. True or False always cites at
least one window above τ; otherwise the answer is Not Given and the closest pages are still listed
under "Checked but not decisive".

## Dataset

**ViFactCheck** (Hoa et al., AAAI 2025) is a Vietnamese fact-checking benchmark of 7,232
human-annotated (claim, evidence) pairs from Vietnamese online news, across 12 topics. On Hugging
Face it is [`tranthaihoa/vifactcheck`](https://huggingface.co/datasets/tranthaihoa/vifactcheck):

| | |
|---|---|
| Columns used | `Statement` (claim), `Evidence` (gold evidence passage), `labels` |
| Labels | 0 = Supported, 1 = Refuted, 2 = NEI (Not Enough Information) |
| Splits | train 5,062 · dev 723 · test 1,447 |
| Mapping in this site | Supported → True, Refuted → False, NEI → Not Given |

The dataset is not copied into this repo; `eval/v0_vifactcheck.py` loads it from Hugging Face.

**A caveat that affects the numbers.** The `BaoNhan/*-ViFactCheck-GE` checkpoints were trained on
their own 5,785 / 723 / 724 re-split drawn from all three Hugging Face splits. Their test set holds
495 HF-train, 72 HF-dev and 157 HF-test rows, so many HF dev and test rows were probably seen in
training. Scores on the HF splits are still fair for *ranking* checkpoints (every model gets the
same rows), but their absolute values are inflated. This is why the repo also has a small
out-of-domain probe set.

**`eval/probe_vi.jsonl`** is a hand-written set of 24 Vietnamese pairs (8 per label) with short,
web-style evidence, the kind the search pipeline produces. It tests robustness to paraphrase. With
24 pairs it is a sanity check, not a benchmark.

The English verifiers are used as published and have not been evaluated on an English dataset in
this repo yet (see [Evaluation](#evaluation)).

## Models and why each was chosen

Every model below runs locally with PyTorch on the Mac GPU (MPS) or, for the optional writer, in Ollama.

| Role | Model | Size | Output |
|---|---|---|---|
| Vietnamese verifier | [`BaoNhan/cafebert-ViFactCheck-GE`](https://huggingface.co/BaoNhan/cafebert-ViFactCheck-GE) + [`BaoNhan/velectra-base-ViFactCheck-GE`](https://huggingface.co/BaoNhan/velectra-base-ViFactCheck-GE), probabilities averaged | BERT-family encoders | Supported / Refuted / NEI |
| English verifier | [`lytang/MiniCheck-Flan-T5-Large`](https://huggingface.co/lytang/MiniCheck-Flan-T5-Large) | 770M | p(supported) |
| English: refuted vs not given | [`MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli) | ~435M | entailment / neutral / contradiction |
| Evidence reranker (vi + en) | [`BAAI/bge-reranker-v2-m3`](https://huggingface.co/BAAI/bge-reranker-v2-m3) | ~568M | relevance 0–1 |
| Language ID | [lingua-py](https://github.com/pemistahl/lingua-py) | tiny | vi / en |
| Answer writer (optional) | `qwen3:8b` in Ollama | ~5 GB at Q4 | 2–4 sentences with [n] |

**Why classifiers decide and an LLM only writes.** Small classifiers give probabilities that can
be thresholded, run in milliseconds per window, give the same answer every time, and can be
measured with macro-F1 on a labelled dataset. A generative model can add facts that are in no
source. So the label comes from the classifiers, and the LLM is optional.

**Vietnamese: `cafebert-ViFactCheck-GE`.** Seven ViFactCheck checkpoints were compared on the M5
(table in [Results](#results-so-far)). cafebert has the best held-out score published on its model
card (macro-F1 0.892) and ties for the best score on the paraphrase probe (0.958). It is a **GE**
(gold evidence) checkpoint, trained on a claim paired with a short evidence passage, which is
exactly what the pipeline feeds it after reranking; FC (full context) checkpoints expect whole
articles. It reads raw Vietnamese, so no word segmentation is needed. `velectra-base` scored about
the same and is about 3× faster. The site averages the two (see [Results](#results-so-far)); to run one
model, set `VI_MODEL=BaoNhan/cafebert-ViFactCheck-GE ./run.sh`.
`bn-newsbert` looked strong on the HF splits but fell to 0.691 on the probe, calling 5 of 8 true
paraphrases False, so it is not used.

**English: MiniCheck + DeBERTa NLI.** MiniCheck-Flan-T5-Large is reported by its authors as the
best fact-checker under 1B parameters, reaching GPT-4-level accuracy on the LLM-AggreFact grounding
benchmark (Tang et al., 2024), which fits the brief of English models under 1B. It only says
supported or unsupported, though, and this site needs three answers. The DeBERTa-v3-large NLI
model (trained on MNLI, FEVER, ANLI, LingNLI and WANLI) splits the unsupported share into
contradiction and neutral:

$$p(S) = p_{\text{MiniCheck}}, \quad p(R) = (1 - p(S))\,\frac{c}{c + n}, \quad p(N) = (1 - p(S))\,\frac{n}{c + n}$$

where *c* and *n* are DeBERTa's contradiction and neutral probabilities. Both models stay under 1B.

**Experimental: Qwen3 8B as an LLM judge (`backend/verifiers/llm_judge.py`).** On real web
windows the Vietnamese classifiers are close to chance (see [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md)),
so an LLM is being tried as the verifier in stage 6. It is a drop-in replacement for the
classifier, *not* a second opinion on the final answer, and **the site does not use it yet**.
For each window it works like this:

1. **Prompt.** Ollama's `/api/chat` gets a fixed system message and one user message,
   `Claim: <hypothesis>` + `Passage: <window>`. The system message defines the three labels and
   tells the model to use only the passage, not its own knowledge:
   SUPPORTED if the passage says the claim is true (every number, date, place and name must
   match); REFUTED if the passage says something that cannot be true at the same time
   (a different place, date or number, or the opposite fact); NOT_ENOUGH_INFO otherwise.
2. **Constrained reply.** Ollama's structured output forces the reply to be exactly
   `{"label": "SUPPORTED" | "REFUTED" | "NOT_ENOUGH_INFO"}`, so there is nothing to parse
   loosely. Temperature 0 and no "thinking" make the same window always get the same label.
   Anything unexpected falls back to NOT_ENOUGH_INFO.
3. **Label → probabilities.** The aggregation needs *p*(S), *p*(R), *p*(N), not just a label.
   Ollama returns the log-probability of the top 5 candidates for each generated token. The judge
   finds the token where the label is written (e.g. `SUP`, `REF`, `NOT`), turns each
   candidate's log-probability into a probability with exp(), and divides by their sum. If the model
   chose SUPPORTED with 0.80 and REFUTED was the runner-up at 0.20, the window gets
   *p*(S) = 0.80, *p*(R) = 0.20, *p*(N) = 0. If log-probabilities are missing (or disagree with
   the label), the chosen label gets 0.9 and the other two 0.05 each.
4. **Same aggregation.** These probabilities go into *rᵢ cᵢ pᵢ* and the τ / δ rule above exactly
   like the classifier's, so the LLM labels windows but never picks the final answer directly.
   Windows are judged 4 at a time in parallel.

This is different from step 8, where Qwen3 only *writes* the explanation after the verdict is
fixed. Whether the judge beats the classifiers on `eval/probe_vi_web.jsonl` has not been measured yet.

**Reranker: `bge-reranker-v2-m3`.** One multilingual cross-encoder covers both languages, and it
reads the hypothesis and the window together, which ranks evidence better than word overlap alone.

**Language ID: lingua-py.** It is accurate on short texts like a one-line hypothesis and works offline.

**Writer: Qwen3 8B.** It writes Vietnamese and English and fits next to the other models in 24 GB at
Q4 (about 10–11 GB for the whole stack). With it off, a template writes the answer.

Labels are always read from each model's `config.id2label`, never hard-coded
(`backend/labels.py`). Licences differ per model and dataset: check each model card before reusing
them outside research.

## Results so far

All measured numbers below come from runs on the author's MacBook Pro M5 (fp16 on MPS, 19 Dec 2026),
reported in [`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md). The raw prediction files stay local
(`eval/results/` is git-ignored).

**Vietnamese verifier, macro-F1 over Supported / Refuted / NEI**

| Checkpoint (`BaoNhan/…-ViFactCheck-GE`) | Model card held-out F1 ¹ | Probe F1 (24) | HF dev F1 (723) | HF test F1 (1,447) | ms / pair |
|---|---|---|---|---|---|
| **cafebert** | **0.892** | **0.958** | 0.947 | 0.952 | 9.2 |
| velectra-base | 0.862 | **0.958** | **0.949** | **0.956** | 2.8 |
| bn-newsbert | 0.860 | 0.691 | 0.923 | 0.936 | 9.1 |
| vibert-base-cased | 0.748 | 0.665 | 0.860 | 0.881 | 3.6 |
| wikibert | 0.784 | 0.648 | 0.850 | 0.880 | 2.8 |
| xlm-roberta-base | 0.785 | 0.431 | 0.795 | 0.824 | 2.9 |
| distilbert-multilingual | 0.735 | 0.429 | 0.755 | 0.781 | 1.6 |

¹ Copied from each model card (its published seed), not measured here. The HF dev and test scores
are about 0.06 higher than the card scores for every model, which fits the training-overlap
caveat in [Dataset](#dataset). The card and probe columns are the fairer guide.


**Default: the mean of cafebert and velectra.** A live check of "Hà Nội ở miền Nam" (19 Dec 2026)
showed that a single model can flip a contradiction to Supported when the evidence runs to two
sentences: cafebert reads "Hà Nội nằm ở miền Bắc … Cụ thể, …" as supporting "miền Nam" at 1.00.
A second probe, [`eval/probe_vi_long.jsonl`](eval/probe_vi_long.jsonl) (20 hand-written pairs with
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

**What the numbers show**

- The two best checkpoints miss the same probe pair: "Đỉnh Fansipan cao hơn 3.000 mét" against
  evidence saying "3.143 mét" comes out Refuted. Numeric comparison is a weak spot.
- Checkpoints that look similar on the HF splits differ a lot on short paraphrased evidence
  (bn-newsbert 0.936 on HF test, 0.691 on the probe). The probe matters because web evidence is
  short and paraphrased.
- Verification is cheap: 8 windows cost under 0.1 s, so the time per check is mostly search and fetching.

**English verifier.** Only a smoke test so far: 3 of 3 hand-written pairs right (one per label).
That shows the loading and the label mapping work; it is not an accuracy figure.

**End to end (search + verify).** Not measured yet. The script and a starter claim set are in
the repo; see [Evaluation](#evaluation).

## Using the site and the API

**The page.** Type a hypothesis (5 to 500 characters), keep the language on Auto or pick VI or EN,
choose how many sources to cite (3 to 10), and press **Check** (or ⌘↵). A progress bar shows
Searching, Reading pages, Verifying and Writing answer. The result card shows the answer, the
confidence, the explanation with `[n]` markers, and the numbered citations: title, domain,
publish date, the exact evidence window, whether it supports or contradicts, and its score. You can
mark each answer Agree or Disagree. **History** reopens past checks (stored in `data/factcheck.sqlite`),
and **About** shows the models and whether SearXNG and Ollama are running.

**The API** (FastAPI, interactive docs at http://localhost:8000/docs):

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/verify` | Check a hypothesis. Streams Server-Sent Events `stage`, `source_found`, `result`, `error`. Add `?stream=false` for one JSON reply. |
| GET | `/api/history` | Past checks, newest first |
| GET | `/api/history/{id}` | One stored result, with its feedback |
| POST | `/api/feedback` | `{"check_id": "...", "agree": true, "note": "..."}` |
| GET | `/api/health` | Model, SearXNG and Ollama status |

```bash
curl -s -X POST 'http://localhost:8000/api/verify?stream=false' -H 'Content-Type: application/json' -d '{"hypothesis": "Hà Nội là thủ đô của Việt Nam", "language": "auto", "max_sources": 5, "explain_with_llm": false}'
```

The reply has `answer` (TRUE, FALSE, NOT_GIVEN), `reason` (supported_by_evidence,
contradicted_by_evidence, no_decisive_evidence, sources_disagree), `confidence`, `explanation`,
`citations` (url, title, domain, published, retrieved_at, evidence, stance, scores, relevance),
`checked_not_decisive`, `queries`, `models` and `timing_ms`.

**Settings** are environment variables, all optional (see `backend/config.py`): `VI_MODEL`, `TAU`,
`DELTA`, `SEARXNG_URL`, `OLLAMA_URL`, `OLLAMA_MODEL`, `FACTCHECK_DB`, `DEVICE` (`auto`, `mps`, `cpu`).

**Developing the frontend.** Run `./run.sh` for the API, then `cd frontend && npm run dev` for a
hot-reloading site on http://localhost:3000.

## Evaluation

The plan has two layers: the verifier alone on given evidence, then the whole web pipeline.

**Verifier only (milestone v0, done for Vietnamese).** Compare ViFactCheck checkpoints:

```bash
source .venv/bin/activate && export HF_HUB_OFFLINE=1
```

```bash
python -m eval.v0_vifactcheck --split probe --models BaoNhan/cafebert-ViFactCheck-GE BaoNhan/velectra-base-ViFactCheck-GE
```

Use `--split dev` or `--split test` for the HF splits (the dataset needs internet the first time).
`python -m scripts.smoke_test` loads every model and classifies a few pairs. Details are in
[`docs/LOCAL_MODELS.md`](docs/LOCAL_MODELS.md).

**End to end (milestone v4, started).** With `./run.sh` running in another terminal:

```bash
python -m eval.e2e
```

It sends every claim in `eval/e2e_claims.jsonl` through the site and prints verdict accuracy and
p50 / p95 latency. It also writes a CSV with one row per cited window and an empty
`really_supports` column: fill it in by hand to get citation precision. The file holds a
**10-claim starter set**; the spec's targets are 50 Vietnamese + 50 English claims, verdict
accuracy ≥ 70%, citation precision ≥ 85%, and latency ≤ 15 s (p50) / ≤ 30 s (p95).

**Tests.** 18 tests cover the decision rule, citations, windows, search merging, the page cache
and the whole API (streaming, history, feedback, errors) with stub models and a fake web, so they
need no torch, no model download and no network:

```bash
uv pip install -r requirements-dev.txt && python -m pytest
```

## Project structure

```
Fact-Check/
├── setup.sh, run.sh           one-time setup and start (macOS)
├── docker-compose.yml         SearXNG on 127.0.0.1:8888
├── searxng/settings.yml       JSON output on, rate limiter off (local only)
├── backend/
│   ├── main.py                FastAPI app, routes, SSE; serves frontend/out at /
│   ├── pipeline.py            runs the stages of one check
│   ├── langid.py              vi / en
│   ├── search.py              query variants, SearXNG client, domain priority
│   ├── fetch.py               httpx + trafilatura, robots.txt, 24 h cache
│   ├── chunk.py               sentences and 1–3 sentence windows
│   ├── rerank.py              bge-reranker-v2-m3
│   ├── verifiers/
│   │   ├── vi_vifactcheck.py  ViFactCheck GE checkpoints
│   │   ├── en_minicheck_nli.py MiniCheck + DeBERTa NLI
│   │   └── llm_judge.py       experimental Qwen3 8B judge (not wired in yet)
│   ├── aggregate.py           S, R, the decision rule and citations
│   ├── writer.py              template or Ollama answer, [n] check
│   ├── models.py              loads the models once (or stubs)
│   ├── db.py                  SQLite: history, page cache, feedback
│   └── labels.py, device.py, config.py, schemas.py
├── frontend/                  Next.js + Tailwind (Check, History, About)
├── eval/                      v0 checkpoint comparison, probe set, end-to-end script
├── scripts/                   model download, smoke test
├── tests/                     pytest suite (stub models, fake web)
└── docs/LOCAL_MODELS.md       model setup notes and v0 results
```

## Limitations

- **Retrieval is the main risk.** If search misses the key page, even a perfect verifier can only
  answer Not Given. The closest pages are always listed so you can see what was read.
- **Domain shift.** ViFactCheck is built from news, so the Vietnamese verifier is weaker on science,
  health and social-media text. Treat the verdict as a research signal.
- **Confidently wrong.** The classifiers can give a wrong label at high confidence, especially on
  numbers. The evidence is always shown, and disagreeing sources give Not Given.
- **Recent events** may not be indexed yet. Publish dates are shown, and the card warns when every
  cited source is older than a year named in the hypothesis.
- **Not checked:** images, video and numbers inside tables.
- **Fair use of sites:** the fetcher respects `robots.txt`, keeps concurrency low, deletes cached
  page text after 24 h, and history keeps only the cited snippets.

This is an automated research tool; check the sources before relying on an answer.

## Status and roadmap

| Milestone | What | Status |
|---|---|---|
| v0 | Load the verifiers, compare ViFactCheck checkpoints by macro-F1 | Done (results above) |
| v1 | Search, fetch, windows, rerank, aggregate: True / False / Not Given with citations | Done |
| v2 | Website, live progress, page cache, history, feedback | Done |
| v3 | Optional Qwen3 8B answer with the `[n]` check | Done; not yet tried against a real Ollama |
| v4 | 100-claim end-to-end set, citation precision, tune τ and δ on dev | Script and starter set in the repo |

## References

- Hoa et al. *ViFactCheck: A New Benchmark Dataset and Methods for Multi-domain News Fact-Checking in Vietnamese.* AAAI 2025.
- Tang, Laban and Durrett. *MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents.* EMNLP 2024.
- Laurer et al. DeBERTa-v3 NLI models, [model card](https://huggingface.co/MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli).
- BAAI bge-reranker-v2-m3, [model card](https://huggingface.co/BAAI/bge-reranker-v2-m3).
- [SearXNG](https://docs.searxng.org), [trafilatura](https://trafilatura.readthedocs.io), [underthesea](https://github.com/undertheseanlp/underthesea), [Ollama](https://ollama.com).
