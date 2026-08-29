# Multi-Agent AML Transaction Monitoring

## What this is

A two-agent financial-crime pipeline, running fully locally (no cloud APIs):

```
Bitcoin transaction graph  →  Agent 1 scores every transaction (GNN)
                           →  Suspicious ones go to Agent 2
                           →  Agent 2 finds relevant laws and writes a compliance report
                           →  Results saved as JSON
```

- **Agent 1** (`agent1_detection/`) — Balanced-BiEGCN, a Graph Neural Network trained on the
  Elliptic++ Bitcoin transaction dataset. 5-seed ensemble + per-timestep Saerens
  recalibration. Outputs `illicit_score` (0-1) and `prediction` per transaction.
  Produces no named patterns — it's a pure scorer.
- **Agent 2** (`agent2_investigation/`) — **RAG-based, not a symbolic/rule engine.** Hybrid
  dense (FAISS) + sparse (BM25) retrieval over real regulatory PDFs (FATF, EU
  5AMLD/6AMLD, FinCEN SAR guidance), cross-encoder re-ranked, fed to a local
  **llama3.1:8b via Ollama** which produces a structured verdict + verbatim
  citations. There is no hardcoded rule table mapping transaction patterns to
  regulations — every citation must be grounded in a retrieved clause (checked
  programmatically) or it's stripped from the output.

`run_pipeline.py` at the repo root wires Agent 1 → Agent 2 and is the main
entry point.

## agent2_investigation/ file layout

Data flow: `ingest.py` (offline, builds `index/`) → `retriever.py` → `compliance_agent.py` (orchestrator) → `reasoner.py`

- **`schemas.py`** — Pydantic contract. `InvestigationSummary` (in, from Agent 1) →
  `ComplianceAssessment` (out, to "Agent 3"). `RetrievedClause` is the internal
  unit passed between retriever and reasoner.
- **`ingest.py`** — one-time/offline. Reads PDFs in `agent2_investigation/corpus/`, sentence-aware
  chunks them (NLTK), embeds with `all-mpnet-base-v2` (768-dim), writes
  `index/regulations.faiss`, `regulations_bm25.pkl`, `metadata.pkl`,
  `chunk_embeddings.npy`. Re-run whenever `agent2_investigation/corpus/` changes.
- **`retriever.py`** (`RegulationRetriever`) — loads the four index files + bi-encoder
  + cross-encoder (`ms-marco-MiniLM-L-6-v2`). `multi_query_retrieve()` is the main
  entry: per-query hybrid dense+BM25 → RRF fusion (per-query, then global) →
  cross-encoder re-rank (min-max normalized per batch + source boost, which is
  currently a no-op — see Known limitations) → optional MMR diversity pass →
  top-N clauses + audit metadata. Clause scores are relative within one
  retrieval (top candidate pinned to 1.0), not globally calibrated.
- **`compliance_agent.py`** (`ComplianceAgent`) — orchestrator. Holds a hardcoded
  `QUERY_BANK` of 12 regulation-flavored questions in 3 tiers (core/elevated/
  high-risk), selected by the transaction's score/confidence. Optionally runs
  HyDE (LLM-generated hypothetical clause) before retrieval. Public entry point:
  `agent.assess(investigation_summary)`.
- **`reasoner.py`** — builds the LLM prompt (strict grounding/citation rules +
  investigation summary + retrieved clauses), calls Ollama in JSON mode, parses
  into `ComplianceAssessment`. Runs two-stage faithfulness verification (exact
  substring, then fuzzy normalized-token match) on every citation and strips
  ungrounded ones. Supports self-consistency (3 samples, majority-vote verdict).
- **`evaluator.py`** — standalone offline eval harness (not part of the live
  pipeline). Runs `eval_gold.json` queries through 3 retrieval configs
  (dense-only / hybrid-no-rerank / full) and reports P@k/R@k/MRR/NDCG@k, plus
  citation-faithfulness rate against a completed `compliance_assessments.json`.

## Run commands

```bash
# Start the LLM server first, in a separate terminal — keep it running
ollama serve

# Sanity check: Agent 1 only, no LLM needed
python run_pipeline.py --dry-run

# Small end-to-end smoke test
python run_pipeline.py --timestep 38 --max-transactions 3

# Research mode (HyDE + self-consistency, slower/higher quality)
python run_pipeline.py --timestep 38 --max-transactions 3 --hyde --self-consistency

# Full run, all timesteps
python run_pipeline.py

# Rebuild the regulation search index (only needed if agent2_investigation/corpus/ changes,
# or if index/ is missing)
python -m agent2_investigation.ingest

# Evaluate retrieval quality
python -m agent2_investigation.evaluator
python -m agent2_investigation.evaluator --per-query
python -m agent2_investigation.evaluator --faithfulness-file results/compliance_assessments.json
```

Results are saved to `results/compliance_assessments.json`.

## Setup gotchas

- **Ollama must be running** (`ollama serve`, model pulled via
  `ollama pull llama3.1:8b`) before running the full pipeline (not `--dry-run`).
  If everything comes back `insufficient_evidence`, Ollama isn't running.
- **If `index/` is missing or empty**, run `python -m agent2_investigation.ingest` first —
  the retriever raises `FileNotFoundError` otherwise. Re-run it whenever PDFs
  in `agent2_investigation/corpus/` change (expected: ~2021 unique chunks from 4 PDFs).
- PyTorch must be installed **separately** (CPU or CUDA 12.1 wheel) before
  `pip install -r requirements.txt` — see `SETUP_GUIDE.md` Step 2.
- `all-mpnet-base-v2` and `cross-encoder/ms-marco-MiniLM-L-6-v2` auto-download
  from Hugging Face on first run (~500MB combined, cached in
  `~/.cache/huggingface/`).
- **Windows console crash (cp1252)**: `python -m agent2_investigation.evaluator` (and other
  scripts printing box-drawing/unicode characters) crashes under the default
  Windows code page. Run with `PYTHONIOENCODING=utf-8` set in the environment.
- **Timesteps 43-49 are unreliable** — the Bitcoin graph shifted dramatically
  after the 2013 Silk Road shutdown, and Agent 1's F1 collapses to ~0 there.
  These are automatically forced to `confidence="low"` regardless of score.
- Data/checkpoints/index already exist in this repo (`data/tx_data.pt`,
  `model_outputs/best_seed*_long.pt`, `index/*`) — you can usually skip
  straight to `ollama serve` + `python run_pipeline.py --dry-run` without
  rebuilding anything.

## Known limitations

- **Crypto/VASP coverage was added in July 2026** (FATF VA Guidance 2021 +
  FinCEN CVC Advisory FIN-2019-A003, corpus now 6 PDFs / ~3,495 chunks), which
  closed the previously documented vocabulary gap (mixing, tumbling, darknet,
  Travel Rule, unhosted, stablecoin all now have corpus hits). Note the FinCEN
  advisory's real enforcement-case summaries (Powers, BTC-e/Vinnik, etc.) are
  tagged `[ENFORCEMENT CASE SUMMARY]` via content-based markers in `ingest.py`
  (they are interleaved with guidance — not page-separable), and FATF Box 3's
  hypothetical stablecoin case study is tagged `[ILLUSTRATIVE EXAMPLE]`.
- **Source boost is a no-op.** `DEFAULT_SOURCE_BOOST` in `retriever.py` keys on
  short labels ("FATF", "FinCEN") but `corpus/_sources.json` overrides every
  chunk's source to long display names ("FATF 40 Recommendations (2025)"), so
  the exact-match lookup never fires. Harmless, but the documented FATF/OFAC
  boost does not actually happen.
- **Clause scores are batch-relative.** After the min-max normalization fix,
  the top retrieved clause always scores 1.0 within its retrieval — there is
  no absolute "how good was the best match" signal. (The earlier note that the
  score bug was "sigmoid applied to the RRF score" was wrong: the sigmoid
  always received the correct cross-encoder logit; the real cause was
  out-of-domain logits from `ms-marco-MiniLM-L-6-v2` on legal text.)
- **FinCEN worked examples** (pages ≥ 13 of the SAR Narrative Guidance) are
  fictional sample narratives. They are labeled `[ILLUSTRATIVE EXAMPLE — not a
  regulatory obligation]` at ingest and the reasoner's Rule 6 forbids citing
  them as obligations — but they remain in the index by design.

See `../README.md` and `SETUP_GUIDE.md` for full setup-from-scratch instructions,
and `pipeline_deep_dive.md` for a deeper explanation of the retrieval/reasoning
internals.
