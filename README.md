# Multi-Agent AML Transaction Monitoring
### Agent 1 (GNN scorer) → Agent 2 (RAG compliance assessor) → wallet-graph investigation

A multi-agent system that detects suspicious Bitcoin transactions on the
Elliptic++ dataset, explains *why* they are suspicious by grounding verdicts in
real regulatory text (FATF / FinCEN / EU AML), and evaluates — honestly —
whether adding wallet-graph investigation recovers cases that transaction-level
scoring misses. Runs fully locally, no cloud APIs.

> **Status:** detection and compliance components are built and run end-to-end.
> The wallet-graph investigation layer and its evaluation are complete as an
> experiment; interpreting whether it improves detection (recovery vs.
> false-positive cost) is in progress. See [Current status](#current-status).

---

## What this system does

```
Bitcoin transaction graph  →  Agent 1 scores every transaction 0–1
                           →  Suspicious ones go to Agent 2
                           →  Agent 2 retrieves relevant regulations + writes a grounded verdict
                           →  (optional) ReAct investigator traverses the wallet graph for more evidence
                           →  Results saved as JSON
```

Two graphs feed the system: the **transaction graph** (Agent 1) and the
**wallet/actor graph** (WalletGAT + graph tools). The investigator can traverse
both.

| Stage | Component | Owner |
|---|---|---|
| Transaction scoring | Agent 1 — Balanced-BiEGCN | P3 |
| Wallet scoring + graph tools | WalletGAT + tool suite | P1 |
| Compliance retrieval + reasoning (base) | Agent 2 RAG assessor | P4 |
| Compliance reasoning fixes | entailment gate, graph-evidence override, robustness | P3 |
| Investigation orchestration | bounded ReAct investigator | P2 |
| Evaluation framework | recovery benchmark, taxonomy, faithfulness, decomposition | P3 |
| Triage router | four-path routing contract | *designed, not integrated* |

---

## Quick start

> For full setup from scratch, see [docs/SETUP_GUIDE.md](docs/SETUP_GUIDE.md). For how
> everything works under the hood, see [docs/pipeline_deep_dive.md](docs/pipeline_deep_dive.md).

```bash
# Activate environment
source venv/bin/activate

# Start the LLM server (keep running in a separate terminal)
ollama serve

# Test Agent 1 only — fast, no LLM needed
python run_pipeline.py --dry-run

# Run the full pipeline (3 transactions, timestep 38)
python run_pipeline.py --timestep 38 --max-transactions 3

# With the wallet-graph ReAct investigator (agent mode)
python run_pipeline.py --timestep 38 --max-transactions 3 --investigator-mode agent

# Single-pass ablation (no graph tools) — honest baseline
python run_pipeline.py --timestep 38 --max-transactions 3 --investigator-mode single_pass

# Research mode — best quality, slower
python run_pipeline.py --timestep 38 --max-transactions 3 --hyde --self-consistency
```

Results are saved to `results/compliance_assessments.json`.

Run one transaction through the investigator directly, from Agent 1's cached
scores (no retraining):

```bash
python -m agent2_investigation.run_investigation node_123 --mode agent \
  --output data/investigation_node_123.json
python -m agent2_investigation.run_investigation node_123 --mode single_pass
```

---

## Setup

```bash
# 1. Install PyTorch matching your CUDA version, then:
pip install -r requirements.txt

# 2. NeighborLoader (wallet-GNN training) needs a compiled sampling backend:
pip install pyg-lib -f https://data.pyg.org/whl/torch-<your-torch-version>.html

# 3. Local LLM for Agent 2 reasoning:
ollama serve
ollama pull llama3.1:8b
```

Large data/model artifacts are tracked with **Git LFS** — run `git lfs pull`
after checkout, or you will get pointer files instead of the real `.pt` / data
files.

---

## Components

### Agent 1 — Balanced-BiEGCN transaction scorer  *(P3)*

A Graph Neural Network trained on Elliptic++ that scores every transaction 0–1
for P(illicit). Balanced-BiEGCN, 5-seed ensemble with per-timestep Saerens
posterior recalibration, recency-aware split (train 1–39, val 40–41,
test 42–49).

- Test **F1 ≈ 0.5644, AUC ≈ 0.8665** on the illicit class.
- A Random Forest baseline reaches **F1 ≈ 0.6070** — it outperforms the GNN.
  Reported honestly: detection F1 is not the project's novelty, and this
  corroborates a dataset-level finding that graph structure adds little over
  engineered features here.
- Performance collapses on timesteps 43–49 for **both** the GNN and the RF,
  identically — a dataset-level fraud-regime shift, so evaluation excludes ts ≥ 43.

Checkpoints: `model_outputs/best_seed*_long.pt`. Wrapper: `agent1_detection/wrapper.py`.

### WalletGAT — wallet/actor GNN + graph tools  *(P1)*

A 2-layer **GATv2** doing real message-passing over the wallet-to-wallet graph
(822,942 addresses, ~5.7M edges) — the first component to model the actor graph
directly. Trained as a 5-seed ensemble.

- 5-seed **ensemble test AUC 0.7040** (per-seed 0.685–0.732).
- All 822,942 wallets scored to `data/wallet_scores.json`.

| seed | AUC | F1 | precision | recall |
|---|---|---|---|---|
| 1 | 0.6851 | 0.2769 | 0.2435 | 0.3210 |
| 7 | 0.7182 | 0.2699 | 0.2686 | 0.2712 |
| 42 | 0.7322 | 0.2614 | 0.2296 | 0.3034 |
| 123 | 0.7023 | 0.2474 | 0.2043 | 0.3136 |
| 999 | 0.6884 | 0.2059 | 0.1433 | 0.3654 |
| **ensemble** | **0.7040** | **0.2753** | **0.2412** | **0.3206** |

**Graph-tool suite** — four typed functions (each returns a Pydantic model) the
investigator calls to traverse the wallet graph:

```python
from agent1_detection.tools import expand_counterparties, wallet_history, trace_flow, cluster_membership
```

Once `data/wallet_scores.json` exists, `wallet_history()` and
`cluster_membership()` return real wallet scores. Interface docs:
`agent1_detection/TOOLS.md`. Model details: `agent1_detection/src/models/wallet_gnn/README.md`.

### Agent 2 — RAG compliance assessor  *(base: P4; reasoning fixes: P3)*

**Base RAG system (P4).** Takes an `InvestigationSummary` from Agent 1 and
produces a grounded `ComplianceAssessment` with verbatim-verified citations:

- **Query builder** — 3-tier query bank (core / elevated / high-risk) fires up to
  12 targeted regulatory searches by score and confidence; optional HyDE.
- **Hybrid retriever** — dense (FAISS, `all-mpnet-base-v2`) + sparse (BM25) fused
  via Reciprocal Rank Fusion, re-ranked by a cross-encoder
  (`ms-marco-MiniLM-L-6-v2`), with source-aware boosting and MMR diversity.
- **Faithfulness checker** — every quoted clause verified verbatim against source;
  non-verbatim quotes stripped and flagged.

**Reasoning fixes (P3).** The base reasoner had a score-anchoring flaw — it
tracked Agent 1's score instead of judging from evidence. Fixes on top:

- **Entailment gate** (`0eec0ae`) — a second, score-blind LLM call that judges
  evidence sufficiency with the score stripped, and deterministically downgrades
  the verdict when no clause specifically entails a violation. Committed rates:
  it fires on **2/160 = 1.25%** of real-pipeline assessments (95% CI 0.34–4.44%,
  `results/taxonomy_sample_assessments.json`, `6c12642`) — both genuine
  `violation_possible` → `no_clear_violation` downgrades at capped confidence
  (`node_110884`, `node_108084`, high-risk retrievals). Forced-conflict
  de-anchoring is **0/20** at the 0.90 arm (0/40 across all escalated arms,
  `results/anchoring_results.json`, `e12b620`), but that run is weak evidence: the
  gate prompt was feature-starved (tx-id + timestep only — the `score` marker
  strips `illicit_score`) and all 20 cases shared one evidence bundle, so
  effective n ≈ 1 evidence condition. At a 1.25% firing rate, 0 firings in 20
  correlated trials is the expected outcome, not a regression.
  *(Retracted: an earlier revision claimed "0/20 → 14/20" here. That came from an
  uncommitted N=5 pilot — 5 transactions × 4 arms — with no committed script or
  results file, and is not commensurable with the 20-transaction run above.)*
- **Crypto-corpus rebuild** (`e598bf9`) — the live index had ingested only 4 of 6
  PDFs (the two crypto documents were absent). Rebuilt to 6 documents / 3,495
  chunks.
- **Graph-evidence override** (`5ea7fe7`) — when a linked wallet scores ≥ 0.90
  illicit (Actor-GNN output, label-free), the verdict is deterministically upgraded
  to `violation_possible`, anchored to FATF Recommendation 20. Runs after the
  entailment gate.
- **Robustness** — bounded `ollama.chat` timeout + retry (`badbeb5`); tolerate
  malformed citations instead of crashing (`fbd1df1`).

### ReAct investigator  *(P2)*

A bounded ReAct controller that plans one action at a time, calls graph or
regulation tools, observes structured results, stops on confidence or budget, and
emits a grounded verdict plus an ordered investigation trace. Evaluation-only
`true_label` fields are stripped before any prompt.

```python
result = ComplianceAgent().investigate(summary, investigator_mode="agent")
```

`InvestigationResult` carries the final `ComplianceAssessment`, every
`InvestigationStep`, the stop reason and budget usage, and a disposition (`sar`,
`monitor`, `rule_gap`, or `clear`). Agent mode defaults to ≤ 6 controller steps
and 5 tool calls per transaction; `single_pass` mode is preserved as an ablation.
Code: `agent2_investigation/investigator.py` (`49e3da4`), orchestration in `agent2_investigation/skills.py`.

> **Investigation-depth fix (`6774465`, P2), committed and re-run (2026-08-22).** This
> change converts investigation depth from a prompt suggestion into a controller
> invariant, forcing `wallet_history` / `trace_flow` before a confident stop. It
> targets the under-drilling failure described in [Current status](#current-status),
> and it worked on its own terms: on the post-fix recovery re-run
> (`results/recovery_postfix.json`) `wallet_history` coverage is 40/40 and `trace_flow`
> is 36/40, against 0/40 and 1/40 before, with zero shallow stops. Recovery on the
> 40 hard illicit cases rose from 18/40 to **31/40 (78%)** at a cost of 4.88 tool
> calls per case. On the matched false-positive run (`results/fp_postfix.json`, 80
> ground-truth-licit controls, complete) the same pipeline flags **48.75% overall
> and 55% of high-score licit cases**, so deeper investigation raised recall and
> false positives together. See the P3 results doc for the full paired analysis.

### P3 evaluation framework  *(P3)*

A leakage-aware evaluation designed to *falsify*, not demonstrate:

- **Hard-case set** — 1,146 cases (low tx-score AND a ground-truth-illicit linked
  wallet). Illicit-wallet ground truth is from Elliptic++ actor labels, **never**
  from WalletGAT output, so the recovery claim stays non-circular.
- **Disagreement taxonomy** (N=160) — where Agent 1 and Agent 2 disagree and who
  ground truth sides with.
- **Citation faithfulness** — survivor faithfulness 100% (202/202), strip rate
  23.1% (reported together, never alone).
- **Recovery benchmark + two-mechanism failure decomposition** — see status.

---

## Rebuild the search index

Run once at setup, and again whenever PDFs are added to `agent2_investigation/corpus/`:

```bash
python -m agent2_investigation.ingest
```

## Evaluate retrieval quality

```bash
python -m agent2_investigation.evaluator                 # compare Baseline vs Hybrid vs Full
python -m agent2_investigation.evaluator --per-query     # per-query breakdown
python -m agent2_investigation.evaluator --output-json eval_results.json
python -m agent2_investigation.evaluator --faithfulness-file results/compliance_assessments.json
```

**Latest retrieval results** (`--k 5`, 10 gold queries):

| Config | P@5 | R@5 | MRR | NDCG@5 |
|---|---|---|---|---|
| Baseline (dense-only, v1) | 0.88 | 0.149 | 1.00 | 0.983 |
| Hybrid (dense + BM25, no rerank) | 0.96 | 0.163 | 1.00 | 0.998 |
| **Full pipeline (hybrid + cross-encoder)** | **0.98** | **0.152** | **1.00** | **1.000** |

---

## Command line options

| Flag | Default | What it does |
|---|---|---|
| `--threshold` | `0.50` | Minimum score to send a transaction to Agent 2 |
| `--timestep` | all | Process only one timestep (1–49) |
| `--model` | `llama3.1:8b` | Which Ollama model to use |
| `--dry-run` | off | Run Agent 1 only, skip the LLM |
| `--max-transactions` | none | Limit how many transactions Agent 2 processes |
| `--investigator-mode` | `single_pass` | `agent` (ReAct wallet-graph investigation) or `single_pass` (no graph tools) |
| `--max-investigation-steps` | `6` | Max controller steps in agent mode |
| `--max-tool-calls` | `5` | Max tool calls per transaction in agent mode |
| `--hyde` | off | Generate a hypothetical regulatory clause before searching |
| `--self-consistency` | off | Run the LLM 3× and majority-vote the verdict |
| `--no-recalibration` | off | Use raw GNN scores instead of recalibrated |
| `--output` | `results/compliance_assessments.json` | Where to save results |

> Verify the exact `--investigator-mode` / step / tool-call flag names against
> `run_pipeline.py` on `main` before relying on them — they were introduced with
> the investigator merge.

---

## Output format

Each transaction in `results/compliance_assessments.json` contains:

| Field | What it means |
|---|---|
| `verdict` | `violation_likely` / `violation_possible` / `no_clear_violation` / `insufficient_evidence` |
| `confidence` | Float 0–1: the LLM's confidence |
| `reasoning` | Plain-English paragraph explaining the decision |
| `citations` | Regulatory clauses used, each with a verbatim quote verified against source |
| `retrieval_metadata` | Audit trail: queries run, whether MMR/HyDE/boost/graph-override were active |

> ⚠️ **Timesteps 43–49** are unreliable. The Bitcoin fraud regime shifts sharply
> in this window (aligned with 2016–2017 events such as the Bitfinex hack and
> AlphaBay takedown), and detection F1 collapses for both the GNN and the RF
> baseline — a dataset-level effect, not a model bug. Evaluation excludes ts ≥ 43.

---

## Dataset

**Elliptic++** (Elmougy & Liu, 2023): 203,769 transaction nodes, 822,942
wallet/actor nodes, 49 timesteps. ~2% illicit, ~21% licit, rest unknown. Label
convention (confirmed): `y == 0` illicit, `y == 1` licit, `y == -1` unknown, for
both transactions and wallets. Regulatory corpus: 6 PDFs (FATF Recommendations,
FATF Virtual Assets, FinCEN SAR, FinCEN Crypto SAR, EU 5AMLD, EU 6AMLD).

---

## Current status

**Built and running:**
- Agent 1 (BiEGCN) — trained, evaluated, honest RF-beats-GNN finding.
- WalletGAT — 5-seed ensemble trained, all wallets scored, graph tools live.
- Agent 2 — base RAG + entailment gate + 6-doc corpus + graph-evidence override,
  committed on `main` and verified end-to-end.
- ReAct investigator — runs in agent and single-pass modes.
- P3 evaluation framework — hard-case set, taxonomy, faithfulness, recovery
  benchmark, all built.

**In progress / under analysis:**
- **Recovery interpretation.** With depth enforcement and the graph-evidence
  override both active, the recovery experiment flags **31/40 (78%)** of hard
  illicit cases that tx-only scoring clears, against a tx-only baseline of 0/40.
  That recovery is still driven by the deterministic override rule, not by improved
  LLM reasoning: all 31 recoveries are override fires, and the reasoner recovers
  none on its own judgment. The key finding, now measured on **complete** matched
  runs: the same override fires on innocent traffic at a comparable rate. On the
  80-case ground-truth-licit control run it flags **48.75% overall and 55% of
  high-score licit cases**, because licit transactions frequently sit near
  high-scoring wallets. So wallet proximity does **not** cleanly discriminate
  illicit from licit; it flags proximity, not behaviour. Notably every licit false
  positive was the override, with zero flagged by the LLM independently. Threshold
  sensitivity is still open. Detailed methodology, exact numbers, and the
  pre-override before/after are in the P3 results doc.
- **Two-mechanism failure decomposition.** Where the pipeline does not recover
  hard cases, the cause splits into (1) the investigator not drilling into the
  wallet graph (control policy) and (2) the reasoner clearing surfaced wallet
  evidence. Mechanism (1) has now been fixed **and re-run** (`6774465`, 2026-08-22):
  drill coverage went to 40/40 `wallet_history` and 36/40 `trace_flow` with zero
  shallow stops, and recovery rose 18/40 to 31/40. Mechanism (2) **remains open**:
  enforcing depth surfaced more evidence without making the reasoner act on it, so
  the override is still doing all the work. Both are documented distinctly in the
  P3 results doc.

**Designed but not integrated:**
- **Triage router.** The four-path routing contract is designed but **not wired
  into `run_pipeline.py`**. The live system uses the ReAct investigator, not the
  router.

---

## Project structure

```
├── run_pipeline.py          Main entry point
├── requirements.txt         Python dependencies
├── pyproject.toml           Project metadata + dependency declaration
├── README.md                This file
│
├── docs/                    All project documentation
│   ├── SETUP_GUIDE.md           Step-by-step setup from scratch
│   ├── pipeline_deep_dive.md    How everything works under the hood
│   ├── results.md               Full results write-up
│   ├── CLAUDE.md                Agent-facing project instructions
│   ├── HARD_CASE_BENCHMARK_DESIGN.md   Hard-case set design rationale
│   └── PROBLEM1_CHANGE_REPORT.md       Depth-fix change report
│
├── agent1_detection/        Transaction scorer + wallet GNN + graph tools
│   ├── wrapper.py           Loads checkpoints, scores transactions
│   ├── tools.py             Graph-tool suite (expand/history/trace/cluster)
│   ├── schemas.py           Tool return models
│   ├── TOOLS.md             Tool interface documentation
│   └── src/models/          balanced_biegcn/ + wallet_gnn/ architectures
│
├── agent2_investigation/    RAG compliance assessor + investigator
│   ├── compliance_agent.py  Main orchestrator + query bank
│   ├── retriever.py         Hybrid search + re-ranking
│   ├── reasoner.py          LLM prompting, entailment gate, graph override, faithfulness
│   ├── investigator.py      Bounded ReAct investigation loop (P2)
│   ├── skills.py            Investigator orchestration (P2)
│   ├── ingest.py            Builds indexes from regulatory PDFs
│   ├── evaluator.py         Retrieval evaluation harness
│   ├── schemas.py           Data models
│   └── corpus/              6 regulatory PDFs
│
├── triage/                  Four-path routing contract (not wired into the pipeline)
│
├── evaluation/              Offline evaluation harnesses (P3)
│   ├── builders/            Build the experiment case sets (hard cases, recovery, FP, taxonomy)
│   ├── analysis/            Score + report over them (stats, metrics, faithfulness, anchoring)
│   └── synthetic/           Synthetic typology generators, overlay, benchmark + tests
│
├── results/                 Committed experiment results (paper evidence)
├── data/                    Graph tensors, wallet/tx score caches, pipeline output
├── model_outputs/           BiEGCN + WalletGAT checkpoints (Git LFS)
└── index/                   FAISS + BM25 search indexes
```

---

## Contributors

Anonymized for double-blind review.
