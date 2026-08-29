"""
Evaluation harness for Agent 2 RAG system.  [Item 10]

Usage
-----
    # Generate the gold query file (do once):
    python -m agent2_investigation.evaluator --init-gold

    # Run the full eval suite — all three configs:
    python -m agent2_investigation.evaluator

    # Run a specific configuration only:
    python -m agent2_investigation.evaluator --config full
    python -m agent2_investigation.evaluator --config hybrid_no_rerank
    python -m agent2_investigation.evaluator --config baseline

    # Also measure faithfulness from a completed run:
    python -m agent2_investigation.evaluator --faithfulness-file results/compliance_assessments.json

    # Save results as JSON for diffing across runs:
    python -m agent2_investigation.evaluator --output-json eval_results.json

Metrics computed
----------------
    Precision@k   |relevant ∩ top-k| / k
    Recall@k      |relevant ∩ top-k| / |relevant|
    MRR           1 / rank_of_first_relevant_result  (0 if none)
    NDCG@k        normalised discounted cumulative gain (graded relevance)
    Quote faithfulness rate   % of citations with verified verbatim quotes

Gold relevance
--------------
    Stored in agent2_investigation/eval_gold.json.  Each entry defines:
      "query"             : the retrieval query text
      "required_keywords" : a chunk is "relevant" if it contains ANY of these
      "description"       : human-readable label (for display only)

    This keyword-based approach avoids the need for manual chunk-level annotation
    while still giving meaningful precision/recall signals.  You can replace it
    with manual chunk IDs once you have annotated the corpus.

Configurations compared
-----------------------
    baseline         : dense-only retrieval (FAISS), no BM25, no reranking  [6*]
    hybrid_no_rerank : dense + BM25 RRF, no cross-encoder reranking
    full             : dense + BM25 RRF + cross-encoder (current default)

Note on corpus expansion [Item 12]
-----------------------------------
    To improve recall on crypto-specific and sanctions queries, add these PDFs
    to agent2_investigation/corpus/ and re-run `python -m agent2_investigation.ingest`:
      - FATF_Guidance_Virtual_Assets_2021.pdf
        Download: https://www.fatf-gafi.org/content/dam/fatf-gafi/guidance/
                  Updated-Guidance-VA-VASP.pdf
      - FinCEN_Crypto_SAR_Guidance.pdf
        Download: https://www.fincen.gov/sites/default/files/shared/
                  FinCENAdvisory_FIN-2019-A003.pdf
    No API key needed — public government documents.
"""

from __future__ import annotations

# ── macOS thread pool / tokenizer segfault fix (must be set before importing libraries) ──
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ──────────────────────────────────────────────────────────────────────────────────────────

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .retriever import RegulationRetriever
from .schemas import RetrievedClause


ROOT     = Path(__file__).resolve().parent.parent
GOLD_PATH = ROOT / "agent2_investigation" / "eval_gold.json"

# [6*] Available configuration names
CONFIGS = ("baseline", "hybrid_no_rerank", "full")


# ─────────────────────────────────────────────────────────────────────────────
# Metric functions
# ─────────────────────────────────────────────────────────────────────────────

def is_relevant(chunk_text: str, required_keywords: List[str]) -> bool:
    """A chunk is relevant if it contains at least one required keyword (case-insensitive)."""
    text_lower = chunk_text.lower()
    return any(kw.lower() in text_lower for kw in required_keywords)


def precision_at_k(retrieved: List[RetrievedClause], keywords: List[str], k: int) -> float:
    top = retrieved[:k]
    if not top:
        return 0.0
    hits = sum(1 for c in top if is_relevant(c.text, keywords))
    return hits / k


def recall_at_k(retrieved: List[RetrievedClause], keywords: List[str], k: int,
                total_relevant: Optional[int] = None) -> float:
    """
    Recall@k.  total_relevant is the number of relevant chunks in the full corpus.
    If unknown, we use the number found in retrieved (lower-bound estimate).
    """
    hits_in_top = sum(1 for c in retrieved[:k] if is_relevant(c.text, keywords))
    if total_relevant is None:
        # Estimate: count relevant across all retrieved (full fetch)
        total_relevant = sum(1 for c in retrieved if is_relevant(c.text, keywords))
    if total_relevant == 0:
        return 0.0
    return hits_in_top / total_relevant


def mrr(retrieved: List[RetrievedClause], keywords: List[str]) -> float:
    """Mean Reciprocal Rank — reciprocal of the rank of the first relevant result."""
    for rank, c in enumerate(retrieved, start=1):
        if is_relevant(c.text, keywords):
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: List[RetrievedClause], keywords: List[str], k: int) -> float:
    """
    NDCG@k with binary relevance (1 = relevant, 0 = not).

    DCG  = Σ  rel_i / log2(i + 1)   for i in 1..k
    IDCG = DCG of the ideal ranking (all relevant chunks first)
    NDCG = DCG / IDCG
    """
    top    = retrieved[:k]
    rels   = [1 if is_relevant(c.text, keywords) else 0 for c in top]
    n_rel  = sum(rels)
    if n_rel == 0:
        return 0.0

    dcg  = sum(r / math.log2(i + 2) for i, r in enumerate(rels))
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(n_rel, k)))
    return dcg / idcg if idcg > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Faithfulness check (wraps the quote-verification logic)
# ─────────────────────────────────────────────────────────────────────────────

def compute_faithfulness_rate(assessments: List[Dict]) -> Tuple[float, int, int]:
    """
    Given a list of serialised ComplianceAssessment dicts (from JSON output),
    compute the fraction of citations whose quoted_clause appears verbatim in
    at least one retrieved clause.

    Returns
    -------
    (rate, verified_count, total_count)
    """
    total = 0
    verified = 0
    for a in assessments:
        retrieved_texts = [rc["text"] for rc in a.get("retrieved_clauses_used", [])]
        for cit in a.get("citations", []):
            total += 1
            quote = cit.get("quoted_clause", "")
            # Accept faithfulness_verified flag if present (from new schema)
            if cit.get("faithfulness_verified", None) is True:
                verified += 1
            elif any(quote in t for t in retrieved_texts):
                verified += 1
    rate = verified / total if total > 0 else float("nan")
    return rate, verified, total


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation runner
# ─────────────────────────────────────────────────────────────────────────────

def _fetch_results(
    retriever: RegulationRetriever,
    query: str,
    fetch_n: int,
    config: str,
) -> List[RetrievedClause]:
    """
    Fetch retrieval results for a single query under the given config.

    Configs
    -------
    baseline         : dense-only FAISS, no BM25, no cross-encoder  [6*]
    hybrid_no_rerank : dense + BM25 RRF, no cross-encoder
    full             : dense + BM25 RRF + cross-encoder (default)
    """
    if config == "full":
        # Use search() which applies hybrid + cross-encoder + sigmoid + source boost
        return retriever.search(query, k=fetch_n, use_mmr=False)[:fetch_n]

    elif config == "hybrid_no_rerank":
        # Hybrid (dense + BM25 RRF), but bypass cross-encoder
        fused = retriever._hybrid_candidates(query, fetch_n)
        return [
            retriever._idx_to_clause(idx, score)
            for idx, score in fused
            if idx < len(retriever.metadata)
        ][:fetch_n]

    elif config == "baseline":
        # [6*] Dense-only: pure FAISS, no BM25 or reranking (equivalent to v1)
        vec   = retriever._embed([query])
        cands = retriever._dense_candidates(vec, fetch_n)
        return [
            retriever._idx_to_clause(idx, score)
            for idx, score in cands
            if idx < len(retriever.metadata)
        ][:fetch_n]

    else:
        raise ValueError(f"Unknown config: {config!r}. Choose from {CONFIGS}.")


def evaluate_config(
    retriever: RegulationRetriever,
    gold:      List[Dict],
    k:         int = 5,
    fetch_n:   int = 50,
    config:    str = "full",
) -> Tuple[Dict[str, float], List[Dict]]:
    """
    Run all gold queries through the retriever and compute aggregate metrics.

    Parameters
    ----------
    retriever  : RegulationRetriever instance
    gold       : list of gold query dicts (from eval_gold.json)
    k          : rank cutoff for P@k, R@k, NDCG@k
    fetch_n    : how many candidates to fetch before reranking
    config     : one of 'baseline', 'hybrid_no_rerank', 'full'

    Returns
    -------
    (aggregate_metrics, per_query_results)
        aggregate_metrics : metric_name → average score
        per_query_results : list of per-query metric dicts (for breakdown table)
    """
    p_scores, r_scores, mrr_scores, ndcg_scores = [], [], [], []
    per_query: List[Dict] = []

    for entry in gold:
        query    = entry["query"]
        keywords = entry["required_keywords"]
        desc     = entry.get("description", query[:50])

        results = _fetch_results(retriever, query, fetch_n, config)

        p  = precision_at_k(results, keywords, k)
        r  = recall_at_k(results, keywords, k)
        m  = mrr(results, keywords)
        nd = ndcg_at_k(results, keywords, k)

        p_scores.append(p)
        r_scores.append(r)
        mrr_scores.append(m)
        ndcg_scores.append(nd)

        per_query.append({
            "description": desc,
            f"P@{k}":      round(p, 4),
            f"R@{k}":      round(r, 4),
            "MRR":         round(m, 4),
            f"NDCG@{k}":  round(nd, 4),
        })

    def avg(lst): return sum(lst) / len(lst) if lst else float("nan")

    aggregate = {
        f"P@{k}":    avg(p_scores),
        f"R@{k}":    avg(r_scores),
        "MRR":       avg(mrr_scores),
        f"NDCG@{k}": avg(ndcg_scores),
        "n_queries": len(gold),
    }
    return aggregate, per_query


def print_results(config_name: str, results: Dict[str, float]) -> None:
    print(f"\n── {config_name} " + "─" * (54 - len(config_name)))
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:<12}  {v:.4f}")
        else:
            print(f"  {k:<12}  {v}")


def print_per_query_breakdown(config_name: str, per_query: List[Dict], k: int) -> None:
    """[6*] Per-query metric table for spotting which queries perform worst."""
    if not per_query:
        return
    print(f"\n── Per-query breakdown: {config_name}")
    header = f"  {'Query':<42}  {'P@'+str(k):<6}  {'R@'+str(k):<6}  {'MRR':<6}  {'NDCG@'+str(k):<7}"
    print(header)
    print("  " + "─" * (len(header) - 2))
    for row in per_query:
        desc = row["description"][:40].ljust(40)
        print(
            f"  {desc}  "
            f"{row[f'P@{k}']:.4f}  "
            f"{row[f'R@{k}']:.4f}  "
            f"{row['MRR']:.4f}  "
            f"{row[f'NDCG@{k}']:.4f}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Gold-set initialisation (run once to create the template)
# ─────────────────────────────────────────────────────────────────────────────

GOLD_TEMPLATE = [
    {
        "description": "SAR filing obligation",
        "query": "What is the legal obligation to file a Suspicious Activity Report when a transaction is suspected of money laundering?",
        "required_keywords": [
            "suspicious activity report", "SAR", "Bank Secrecy Act", "BSA",
            "money laundering", "reporting obligation"
        ]
    },
    {
        "description": "Customer due diligence",
        "query": "What customer due diligence measures must obliged entities apply under AML regulations?",
        "required_keywords": [
            "customer due diligence", "CDD", "identify", "verify", "beneficial owner",
            "obliged entit", "risk-based"
        ]
    },
    {
        "description": "Structuring / threshold evasion",
        "query": "What regulations prohibit structuring transactions below reporting thresholds to evade CTR filing?",
        "required_keywords": [
            "structuring", "threshold", "currency transaction report", "CTR",
            "smurfing", "evasion", "reporting"
        ]
    },
    {
        "description": "Layering in money laundering",
        "query": "How do AML regulations address the layering phase of money laundering through complex transaction chains?",
        "required_keywords": [
            "layering", "placement", "integration", "money laundering",
            "transaction chain", "illicit funds", "obscure"
        ]
    },
    {
        "description": "Enhanced due diligence for PEPs",
        "query": "When must enhanced due diligence be applied to politically exposed persons or high-risk customers?",
        "required_keywords": [
            "enhanced due diligence", "EDD", "politically exposed",
            "PEP", "high-risk", "correspondent"
        ]
    },
    {
        "description": "Beneficial ownership identification",
        "query": "What are the obligations to identify the ultimate beneficial owner of a company or account?",
        "required_keywords": [
            "beneficial owner", "UBO", "ultimate beneficial", "shell compan",
            "nominee", "transparency", "disclosure"
        ]
    },
    {
        "description": "Sanctions screening",
        "query": "What obligations apply when a transaction involves a party on a sanctions or SDN list?",
        "required_keywords": [
            "sanction", "SDN", "OFAC", "designated", "asset freeze",
            "blocked", "prohibited transaction"
        ]
    },
    {
        "description": "Virtual assets / cryptocurrency AML",
        "query": "What AML obligations apply to virtual asset service providers under the FATF Travel Rule?",
        "required_keywords": [
            "virtual asset", "cryptocurrency", "VASP", "Travel Rule",
            "blockchain", "crypto", "digital asset"
        ]
    },
    {
        "description": "High-risk jurisdictions",
        "query": "What countermeasures must be applied to transactions from FATF grey or black list jurisdictions?",
        "required_keywords": [
            "high-risk", "jurisdiction", "grey list", "black list",
            "countermeasure", "FATF", "non-cooperative", "scrutiny"
        ]
    },
    {
        "description": "Record keeping obligations",
        "query": "How long must financial institutions retain transaction records and make them available to authorities?",
        "required_keywords": [
            "record keeping", "record-keeping", "retention", "five year",
            "competent authority", "audit trail", "identity document"
        ]
    },
]


def init_gold() -> None:
    """Write the template gold set to eval_gold.json."""
    GOLD_PATH.write_text(json.dumps(GOLD_TEMPLATE, indent=2))
    print(f"Gold set template written to {GOLD_PATH}")
    print("Review and edit the 'required_keywords' lists to match your corpus.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate Agent 2 RAG retrieval quality."
    )
    parser.add_argument(
        "--init-gold", action="store_true",
        help="Write the gold query template to agent2_investigation/eval_gold.json and exit."
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Rank cutoff for P@k, R@k, NDCG@k (default: 5)."
    )
    parser.add_argument(
        "--config", choices=list(CONFIGS) + ["all"], default="all",  # [6*]
        help=(
            "Which configuration to run: "
            "'baseline' (dense-only, v1 equivalent), "
            "'hybrid_no_rerank' (dense+BM25, no cross-encoder), "
            "'full' (full pipeline), "
            "or 'all' (default — runs all three and shows delta table)."
        ),
    )
    parser.add_argument(
        "--faithfulness-file", type=str, default=None,
        help="Path to compliance_assessments.json to compute faithfulness rate."
    )
    parser.add_argument(
        "--output-json", type=str, default=None,  # [6*]
        help="Path to write evaluation results as JSON (for diffing across runs).",
    )
    parser.add_argument(
        "--per-query", action="store_true",  # [6*]
        help="Print a per-query metric breakdown table.",
    )
    args = parser.parse_args()

    if args.init_gold:
        init_gold()
        return

    gold = load_gold()
    print(f"Loaded {len(gold)} gold queries from {GOLD_PATH}")

    retriever = RegulationRetriever()

    print("\n" + "=" * 62)
    print("RETRIEVAL EVALUATION")
    print("=" * 62)

    all_results: Dict[str, Dict] = {}
    all_per_query: Dict[str, List[Dict]] = {}

    run_configs = list(CONFIGS) if args.config == "all" else [args.config]

    for cfg in run_configs:
        label_map = {
            "baseline":         "Baseline (dense-only, v1 equivalent)",
            "hybrid_no_rerank": "Hybrid (dense + BM25), no rerank",
            "full":             "Full pipeline (hybrid + cross-encoder rerank)",
        }
        agg, per_q = evaluate_config(retriever, gold, k=args.k, config=cfg)
        all_results[cfg]   = agg
        all_per_query[cfg] = per_q
        print_results(label_map[cfg], agg)
        if args.per_query:
            print_per_query_breakdown(label_map[cfg], per_q, args.k)

    # Delta table — only shown when running all configs
    if args.config == "all" and len(run_configs) == 3:
        print("\n" + "=" * 62)
        print("DELTA  (full − baseline)  |  (full − hybrid_no_rerank)")
        print("=" * 62)
        for metric in [f"P@{args.k}", f"R@{args.k}", "MRR", f"NDCG@{args.k}"]:
            d1 = all_results["full"].get(metric, 0) - all_results["baseline"].get(metric, 0)
            d2 = all_results["full"].get(metric, 0) - all_results["hybrid_no_rerank"].get(metric, 0)
            s1 = "+" if d1 >= 0 else ""
            s2 = "+" if d2 >= 0 else ""
            print(f"  {metric:<12}  vs baseline: {s1}{d1:.4f}   vs hybrid: {s2}{d2:.4f}")

    # Faithfulness evaluation (if JSON file provided)
    if args.faithfulness_file:
        fpath = Path(args.faithfulness_file)
        if fpath.exists():
            assessments = json.loads(fpath.read_text())
            rate, verified, total = compute_faithfulness_rate(assessments)
            print(
                f"\nQuote faithfulness rate: {rate:.1%}  "
                f"({verified}/{total} citations verified, "
                f"{len(assessments)} assessments evaluated)"
            )
        else:
            print(f"[warn] faithfulness file not found: {fpath}")

    # JSON output (for CI / run-to-run diffing)
    if args.output_json:
        out = {
            "k":      args.k,
            "config": args.config,
            "results": all_results,
        }
        Path(args.output_json).write_text(json.dumps(out, indent=2))
        print(f"\nEvaluation results saved to {args.output_json}")


def load_gold() -> List[Dict]:
    if not GOLD_PATH.exists():
        raise FileNotFoundError(
            f"Gold set not found: {GOLD_PATH}\n"
            "Run `python -m agent2_investigation.evaluator --init-gold` to create a template."
        )
    return json.loads(GOLD_PATH.read_text())


if __name__ == "__main__":
    main()
