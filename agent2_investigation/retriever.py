"""
Retriever: query → top-k regulatory clauses.

Improvements over v1
--------------------
  [3]  Upgraded embedding model: all-mpnet-base-v2 (768-dim). Must match ingest.py.
  [4]  Cross-encoder re-ranking (cross-encoder/ms-marco-MiniLM-L-6-v2).
       Bi-encoder retrieval fetches N candidates; cross-encoder re-scores each
       (query, chunk) pair jointly for much higher precision.
  [5]  Reciprocal Rank Fusion (RRF, Cormack et al. 2009).
       Multiple ranked lists (per query, dense + sparse) are fused into one
       global ranking. A chunk appearing highly across many queries gets a
       boosted composite score.
  [8]  multi_query_retrieve() — accepts a labelled query list from
       ComplianceAgent, runs hybrid search per query, applies global RRF
       fusion, then cross-encoder re-ranks the candidate pool.
  [9]  Hybrid retrieval: dense (FAISS) + sparse (BM25) are each run and
       fused with RRF before the cross-encoder re-ranking step.
  [2*] Cross-encoder score min-max normalisation: raw logits are rescaled
       linearly within each rerank batch so the best candidate in the batch
       lands near 1.0 and the worst near 0.0, before being stored in
       RetrievedClause.score. ms-marco-MiniLM-L-6-v2 is trained on short
       MS MARCO web queries/passages; fed long-form regulatory text it
       returns systematically very negative logits, so a fixed sigmoid
       collapsed every candidate toward 0 regardless of relative relevance.
       Min-max scaling keeps scores human- and LLM-readable (0 = least
       relevant in this batch, 1 = most relevant in this batch) while
       preserving the cross-encoder's ranking.
  [2*] MMR diversity re-ranking (Carbonell & Goldstein 1998): after cross-
       encoder re-ranking, a Maximal Marginal Relevance pass selects the
       final output clauses to maximise both relevance and diversity. Removes
       near-duplicate paragraphs from the same PDF page that waste LLM context.
  [3*] Source-aware score boosting: a small multiplicative factor (configurable)
       is applied to cross-encoder scores based on the regulatory body. For
       AML/crypto transactions, FATF and OFAC clauses are boosted slightly
       over generic EU AML directives.

No external API keys required.
Models are downloaded from Hugging Face Hub on first run:
  all-mpnet-base-v2                     ~420 MB  (already covers ingest.py too)
  cross-encoder/ms-marco-MiniLM-L-6-v2  ~90 MB
Both are cached in ~/.cache/huggingface/.
"""

from __future__ import annotations

# ── macOS / tokenizer segfault fix (must be set before importing transformers) ──
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
# ────────────────────────────────────────────────────────────────────────────

import pickle
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import faiss
import numpy as np
from sentence_transformers import CrossEncoder, SentenceTransformer

from .schemas import InvestigationSummary, RetrievedClause


ROOT       = Path(__file__).resolve().parent.parent
INDEX_DIR  = ROOT / "index"

EMBED_MODEL         = "all-mpnet-base-v2"                      # must match ingest.py
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # ~90 MB, CPU-friendly
RRF_K               = 60   # standard RRF constant (Cormack et al. 2009)

# [3*] Source-aware boosting factors.
# Applied as a small multiplicative bonus to cross-encoder normalised scores.
# Values intentionally small (max 5%) to avoid overriding semantic relevance.
DEFAULT_SOURCE_BOOST: Dict[str, float] = {
    "FATF":             1.05,
    "FinCEN":           1.03,
    "OFAC":             1.04,
    "EU AML Directive": 1.00,
    "Other":            1.00,
}

# [2*] MMR lambda: weight between relevance (1.0) and diversity (0.0).
# 0.7 is relevance-biased — good for compliance where precision matters more.
MMR_LAMBDA = 0.7


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _min_max_normalize(raw_scores: List[float]) -> List[float]:
    """
    [2*] Min-max normalise raw cross-encoder logits within a single batch.

    ms-marco-MiniLM-L-6-v2 returns systematically very negative logits when
    fed long-form regulatory queries/passages (out-of-domain for its MS
    MARCO web-search training data), so a fixed sigmoid collapses every
    candidate toward 0 regardless of relative relevance. Scaling within the
    batch instead maps the best candidate to ~1.0 and the worst to ~0.0,
    preserving the cross-encoder's ranking while keeping scores readable.

    Falls back to 0.5 for every score when all raw scores in the batch are
    equal (avoids divide-by-zero; there's no relative signal to scale).
    """
    if not raw_scores:
        return []
    finite = [score for score in raw_scores if math.isfinite(score)]
    if not finite:
        return [0.5] * len(raw_scores)
    # A non-finite model output carries no ranking signal. Pin it to the
    # weakest finite score so it can never float to the top via NaN ordering.
    floor = min(finite)
    cleaned = [score if math.isfinite(score) else floor for score in raw_scores]
    lo, hi = min(cleaned), max(cleaned)
    if hi - lo < 1e-9:
        return [0.5] * len(raw_scores)
    return [(s - lo) / (hi - lo) for s in cleaned]


def _rrf_fuse(
    ranked_lists: List[List[Tuple[int, float]]],
    k: int = RRF_K,
) -> List[Tuple[int, float]]:
    """
    Reciprocal Rank Fusion across multiple ranked lists.

    Each list is [(chunk_idx, score), ...] sorted best-first.
    Returns a merged list sorted by composite RRF score (descending).
    """
    doc_rrf: Dict[int, float] = {}
    for ranked in ranked_lists:
        for rank, (idx, _) in enumerate(ranked):
            doc_rrf[idx] = doc_rrf.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(doc_rrf.items(), key=lambda x: x[1], reverse=True)


# ─────────────────────────────────────────────────────────────────────────────
# Retriever
# ─────────────────────────────────────────────────────────────────────────────

class RegulationRetriever:
    """
    Hybrid retriever with cross-encoder re-ranking, MMR diversity, and
    source-aware score boosting.

    Primary path  (search / multi_query_retrieve):
      1. Dense FAISS search (all-mpnet-base-v2 bi-encoder)
      2. Sparse BM25 search (exact keyword matching)
      3. RRF fusion of dense + sparse ranked lists
      4. Cross-encoder re-ranking of the fused candidate pool
         → scores min-max normalised within the batch to [0, 1]
         → source-aware boost applied
      5. [Optional] MMR diversity pass to remove near-duplicate clauses

    Multi-query path  (multi_query_retrieve):
      Same as above but repeated across N queries; a second global RRF
      fusion is applied across all per-query results before the final
      cross-encoder re-ranking step.
    """

    def __init__(
        self,
        embed_model:         str = EMBED_MODEL,
        cross_encoder_model: str = CROSS_ENCODER_MODEL,
        source_boost:        Optional[Dict[str, float]] = None,
    ) -> None:
        idx_path      = INDEX_DIR / "regulations.faiss"
        meta_path     = INDEX_DIR / "metadata.pkl"
        bm25_path     = INDEX_DIR / "regulations_bm25.pkl"
        embeddings_path = INDEX_DIR / "chunk_embeddings.npy"

        if not idx_path.exists() or not meta_path.exists():
            raise FileNotFoundError(
                f"No FAISS index in {INDEX_DIR}. "
                "Run `python -m agent2_investigation.ingest` first."
            )

        self.faiss_index: faiss.Index = faiss.read_index(str(idx_path))
        with open(meta_path, "rb") as fh:
            self.metadata: List[Dict] = pickle.load(fh)

        print(f"[Retriever] Loading bi-encoder: {embed_model}")
        self.bi_encoder = SentenceTransformer(embed_model)

        print(f"[Retriever] Loading cross-encoder: {cross_encoder_model}")
        self.cross_encoder = CrossEncoder(cross_encoder_model)

        # [2*] Pre-computed chunk embeddings for MMR (optional — graceful fallback)
        self.chunk_embeddings: Optional[np.ndarray] = None
        if embeddings_path.exists():
            self.chunk_embeddings = np.load(str(embeddings_path))
            print(f"[Retriever] Loaded chunk embeddings for MMR  "
                  f"({self.chunk_embeddings.shape[0]} chunks, "
                  f"{self.chunk_embeddings.shape[1]}-dim).")
        else:
            print(
                "[Retriever] chunk_embeddings.npy not found — MMR disabled. "
                "Re-run `python -m agent2_investigation.ingest` to enable MMR diversity re-ranking."
            )

        # BM25 — graceful fallback if old index predates hybrid support
        self.bm25            = None
        self.bm25_tokenized: Optional[List[List[str]]] = None
        if bm25_path.exists():
            with open(bm25_path, "rb") as fh:
                data = pickle.load(fh)
            self.bm25           = data["bm25"]
            self.bm25_tokenized = data["tokenized"]
        else:
            print(
                "[Retriever] BM25 index not found — dense-only mode. "
                "Re-run `python -m agent2_investigation.ingest` to enable hybrid retrieval."
            )

        # [3*] Source boosting map
        self.source_boost: Dict[str, float] = (
            source_boost if source_boost is not None else DEFAULT_SOURCE_BOOST
        )

    # ── Private helpers ───────────────────────────────────────────────────────

    def _embed(self, texts: List[str]) -> np.ndarray:
        return self.bi_encoder.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            device="cpu",
        ).astype("float32")

    def _dense_candidates(self, query_vec: np.ndarray, n: int) -> List[Tuple[int, float]]:
        """Top-n FAISS results as (chunk_idx, cosine_score)."""
        scores, idxs = self.faiss_index.search(query_vec, n)
        return [
            (int(i), float(s))
            for i, s in zip(idxs[0], scores[0])
            if i >= 0
        ]

    def _sparse_candidates(self, query: str, n: int) -> List[Tuple[int, float]]:
        """Top-n BM25 results as (chunk_idx, bm25_score)."""
        if self.bm25 is None:
            return []
        # [1*] Use same stop-word-aware tokenisation as ingest
        from .ingest import _tokenize_for_bm25
        tokens = _tokenize_for_bm25(query)
        scores = self.bm25.get_scores(tokens)           # np.ndarray [N_chunks]
        top_idxs = np.argsort(scores)[::-1][:n]
        return [(int(i), float(scores[i])) for i in top_idxs]

    def _hybrid_candidates(
        self, query: str, n: int
    ) -> List[Tuple[int, float]]:
        """Hybrid: dense + BM25 → RRF fusion. Returns top-n (idx, rrf_score)."""
        vec    = self._embed([query])
        dense  = self._dense_candidates(vec, n)
        sparse = self._sparse_candidates(query, n)
        lists  = [l for l in [dense, sparse] if l]     # drop empty
        return _rrf_fuse(lists)[:n]

    def _idx_to_clause(self, idx: int, score: float) -> RetrievedClause:
        m = self.metadata[idx]
        return RetrievedClause(
            source=m["source"],
            document=m["document"],
            page=m.get("page"),
            text=m["text"],
            score=score,
        )

    def _rerank(
        self,
        rerank_query: str,
        candidates: List[Tuple[int, RetrievedClause]],
        apply_source_boost: bool = True,
    ) -> List[Tuple[int, RetrievedClause]]:
        """
        Cross-encoder re-ranking with min-max normalisation and source boosting.

        [2*] Raw logit scores from the cross-encoder are min-max scaled within
             this batch so the stored score is always in [0, 1].
        [3*] An optional small multiplicative boost is applied per source label.

        Takes (chunk_idx, clause) pairs, returns them re-sorted by the
        boosted normalised score (higher = more relevant to rerank_query).
        The clause's .score field is updated to the final score.
        """
        if not candidates:
            return candidates
        pairs = [(rerank_query, c.text) for _, c in candidates]
        raw_scores = [float(s) for s in self.cross_encoder.predict(pairs)]
        # [2*] Min-max normalisation within this batch
        norm_scores = _min_max_normalize(raw_scores)

        # Carry the RAW cross-encoder logit alongside the normalised score. The
        # raw logit is an absolute match-quality signal (unlike `score`, which
        # is batch-relative and pins the top clause to ~1.0); it is exposed via
        # RetrievedClause.raw_relevance for downstream weak-retrieval detection.
        # It is NOT used for boosting, sorting, or MMR — those still key off the
        # normalised `score` exactly as before.
        boosted: List[Tuple[float, float, Tuple[int, RetrievedClause]]] = []
        for raw_score, norm_score, (idx, c) in zip(raw_scores, norm_scores, candidates):
            # [3*] Source-aware boost
            if apply_source_boost:
                # Extract the base source label (before any [query: ...] tag)
                base_source = c.source.split("[query:")[0].strip()
                boost = self.source_boost.get(base_source, 1.0)
                norm_score = min(norm_score * boost, 1.0)  # cap at 1.0
            boosted.append((norm_score, raw_score, (idx, c)))

        ranked = sorted(boosted, key=lambda x: x[0], reverse=True)
        return [
            (idx, c.model_copy(update={
                "score": s,
                "raw_relevance": raw if math.isfinite(raw) else None,
            }))
            for s, raw, (idx, c) in ranked
        ]

    def _mmr_rerank(
        self,
        candidates: List[Tuple[int, RetrievedClause]],
        lam: float = MMR_LAMBDA,
    ) -> List[Tuple[int, RetrievedClause]]:
        """
        [2*] Maximal Marginal Relevance diversity re-ranking.

        Greedily selects the next clause that maximises:
            λ × relevance_score  −  (1−λ) × max_cosine_sim_to_already_selected

        Requires chunk_embeddings to be loaded (set during __init__).
        Falls back to the original order if embeddings are unavailable.

        Parameters
        ----------
        candidates : cross-encoder re-ranked (idx, clause) list — relevance order
        lam        : lambda trade-off (0=pure diversity, 1=pure relevance)
        """
        if self.chunk_embeddings is None or not candidates:
            return candidates  # graceful fallback

        n = len(candidates)
        idxs    = [idx for idx, _ in candidates]
        # COUPLING: c.score is the min-max normalised [0,1] score set by
        # _rerank(). The λ·relevance term below depends on that magnitude —
        # under the old sigmoid scores (~1e-4) relevance was effectively
        # weightless and MMR degenerated to near-pure diversity selection.
        # If _rerank()'s score scaling ever changes, re-tune MMR_LAMBDA.
        scores  = np.array([c.score for _, c in candidates], dtype=np.float32)

        # Gather unit-norm embeddings for the candidates
        vecs = np.vstack([self.chunk_embeddings[idx] for idx in idxs])
        # Normalise (already L2-normed from ingest, but be safe)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        vecs  = vecs / np.where(norms > 0, norms, 1.0)

        selected_indices: List[int] = []   # positions in `candidates`
        remaining = list(range(n))

        for _ in range(n):
            if not remaining:
                break
            if not selected_indices:
                # First pick: highest relevance
                pick = max(remaining, key=lambda i: scores[i])
            else:
                sel_vecs = vecs[selected_indices]   # shape [k, dim]
                best_mmr = -1e9
                pick     = remaining[0]
                for i in remaining:
                    rel  = float(scores[i])
                    # Max cosine similarity to any already-selected clause
                    sims = vecs[i] @ sel_vecs.T
                    max_sim = float(np.max(sims))
                    mmr_i = lam * rel - (1.0 - lam) * max_sim
                    if mmr_i > best_mmr:
                        best_mmr = mmr_i
                        pick     = i
            selected_indices.append(pick)
            remaining.remove(pick)

        return [candidates[i] for i in selected_indices]

    # ── Public API ────────────────────────────────────────────────────────────

    def search(self, query: str, k: int = 5, use_mmr: bool = True) -> List[RetrievedClause]:
        """
        Single-query hybrid search with cross-encoder re-ranking.

        Fetches 4× candidates via hybrid retrieval, re-ranks with the
        cross-encoder (min-max normalised + source-boosted), optionally
        applies MMR diversity, and returns the top-k.
        """
        n_cands = max(k * 4, 20)
        fused   = self._hybrid_candidates(query, n_cands)
        cands   = [(idx, self._idx_to_clause(idx, s)) for idx, s in fused]
        reranked = self._rerank(query, cands)
        if use_mmr and self.chunk_embeddings is not None:
            reranked = self._mmr_rerank(reranked)
        return [c for _, c in reranked[:k]]

    def multi_query_retrieve(
        self,
        labelled_queries: List[Tuple[str, str, int]],   # (label, query_text, quota)
        rerank_query:     str,
        max_output:       int = 12,
        use_hyde:         bool = False,
        hyde_text:        Optional[str] = None,
        use_mmr:          bool = True,
        apply_source_boost: bool = True,
    ) -> Tuple[List[RetrievedClause], Dict]:
        """
        Multi-query hybrid retrieval with global RRF + cross-encoder re-ranking
        + optional MMR diversity.

        Algorithm
        ---------
        1. For each (label, query, quota):
              run hybrid (dense + BM25) → per-query RRF ranked list
        2. If use_hyde and hyde_text is set:
              embed the hypothetical doc → additional dense search → add list
        3. Global RRF across all per-query lists
        4. Cross-encoder re-rank the top (3 × max_output) candidates
           against rerank_query (a natural-language summary of the investigation)
           → scores min-max normalised within the batch to [0,1]
           → optional source-aware boost applied
        5. [Optional] MMR diversity pass to reduce near-duplicate paragraphs
        6. Deduplicate (exact text match) and return top max_output,
           with each clause tagged [query: <label>] in its source field.

        Returns
        -------
        (clauses, metadata_dict)
            clauses       : list of RetrievedClause
            metadata_dict : observability info (n_queries_run, use_hyde, use_mmr,
                            n_candidates_before_rerank, apply_source_boost)
        """
        n_cands_per_query = max_output * 3   # fetch more than needed, prune later

        all_ranked_lists: List[List[Tuple[int, float]]] = []
        idx_to_label:     Dict[int, str]                = {}

        # Step 1 — per-query hybrid retrieval
        for label, qtext, quota in labelled_queries:
            per_q = self._hybrid_candidates(qtext, max(quota * 4, n_cands_per_query))
            all_ranked_lists.append(per_q)
            for idx, _ in per_q:
                idx_to_label.setdefault(idx, label)

        # Step 2 — HyDE pass (embed hypothetical doc as an extra query)
        if use_hyde and hyde_text:
            hyde_vec = self._embed([hyde_text])
            hyde_dense  = self._dense_candidates(hyde_vec, n_cands_per_query)
            hyde_sparse  = self._sparse_candidates(hyde_text, n_cands_per_query)
            hyde_lists  = [l for l in [hyde_dense, hyde_sparse] if l]
            hyde_ranked = _rrf_fuse(hyde_lists)[:n_cands_per_query]
            all_ranked_lists.append(hyde_ranked)
            for idx, _ in hyde_ranked:
                idx_to_label.setdefault(idx, "hyde")

        # Step 3 — global RRF across all queries
        global_fused = _rrf_fuse(all_ranked_lists)

        # Build (idx, clause) pairs for the cross-encoder
        n_rerank = max_output * 3
        rerank_input = [
            (idx, self._idx_to_clause(idx, score))
            for idx, score in global_fused[:n_rerank]
            if idx < len(self.metadata)
        ]
        n_candidates_before_rerank = len(rerank_input)

        # Step 4 — cross-encoder re-ranking (min-max normalisation + source boost)
        reranked = self._rerank(
            rerank_query, rerank_input, apply_source_boost=apply_source_boost
        )

        # Step 5 — MMR diversity pass
        if use_mmr:
            reranked = self._mmr_rerank(reranked)

        # Step 6 — deduplicate and tag
        seen_texts: set = set()
        output: List[RetrievedClause] = []
        for idx, clause in reranked:
            if clause.text in seen_texts:
                continue
            seen_texts.add(clause.text)
            label = idx_to_label.get(idx, "retrieved")
            tagged = clause.model_copy(update={
                "source": f"{clause.source}  [query: {label}]"
            })
            output.append(tagged)
            if len(output) >= max_output:
                break

        retrieval_metadata = {
            "n_queries_run":              len(labelled_queries),
            "use_hyde":                   use_hyde and hyde_text is not None,
            "use_mmr":                    use_mmr and self.chunk_embeddings is not None,
            "apply_source_boost":         apply_source_boost,
            "n_candidates_before_rerank": n_candidates_before_rerank,
            "n_output_clauses":           len(output),
        }

        return output, retrieval_metadata
