"""
Ingest regulatory PDFs into a FAISS dense index + BM25 sparse index.

Improvements over v1
--------------------
  [2]  Sentence-aware chunking (NLTK punkt tokenizer) replaces the raw
       500-char character window. Sentence boundaries are respected so no
       legal clause is split mid-sentence.
  [3]  Upgraded embedding model: all-mpnet-base-v2 (768-dim) instead of
       all-MiniLM-L6-v2 (384-dim). MPNet consistently outperforms MiniLM on
       domain-specific retrieval benchmarks.
  [9]  BM25 sparse index built alongside FAISS, saved to index/ for hybrid
       retrieval at query time (dense + sparse → RRF fusion).
  [+]  Noise removal: page numbers, all-caps headers, and short label lines
       are stripped before chunking.
  [+]  Chunk-level MD5 deduplication: identical chunks (e.g. from repeated
       clauses in preamble and body) are indexed only once.
  [1*] OVERLAP_SENTENCES increased 1 → 2: a two-sentence sliding window
       ensures that legal clauses spanning a sentence boundary appear intact
       in at least one chunk (~5–8% more chunks, better recall).
  [1*] _tokenize_for_bm25(): strips punctuation and common AML/legal stop-
       words before BM25 indexing, improving term-frequency quality.
  [1*] chunk_index stored in metadata for downstream MMR re-ranking.

No external API keys required.
All models are downloaded from Hugging Face Hub on first run and cached
in ~/.cache/huggingface/  (~420 MB for all-mpnet-base-v2).

IMPORTANT: if you previously ran ingest with all-MiniLM-L6-v2, you MUST
re-run this script because the FAISS index dimension changed (384 → 768).
"""

from __future__ import annotations

# ── macOS / tokenizer segfault fix (must be set before importing transformers) ──
# HuggingFace tokenizers use a Rust thread-pool that crashes when forked on
# macOS.  Disabling parallelism BEFORE importing transformers prevents the
# segfault that occurs at the start of SentenceTransformer.encode().\n# OMP/MKL thread limits stop PyTorch's OpenMP from fighting macOS's process
# model during batch encoding of large corpora.
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ["KMP_DUPLICATE_LIB_OK"]   = "TRUE"
# ────────────────────────────────────────────────────────────────────────────

import hashlib
import json
import pickle
import re
from pathlib import Path
from typing import Dict, List

import faiss
import nltk
import numpy as np
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


ROOT       = Path(__file__).resolve().parent.parent   # project root
CORPUS_DIR = ROOT / "agent2_investigation" / "corpus"
INDEX_DIR  = ROOT / "index"
INDEX_DIR.mkdir(exist_ok=True)

# ── Model & chunking config ──────────────────────────────────────────────────
EMBED_MODEL          = "all-mpnet-base-v2"   # 768-dim, stronger than all-MiniLM-L6-v2
MAX_WORDS_PER_CHUNK  = 100                   # ~ 500 chars equivalent
OVERLAP_SENTENCES    = 2                     # [1*] increased from 1 → 2 for better clause coverage

# Pages >= this value in the named PDF are fictional worked-example SAR
# narratives (appendix), not regulatory text. They stay in the index but are
# labelled so the reasoner never treats them as legal obligations.
EXAMPLE_APPENDIX_START = {"FinCEN_SAR_Narrative_Guidance.pdf": 13}
ILLUSTRATIVE_TAG = " [ILLUSTRATIVE EXAMPLE — not a regulatory obligation]"
CASE_TAG         = " [ENFORCEMENT CASE SUMMARY — not a regulatory obligation]"

# Content-based narrative classification, for documents where case material is
# interleaved mid-page with genuine guidance (no clean page boundary — a page
# cutoff would discard the guidance). A chunk matching ANY marker regex for its
# document gets the associated (tag, chunk_type). Markers are case-specific
# proper nouns validated against the full document text: they occur only inside
# the narrative boxes, never in the red-flag lists or obligation sections.
CONTENT_NARRATIVE_MARKERS: Dict[str, tuple] = {
    # Real enforcement-action summaries (Powers, BTC-e/Vinnik, Wright, ...)
    # interleaved with typology guidance on pages 3-7.
    "FinCEN_Crypto_SAR_Guidance.pdf": (
        CASE_TAG,
        "enforcement_case",
        [
            r"\bAlphaBay\b", r"\bCazes\b", r"\bAlpha02\b",
            r"\bEric Powers\b", r"\bPowers\b",
            r"\bKhorashadizadeh\b", r"\bGhorbaniyan\b", r"\bSamSam\b",
            r"\bBTC-e\b", r"\bVinnik\b", r"\bCanton Business\b",
            r"\bKhalil Wright\b", r"\bWright\b",
        ],
    ),
    # Box 3 (pp. 35-37): "Hypothetical case study of a stablecoin arrangement"
    # — the only fictional content in the document ("Company"/"Coin" scenario).
    "FATF_Guidance_Virtual_Assets_2021.pdf": (
        ILLUSTRATIVE_TAG,
        "example_narrative",
        [
            r"Hypothetical case study", r"\bAuthorised Participant\b",
            r"\b[Tt]he Coin\b", r"\bReserve Fund\b",
        ],
    ),
}

# [1*] AML/legal stop-words that carry no BM25 discriminative value
_BM25_STOP_WORDS: frozenset = frozenset({
    "the", "a", "an", "and", "or", "of", "in", "to", "for", "with",
    "by", "on", "at", "from", "as", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "must", "shall",
    "that", "this", "these", "those", "it", "its", "their", "they",
    "such", "any", "all", "each", "other", "than", "not", "no",
    "also", "which", "who", "what", "where", "when", "how",
})


# ── NLTK bootstrap ──────────────────────────────────────────────────────────

def _ensure_nltk() -> None:
    """Download NLTK punkt tokenizer data if not present (one-time, ~12 MB)."""
    for resource in ("punkt", "punkt_tab"):
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            print(f"Downloading NLTK tokenizer data ({resource}) ...")
            nltk.download(resource, quiet=True)


# ── Text cleaning ────────────────────────────────────────────────────────────

def clean_page_text(text: str) -> str:
    """
    Strip common PDF extraction noise before sentence tokenisation.

    Removes:
      - Standalone page numbers / roman numerals / separator lines
      - All-caps lines >= 5 chars without sentence punctuation (headers/footers)
      - Very short lines <= 3 words and < 25 chars (likely labels / numbering)
    """
    lines = text.split("\n")
    kept: List[str] = []
    for line in lines:
        s = line.strip()
        if not s:
            kept.append("")
            continue
        # Pure page numbers / decorators
        if re.match(r"^[\d\s\-–—|©•ivxlcdmIVXLCDM]+$", s):
            continue
        # All-caps headers / footers (no sentence-ending punctuation)
        if len(s) >= 5 and s.isupper() and not re.search(r"[.,:;()\[\]]", s):
            continue
        # Very short label-like lines
        if len(s.split()) <= 3 and len(s) < 25 and not s[-1] in ".,:;":
            continue
        kept.append(line)
    return "\n".join(kept)


# ── [1*] BM25 tokenisation ───────────────────────────────────────────────────

def _tokenize_for_bm25(text: str) -> List[str]:
    """
    Tokenise a chunk for BM25 indexing.

    - Lower-case and split on whitespace/punctuation
    - Remove common legal stop-words (they have near-zero TF-IDF value)
    - Remove pure-numeric tokens (article numbers don't help recall)

    This tightens term-frequency distributions and improves BM25 precision
    versus the naive `.lower().split()` approach.
    """
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return [t for t in tokens if t not in _BM25_STOP_WORDS and not t.isdigit()]


# ── Sentence-aware chunking ──────────────────────────────────────────────────

def chunk_by_sentences(
    text: str,
    max_words: int = MAX_WORDS_PER_CHUNK,
    overlap: int   = OVERLAP_SENTENCES,
) -> List[str]:
    """
    Group sentences into chunks of at most max_words total words.

    Consecutive chunks share `overlap` sentences at the boundary so no
    regulatory clause is cut at a chunk border.

    Falls back to the cleaned raw text as a single chunk if sentence
    tokenisation yields nothing.
    """
    text = " ".join(text.split())   # normalise internal whitespace
    if not text:
        return []

    sentences = nltk.sent_tokenize(text)
    if not sentences:
        return [text] if text else []

    chunks: List[str] = []
    i = 0
    while i < len(sentences):
        group: List[str] = []
        word_count = 0
        j = i
        while j < len(sentences):
            wc = len(sentences[j].split())
            # Always include at least one sentence even if it alone exceeds limit
            if group and word_count + wc > max_words:
                break
            group.append(sentences[j])
            word_count += wc
            j += 1

        if group:
            chunks.append(" ".join(group))

        # Advance by (sentences consumed − overlap), at least 1
        advance = max(1, (j - i) - overlap)
        i += advance

    return chunks


# ── PDF reading ──────────────────────────────────────────────────────────────

def read_pdf(path: Path) -> List[Dict]:
    """Return [{page: int, text: str}] for every non-empty page in the PDF."""
    reader = PdfReader(str(path))
    out: List[Dict] = []
    for i, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as e:
            print(f"  [warn] page {i} of {path.name} unreadable: {e}")
            raw = ""
        cleaned = clean_page_text(raw)
        if cleaned.strip():
            out.append({"page": i, "text": cleaned})
    return out


# ── Helpers ──────────────────────────────────────────────────────────────────

def _md5(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def infer_source_label(filename: str) -> str:
    f = filename.lower()
    if "fatf" in f:
        return "FATF"
    if "fincen" in f or "sar" in f:
        return "FinCEN"
    if "aml" in f or "amld" in f or "eu" in f:
        return "EU AML Directive"
    if "ofac" in f or "sanction" in f:
        return "OFAC"
    return "Other"


def load_source_overrides() -> Dict[str, str]:
    p = CORPUS_DIR / "_sources.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ── Main build function ──────────────────────────────────────────────────────

def build_index() -> None:
    _ensure_nltk()

    pdfs = sorted(CORPUS_DIR.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {CORPUS_DIR}.")
        print("Drop FATF / FinCEN / EU AML PDFs there and re-run.")
        return

    overrides = load_source_overrides()
    print(f"Loading embedding model: {EMBED_MODEL}  (downloads on first run, ~420 MB)")
    model = SentenceTransformer(EMBED_MODEL)

    all_chunks:    List[str]  = []
    tokenized_bm25: List[List[str]] = []   # [1*] pre-tokenised for BM25
    metadata:      List[Dict] = []
    seen_hashes:   set        = set()
    dup_count = 0
    chunk_index = 0   # [1*] global sequential index for downstream MMR

    for pdf_path in pdfs:
        print(f"Reading {pdf_path.name} ...")
        pages  = read_pdf(pdf_path)
        source = overrides.get(pdf_path.name) or infer_source_label(pdf_path.name)
        example_start = EXAMPLE_APPENDIX_START.get(pdf_path.name)
        content_rule  = CONTENT_NARRATIVE_MARKERS.get(pdf_path.name)
        for p in pages:
            # Label fictional appendix narratives so they are never cited as law
            is_example = example_start is not None and p["page"] >= example_start
            page_source = source + ILLUSTRATIVE_TAG if is_example else source
            for chunk in chunk_by_sentences(p["text"]):
                h = _md5(chunk)
                if h in seen_hashes:
                    dup_count += 1
                    continue
                seen_hashes.add(h)
                chunk_source = page_source
                chunk_type   = "example_narrative" if is_example else "regulatory"
                # Content-based narrative classification (interleaved docs)
                if content_rule and not is_example:
                    tag, ctype, patterns = content_rule
                    if any(re.search(pat, chunk) for pat in patterns):
                        chunk_source = source + tag
                        chunk_type   = ctype
                all_chunks.append(chunk)
                tokenized_bm25.append(_tokenize_for_bm25(chunk))   # [1*]
                metadata.append({
                    "source":      chunk_source,
                    "document":    pdf_path.name,
                    "page":        p["page"],
                    "text":        chunk,
                    "hash":        h,
                    "chunk_index": chunk_index,   # [1*] for MMR lookup
                    "chunk_type":  chunk_type,
                })
                chunk_index += 1

    if not all_chunks:
        print("No text extracted from any PDF. Are they scanned? OCR them first.")
        return

    print(f"  Chunks: {len(all_chunks)} unique  ({dup_count} duplicates removed)")
    print(f"  Overlap sentences: {OVERLAP_SENTENCES}  (higher = better clause coverage)")

    # ── Dense FAISS index ────────────────────────────────────────────────────
    print(f"\nEmbedding {len(all_chunks)} chunks with {EMBED_MODEL} ...")
    # batch_size=16 and device='cpu' prevent macOS segfaults during batch encoding.
    # OMP/MKL thread limits (set at top of file) stop OpenMP contention.
    embeddings = model.encode(
        all_chunks,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
        batch_size=16,
        device="cpu",
    ).astype("float32")

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])   # cosine via IP on L2-norm vecs
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(INDEX_DIR / "regulations.faiss"))

    with open(INDEX_DIR / "metadata.pkl", "wb") as f:
        pickle.dump(metadata, f)

    # [1*] Save embeddings matrix for MMR re-ranking at query time
    np.save(str(INDEX_DIR / "chunk_embeddings.npy"), embeddings)

    print(f"FAISS index saved  ({embeddings.shape[1]}-dim, {len(all_chunks)} chunks).")

    # ── Sparse BM25 index ────────────────────────────────────────────────────
    print("Building BM25 sparse index ...")
    bm25 = BM25Okapi(tokenized_bm25)   # [1*] uses improved tokenization
    with open(INDEX_DIR / "regulations_bm25.pkl", "wb") as f:
        pickle.dump({"bm25": bm25, "tokenized": tokenized_bm25}, f)
    print("BM25 index saved.")

    print(f"\nIndex built: {len(all_chunks)} chunks from {len(pdfs)} PDFs → {INDEX_DIR}/")


if __name__ == "__main__":
    build_index()

