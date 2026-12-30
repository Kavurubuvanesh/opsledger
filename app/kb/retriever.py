from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path
from typing import Dict, List, Literal, Optional, Set, Tuple

import numpy as np
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from app.config import EMBEDDING_MODEL, GEMINI_API_KEY, KB_DOCS_DIR

logger = logging.getLogger(__name__)

RRF_K = 60
EMBEDDINGS_CACHE_PATH = KB_DOCS_DIR.parent / "kb_embeddings.npz"

STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
    "did", "do", "does", "for", "from", "get", "had", "has", "have", "how",
    "i", "if", "in", "into", "is", "it", "its", "may", "me", "my", "no",
    "not", "of", "on", "or", "our", "policy", "please", "should", "so",
    "some", "tell", "that", "the", "their", "them", "then", "there", "these",
    "this", "to", "us", "was", "we", "were", "what", "when", "where",
    "which", "who", "will", "with", "would", "you", "your", "about", "any",
    "also", "been", "being", "give", "like", "more", "need", "want",
    "company", "opsledger", "document", "documents", "rule", "rules",
    "section", "question", "help", "explain", "check", "order",
})


class PolicyChunk(BaseModel):
    chunk_id: str  # e.g. "POL-010 §10.1"
    doc_id: str    # e.g. "POL-010"
    doc_title: str
    effective_date: str
    section: str   # e.g. "§10.1"
    section_title: str
    text: str


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    section_title: str
    effective_date: str
    text: str
    bm25_score: float
    vector_score: Optional[float] = None
    rrf_score: float


class RetrievalResult(BaseModel):
    query: str
    requested_mode: Literal["hybrid", "bm25"]
    effective_mode: Literal["hybrid", "bm25", "bm25_fallback"]
    chunks: List[RetrievedChunk]
    top_bm25_score: float
    top_vector_score: Optional[float] = None
    is_low_confidence: bool


def _tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    lowered = text.lower()
    # Preserve policy IDs (pol-001) and section numbers (10.1) alongside word tokens
    special = re.findall(r"pol-\d{3}|\d+\.\d+", lowered)
    words = re.findall(r"[a-z0-9]+", lowered)
    tokens = special + words
    if drop_stopwords:
        return [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return [t for t in tokens if len(t) > 1]


def _normalize_whitespace(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n").strip()


def load_policy_chunks(docs_dir: Path | None = None) -> List[PolicyChunk]:
    target_dir = docs_dir or KB_DOCS_DIR
    chunks: List[PolicyChunk] = []

    for md_path in sorted(target_dir.glob("POL-*.md")):
        raw = _normalize_whitespace(md_path.read_text(encoding="utf-8"))
        lines = raw.split("\n")

        doc_id_match = re.match(r"(POL-\d{3})", md_path.name)
        doc_id = doc_id_match.group(1) if doc_id_match else md_path.stem

        doc_title = doc_id
        effective_date = ""
        header_end_idx = 0

        for idx, line in enumerate(lines):
            if line.startswith("# "):
                doc_title = line[2:].strip()
                header_end_idx = idx + 1
            elif line.lower().startswith("effective date:"):
                effective_date = line.split(":", 1)[1].strip()
                header_end_idx = idx + 1
            elif line.startswith("## "):
                break

        body = "\n".join(lines[header_end_idx:])
        sections = re.split(r"(?=^##\s+)", body, flags=re.MULTILINE)

        for sec in sections:
            sec = sec.strip()
            if not sec.startswith("## "):
                continue
            sec_lines = sec.split("\n")
            heading = sec_lines[0][3:].strip()
            sec_body = "\n".join(sec_lines[1:]).strip()

            sec_match = re.match(r"(§\d+\.\d+)\s*(.*)", heading)
            if sec_match:
                section = sec_match.group(1)
                section_title = sec_match.group(2).strip()
            else:
                section = heading.split()[0]
                section_title = heading

            chunk_id = f"{doc_id} {section}"
            full_text = f"{doc_title} (Effective: {effective_date})\n{heading}\n{sec_body}"
            chunks.append(
                PolicyChunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    doc_title=doc_title,
                    effective_date=effective_date,
                    section=section,
                    section_title=section_title,
                    text=full_text,
                )
            )

    return chunks


def _corpus_hash(chunks: List[PolicyChunk]) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.chunk_id.encode("utf-8"))
        h.update(c.text.encode("utf-8"))
    return h.hexdigest()


def _cosine_similarities(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    q_norm = np.linalg.norm(query_vec)
    d_norms = np.linalg.norm(doc_matrix, axis=1)
    denom = np.where((d_norms * q_norm) == 0, 1e-12, d_norms * q_norm)
    return (doc_matrix @ query_vec) / denom


def _is_placeholder_key(api_key: str) -> bool:
    cleaned = (api_key or "").strip()
    return not cleaned or cleaned == "your_gemini_api_key_here"


class HybridRetriever:
    """BM25 + Gemini Vector Search with Reciprocal Rank Fusion (RRF)."""

    def __init__(
        self,
        docs_dir: Path | None = None,
        api_key: str | None = None,
        embedding_model: str = EMBEDDING_MODEL,
        cache_path: Path | None = None,
        doc_embeddings: np.ndarray | None = None,
        embed_fn=None,
    ) -> None:
        self.docs_dir = docs_dir or KB_DOCS_DIR
        self.api_key = GEMINI_API_KEY if api_key is None else api_key
        self.embedding_model = embedding_model
        self.cache_path = cache_path or EMBEDDINGS_CACHE_PATH
        self._embed_fn = embed_fn
        self._client = None

        self.chunks: List[PolicyChunk] = load_policy_chunks(self.docs_dir)
        self._tokenized_corpus: List[List[str]] = [
            _tokenize(f"{c.chunk_id} {c.text}", drop_stopwords=True)
            for c in self.chunks
        ]
        self._corpus_vocab: Set[str] = set().union(*self._tokenized_corpus) if self._tokenized_corpus else set()
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self._tokenized_corpus else None

        self._corpus_sha = _corpus_hash(self.chunks)
        self._doc_embeddings: Optional[np.ndarray] = doc_embeddings
        self._embeddings_loaded = doc_embeddings is not None
        self._embeddings_failed = False

    def valid_citations(self) -> Set[str]:
        valid: Set[str] = set()
        for c in self.chunks:
            valid.add(c.chunk_id)
            valid.add(c.doc_id)
        return valid

    def _get_genai_client(self):
        if self._client is None:
            from google import genai
            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if self._embed_fn is not None:
            vecs = self._embed_fn(texts)
            return np.asarray(vecs, dtype=np.float32)

        client = self._get_genai_client()
        response = client.models.embed_content(
            model=self.embedding_model,
            contents=texts,
        )
        vectors = [emb.values for emb in response.embeddings]
        return np.asarray(vectors, dtype=np.float32)

    def _ensure_embeddings(self) -> bool:
        if self._embeddings_loaded:
            return self._doc_embeddings is not None
        if self._embeddings_failed:
            return False

        # Try loading cached embeddings matching exact corpus hash
        if self._embed_fn is None and self.cache_path.exists():
            try:
                data = np.load(str(self.cache_path), allow_pickle=False)
                cached_hash = str(data["corpus_hash"])
                cached_model = str(data["model"])
                if cached_hash == self._corpus_sha and cached_model == self.embedding_model:
                    vecs = data["embeddings"]
                    if vecs.shape[0] == len(self.chunks):
                        self._doc_embeddings = vecs.astype(np.float32)
                        self._embeddings_loaded = True
                        return True
            except Exception as exc:
                logger.warning("Failed to load embeddings cache: %s", exc)

        if self._embed_fn is None and _is_placeholder_key(self.api_key):
            return False

        try:
            texts = [c.text for c in self.chunks]
            vecs = self._embed_texts(texts)
            if vecs.shape[0] != len(self.chunks):
                raise ValueError(f"Expected {len(self.chunks)} embeddings, got {vecs.shape[0]}")
            self._doc_embeddings = vecs
            self._embeddings_loaded = True

            if self._embed_fn is None:
                try:
                    self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(
                        str(self.cache_path),
                        embeddings=vecs,
                        corpus_hash=np.array(self._corpus_sha),
                        model=np.array(self.embedding_model),
                    )
                except Exception as exc:
                    logger.warning("Could not persist embeddings cache: %s", exc)
            return True
        except Exception as exc:
            logger.warning("Embedding generation failed; falling back to BM25: %s", exc)
            self._embeddings_failed = True
            return False

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: Literal["hybrid", "bm25"] = "hybrid",
    ) -> RetrievalResult:
        if not self.chunks or self._bm25 is None:
            return RetrievalResult(
                query=query,
                requested_mode=mode,
                effective_mode="bm25",
                chunks=[],
                top_bm25_score=0.0,
                top_vector_score=None,
                is_low_confidence=True,
            )

        q_tokens = _tokenize(query, drop_stopwords=True)
        q_tokens_unique = list(dict.fromkeys(q_tokens))
        raw_bm25 = np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float64) if q_tokens else np.zeros(len(self.chunks))
        bm25_order = np.argsort(-raw_bm25, kind="stable")
        bm25_ranks: Dict[int, int] = {int(idx): rank + 1 for rank, idx in enumerate(bm25_order)}

        effective_mode: Literal["hybrid", "bm25", "bm25_fallback"] = "bm25"
        vec_scores: Optional[np.ndarray] = None
        vec_ranks: Dict[int, int] = {}

        if mode == "hybrid":
            if self._ensure_embeddings() and self._doc_embeddings is not None:
                try:
                    q_vec = self._embed_texts([query])[0]
                    vec_scores = _cosine_similarities(q_vec, self._doc_embeddings)
                    vec_order = np.argsort(-vec_scores, kind="stable")
                    vec_ranks = {int(idx): rank + 1 for rank, idx in enumerate(vec_order)}
                    effective_mode = "hybrid"
                except Exception as exc:
                    logger.warning("Query embedding failed; falling back to BM25: %s", exc)
                    effective_mode = "bm25_fallback"
            else:
                effective_mode = "bm25_fallback"

        scored: List[Tuple[float, int]] = []
        for idx in range(len(self.chunks)):
            if effective_mode == "hybrid" and vec_scores is not None:
                rrf = (1.0 / (RRF_K + bm25_ranks[idx])) + (1.0 / (RRF_K + vec_ranks[idx]))
            else:
                rrf = 1.0 / (RRF_K + bm25_ranks[idx])
            scored.append((rrf, idx))

        # Sort by RRF descending, then BM25 score descending for deterministic ties
        scored.sort(key=lambda item: (item[0], float(raw_bm25[item[1]])), reverse=True)

        top_bm25 = float(np.max(raw_bm25)) if len(raw_bm25) else 0.0
        top_vec = float(np.max(vec_scores)) if vec_scores is not None and len(vec_scores) else None

        overlap_tokens = [t for t in q_tokens_unique if t in self._corpus_vocab]
        has_zero_overlap = len(overlap_tokens) == 0

        # Measure how well the SINGLE best chunk covers the query's unique content tokens.
        # Prevents off-topic queries (e.g. "parental leave ... payment support") from passing
        # just because scattered generic words appear across different policy docs.
        q_set = set(q_tokens_unique)
        best_chunk_cov = max(
            (len(q_set & set(doc_toks)) / max(1, len(q_set)) for doc_toks in self._tokenized_corpus),
            default=0.0,
        )

        # In hybrid mode (real embeddings), trust semantic similarity first.
        if top_vec is not None:
            is_low_confidence = top_vec < 0.62 or (has_zero_overlap and top_vec < 0.68)
        else:
            is_low_confidence = (
                has_zero_overlap
                or top_bm25 < 1.2
                or (len(q_tokens_unique) >= 4 and best_chunk_cov < 0.50)
            )

        results: List[RetrievedChunk] = []
        for rrf_score, idx in scored[:top_k]:
            chunk = self.chunks[idx]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    section=chunk.section,
                    section_title=chunk.section_title,
                    effective_date=chunk.effective_date,
                    text=chunk.text,
                    bm25_score=round(float(raw_bm25[idx]), 4),
                    vector_score=round(float(vec_scores[idx]), 4) if vec_scores is not None else None,
                    rrf_score=round(float(rrf_score), 6),
                )
            )

        return RetrievalResult(
            query=query,
            requested_mode=mode,
            effective_mode=effective_mode,
            chunks=results,
            top_bm25_score=round(top_bm25, 4),
            top_vector_score=round(top_vec, 4) if top_vec is not None else None,
            is_low_confidence=is_low_confidence,
        )


_SINGLETON_RETRIEVER: Optional[HybridRetriever] = None


def get_retriever() -> HybridRetriever:
    global _SINGLETON_RETRIEVER
    if _SINGLETON_RETRIEVER is None:
        _SINGLETON_RETRIEVER = HybridRetriever()
    return _SINGLETON_RETRIEVER
