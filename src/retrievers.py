"""Các phương pháp retrieval cho Day 7. Mọi retriever trả cùng một định dạng:

{id, text, source_id, source, page, metadata, score, rank, method}

- DenseRetriever: query embedding (cùng model Day 6) → Chroma collection Day 6, cosine.
- BM25Retriever: lexical BM25 (rank_bm25) trên data/chunks.json; tách từ theo âm tiết,
  tùy chọn thêm bigram âm tiết để gần với "từ" tiếng Việt (vd. "người lao_động").
- HybridRRF: hợp nhất ranking dense + BM25 bằng Reciprocal Rank Fusion (không cộng score thô).

Filter chỉ nhận metadata do người dùng nêu hoặc do agent suy ra từ câu hỏi (ghi trong trace);
không bao giờ lấy từ gold.
"""
from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "blld2019_B_structure600"
ALLOWED_FILTERS = {"chapter", "article", "section"}


def load_chunks(path: Path = ROOT / "data/chunks.json") -> list[dict[str, Any]]:
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_filters(filters: dict[str, Any] | None) -> dict[str, Any]:
    if not filters:
        return {}
    bad = set(filters) - ALLOWED_FILTERS
    if bad:
        raise ValueError(f"filter không hỗ trợ: {sorted(bad)}")
    out: dict[str, Any] = {}
    for k, v in filters.items():
        if v is None or v == "":
            continue
        if k == "article":            # metadata Day 6: số nguyên (Điều 21 → 21)
            out[k] = int(v)
        elif k == "chapter":          # metadata Day 6: số La Mã dạng chuỗi ("III")
            out[k] = _roman(int(v)) if str(v).isdigit() else str(v).strip().upper()
        else:                         # section: chuỗi ("1")
            out[k] = str(v).strip()
    return out


def _roman(n: int) -> str:
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    s = ""
    for v, r in vals:
        while n >= v:
            s, n = s + r, n - v
    return s


def _matches(meta: dict[str, Any], filters: dict[str, Any]) -> bool:
    return all(meta.get(k) == v for k, v in filters.items())


def _out(chunk: dict[str, Any], score: float, rank: int, method: str) -> dict[str, Any]:
    return {"id": chunk["id"], "text": chunk["text"], "source_id": chunk["source_id"],
            "source": chunk["source"], "page": chunk["page"], "metadata": chunk.get("metadata", {}),
            "score": round(float(score), 6), "rank": rank, "method": method}


class DenseRetriever:
    name = "dense"

    def __init__(self, db_path: Path = ROOT / "chroma_db", collection: str = COLLECTION, embedder=None):
        import chromadb
        from src.embeddings import LocalEmbedder

        self.embedder = embedder or LocalEmbedder()
        self.col = chromadb.PersistentClient(path=str(db_path)).get_collection(collection)
        meta = self.col.metadata or {}
        if meta.get("embedding_model") != self.embedder.model_name or meta.get("dimensions") != self.embedder.dimensions:
            raise RuntimeError(f"Index không khớp embedding: {meta}")
        self.by_id = {c["id"]: c for c in load_chunks()}

    def search(self, query: str, *, filters: dict[str, Any] | None = None, top_k: int = 3) -> list[dict[str, Any]]:
        f = _clean_filters(filters)
        where = None
        if f:
            clauses = [{k: {"$eq": v}} for k, v in f.items()]
            where = clauses[0] if len(clauses) == 1 else {"$and": clauses}
        res = self.col.query(query_embeddings=[self.embedder.embed_query(query)], n_results=top_k,
                             where=where, include=["distances"])
        return [_out(self.by_id[cid], 1 - dist, r, self.name)
                for r, (cid, dist) in enumerate(zip(res["ids"][0], res["distances"][0]), 1)]


def syllables(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text.lower())
    return re.findall(r"\w+", text)


class BM25Retriever:
    def __init__(self, chunks: list[dict[str, Any]] | None = None, bigrams: bool = True,
                 k1: float = 1.5, b: float = 0.75):
        from rank_bm25 import BM25Okapi

        self.chunks = chunks or load_chunks()
        self.bigrams = bigrams
        self.name = "bm25_bigram" if bigrams else "bm25"
        self.bm25 = BM25Okapi([self.tokenize(c["text"]) for c in self.chunks], k1=k1, b=b)

    def tokenize(self, text: str) -> list[str]:
        toks = syllables(text)
        if self.bigrams:
            toks = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
        return toks

    def search(self, query: str, *, filters: dict[str, Any] | None = None, top_k: int = 3) -> list[dict[str, Any]]:
        f = _clean_filters(filters)
        scores = self.bm25.get_scores(self.tokenize(query))
        order = sorted((i for i in range(len(self.chunks)) if _matches(self.chunks[i].get("metadata", {}), f)),
                       key=lambda i: -scores[i])
        order = [i for i in order if scores[i] > 0][:top_k]
        return [_out(self.chunks[i], scores[i], r, self.name) for r, i in enumerate(order, 1)]


class HybridRRF:
    """RRF: score(d) = Σ 1/(k + rank_i(d)) trên các retriever thành phần."""

    def __init__(self, retrievers: list, k: int = 60, candidates: int = 20):
        self.retrievers, self.k, self.candidates = retrievers, k, candidates
        self.name = "hybrid_rrf(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, *, filters: dict[str, Any] | None = None, top_k: int = 3) -> list[dict[str, Any]]:
        fused: dict[str, float] = {}
        seen: dict[str, dict[str, Any]] = {}
        for r in self.retrievers:
            for hit in r.search(query, filters=filters, top_k=self.candidates):
                fused[hit["id"]] = fused.get(hit["id"], 0.0) + 1.0 / (self.k + hit["rank"])
                seen.setdefault(hit["id"], hit)
        order = sorted(fused, key=lambda i: -fused[i])[:top_k]
        return [_out(seen[i], fused[i], r, self.name) for r, i in enumerate(order, 1)]


def build(method: str, **kw):
    """Factory theo tên cấu hình trong configs/*.json."""
    if method == "dense":
        return DenseRetriever()
    if method == "bm25":
        return BM25Retriever(bigrams=kw.get("bigrams", True))
    if method == "hybrid_rrf":
        return HybridRRF([DenseRetriever(), BM25Retriever(bigrams=kw.get("bigrams", True))],
                         k=kw.get("rrf_k", 60), candidates=kw.get("candidates", 20))
    raise ValueError(f"method không hỗ trợ: {method}")
