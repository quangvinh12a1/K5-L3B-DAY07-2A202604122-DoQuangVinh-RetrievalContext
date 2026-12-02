"""Dựng lại vector store Day 6 (cấu hình B, chunk theo cấu trúc Điều, max 600 ký tự) cho Day 7.

Đầu vào: data/day6/chunks_B.jsonl (copy từ repo Day06, data/processed/chunks_B.jsonl).
Đầu ra:
- chroma_db/ collection `blld2019_B_structure600` (cosine, cùng embedding model với Day 6; không commit)
- data/chunks.json theo schema Day 7 (id, text, source_id, source, page, metadata)
- results/index_build.json: số chunk, model, số chiều, sha256 đầu vào, thời gian

Tùy chọn --compare-day6 <đường dẫn chroma_db Day06>: so vector mới với vector Day 6 đã lưu
để chứng minh index tương thích (cosine giữa hai vector cùng chunk_id).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLLECTION = "blld2019_B_structure600"


def flat_metadata(c: dict) -> dict:
    """Giống Chunk.flat_metadata() của Day 6: chỉ giữ giá trị scalar khác None."""
    meta = {"document_id": c["document_id"], "source": c["source"], "page": c["page"]}
    for k, v in c.get("metadata", {}).items():
        if v is not None:
            meta[k] = v
    return meta


def to_day7(c: dict) -> dict:
    return {"id": c["chunk_id"], "text": c["text"], "source_id": c["document_id"],
            "source": c["source"], "page": c["page"],
            "metadata": {k: v for k, v in c.get("metadata", {}).items() if v is not None}}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=Path, default=ROOT / "data/day6/chunks_B.jsonl")
    ap.add_argument("--db", type=Path, default=ROOT / "chroma_db")
    ap.add_argument("--compare-day6", type=Path, default=None)
    args = ap.parse_args()

    import chromadb
    from src.embeddings import LocalEmbedder

    raw = args.chunks.read_bytes()
    chunks = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
    ids = [c["chunk_id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("chunk_id bị trùng")

    t0 = time.perf_counter()
    emb = LocalEmbedder()
    vectors = emb.embed_documents([c["text"] for c in chunks])
    t_embed = time.perf_counter() - t0

    client = chromadb.PersistentClient(path=str(args.db))
    col = client.get_or_create_collection(COLLECTION, metadata={
        "hnsw:space": "cosine", "embedding_model": emb.model_name, "dimensions": emb.dimensions})
    stale = sorted(set(col.get(include=[])["ids"]) - set(ids))
    if stale:
        col.delete(ids=stale)
    col.upsert(ids=ids, embeddings=vectors, documents=[c["text"] for c in chunks],
               metadatas=[flat_metadata(c) for c in chunks])

    (ROOT / "data/chunks.json").write_text(
        json.dumps([to_day7(c) for c in chunks], ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    report = {"collection": COLLECTION, "chunks": len(chunks), "collection_count": col.count(),
              "stale_deleted": len(stale), "embedding_model": emb.model_name,
              "dimensions": emb.dimensions, "max_seq_length": emb.max_seq_length,
              "input": str(args.chunks.relative_to(ROOT)).replace("\\", "/"),
              "input_sha256": hashlib.sha256(raw).hexdigest(), "embed_seconds": round(t_embed, 2),
              "truncation": emb.truncation_report([c["text"] for c in chunks])}

    if args.compare_day6:
        import numpy as np
        old = chromadb.PersistentClient(path=str(args.compare_day6)).get_collection(COLLECTION)
        got = old.get(ids=ids, include=["embeddings"])
        old_vec = dict(zip(got["ids"], got["embeddings"]))
        sims = [float(np.dot(v, old_vec[i])) for i, v in zip(ids, vectors) if i in old_vec]
        report["compare_day6"] = {"day6_count": old.count(), "matched_ids": len(sims),
                                  "min_cosine": round(min(sims), 6) if sims else None,
                                  "mean_cosine": round(sum(sims) / len(sims), 6) if sims else None}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/index_build.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                                   encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
