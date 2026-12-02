"""Embedding thật chạy local bằng Sentence Transformers (copy từ repo Day06 src/embeddings.py). Không có fallback sang vector giả."""
from __future__ import annotations

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class LocalEmbedder:
    """Query và document dùng cùng một cách mã hóa (model này không dùng prefix query:/passage:).

    Vector được chuẩn hóa L2 để dùng metric cosine. Văn bản dài hơn max_seq_length token
    bị model cắt bớt; truncation_report() đo tỷ lệ chunk bị cắt.
    """

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.model = SentenceTransformer(model_name, device=device)
        self.dimensions = int(self.model.get_sentence_embedding_dimension())
        self.max_seq_length = int(self.model.max_seq_length)
        self.batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=False, convert_to_numpy=True)
        if len(vectors) != len(texts) or vectors.shape[1] != self.dimensions:
            raise RuntimeError("Số vector hoặc số chiều không khớp")
        return vectors.tolist()

    def embed_query(self, question: str) -> list[float]:
        return self.embed_documents([question])[0]

    def truncation_report(self, texts: list[str]) -> dict:
        tokenizer = self.model.tokenizer
        lengths = [len(tokenizer(t, add_special_tokens=True)["input_ids"]) for t in texts]
        over = sum(1 for n in lengths if n > self.max_seq_length)
        lengths_sorted = sorted(lengths)
        return {"max_seq_length": self.max_seq_length, "chunks": len(texts), "truncated": over,
                "token_median": lengths_sorted[len(lengths) // 2] if lengths else 0,
                "token_max": max(lengths) if lengths else 0}
