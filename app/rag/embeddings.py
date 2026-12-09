"""Dense + sparse (BM25) encoders shared by ingestion and retrieval, so both sides always use the same models."""
from __future__ import annotations

from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import models

from app import config

DENSE = "dense"
SPARSE = "bm25"


@lru_cache(maxsize=1)
def dense_model() -> TextEmbedding:
    return TextEmbedding(config.EMBED_MODEL)


@lru_cache(maxsize=1)
def sparse_model() -> SparseTextEmbedding:
    return SparseTextEmbedding(config.SPARSE_MODEL)


def dense_dim() -> int:
    return len(next(iter(dense_model().embed(["dimension probe"]))))


def embed_passages(texts: list[str]) -> tuple[list[list[float]], list[models.SparseVector]]:
    dense = [v.tolist() for v in dense_model().passage_embed(texts)]
    sparse = [models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
              for s in sparse_model().passage_embed(texts)]
    return dense, sparse


def embed_query(text: str) -> tuple[list[float], models.SparseVector]:
    dense = next(iter(dense_model().query_embed(text))).tolist()
    s = next(iter(sparse_model().query_embed(text)))
    return dense, models.SparseVector(indices=s.indices.tolist(), values=s.values.tolist())
