"""Hybrid (dense + BM25, RRF-fused) search over the policy index with mandatory payload filters.

Expired editions are removed by the Qdrant payload filter, never by prompting: unless the caller explicitly
passes year=2022, every search is pinned to the current edition (year=2026, is_current=true).
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models

from app import config
from app.contract import traced_tool
from app.rag.embeddings import DENSE, SPARSE, embed_query

_ALLOWED: dict[str, tuple] = {
    "year": config.KNOWN_EDITION_YEARS,
    "state": config.STATES,
    "product": config.PRODUCTS,
    "is_current": (True, False),
    "file_name": (),  # any value
    "page": tuple(range(1, 8)),
}
PREFETCH_LIMIT = 20


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    return QdrantClient(url=config.QDRANT_URL, timeout=30)


def edition_filters(*, state: str | None = None, product: str | None = None, year: int | None = None) -> dict:
    """The canonical filter for one policy form. Current edition unless a historical year is requested."""
    f: dict[str, Any] = {}
    if year is None or year == config.CURRENT_EDITION_YEAR:
        f["year"] = config.CURRENT_EDITION_YEAR
        f["is_current"] = True
    else:
        f["year"] = int(year)
    if state:
        f["state"] = state
    if product:
        f["product"] = product
    return f


def normalize_filters(filters: dict | None) -> dict:
    f = dict(filters or {})
    for key, value in f.items():
        if key not in _ALLOWED:
            raise ValueError(f"unsupported filter field {key!r}; allowed: {sorted(_ALLOWED)}")
        allowed = _ALLOWED[key]
        for v in value if isinstance(value, (list, tuple)) else [value]:
            if allowed and v not in allowed:
                raise ValueError(f"invalid value {v!r} for filter {key!r}; allowed: {list(allowed)}")
    if "year" not in f and "file_name" not in f:
        # Never search across editions implicitly: default to the edition in force.
        f["year"] = config.CURRENT_EDITION_YEAR
    if f.get("year") == config.CURRENT_EDITION_YEAR:
        f.setdefault("is_current", True)
    return f


def to_qdrant_filter(f: dict) -> models.Filter:
    must = []
    for key, value in f.items():
        if isinstance(value, (list, tuple)):
            must.append(models.FieldCondition(key=key, match=models.MatchAny(any=list(value))))
        else:
            must.append(models.FieldCondition(key=key, match=models.MatchValue(value=value)))
    return models.Filter(must=must)


def retrieve(query: str, filters: dict | None = None, top_k: int = 4) -> list[dict]:
    """Search policy chunks. Filters are normalized *before* the traced call, so `tool_calls[].args.filters`
    is exactly the payload filter Qdrant applies."""
    return _retrieve(query=query, filters=normalize_filters(filters), top_k=top_k)


@traced_tool("retrieve")
def _retrieve(query: str, filters: dict, top_k: int = 4) -> list[dict]:
    flt = to_qdrant_filter(filters)
    dense, sparse = embed_query(query)
    res = client().query_points(
        config.QDRANT_COLLECTION,
        prefetch=[
            models.Prefetch(query=dense, using=DENSE, filter=flt, limit=PREFETCH_LIMIT),
            models.Prefetch(query=sparse, using=SPARSE, filter=flt, limit=PREFETCH_LIMIT),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        query_filter=flt,
        limit=top_k,
        with_payload=True,
    )
    return [
        {
            "chunk_id": p.payload["chunk_id"],
            "file_name": p.payload["file_name"],
            "page": p.payload["page"],
            "section": p.payload.get("section"),
            "state": p.payload["state"],
            "product": p.payload["product"],
            "year": p.payload["year"],
            "score": round(float(p.score), 4),
            "text": p.payload["text"],
        }
        for p in res.points
    ]


def chunk_meta(file_name: str) -> dict | None:
    """Form-level metadata (form id, superseded_by, ...) for one file, read from its page-1 point."""
    points, _ = client().scroll(
        config.QDRANT_COLLECTION,
        scroll_filter=to_qdrant_filter({"file_name": file_name, "page": 1}),
        limit=1, with_payload=True, with_vectors=False,
    )
    return points[0].payload if points else None
