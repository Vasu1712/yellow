"""Thin async client for Ollama /api/chat with JSON-schema-constrained (Pydantic) structured output.

The LLM is used for classification, extraction and phrasing only. Every value it returns is validated by
Pydantic here and then by deterministic code before it can affect state, tools or numbers.
"""
from __future__ import annotations

import json
import logging
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from app import config

log = logging.getLogger("llm")
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


def ollama_schema(model: type[BaseModel]) -> dict:
    """Pydantic's JSON schema, reshaped for grammar-constrained decoding: every field required (nullable
    fields must be *decided*, not skipped), `anyOf[X, null]` -> `type: [X, "null"]`, enums keep an explicit
    null, and defaults/titles are dropped. Field descriptions are kept: they are the per-field instructions."""
    schema = model.model_json_schema()
    props = schema.get("properties", {})
    for prop in props.values():
        prop.pop("default", None)
        prop.pop("title", None)
        options = prop.pop("anyOf", None)
        if not options:
            continue
        nullable = any(o.get("type") == "null" for o in options)
        concrete = [o for o in options if o.get("type") != "null"]
        if len(concrete) == 1 and "enum" in concrete[0]:
            prop["enum"] = list(concrete[0]["enum"]) + ([None] if nullable else [])
        elif all("type" in o and len(o) == 1 for o in concrete):
            prop["type"] = [o["type"] for o in concrete] + (["null"] if nullable else [])
        else:
            prop["anyOf"] = options
    schema["required"] = list(props)
    schema.pop("title", None)
    return schema


class LLM:
    def __init__(self, base_url: str = config.OLLAMA_BASE_URL, model: str = config.LLM_MODEL) -> None:
        self.model = model
        self._client = httpx.AsyncClient(base_url=base_url, timeout=config.LLM_TIMEOUT_S)

    async def check_model(self) -> None:
        r = await self._client.get("/api/tags")
        r.raise_for_status()
        names = {m.get(k) for m in r.json().get("models", []) for k in ("name", "model")}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise LLMError(f"Ollama model {self.model!r} is not available (have: {sorted(n for n in names if n)}). "
                           f"Run: ollama pull {self.model}  (or set LLM_MODEL)")

    async def structured(self, schema: type[T], system: str, user: str, *, history: list[dict] | None = None,
                         num_predict: int = 400) -> T:
        """One chat call whose output is constrained to `schema`'s JSON schema and validated with Pydantic."""
        messages = [{"role": "system", "content": system}, *(history or []), {"role": "user", "content": user}]
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "format": ollama_schema(schema),
            "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 7, "num_predict": num_predict, "num_ctx": 8192},
        }
        last_err: Exception | None = None
        for attempt in range(2):
            try:
                r = await self._client.post("/api/chat", json=body)
                r.raise_for_status()
                content = r.json()["message"]["content"]
                return schema.model_validate(json.loads(content))
            except (httpx.HTTPError, json.JSONDecodeError, ValidationError, KeyError) as e:
                last_err = e
                log.warning("LLM %s call failed (attempt %d): %s", schema.__name__, attempt + 1, e)
        raise LLMError(f"{schema.__name__}: {last_err}")

    async def warmup(self) -> None:
        class _Ping(BaseModel):
            ok: bool

        await self.structured(_Ping, "Reply with JSON.", "ping", num_predict=8)

    async def aclose(self) -> None:
        await self._client.aclose()
