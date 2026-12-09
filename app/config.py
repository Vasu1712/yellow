"""Runtime configuration. Everything is overridable via environment / .env."""
from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:7b-instruct")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "120"))

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "meridian_policies")
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
SPARSE_MODEL = os.getenv("SPARSE_MODEL", "Qdrant/bm25")

POLICY_DIR = Path(os.getenv("POLICY_DIR", ROOT / "data" / "policies"))
CLAIMS_DB = Path(os.getenv("CLAIMS_DB", ROOT / "data" / "claims.db"))
FNOL_SCHEMA_PATH = ROOT / "schemas" / "fnol_claim.schema.json"
FNOL_OUT_DIR = Path(os.getenv("FNOL_OUT_DIR", ROOT / "out" / "fnol"))

# The edition in force. 2022 forms are superseded and are only searched when the user explicitly asks.
CURRENT_EDITION_YEAR = 2026
KNOWN_EDITION_YEARS = (2022, 2026)
STATES = ("CA", "NY", "TX")
PRODUCTS = ("Auto", "Homeowners", "Renters", "Umbrella")
STATE_NAMES = {"CA": "California", "NY": "New York", "TX": "Texas"}


def today() -> date:
    """'Today' for date-of-loss validation. CONTRACT.md defines no reference date, so this is the system
    clock; APP_TODAY=YYYY-MM-DD pins it for reproducible evals."""
    pinned = os.getenv("APP_TODAY")
    return date.fromisoformat(pinned) if pinned else date.today()
