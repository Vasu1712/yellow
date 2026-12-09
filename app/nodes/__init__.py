"""Route nodes. Each node module imports only the tools its route may use, so tool scoping is structural:
`account` cannot reach retrieval, `policy_qa` cannot reach claims or billing."""
from __future__ import annotations

from dataclasses import dataclass, field

from app.contract import Citation


@dataclass
class NodeResult:
    reply: str
    route: str
    citations: list[Citation] = field(default_factory=list)
    state: dict = field(default_factory=dict)
    pending_action: dict | None = None
    pending_clarify: dict | None = None  # remembered for the next turn
    memory: dict | None = None  # e.g. the resolved target of a policy question, for follow-ups


def usd(value: float) -> str:
    return f"${value:,.2f}"
