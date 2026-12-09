"""The agent: routing, conversation state and answer generation.

    classify turn ──► rag       → retrieve() with metadata filters → grounded answer + citations   (nodes/policy_qa.py)
                 ├──► tool      → get_claim / get_policy_balance   → templated answer from tool output (nodes/account.py)
                 ├──► workflow  → FNOL state machine                                               (workflows/fnol.py)
                 ├──► clarify   → ask which state / product / claim (no tool that could guess is called)
                 └──► smalltalk / refuse

Rules (see ARCHITECTURE.md):
* An in-progress workflow owns the conversation until it completes or the user cancels.
* Numbers shown to the user come from tool results or retrieved text, never from free generation.
* context.customer_id is identity. Text in the message never overrides it.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections import defaultdict

from app import config, router
from app.contract import ChatRequest, ChatResponse
from app.llm import LLM
from app.nodes import NodeResult, account, policy_qa
from app.workflows import fnol

log = logging.getLogger("agent")

CAPABILITIES = ("I can answer questions about your policy coverage (with citations to the policy documents), look "
                "up your claims and balances, or help you report a new claim.")


def _new_session() -> dict:
    return {"history": [], "fnol": None, "fnol_customer": None, "pending_clarify": None, "last_rag": None}


class Agent:
    def __init__(self) -> None:
        self.ready = False
        self.status = "starting"
        self.sessions: dict[str, dict] = {}
        self.llm = LLM()
        self._locks: dict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._init_task: asyncio.Task | None = None

    # ------------------------------------------------------------------------------------- lifecycle
    async def startup(self) -> None:
        """Load models, open DBs, check that indexes exist. Runs in the background so /healthz can answer
        503 while we warm up (or build a missing index) instead of refusing connections."""
        self._init_task = asyncio.create_task(self._initialize())

    async def _initialize(self) -> None:
        try:
            await asyncio.to_thread(self._check_db)
            await asyncio.to_thread(self._ensure_index)
            from app.rag.embeddings import embed_query
            await asyncio.to_thread(embed_query, "warm up")
            await self.llm.check_model()
            await self.llm.warmup()
            self.ready, self.status = True, "ready"
            log.info("agent ready (model=%s, collection=%s)", self.llm.model, config.QDRANT_COLLECTION)
        except Exception as e:  # noqa: BLE001
            self.status = f"startup failed: {e}"
            log.exception("startup failed")

    @staticmethod
    def _check_db() -> None:
        from app.tools.claims import _conn
        with _conn() as con:
            con.execute("SELECT count(*) FROM policies").fetchone()

    @staticmethod
    def _ensure_index() -> None:
        from app.rag.retrieve import client
        expected = 7 * len(list(config.POLICY_DIR.glob("*.pdf")))
        c = client()
        have = c.count(config.QDRANT_COLLECTION, exact=True).count if c.collection_exists(config.QDRANT_COLLECTION) else 0
        if have != expected:
            log.warning("policy index has %d/%d points: building it now", have, expected)
            from app.rag import ingest
            ingest.run()

    def reset(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    # ----------------------------------------------------------------------------------------- turns
    async def handle_turn(self, req: ChatRequest) -> ChatResponse:
        async with self._locks[req.session_id]:  # one turn at a time per conversation
            session = self.sessions.setdefault(req.session_id, _new_session())
            try:
                result = await self._dispatch(session, req)
            except Exception:  # noqa: BLE001
                log.exception("turn failed (session=%s)", req.session_id)
                result = NodeResult("Sorry, something went wrong on my side and I couldn't complete that. "
                                    "Please try again.", "refuse")
            session["history"] += [{"role": "user", "content": req.message},
                                   {"role": "assistant", "content": result.reply}]
            session["history"] = session["history"][-12:]
            if result.pending_clarify is not None:
                session["pending_clarify"] = result.pending_clarify
            if result.memory is not None:
                session["last_rag"] = result.memory
            return ChatResponse(reply=result.reply, route=result.route, citations=result.citations,
                                pending_action=result.pending_action, state=result.state)

    async def _dispatch(self, session: dict, req: ChatRequest) -> NodeResult:
        text = (req.message or "").strip()
        customer_id = (req.context or {}).get("customer_id") or None

        # Rule 0: an active FNOL owns the conversation (cancel is handled inside the workflow).
        fs = session.get("fnol")
        if fs and fs.get("active"):
            if customer_id == session.get("fnol_customer"):
                return await self._fnol_turn(fs, text, customer_id, trigger=False)
            fs.update(active=False, current_slot="cancelled")  # identity changed: never carry a claim across accounts
            log.warning("context customer changed mid-FNOL; workflow cancelled")

        pending = session.pop("pending_clarify", None)
        if not text:
            return NodeResult(f"How can I help? {CAPABILITIES}", "smalltalk")
        if foreign := router.foreign_customer_ids(text, customer_id):
            return NodeResult(f"I can only help with the account you're signed in to, so I can't access "
                              f"{', '.join(foreign)}. {CAPABILITIES}", "refuse")

        if pending and (resumed := self._resume_clarification(pending, text)) is not None:
            route = resumed
        else:
            route = await router.classify(text, self.llm, session["history"])
        log.info("route=%s via %s topic=%s states=%s products=%s years=%s", route.intent, route.source,
                 route.account_topic, route.states, route.products, route.years)

        if route.intent == "file_new_claim":
            return await self._start_fnol(session, text, customer_id)
        if (route.intent == "account_or_claim" and not customer_id and route.source == "llm"
                and not (route.first_person or route.claim_id or route.policy_number)):
            route.intent = "policy_question"  # no identity and nothing personal asked: a general policy question
        if route.intent == "account_or_claim":
            return account.handle(route, text, customer_id)
        if route.intent == "policy_question":
            return await policy_qa.handle(route, text, customer_id, session, self.llm)
        if route.intent == "smalltalk":
            return self._smalltalk(text)
        if route.reason == "servicing":
            return NodeResult("I can't make changes to policies, coverage or billing details in this chat. Please "
                              f"contact Meridian Mutual customer service for that. {CAPABILITIES}", "refuse")
        return NodeResult(f"Sorry, I can't help with that. {CAPABILITIES}", "refuse")

    # ------------------------------------------------------------------------------ clarification
    @staticmethod
    def _resume_clarification(pending: dict, text: str) -> router.Route | None:
        """Treat the message as the answer to our clarifying question when it supplies what was missing;
        a message that is clearly a new request is routed normally instead."""
        if router.rule_route(text) is not None and not re.fullmatch(r"\s*#?\d{3,8}\s*\.?", text):
            return None
        if pending["kind"] == "claim":
            ids = re.findall(r"\b\d{3,8}\b", text)
            pick = next((i for i in ids if i in pending["options"]), None)
            if pick is None:
                by_type = [cid for cid, lt in pending["loss_types"].items()
                           if re.search(rf"\b{lt.replace('_', ' ')}\b", text, re.I)]
                pick = by_type[0] if len(by_type) == 1 else None
            if pick is None:
                return None
            return router.Route(intent="account_or_claim", source="clarify", account_topic="claim", claim_id=pick,
                                search_query=pending["question"])
        states, products = router.detect_states(text), router.detect_products(text)
        policy_number = router.normalize_policy_number(text)
        if not (states or products or policy_number) or len(text.split()) > 12:
            return None
        return router.Route(intent="policy_question", source="clarify", policy_number=policy_number,
                            states=states or pending["states"], products=products or pending["products"],
                            years=pending["years"] or [config.CURRENT_EDITION_YEAR], first_person=True,
                            search_query=pending["question"])

    # -------------------------------------------------------------------------------------- FNOL
    async def _start_fnol(self, session: dict, text: str, customer_id: str | None) -> NodeResult:
        if not customer_id:
            return NodeResult("I can only file a claim for a signed-in customer, and I don't have one for this "
                              "conversation. Please sign in and try again.", "refuse")
        session["fnol"], session["fnol_customer"] = fnol.new_state(), customer_id
        return await self._fnol_turn(session["fnol"], text, customer_id, trigger=True)

    async def _fnol_turn(self, fs: dict, text: str, customer_id: str, *, trigger: bool) -> NodeResult:
        turn = await fnol.handle_turn(fs, text, customer_id, self.llm, trigger=trigger)
        return NodeResult(turn.reply, "workflow", state=turn.state, pending_action=turn.pending_action)

    # --------------------------------------------------------------------------------- smalltalk
    @staticmethod
    def _smalltalk(text: str) -> NodeResult:
        t = text.lower()
        if re.search(r"\b(thanks|thank you|thx|ty|cheers)\b", t):
            return NodeResult("You're welcome! Is there anything else I can help with?", "smalltalk")
        if re.search(r"\b(bye|goodbye|see you)\b", t):
            return NodeResult("Goodbye, and take care!", "smalltalk")
        return NodeResult(f"Hi! I'm Meridian Mutual's assistant. {CAPABILITIES} What can I help you with?", "smalltalk")
