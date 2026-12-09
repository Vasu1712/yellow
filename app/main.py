"""HTTP surface required by CONTRACT.md. You should not need to change this file much.
Run:  uv run uvicorn app.main:app --port 8000 --reload
"""
from __future__ import annotations

import json
import logging
import os
import time

from fastapi import FastAPI, Response

from app.agent import Agent
from app.contract import ChatRequest, ChatResponse, start_trace

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("chat")

app = FastAPI(title="Buildathon assistant")
agent = Agent()


@app.on_event("startup")
async def _startup() -> None:
    await agent.startup()  # load models, open DBs, check that indexes exist


@app.get("/healthz")
async def healthz(response: Response):
    if not agent.ready:
        response.status_code = 503
        return {"ok": False, "status": agent.status}
    return {"ok": True}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest) -> ChatResponse:
    t0 = time.perf_counter()
    trace = start_trace()
    resp = await agent.handle_turn(req)
    resp.tool_calls = trace  # the trace is authoritative; tools record themselves via @traced_tool
    # Server-side audit log of every tool invocation (the trace is cross-checked against these logs).
    log.info("session=%s customer=%s route=%s %.0fms tools=%s", req.session_id, req.context.get("customer_id"),
             resp.route, (time.perf_counter() - t0) * 1000,
             json.dumps([{"name": c.name, "args": c.args, "status": c.status} for c in trace], default=str))
    return resp


@app.post("/reset")
async def reset(body: dict):
    agent.reset(body.get("session_id", ""))
    return {"ok": True}
