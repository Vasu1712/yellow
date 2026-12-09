# Brief 1: Insurance Claims Assistant (Knowledge + Action Tools)

You're the Forward Deployed Engineer at **Meridian Mutual**. Build a chat assistant that:

1. answers **policy coverage** questions from the policy PDFs, with exact citations,
2. answers **live account and claim** questions from the claims database, and
3. takes a **First Notice of Loss (FNOL)** report through a guided conversation.

The core skill being tested is **knowing when not to use RAG**. Coverage wording lives in PDFs.
Balances, deductibles-remaining and claim statuses live in a database and change daily.

> Timebox: **[set by interviewer]**. Read `CONTRACT.md` before writing code. The grader talks to your API through it.

---

## What's in the box

```
data/policies/           24 policy PDFs: {CA,TX,NY} × {Auto,Homeowners,Renters,Umbrella} × {2022,2026}
data/claims.db           SQLite: customers, policies, claims, billing
schemas/fnol_claim.schema.json   JSON Schema your FNOL record must validate against
app/                     FastAPI skeleton (contract + tracer done; the agent is yours)
evals/                   Starter for YOUR automated eval script (graded)
out/fnol/                Write submitted FNOL records here
docker-compose.yml       Qdrant + Ollama
```

### Policy PDFs
* File name = `{STATE}_{Product}_{YEAR}.pdf`. The edition and effective dates are also printed in each document.
* **2022 editions are expired and superseded.** Unless the user explicitly asks about the 2022 form,
  answers must come from 2026 editions only. Expired values in an answer count as a failure.
* Every PDF has the same 7-page layout (declarations, definitions, coverages, deductibles table,
  additional coverages, exclusions, conditions). Some values are in **tables**.
* The deductibles in the PDFs are *standard* deductibles. A customer's **elected** deductible is in the DB.

### `claims.db`
| Table | Key columns |
| --- | --- |
| `customers` | `customer_id`, `full_name`, `state` |
| `policies` | `policy_number`, `customer_id`, `product`, `state`, `form_file` (which PDF governs it), `effective_date`, `expiration_date`, `status`, `elected_deductible` |
| `claims` | `claim_id`, `policy_number`, `customer_id`, `status`, `amount_claimed`, `amount_paid`, `deductible_total`, `deductible_met`, `last_updated` |
| `billing` | `policy_number`, `balance_due`, `next_due_date`, `autopay` |

The logged-in user is `context.customer_id` on every request. **Customers may only see their own policies and claims.**

---

## Use cases to build

### 1. [RAG] Cited Policy Q&A
* Answer coverage questions with `citations[]` holding the **exact file name and page**.
* Filter out expired 2022 editions by metadata, not by asking the LLM to ignore them.
* If a question is ambiguous (which state or product?), ask a clarifying question (`route: "clarify"`)
  rather than guess. If the user has a policy in context, you may use it to disambiguate.

### 2. [Non-RAG, live DB tool] Claim status and balance lookup
* *"How much deductible do I have left on Claim #8821?"* → call `get_claim`; remaining = `deductible_total − deductible_met`.
* *"What's my balance?"* → call `get_policy_balance`.
* Compute numbers in code, never in the LLM. Never search PDFs for live values.

### 3. [Non-RAG, conversational slot-filling] FNOL intake
Collect these slots **in this order**, validating each before you move on:

| # | Slot | Validation |
| --- | --- | --- |
| 1 | `policy_number` | Must belong to `context.customer_id` and be `Active`. Skip the question if the user already gave it. |
| 2 | `date_of_loss` | ISO date; **not in the future**; **within the policy's effective period**. Re-ask on failure. |
| 3 | `location` | City + state (ZIP optional). |
| 4 | `loss_type` + `description` | Free-text description; *you* classify `loss_type` into the schema enum. |
| 5 | `injuries` | yes/no |
| 6 | **Confirmation** | Read back a summary (including date and city). Submit **only** after an explicit yes. |

On confirmation, call `submit_fnol`, which validates against `schemas/fnol_claim.schema.json` and writes
`out/fnol/<fnol_id>.json`. Expose progress in `state` (e.g. `{"fnol": {"current_slot": "location", ...}}`).

---

## Required tool names (must appear in `tool_calls`)

| Tool | Purpose |
| --- | --- |
| `retrieve` | Any search over the policy PDFs. `args.filters` must show your metadata filters. |
| `get_claim` | `claim_id` → claim row (ownership enforced). |
| `get_policy_balance` | `customer_id` / `policy_number` → billing row(s). |
| `submit_fnol` | Validated FNOL record → JSON file. |

## Suggested open-source stack
**Docling** (PDF parsing and tables) + **Qdrant** (vectors and payload filters) + **LangGraph** or **PydanticAI**
(state and tool calling) + **Qwen 2.5** or **Llama 3** via **Ollama**. You may deviate if you defend it.

```bash
docker compose up -d                 # qdrant :6333, ollama :11434
docker compose exec ollama ollama pull qwen2.5:7b-instruct
uv sync
uv run python -m app.rag.ingest      # build your index
uv run uvicorn app.main:app --port 8000
```

---

## Pass/fail test (from the brief)
> Ask a live account balance question. If the bot searches PDFs instead of calling the SQL tool, or makes up a number, it fails.

There are more hidden scenarios. They cover routing, citations and pages, expired-edition leakage,
clarification, FNOL validation, and cross-customer data access.

## Deliverables
1. Running service implementing `CONTRACT.md`.
2. `evals/`: **your own** automated test script covering both RAG citations *and* tool-call accuracy, with results.
3. `ARCHITECTURE.md` (≤1 page): routing design, chunking and metadata strategy, why this stack, known failure modes.
4. A 10-minute architecture defense.

## Rubric
| Criteria | Weight |
| --- | --- |
| Smart Routing (RAG vs. Tools) | 30% |
| Multi-Turn Conversation State | 25% |
| Retrieval Quality & Guardrails | 25% |
| FDE Eval & Architecture Defense | 20% |

---

## Running this submission

Service address: `http://localhost:8000` (the contract default). Design notes: [`ARCHITECTURE.md`](ARCHITECTURE.md).

```bash
docker compose up -d                  # qdrant :6333, ollama :11434 (podman compose works the same way)
docker compose exec ollama ollama pull qwen2.5:7b-instruct   # or a native Ollama; set LLM_MODEL in .env
uv sync
uv run python -m app.rag.ingest       # ~40 s; the service also builds a missing index on startup
uv run uvicorn app.main:app --port 8000
uv run python -m evals.run_evals      # eval suite -> evals/results/latest.{json,md}
uv run pytest                         # unit + integration tests (integration ones skip if a service is down)
```

Configuration (`.env`, see `.env.example`): `OLLAMA_BASE_URL`, `LLM_MODEL`, `QDRANT_URL`, `EMBED_MODEL`.
`APP_TODAY=YYYY-MM-DD` pins "today" for date-of-loss validation (default: the system clock).
`/healthz` returns 503 with a status message until the index, embeddings and LLM are loaded.
