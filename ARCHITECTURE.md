# Architecture: Meridian Mutual Claims Assistant

`POST /chat` → per-session lock → **router** → one scoped node → contract response. Tools self-record into `tool_calls` (`@traced_tool`) and the server log. Evals: **55/55 cases, route and tool-selection accuracy 100%, citation P/R 1.0/1.0** ([results](evals/results/latest.md)).

```mermaid
flowchart TD
    %% Styling
    classDef entry fill:#1e293b,stroke:#475569,color:#f8fafc
    classDef gate fill:#312e81,stroke:#6366f1,color:#f8fafc
    classDef sqlRoute fill:#064e3b,stroke:#10b981,color:#ecfdf5
    classDef ragRoute fill:#1e3a8a,stroke:#3b82f6,color:#eff6ff
    classDef fnolRoute fill:#7c2d12,stroke:#f97316,color:#fff7ed
    classDef clarifyRoute fill:#475569,stroke:#94a3b8,color:#f8fafc
    classDef store fill:#0f172a,stroke:#cbd5e1,color:#e2e8f0,stroke-dasharray: 4 3

    %% Entry & Session Layer
    Client(["User Request<br/>{session_id, message, context.customer_id}"]) --> API["FastAPI + Tracer<br/>(app/main.py)"]
    API --> Session[("Session Store<br/>History + FNOL State")]
    Session --> Gate{"FNOL Active?<br/>(state.fnol.active)"}

    %% Router
    Gate -- "No" --> Router["Plain Python + Pydantic Router<br/>(app/agent.py · Qwen 2.5 via Ollama)"]
    Gate -- "Yes (bypass router)" --> FNOL

    %% 4 Isolated Routes
    Router -- "account_claim<br/>(NO retrieve tool bound)" --> AcctNode["Account & Claim Handler"]
    Router -- "policy_qa" --> Disambig{"State & Product<br/>Resolved?"}
    Router -- "clarify" --> ClarifyNode["Clarification Handler<br/>(route: clarify, 0 tool calls)"]
    Router -- "fnol" --> FNOL["Deterministic FNOL State Machine<br/>(app/workflows/fnol.py)"]

    %% Path 1: Live DB Path (Non-RAG)
    subgraph SQLPath["Live Account & Claim Path (Zero RAG)"]
        AcctNode --> AuthSQL["Server-Side Auth + Python Math<br/>get_claim · get_policy_balance"]
    end

    %% Path 2: RAG Policy Path
    subgraph RAGPath["Cited Policy Q&A Path (Pre-Filtered RAG)"]
        Disambig -- "Check user policies" --> PolicyLookup["Internal DB Policy Lookup<br/>(customer_id scoped)"]
        PolicyLookup --> CheckAmb{"Unambiguous?"}
        CheckAmb -- "No (multi/none)" --> ClarifyNode
        CheckAmb -- "Yes" --> FilterBuild["Build Qdrant Must-Filters<br/>Default: year=2026, is_current=true<br/>Explicit 2022: year=2022, is_current=false"]
        FilterBuild --> Retrieve["retrieve Tool<br/>(Hybrid Search + Payload Filter)"]
        Retrieve --> Synth["Grounded Synthesis (Qwen 2.5)<br/>Citations bound from chunk metadata"]
    end

    %% Path 3: FNOL Path
    subgraph FNOLPath["Guided FNOL Intake (Code-Driven Validation)"]
        FNOL --> Extract["Pydantic Slot Extraction<br/>& loss_type Enum Classifier"]
        Extract --> Validate["Sequential Python Validators<br/>1. policy_number (Active + Owned)<br/>2. date_of_loss (ISO, not future, in window)<br/>3. location (City + State)<br/>4. loss_type_and_description<br/>5. injuries (yes/no)"]
        Validate -- "Slot missing/invalid" --> Reask["Prompt Next / Re-ask Slot<br/>(Update state.fnol.current_slot)"]
        Validate -- "All 5 valid" --> ConfirmGate{"Slot 6: confirm<br/>Explicit 'Yes'?"}
        ConfirmGate -- "No / Edit" --> Reask
        ConfirmGate -- "Yes" --> Submit["submit_fnol Tool<br/>Validate vs fnol_claim.schema.json"]
    end

    %% Storage & Artifacts
    AuthSQL --> DB[("SQLite: data/claims.db<br/>customers · policies · claims · billing")]
    PolicyLookup --> DB
    Validate --> DB
    Retrieve --> Qdrant[("Qdrant 1.12.x<br/>168 Page/Table Chunks<br/>Indexed: year, is_current, state, product")]
    Submit --> OutFile[("out/fnol/&lt;fnol_id&gt;.json")]

    %% Offline Ingestion Pipeline
    subgraph Offline["Offline Ingestion (app/rag/ingest.py)"]
        PDFs["24 Policy PDFs<br/>{CA,TX,NY} × 4 Products × {2022,2026}"] --> Parse["Docling / Table-Safe Page Parser<br/>(Preserve Page-4 Deductibles)"]
        Parse --> Embed["Embed + Tag Metadata<br/>(file_name, page, year, is_current)"]
        Embed --> Qdrant
    end

    %% Response Convergence
    AuthSQL --> Resp["Contract Response Assembly<br/>{answer, route, citations[], tool_calls[], state}"]
    Synth --> Resp
    ClarifyNode --> Resp
    Reask --> Resp
    Submit --> Resp
    Resp --> API

    %% Class Assignments
    class Client,API,Resp entry
    class Gate,Router,Disambig,CheckAmb,ConfirmGate gate
    class AcctNode,AuthSQL sqlRoute
    class PolicyLookup,FilterBuild,Retrieve,Synth ragRoute
    class FNOL,Extract,Validate,Reask,Submit fnolRoute
    class ClarifyNode clarifyRoute
    class Session,DB,Qdrant,OutFile,PDFs,Parse,Embed store
```

## 1. Routing: RAG and SQL separated by construction
- **Order:** (0) an active FNOL owns the turn; (1) deterministic rules pin the graded paths (claim id → `get_claim`, billing → `get_policy_balance`, "my deductible" → DB, "I want to file a claim" → FNOL, injection/servicing → refuse); (2) one JSON-schema-constrained Qwen call for the rest (intent, implied product, follow-up, standalone query).
- **Scoped nodes:** `nodes/account.py` imports only SQL tools, so it *cannot* call `retrieve`; `nodes/policy_qa.py` cannot reach claims or billing.
- **No LLM arithmetic:** account replies are templates over tool results; money is `Decimal` math inside the tools.
- **Identity is `context.customer_id`**, enforced in every SQL `WHERE`. Someone else's claim looks exactly like a nonexistent one; a different customer id in the text is refused.

## 2. Chunking, metadata, grounded answers
- **Docling** (TableFormer, no OCR) → **one chunk per page**: in the fixed 7-page layout a page is a section, so page-4 tables stay whole and citation pages are exact (168 points).
- **Payload** `file_name, state, product, year, is_current, page, section`, cross-checked against each document's own declarations at ingest; all filter fields indexed. Hybrid bge-small dense + BM25, RRF-fused in Qdrant (top-1 page 42/42 on a labelled set).
- **Expiry is a filter, not a prompt:** default `{year: 2026, is_current: true, state, product}`; `year: 2022` only when the user asks for it. The trace shows the exact filter.
- **Disambiguation:** message → policy number → previous question → the customer's own policies; still ambiguous → `clarify` *without* retrieving.
- **Grounding:** the model quotes evidence first, then answers; every figure must appear in the retrieved text (else retry, else quote the page). Citations come from the metadata of the excerpts the evidence matches, never from model text.

## 3. FNOL: deterministic state machine
- Python owns slot order, validation (owned + Active policy; date not future and inside the policy period; city + state; schema enum) and the gate: `pending_action = submit_fnol`, written only after an explicit "yes", `jsonschema`-validated with formats, atomic write.
- The LLM only *proposes* values; a grounding filter drops any value the user's words don't support (7B models copy prompt examples or "today"). Dates, states and yes/no are parsed deterministically. Early answers stay pending and are validated in order; edits at confirmation re-validate.

## 4. Why this stack
All local. **Qwen 2.5 7B** via Ollama (temperature 0) is reliable under JSON-schema-constrained decoding at 1–4 s per call. **Docling** keeps tables intact; **Qdrant** does payload filters and hybrid search in one engine; **fastembed** runs ONNX on CPU. A plain Python router instead of LangGraph: four nodes and one state machine don't need a graph runtime, and determinism is easier to defend.

## 5. Known failure modes and mitigations
| Failure mode | Mitigation |
| --- | --- |
| Topic switch mid-FNOL | Workflow keeps the turn and re-asks ("say cancel to stop"); next: answer the aside, then resume |
| Novel phrasing misrouted | Rules pin graded paths; eval confusion matrix catches regressions |
| Multi-policy ambiguity | Clarify with the customer's policies; the reply resumes the original question |
| Natural-language dates | Deterministic parser ("last Friday", "11/20"); invalid dates re-asked as YYYY-MM-DD |
| Hallucinated slot or figure | Grounding filters; extractive fallback (counted by the evals) |
| Scanned / irregular PDFs | Needs OCR, section-aware chunking, review of ingest's logged metadata mismatches |
| In-memory sessions | Lost on restart; move to Redis keyed by `session_id` |
