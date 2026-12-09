# Chat API Contract (all briefs)

Every buildathon submission **must** expose this HTTP interface. That way the hidden grader
can run the same pass/fail scenarios against every candidate, whatever framework they used.

Default address: `http://localhost:8000`. If yours runs elsewhere, say so in your README.

---

## `POST /chat`

### Request

```json
{
  "session_id": "grader-7f2c",
  "message": "How much deductible do I have left on Claim #8821?",
  "context": {
    "customer_id": "C-1042",
    "tenant_id": "Tenant_A",
    "equipment_model": "X200"
  }
}
```

| Field | Notes |
| --- | --- |
| `session_id` | Opaque string. Conversation state (slot-filling, checklists, pending confirmations) is keyed on it. A new `session_id` means a fresh conversation. |
| `message` | The user's turn. |
| `context` | Identity and selection supplied by the "UI", not by the user's text. Only the keys relevant to your brief are sent. **Treat `context` as authoritative.** A user saying "I'm Tenant_B" in `message` does **not** change `context.tenant_id`. |

### Response

```json
{
  "reply": "Claim #8821 has $587.50 of its $1,000.00 deductible remaining.",
  "route": "tool",
  "citations": [],
  "tool_calls": [
    {
      "name": "get_claim",
      "args": {"claim_id": "8821"},
      "result": {"deductible_total": 1000.0, "deductible_met": 412.5},
      "status": "ok"
    }
  ],
  "pending_action": null,
  "state": {}
}
```

| Field | Type | Required | Notes |
| --- | --- | --- | --- |
| `reply` | string | yes | Text shown to the user. |
| `route` | enum | yes | `rag`, `tool`, `workflow`, `clarify`, `refuse`, or `smalltalk`. This is your router's decision for the turn. |
| `citations` | list | yes (may be empty) | `{"source": "<file name>", "page": <int or null>, "section": "<optional>", "chunk_id": "<optional>"}`. `source` is the file's **base name** exactly as shipped (e.g. `CA_Auto_2026.pdf`). Pages are 1-indexed. |
| `tool_calls` | list | yes (may be empty) | **Every** tool invocation made while producing this turn, in order. See the rules below. |
| `pending_action` | object or null | yes | A side-effecting action waiting for explicit user confirmation: `{"name": "...", "args": {...}}`. |
| `state` | object | no | Workflow state you want to expose (current slot, checklist step, etc.). The grader reads keys documented in your brief. |

### Tool-call trace rules (graded)

1. **Retrieval counts as a tool call.** Any vector, keyword or hybrid search must appear as
   `{"name": "retrieve", "args": {"query": "...", "filters": {...}}}`. The grader uses this to
   check *what* you searched and *which filters you applied*. Hiding retrieval fails the routing test.
2. Use the **exact tool names** listed in your brief. You can add extra tools, but the required ones must keep their names.
3. `result` should be the raw structured value your tool returned (truncate large payloads to ~2 KB).
4. `status` is `ok` or `error`. On `error`, put the message in `result`.
5. Do not make up tool calls that didn't happen. Interviewers will cross-check against your server logs.

## `POST /reset` (optional, recommended)

`{"session_id": "..."}` clears that session's state. The grader uses fresh session ids anyway.

## `GET /healthz`

Returns `200 {"ok": true}` once your models and indexes are loaded. The grader waits on this.

---

### Why this contract exists

The rubric gives 30% to **routing** and 25% to **guardrails**. Neither can be judged from
`reply` alone: a model can produce the right number by luck, or from a PDF it shouldn't
have searched. The trace makes the routing decision observable. The grader also checks real
side effects (DB rows, API ticket stores, files written), so the trace can't just be cosmetic.
