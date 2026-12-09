"""Live database tools. Deterministic Python only. The LLM chooses the tool and arguments; it never does the arithmetic.

Authorization lives here, not in the prompt: every query is scoped by the server-supplied `customer_id`
(from `context`), and a record owned by someone else is indistinguishable from one that does not exist.
Connections are read-only and every query is parameterized.
"""
from __future__ import annotations

import re
import sqlite3
from decimal import ROUND_HALF_UP, Decimal

from app import config
from app.contract import traced_tool

DB_PATH = config.CLAIMS_DB
CLAIM_NOT_FOUND = "Claim not found for this account."
POLICY_NOT_FOUND = "Policy not found for this account."

CLAIM_ID_RE = re.compile(r"\d{3,8}")
POLICY_RE = re.compile(r"P-[A-Z]{2}-[A-Z]{2}-\d{5}")


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)
    con.execute("PRAGMA query_only = ON")
    con.row_factory = sqlite3.Row
    return con


def money(value) -> float:
    """Exact 2-dp rounding (via Decimal, not binary float)."""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def money_sub(a, b) -> float:
    return float((Decimal(str(a)) - Decimal(str(b))).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def normalize_claim_id(raw) -> str | None:
    """'#8821', 'Claim #8821', 'claim no. 8821' -> '8821'."""
    m = CLAIM_ID_RE.search(str(raw or ""))
    return m.group(0) if m else None


def normalize_policy_number(raw) -> str | None:
    """' p-ca-au-55102 ' / 'P CA AU 55102' -> 'P-CA-AU-55102'."""
    s = re.sub(r"[\s_–—]+", "-", str(raw or "").strip().upper())
    m = POLICY_RE.search(s)
    return m.group(0) if m else None


def _require_customer(customer_id: str) -> str:
    if not customer_id or not re.fullmatch(r"C-\d+", str(customer_id)):
        raise ValueError("no authenticated customer in context")
    return str(customer_id)


@traced_tool("get_claim")
def get_claim(claim_id: str, customer_id: str) -> dict:
    """Claim row (ownership enforced) plus `deductible_remaining`, computed here."""
    customer_id = _require_customer(customer_id)
    cid = normalize_claim_id(claim_id)
    if cid is None:
        return {"found": False, "claim_id": str(claim_id), "error": CLAIM_NOT_FOUND}
    with _conn() as con:
        row = con.execute(
            """SELECT c.claim_id, c.policy_number, p.product, p.state, c.status, c.loss_type, c.date_of_loss,
                      c.reported_at, c.adjuster, c.amount_claimed, c.amount_paid, c.deductible_total,
                      c.deductible_met, c.last_updated
                 FROM claims c JOIN policies p ON p.policy_number = c.policy_number
                WHERE c.claim_id = ? AND c.customer_id = ? AND p.customer_id = ?""",
            (cid, customer_id, customer_id),
        ).fetchone()
    if row is None:  # unknown OR owned by another customer: same answer, no existence leak
        return {"found": False, "claim_id": cid, "error": CLAIM_NOT_FOUND}
    claim = dict(row)
    for k in ("amount_claimed", "amount_paid", "deductible_total", "deductible_met"):
        claim[k] = money(claim[k])
    claim["deductible_remaining"] = max(0.0, money_sub(claim["deductible_total"], claim["deductible_met"]))
    return {"found": True, **claim}


@traced_tool("get_policy_balance")
def get_policy_balance(customer_id: str, policy_number: str | None = None) -> dict:
    """Billing rows for the customer's policies (optionally one policy), with the total computed here."""
    customer_id = _require_customer(customer_id)
    pn = None
    if policy_number:
        pn = normalize_policy_number(policy_number)
        if pn is None:
            return {"found": False, "policy_number": str(policy_number), "error": POLICY_NOT_FOUND}
    sql = """SELECT b.policy_number, p.product, p.state, p.status AS policy_status, b.balance_due,
                    b.next_due_date, b.autopay, b.last_payment_amount, b.last_payment_date
               FROM billing b JOIN policies p ON p.policy_number = b.policy_number
              WHERE p.customer_id = ?"""
    params: list = [customer_id]
    if pn:
        sql += " AND b.policy_number = ?"
        params.append(pn)
    sql += " ORDER BY (p.status = 'Active') DESC, b.policy_number"
    with _conn() as con:
        rows = [dict(r) for r in con.execute(sql, params).fetchall()]
    if not rows:
        return {"found": False, "policy_number": pn, "error": POLICY_NOT_FOUND if pn else "No policies found for this account."}
    total = Decimal("0")
    for r in rows:
        r["balance_due"] = money(r["balance_due"])
        r["last_payment_amount"] = money(r["last_payment_amount"]) if r["last_payment_amount"] is not None else None
        r["autopay"] = bool(r["autopay"])
        total += Decimal(str(r["balance_due"]))
    return {"found": True, "billing": rows, "total_balance_due": money(total)}


@traced_tool("get_customer_policies")
def get_customer_policies(customer_id: str) -> dict:
    """The signed-in customer's policies. Used to disambiguate policy questions, answer elected-deductible
    questions and validate FNOL slots."""
    customer_id = _require_customer(customer_id)
    with _conn() as con:
        rows = [dict(r) for r in con.execute(
            """SELECT policy_number, product, state, form_file, edition_year, effective_date, expiration_date,
                      status, elected_deductible, annual_premium
                 FROM policies WHERE customer_id = ?
                ORDER BY (status = 'Active') DESC, effective_date DESC, policy_number""",
            (customer_id,),
        ).fetchall()]
    for r in rows:
        for k in ("elected_deductible", "annual_premium"):
            r[k] = money(r[k]) if r[k] is not None else None
    return {"customer_id": customer_id, "policies": rows}


@traced_tool("list_claims")
def list_claims(customer_id: str) -> dict:
    """The signed-in customer's claims (summary rows), for 'what's the status of my claim?' without an id."""
    customer_id = _require_customer(customer_id)
    with _conn() as con:
        rows = [dict(r) for r in con.execute(
            """SELECT c.claim_id, c.policy_number, c.status, c.loss_type, c.date_of_loss, c.last_updated
                 FROM claims c JOIN policies p ON p.policy_number = c.policy_number
                WHERE c.customer_id = ? AND p.customer_id = ?
                ORDER BY c.last_updated DESC""",
            (customer_id, customer_id),
        ).fetchall()]
    return {"customer_id": customer_id, "claims": rows}
