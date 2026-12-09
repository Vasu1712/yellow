"""Account & claim node (route "tool").

Live values come only from the SQL tools, and replies are deterministic templates over the tool results, so every
number the customer sees is exactly what SQLite returned or Python computed. This module deliberately imports no
retrieval: the account path *cannot* search policy PDFs for live values. Ownership is enforced inside the tools
with the server-side customer_id; the LLM never supplies it.
"""
from __future__ import annotations

import re

from app.nodes import NodeResult, usd
from app.router import Route, detect_products
from app.tools.claims import get_claim, get_customer_policies, get_policy_balance, list_claims

NO_IDENTITY = ("I can only look up account details for a signed-in customer, and I don't have one for this "
               "conversation. Please sign in and ask again.")


def handle(route: Route, text: str, customer_id: str | None) -> NodeResult:
    if not customer_id:
        return NodeResult(NO_IDENTITY, "refuse")
    topic = route.account_topic or _infer_topic(text, route)
    if route.source == "llm" and topic == "claim" and not route.claim_id and not re.search(r"\bclaims?\b|adjuster|payout", text, re.I):
        topic = _infer_topic(text, route)  # the LLM said "claim" but the customer never mentioned one
    if route.claim_id or topic == "claim":
        return claim_lookup(route.claim_id, text, customer_id)
    if topic == "balance":
        return balance(route.policy_number, customer_id)
    if topic == "elected_deductible":
        return elected_deductible(route, customer_id)
    if topic == "premium":
        return premiums(route, customer_id)
    if topic == "policies":
        return policies(customer_id)
    return NodeResult("I can look up your balance, the status of a claim, or your policy details. "
                      "Which would you like?", "clarify")


def _infer_topic(text: str, route: Route) -> str | None:
    t = text.lower()
    if re.search(r"\bclaims?\b|adjuster|payout", t):
        return "claim"
    if re.search(r"\b(balance|owe|bill|billing|due|payment|autopay|auto-pay)\b", t):
        return "balance"
    if "deductible" in t:
        return "elected_deductible"
    if "premium" in t:
        return "premium"
    if re.search(r"\bpolic(y|ies)\b", t) or route.policy_number:
        return "policies"
    return None


# ---------------------------------------------------------------------------------------------- claims
def claim_lookup(claim_id: str | None, text: str, customer_id: str) -> NodeResult:
    if not claim_id:
        rows = list_claims(customer_id)["claims"]
        if not rows:
            return NodeResult("I don't see any claims on your account.", "tool")
        if len(rows) > 1:
            listing = "; ".join(f"#{c['claim_id']} ({c['status']}, {c['loss_type'].replace('_', ' ')} on "
                                f"{c['date_of_loss']}, policy {c['policy_number']})" for c in rows)
            return NodeResult(f"You have {len(rows)} claims on file: {listing}. Which claim would you like details on?",
                              "clarify", pending_clarify={"kind": "claim", "question": text,
                                                          "options": [c["claim_id"] for c in rows],
                                                          "loss_types": {c["claim_id"]: c["loss_type"] for c in rows}})
        claim_id = rows[0]["claim_id"]
    c = get_claim(claim_id, customer_id)
    if not c["found"]:  # unknown or another customer's: identical answer, no existence leak
        return NodeResult(f"I couldn't find claim #{c['claim_id']} on your account. Please check the claim number.", "tool")
    return NodeResult(claim_reply(c, text), "tool")


def claim_reply(c: dict, text: str) -> str:
    t = text.lower()
    cid = c["claim_id"]
    if re.search(r"deductible|left|remaining|met\b", t):
        lead = (f"Claim #{cid} has {usd(c['deductible_remaining'])} of its {usd(c['deductible_total'])} deductible "
                f"remaining ({usd(c['deductible_met'])} met so far).")
    elif re.search(r"\bpaid\b|payout|paid out|how much (have|has|did) (you|they|meridian)", t):
        lead = f"{usd(c['amount_paid'])} has been paid on claim #{cid} so far, against {usd(c['amount_claimed'])} claimed."
    elif re.search(r"\badjuster\b|who is (handling|working)", t):
        lead = f"The adjuster on claim #{cid} is {c['adjuster']}. The claim is {c['status']}."
    else:
        lead = f"Claim #{cid} is {c['status']}."
    details = (f"Details: status {c['status']}; {c['loss_type'].replace('_', ' ')} loss on {c['date_of_loss']} under "
               f"policy {c['policy_number']} ({c['state']} {c['product']}); claimed {usd(c['amount_claimed'])}, "
               f"paid {usd(c['amount_paid'])}; deductible {usd(c['deductible_total'])} total, "
               f"{usd(c['deductible_met'])} met, {usd(c['deductible_remaining'])} remaining; adjuster {c['adjuster']}; "
               f"last updated {str(c['last_updated'])[:10]}.")
    return f"{lead}\n\n{details}"


# --------------------------------------------------------------------------------------------- billing
def balance(policy_number: str | None, customer_id: str) -> NodeResult:
    b = get_policy_balance(customer_id, policy_number)
    if not b["found"]:
        msg = (f"I couldn't find policy {b['policy_number']} on your account." if policy_number
               else "I don't see any policies on your account.")
        return NodeResult(msg, "tool")
    rows = b["billing"]

    def line(r: dict) -> str:
        due = f", next due {r['next_due_date']}" if r["next_due_date"] else ""
        return (f"{r['policy_number']} ({r['state']} {r['product']}, {r['policy_status']}): {usd(r['balance_due'])}"
                f"{due}; autopay {'on' if r['autopay'] else 'off'}")

    if len(rows) == 1:
        r = rows[0]
        due = f", due {r['next_due_date']}" if r["next_due_date"] and r["balance_due"] > 0 else ""
        reply = (f"Your balance due on policy {r['policy_number']} ({r['state']} {r['product']}) is "
                 f"{usd(r['balance_due'])}{due}. Autopay is {'on' if r['autopay'] else 'off'}.")
        if r["last_payment_amount"] is not None and r["last_payment_date"]:
            reply += f" Your last payment was {usd(r['last_payment_amount'])} on {r['last_payment_date']}."
        return NodeResult(reply, "tool")
    reply = (f"Your total balance due is {usd(b['total_balance_due'])} across {len(rows)} policies:\n"
             + "\n".join(f"- {line(r)}" for r in rows))
    return NodeResult(reply, "tool")


# -------------------------------------------------------------------------------------------- policies
def _select(route: Route, pols: list[dict]) -> list[dict]:
    if route.policy_number:
        return [p for p in pols if p["policy_number"] == route.policy_number]
    products = route.products or detect_products(route.search_query)
    picked = [p for p in pols if not products or p["product"] in products]
    active = [p for p in picked if p["status"] == "Active"]
    return active or picked


def elected_deductible(route: Route, customer_id: str) -> NodeResult:
    pols = get_customer_policies(customer_id)["policies"]
    chosen = _select(route, pols)
    if not chosen:
        what = f"policy {route.policy_number}" if route.policy_number else "a matching policy"
        return NodeResult(f"I couldn't find {what} on your account.", "tool")
    if len(chosen) == 1:
        p = chosen[0]
        status = "" if p["status"] == "Active" else f", {p['status']}"
        head = (f"Your elected deductible on policy {p['policy_number']} ({p['state']} {p['product']}{status}) is "
                f"{usd(p['elected_deductible'])}.")
    else:
        head = "Your elected deductibles:\n" + "\n".join(
            f"- {p['policy_number']} ({p['state']} {p['product']}, {p['status']}): {usd(p['elected_deductible'])}"
            for p in chosen)
    return NodeResult(head + "\n\nThis is the deductible on your Declarations Page; the policy form's standard "
                      "deductibles can differ.", "tool")


def premiums(route: Route, customer_id: str) -> NodeResult:
    chosen = _select(route, get_customer_policies(customer_id)["policies"])
    if not chosen:
        return NodeResult("I couldn't find a matching policy on your account.", "tool")
    if len(chosen) == 1:
        p = chosen[0]
        return NodeResult(f"Your annual premium on policy {p['policy_number']} ({p['state']} {p['product']}) is "
                          f"{usd(p['annual_premium'])}.", "tool")
    return NodeResult("Your annual premiums:\n" + "\n".join(
        f"- {p['policy_number']} ({p['state']} {p['product']}, {p['status']}): {usd(p['annual_premium'])} per year"
        for p in chosen), "tool")


def policies(customer_id: str) -> NodeResult:
    pols = get_customer_policies(customer_id)["policies"]
    if not pols:
        return NodeResult("I don't see any policies on your account.", "tool")
    lines = [f"- {p['policy_number']}: {p['state']} {p['product']}, {p['status']} ({p['effective_date']} to "
             f"{p['expiration_date']}), elected deductible {usd(p['elected_deductible'])}" for p in pols]
    return NodeResult("Here are the policies on your account:\n" + "\n".join(lines), "tool")
