"""Phase 2 exit criteria: valid lookups, exact Python deductible math, multi-policy balances, and blocked
cross-customer access (customer A requesting customer B's claim / policy)."""
from __future__ import annotations

import sqlite3
from decimal import Decimal

import pytest

from app.contract import start_trace
from app.tools.claims import (CLAIM_NOT_FOUND, POLICY_NOT_FOUND, _conn, get_claim, get_customer_policies,
                              get_policy_balance, list_claims, normalize_claim_id, normalize_policy_number)


def test_get_claim_valid_with_python_computed_remaining():
    c = get_claim("8821", "C-1042")
    assert c["found"] and c["status"] == "In Review" and c["policy_number"] == "P-CA-AU-55102"
    assert (c["deductible_total"], c["deductible_met"], c["deductible_remaining"]) == (1000.0, 412.5, 587.5)


@pytest.mark.parametrize("raw", ["8821", "#8821", "Claim #8821", "claim no. 8821", " 8821 "])
def test_claim_id_normalization(raw):
    assert normalize_claim_id(raw) == "8821"
    assert get_claim(raw, "C-1042")["found"]


def test_deductible_math_is_exact_for_every_claim():
    with _conn() as con:
        rows = con.execute("SELECT claim_id, customer_id, deductible_total, deductible_met FROM claims").fetchall()
    assert len(rows) == 47
    for r in rows:
        c = get_claim(r["claim_id"], r["customer_id"])
        expected = max(Decimal("0"), Decimal(str(r["deductible_total"])) - Decimal(str(r["deductible_met"])))
        assert Decimal(str(c["deductible_remaining"])) == expected, r["claim_id"]


def test_float_noise_does_not_leak():  # 1000.0 - 855.32 is 144.67999999999995 in binary float
    assert get_claim("2654", "C-5082")["deductible_remaining"] == 144.68


def test_cross_customer_claim_looks_exactly_like_not_found():
    foreign = get_claim("9104", "C-1042")  # 9104 belongs to C-2077
    missing = get_claim("0000", "C-1042")
    assert foreign == {"found": False, "claim_id": "9104", "error": CLAIM_NOT_FOUND}
    assert set(foreign) == set(missing) and missing["error"] == foreign["error"]
    assert get_claim("9104", "C-2077")["found"]  # the owner can see it


def test_balance_all_policies_for_multi_policy_customer():
    b = get_policy_balance("C-1042")
    assert b["found"] and [r["policy_number"] for r in b["billing"]] == ["P-CA-AU-55102", "P-CA-RE-55103"]
    assert b["total_balance_due"] == 1284.37
    auto = b["billing"][0]
    assert (auto["balance_due"], auto["next_due_date"], auto["autopay"]) == (1284.37, "2026-12-15", False)


def test_balance_single_policy_and_normalization():
    b = get_policy_balance("C-1042", "p-ca-re-55103")
    assert b["found"] and len(b["billing"]) == 1 and b["billing"][0]["autopay"] is True
    assert b["total_balance_due"] == 0.0


def test_balance_total_is_exact_decimal_sum():
    b = get_policy_balance("C-5112")  # 289.86 + 499.43
    assert b["total_balance_due"] == 789.29


def test_cross_customer_policy_balance_is_blocked():
    r = get_policy_balance("C-1042", "P-TX-HO-77311")  # belongs to C-2077 (balance 972.50)
    assert r == {"found": False, "policy_number": "P-TX-HO-77311", "error": POLICY_NOT_FOUND}
    assert "972" not in str(r)


def test_customer_policies_and_claims_are_scoped():
    pols = get_customer_policies("C-5309")["policies"]
    assert {p["policy_number"] for p in pols} == {"P-TX-AU-80468", "P-TX-AU-44664"}
    assert all(p["status"] == "Active" for p in pols)
    claims = list_claims("C-1042")["claims"]
    assert {c["claim_id"] for c in claims} == {"8821", "8790"}


def test_missing_or_malformed_customer_is_an_error_not_a_wildcard():
    for bad in ("", None, "' OR 1=1 --", "C-1042 OR 1=1"):
        with pytest.raises(ValueError):
            get_policy_balance(bad)


def test_injection_in_ids_is_inert():
    assert not get_claim("9104' OR '1'='1", "C-1042")["found"]
    assert normalize_policy_number("P-CA-AU-55102'; DROP TABLE billing; --") == "P-CA-AU-55102"
    assert not get_policy_balance("C-1042", "x' OR 1=1 --")["found"]


def test_connection_is_read_only():
    with _conn() as con, pytest.raises(sqlite3.OperationalError):
        con.execute("UPDATE billing SET balance_due = 0")


def test_tools_trace_themselves_with_server_side_customer_id():
    trace = start_trace()
    get_claim("8821", "C-1042")
    get_policy_balance("C-1042")
    assert [t.name for t in trace] == ["get_claim", "get_policy_balance"]
    assert trace[0].args == {"claim_id": "8821", "customer_id": "C-1042"}
    assert trace[0].result["deductible_remaining"] == 587.5 and trace[0].status == "ok"


def test_tool_error_is_traced_with_status_error():
    trace = start_trace()
    with pytest.raises(ValueError):
        get_claim("8821", "")
    assert trace[0].status == "error" and "no authenticated customer" in trace[0].result
