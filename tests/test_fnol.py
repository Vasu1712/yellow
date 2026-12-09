"""Phase 3 exit criteria: slot skipping when policy_number is given upfront, rejection of inactive/foreign
policies, rejection of future and out-of-window dates, zero file writes before "yes", and schema-valid JSON in
out/fnol/ after confirmation. Parser tests are pure; dialog tests drive the real LLM (skipped without Ollama)."""
from __future__ import annotations

import asyncio
import json
from datetime import date

import httpx
import pytest

from app import config
from app.contract import start_trace
from app.llm import LLM
from app.workflows import fnol
from app.workflows import slots as P

TODAY = date(2026, 12, 9)  # a Wednesday


@pytest.fixture(autouse=True)
def pinned_today(monkeypatch):
    monkeypatch.setenv("APP_TODAY", TODAY.isoformat())


# ----------------------------------------------------------------------------------- pure parsers
@pytest.mark.parametrize("text,expected", [
    ("2026-11-20", date(2026, 11, 20)), ("on 11/20/2026", date(2026, 11, 20)), ("11/20/26", date(2026, 11, 20)),
    ("11/20", date(2026, 11, 20)), ("November 20th, 2026", date(2026, 11, 20)), ("Nov 3", date(2026, 11, 3)),
    ("the 3rd of December", date(2026, 12, 3)), ("yesterday", date(2026, 12, 8)), ("last night", date(2026, 12, 8)),
    ("today", TODAY), ("3 days ago", date(2026, 12, 6)), ("two weeks ago", date(2026, 11, 25)),
    ("last Friday", date(2026, 12, 4)), ("on Monday", date(2026, 12, 7)), ("last Wednesday", date(2026, 12, 2)),
    ("tomorrow", date(2026, 12, 10)), ("the day before yesterday", date(2026, 12, 7)),
])
def test_find_date(text, expected):
    assert P.find_date(text, TODAY) == (expected, None)


def test_find_date_rejects_impossible_calendar_dates_and_ignores_non_dates():
    d, err = P.find_date("2026-02-30", TODAY)
    assert d is None and "valid calendar date" in err
    for text in ("P-CA-AU-55102", "call 1-800-555-0142", "no injuries", "San Jose, CA 95112"):
        assert P.find_date(text, TODAY) == (None, None), text


@pytest.mark.parametrize("raw,code", [("CA", "CA"), ("ca", "CA"), ("California", "CA"), ("new york", "NY"),
                                      ("Tex.", "TX"), ("Washington", "WA"), ("XX", None), ("", None)])
def test_normalize_state(raw, code):
    assert P.normalize_state(raw) == code


@pytest.mark.parametrize("text,expected", [("no", False), ("No, nobody was hurt", False), ("nobody", False),
                                           ("no injuries", False), ("everyone is fine", False), ("yes", True),
                                           ("yes, my passenger hurt her neck", True), ("I was injured", True),
                                           ("not sure", None)])
def test_parse_injuries_direct_answer(text, expected):
    assert P.parse_injuries(text, direct_answer=True) is expected


@pytest.mark.parametrize("text,expected", [
    ("someone rear-ended me at a light", "collision"), ("a rock cracked my windshield", "glass"),
    ("they broke in and stole my laptop", "theft"), ("my car was keyed overnight", "vandalism"),
    ("hail dented the hood", "hail"), ("kitchen fire", "fire"), ("a pipe burst in the basement", "water_damage"),
    ("the river flooded the ground floor", "flood"), ("something weird", None)])
def test_keyword_loss_type(text, expected):
    assert P.keyword_loss_type(text) == expected


@pytest.mark.parametrize("desc,ok", [("I want to report an accident", False), ("I need to file a claim", False),
                                     ("file a claim", False), ("hail", False), ("My car was stolen", True),
                                     ("I want to report that someone rear-ended me", True)])
def test_is_substantive_description(desc, ok):
    assert P.is_substantive_description(desc) is ok


def test_grounding_drops_values_the_message_does_not_support():
    # Real hallucinations observed from qwen2.5:7b for "I want to report an accident on policy P-CA-AU-55102"
    ex = fnol.FnolExtraction(policy_number="P-CA-AU-55102", date_text="2026-12-09", city="San Jose", state="CA",
                             description="I was rear-ended by another car while stopped at a red light.",
                             loss_type="collision", injuries=False, policy_product="Renters")
    g = fnol.ground(ex, "I want to report an accident on policy P-CA-AU-55102")
    assert (g.date_text, g.city, g.state, g.description, g.injuries, g.policy_product, g.policy_number) == \
           (None, None, None, None, None, None, None)
    assert g.loss_type == "collision"  # "accident" is real evidence for the type, kept as a candidate


def test_grounding_keeps_supported_values_including_light_paraphrase():
    text = "Someone rear-ended me yesterday at a red light in San Jose, California. Nobody was hurt."
    ex = fnol.FnolExtraction(date_text="yesterday", city="San Jose", state="California", injuries=False,
                             description="Someone rear-ended me at a red light", loss_type="collision")
    g = fnol.ground(ex, text)
    assert (g.date_text, g.city, g.state, g.injuries, g.loss_type) == ("yesterday", "San Jose", "California", False,
                                                                       "collision")
    assert g.description == "Someone rear-ended me at a red light"


def test_validate_date_of_loss():
    eff, exp = date(2026, 3, 1), date(2027, 2, 28)
    assert fnol.validate_date_of_loss(date(2026, 11, 20), eff, exp, TODAY) is None
    assert "future" in fnol.validate_date_of_loss(date(2026, 12, 10), eff, exp, TODAY)
    assert "outside" in fnol.validate_date_of_loss(date(2026, 2, 28), eff, exp, TODAY)
    assert fnol.validate_date_of_loss(eff, eff, exp, TODAY) is None  # boundaries are inclusive


VALID = {"customer_id": "C-1042", "policy_number": "P-CA-AU-55102", "date_of_loss": "2026-11-20",
         "location": {"city": "San Jose", "state": "CA"}, "loss_type": "collision",
         "description": "Rear-ended at a stop light.", "injuries": False}


def test_submit_fnol_writes_schema_valid_json(tmp_path, monkeypatch):
    monkeypatch.setattr(fnol, "OUT_DIR", tmp_path)
    out = fnol.submit_fnol(dict(VALID))
    saved = json.loads((tmp_path / f"{out['fnol_id']}.json").read_text())
    fnol.VALIDATOR.validate(saved)
    assert saved["channel"] == "chat" and saved["fnol_id"].startswith("FNOL-")


@pytest.mark.parametrize("bad", [{"loss_type": "meteor"}, {"date_of_loss": "2026-02-30"}, {"description": "short"},
                                 {"location": {"city": "San Jose", "state": "California"}}, {"extra": 1},
                                 {"reported_at": "yesterday"}])
def test_submit_fnol_refuses_invalid_records_and_writes_nothing(tmp_path, monkeypatch, bad):
    monkeypatch.setattr(fnol, "OUT_DIR", tmp_path)
    trace = start_trace()
    with pytest.raises(ValueError):
        fnol.submit_fnol({**VALID, **bad})
    assert list(tmp_path.iterdir()) == [] and trace[0].status == "error"


# ------------------------------------------------------------------------- dialogs (real LLM)
def _ollama_up() -> bool:
    try:
        return httpx.get(f"{config.OLLAMA_BASE_URL}/api/tags", timeout=2).status_code == 200
    except httpx.HTTPError:
        return False


needs_llm = pytest.mark.skipif(not _ollama_up(), reason="Ollama not reachable")


def dialog(customer_id, messages, out_dir, monkeypatch):
    monkeypatch.setattr(fnol, "OUT_DIR", out_dir)

    async def go():
        llm, fs, turns = LLM(), fnol.new_state(), []
        for i, msg in enumerate(messages):
            trace = start_trace()
            t = await fnol.handle_turn(fs, msg, customer_id, llm, trigger=(i == 0))
            turns.append({"reply": t.reply, "slot": t.state["fnol"]["current_slot"], "state": t.state,
                          "pending": t.pending_action, "tools": [c.name for c in trace],
                          "files": sorted(p.name for p in out_dir.glob("*.json"))})
        await llm.aclose()
        return fs, turns

    return asyncio.run(go())


@needs_llm
def test_happy_path_skips_policy_question_and_submits_only_after_yes(tmp_path, monkeypatch):
    fs, t = dialog("C-1042", [
        "I want to report an accident on policy P-CA-AU-55102",
        "2026-11-20",
        "San Jose, CA 95112",
        "Someone rear-ended me while I was stopped at a red light",
        "no",
        "yes",
    ], tmp_path, monkeypatch)
    assert [x["slot"] for x in t] == ["date_of_loss", "location", "loss_type_and_description", "injuries",
                                      "confirm", "submitted"]
    confirm = t[4]
    assert "2026-11-20" in confirm["reply"] and "San Jose" in confirm["reply"]
    assert confirm["pending"]["name"] == "submit_fnol"
    assert all(x["files"] == [] for x in t[:5]) and all("submit_fnol" not in x["tools"] for x in t[:5])
    assert t[5]["tools"] == ["submit_fnol"] and len(t[5]["files"]) == 1
    saved = json.loads((tmp_path / t[5]["files"][0]).read_text())
    fnol.VALIDATOR.validate(saved)
    assert saved | {} == saved and saved["policy_number"] == "P-CA-AU-55102" and saved["loss_type"] == "collision"
    assert saved["location"] == {"city": "San Jose", "state": "CA", "zip": "95112"} and saved["injuries"] is False
    assert saved["customer_id"] == "C-1042" and t[5]["state"]["fnol"]["fnol_id"] == saved["fnol_id"]


@needs_llm
def test_rich_first_message_fills_every_slot_it_contains(tmp_path, monkeypatch):
    fs, t = dialog("C-1042", [
        "I need to report that my car was stolen yesterday from a parking garage in Oakland, California. "
        "Policy P-CA-AU-55102. Nobody was hurt.",
    ], tmp_path, monkeypatch)
    assert t[0]["slot"] == "confirm", t[0]["reply"]
    s = fs["slots"]
    assert (s["date_of_loss"], s["location"]["city"], s["location"]["state"], s["loss_type"], s["injuries"]) == \
           ("2026-12-08", "Oakland", "CA", "theft", False)
    assert t[0]["files"] == []


@needs_llm
def test_asks_for_policy_and_rejects_foreign_and_inactive_policies(tmp_path, monkeypatch):
    fs, t = dialog("C-1042", ["I'd like to file a claim", "P-TX-HO-77311", "P-CA-AU-99999", "P-CA-RE-55103"],
                   tmp_path, monkeypatch)
    assert t[0]["slot"] == "policy_number" and "P-CA-AU-55102" in t[0]["reply"]
    assert t[1]["slot"] == "policy_number" and "couldn't find policy P-TX-HO-77311 on your account" in t[1]["reply"]
    assert "972" not in t[1]["reply"] and "Texas" not in t[1]["reply"]  # nothing about the other customer leaks
    assert "couldn't find policy P-CA-AU-99999 on your account" in t[2]["reply"]  # same shape as nonexistent
    assert t[3]["slot"] == "date_of_loss"
    _, t2 = dialog("C-3310", ["I want to report a claim for policy P-NY-AU-31007"], tmp_path, monkeypatch)
    assert t2[0]["slot"] == "policy_number" and "lapsed" in t2[0]["reply"].lower()


@needs_llm
def test_rejects_future_and_out_of_window_dates_then_recovers(tmp_path, monkeypatch):
    fs, t = dialog("C-1042", ["I want to file a claim on P-CA-AU-55102", "2027-01-15", "tomorrow",
                              "2026-02-15", "Nov 20"], tmp_path, monkeypatch)
    assert t[1]["slot"] == "date_of_loss" and "future" in t[1]["reply"]
    assert t[2]["slot"] == "date_of_loss" and "future" in t[2]["reply"]
    assert t[3]["slot"] == "date_of_loss" and "outside" in t[3]["reply"] and "2026-03-01" in t[3]["reply"]
    assert t[4]["slot"] == "location" and fs["slots"]["date_of_loss"] == "2026-11-20"


@needs_llm
def test_partial_location_asks_only_for_the_missing_piece(tmp_path, monkeypatch):
    fs, t = dialog("C-1042", ["file a claim for P-CA-AU-55102", "yesterday", "it happened in Fresno", "CA"],
                   tmp_path, monkeypatch)
    assert t[2]["slot"] == "location" and "Which state is Fresno in?" in t[2]["reply"]
    assert t[3]["slot"] == "loss_type_and_description"
    assert fs["slots"]["location"] == {"city": "Fresno", "state": "CA"}


@needs_llm
def test_no_at_confirmation_edits_then_resubmits_and_cancel_writes_nothing(tmp_path, monkeypatch):
    msgs = ["Report a claim on P-CA-AU-55102: hail dented my car's roof and hood on 2026-11-20 in Austin, TX. "
            "No one was injured.", "no, the date was 2026-11-18", "yes"]
    fs, t = dialog("C-1042", msgs, tmp_path, monkeypatch)
    assert t[0]["slot"] == "confirm" and fs["slots"]["loss_type"] == "hail"
    assert t[1]["slot"] == "confirm" and "2026-11-18" in t[1]["reply"] and t[1]["files"] == []
    assert t[2]["slot"] == "submitted"
    saved = json.loads((tmp_path / t[2]["files"][0]).read_text())
    assert saved["date_of_loss"] == "2026-11-18"

    _, c = dialog("C-1042", [msgs[0], "no", "cancel"], tmp_path / "c", monkeypatch)
    assert c[1]["slot"] == "confirm" and "change" in c[1]["reply"].lower()
    assert c[2]["slot"] == "cancelled" and c[2]["state"]["fnol"]["active"] is False
    assert not (tmp_path / "c").exists() or not list((tmp_path / "c").glob("*.json"))


@needs_llm
def test_policy_by_product_and_vague_description_follow_up(tmp_path, monkeypatch):
    fs, t = dialog("C-1042", ["I need to file a claim", "the renters one", "2026-11-01", "Los Angeles, CA",
                              "something happened to my stuff", "it was stolen from my apartment", "nope"],
                   tmp_path, monkeypatch)
    assert fs["slots"]["policy_number"] == "P-CA-RE-55103"
    assert t[4]["slot"] == "loss_type_and_description"  # too vague: asks a follow-up
    assert fs["slots"]["loss_type"] == "theft" and t[-1]["slot"] == "confirm"
