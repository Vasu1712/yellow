"""FNOL slot-filling workflow. Slot order and validation rules are in README.md.

A deterministic state machine owns slot order, validation and the confirmation gate. The LLM only proposes
candidate values (`FnolExtraction`) and classifies `loss_type` into the schema's enum; every candidate is
re-validated here before it is accepted, and `submit_fnol` runs only after an explicit "yes".

Each turn: (1) cancel? (2) at the confirmation step: yes -> submit, otherwise apply edits; (3) extract
candidates for *any* slot from the message (so information given early is not asked for again); (4) walk
the slots in order 1..5, validating each pending candidate, and ask for the first slot that is missing or
invalid; (5) when all five are valid, read back a summary and expose `pending_action = submit_fnol`.
"""
from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Literal, Optional

from jsonschema import Draft202012Validator
from pydantic import BaseModel, Field

from app import config
from app.contract import traced_tool
from app.llm import LLM, LLMError
from app.tools.claims import get_customer_policies, normalize_policy_number
from app.workflows import slots as P

log = logging.getLogger("fnol")

KIT = config.ROOT
SCHEMA = json.loads(config.FNOL_SCHEMA_PATH.read_text())
VALIDATOR = Draft202012Validator(SCHEMA, format_checker=Draft202012Validator.FORMAT_CHECKER)
OUT_DIR = config.FNOL_OUT_DIR
LOSS_TYPES: tuple[str, ...] = tuple(SCHEMA["properties"]["loss_type"]["enum"])  # loaded from the schema

SLOTS = ["policy_number", "date_of_loss", "location", "loss_type_and_description", "injuries", "confirm"]
COLLECT = SLOTS[:-1]

QUESTIONS = {
    "policy_number": "Which policy is this claim for? Please share the policy number (format P-XX-XX-12345).",
    "date_of_loss": "What date did the loss happen? (for example 2026-11-20)",
    "location": "Where did it happen? Please give the city and state (ZIP code optional).",
    "loss_type_and_description": "Please briefly describe what happened.",
    "injuries": "Was anyone injured? (yes or no)",
}
LOSS_TYPE_QUESTION = ("Thanks. What kind of loss was it: collision, glass, theft, vandalism, hail, fire, "
                      "water damage, flood, or other?")


# ------------------------------------------------------------------------------- deterministic rules
def validate_date_of_loss(value: date, policy_effective: date, policy_expiry: date, today: date | None = None) -> str | None:
    """Return an error message or None: not in the future; within the policy period (inclusive)."""
    today = today or config.today()
    if value > today:
        return f"{value.isoformat()} is in the future (today is {today.isoformat()})."
    if not policy_effective <= value <= policy_expiry:
        return (f"{value.isoformat()} is outside this policy's effective period "
                f"({policy_effective.isoformat()} to {policy_expiry.isoformat()}).")
    return None


def new_fnol_id() -> str:
    return f"FNOL-{config.today():%Y%m%d}-{uuid.uuid4().hex[:8].upper()}"


@traced_tool("submit_fnol")
def submit_fnol(record: dict) -> dict:
    """Validate against SCHEMA (jsonschema, formats enforced) and write OUT_DIR/<fnol_id>.json.
    Only called after the user has explicitly confirmed the summary. Never writes an invalid record."""
    rec = dict(record)
    rec.setdefault("fnol_id", new_fnol_id())
    rec.setdefault("reported_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    rec.setdefault("channel", "chat")
    errors = sorted(VALIDATOR.iter_errors(rec), key=lambda e: list(map(str, e.absolute_path)))
    if errors:
        raise ValueError("FNOL record failed schema validation: " + "; ".join(
            f"{'/'.join(map(str, e.absolute_path)) or '(record)'}: {e.message}" for e in errors))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"{rec['fnol_id']}.json"
    if path.exists():
        raise FileExistsError(f"{path.name} already exists")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(rec, indent=2))
    tmp.replace(path)  # atomic: a reader never sees a half-written record
    try:
        shown = str(path.relative_to(config.ROOT))
    except ValueError:
        shown = str(path)
    return {"fnol_id": rec["fnol_id"], "status": "submitted", "path": shown}


# ------------------------------------------------------------------------------------ LLM extraction
class FnolExtraction(BaseModel):
    policy_number: Optional[str] = Field(None, description="Policy number exactly as written (looks like P-CA-AU-12345)")
    policy_product: Optional[Literal["Auto", "Homeowners", "Renters", "Umbrella"]] = Field(
        None, description="If the customer refers to a policy by its type ('my auto policy', 'the renters one'): that type")
    date_text: Optional[str] = Field(None, description="The exact words saying WHEN the loss happened, e.g. 'yesterday', 'Nov 3', '2026-11-20'")
    city: Optional[str] = Field(None, description="City where the loss happened")
    state: Optional[str] = Field(None, description="US state where the loss happened, as written")
    zip: Optional[str] = Field(None, description="5-digit ZIP code where the loss happened")
    street: Optional[str] = Field(None, description="Street address where the loss happened")
    description: Optional[str] = Field(None, description="What happened, in the customer's own words; no added details")
    loss_type: Optional[Literal[LOSS_TYPES]] = Field(None, description="Type of loss, classified from what happened")
    injuries: Optional[bool] = Field(None, description="true if someone was injured, false if they say nobody was hurt")


EXTRACT_SYSTEM = """You extract details for an insurance First Notice of Loss (FNOL) from the customer's latest message.
The assistant's last question was: "{asked}"
Rules:
- Fill a field only when the message states it; otherwise use null. Never guess or invent values.
- If the message answers the assistant's question, put the answer in the matching field.
- loss_type, from what happened: collision = vehicle crash, hit, rear-ended, accident with another car or object;
  glass = windshield/window glass damage only; theft = something stolen, burglary, break-in;
  vandalism = deliberate damage (keyed, graffiti, slashed tires); hail = hail damage; fire = fire, smoke, burning;
  water_damage = burst or leaking pipe, appliance leak, overflow, sewer or drain back-up;
  flood = rising surface water or storm flooding; other = anything else. null if no loss is described.
- description: the customer's own account of what happened (not their request to file a claim).
- Extract every field the message states, even ones the assistant did not ask about.
Example message: "Our kitchen caught fire last Tuesday at the house on 12 Elm St, Dallas, TX 75201. My son burned his hand."
Example output: {{"policy_number": null, "policy_product": null, "date_text": "last Tuesday", "city": "Dallas",
"state": "TX", "zip": "75201", "street": "12 Elm St", "description": "Our kitchen caught fire at the house",
"loss_type": "fire", "injuries": true}}"""


async def _extract(fs: dict, text: str, llm: LLM) -> FnolExtraction:
    asked = LOSS_TYPE_QUESTION if fs["_asked"] == "loss_type" else QUESTIONS.get(fs["current_slot"], "Is this correct?")
    raw = await llm.structured(FnolExtraction, EXTRACT_SYSTEM.format(asked=asked), text, num_predict=300)
    return ground(raw, text)


# Grounding: the LLM *proposes*, the user's own words *dispose*. A 7B model will happily fill a field from
# the prompt's examples or from "today" when the message says nothing; any value that is not supported by
# the message text is dropped here, before it can become a slot candidate.
_STOP = {"the", "and", "was", "were", "with", "that", "this", "from", "into", "onto", "while", "when", "then",
         "have", "had", "has", "for", "our", "their", "there", "they", "she", "his", "her", "him", "you", "your",
         "my", "me", "i", "a", "an", "it", "its", "of", "on", "in", "at", "to", "by", "is", "are", "be", "been"}
_PRODUCT_WORDS = {"Auto": r"\b(auto|car|vehicle|truck|suv)\b", "Homeowners": r"\b(home|homeowners?|house)\b",
                  "Renters": r"\b(renters?|apartment|tenant|rental)\b", "Umbrella": r"\bumbrella\b"}


def _product_hint(text: str) -> str | None:
    """Deterministic 'which policy' hint from the user's words ('car accident' -> Auto), if unambiguous."""
    hits = [p for p, rx in _PRODUCT_WORDS.items() if re.search(rx, text, re.I)]
    return hits[0] if len(hits) == 1 else None


def _norm(s: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip() + " "


def _phrase_in(value: str | None, text: str) -> bool:
    return bool(value and value.strip()) and _norm(value) in _norm(text)


def _mostly_in(value: str | None, text: str, threshold: float = 0.6) -> bool:
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9'-]*", (value or "").lower()) if w not in _STOP and len(w) > 2]
    if not words:
        return False
    have = set(re.findall(r"[a-z0-9][a-z0-9'-]*", text.lower()))
    hits = sum(1 for w in words if w in have or any(h[:5] == w[:5] for h in have if len(h) >= 5 and len(w) >= 5))
    return hits / len(words) >= threshold


def ground(ex: FnolExtraction, text: str) -> FnolExtraction:
    out = ex.model_copy()
    out.policy_number = None  # policy numbers only ever come from the regex over the raw text
    if out.policy_product and not re.search(_PRODUCT_WORDS[out.policy_product], text, re.I):
        out.policy_product = None
    if not _phrase_in(out.date_text, text):
        out.date_text = None
    if not _phrase_in(out.city, text):
        out.city = None
    if out.state:
        code, bare = P.normalize_state(out.state), P.strip_ids(text)
        named = code and (re.search(rf"\b{code}\b", bare) or _phrase_in(P.US_STATES[code], bare))
        out.state = out.state if named else None
    if out.zip and not re.search(rf"\b{re.escape(out.zip.strip())}\b", text):
        out.zip = None
    if not _phrase_in(out.street, text):
        out.street = None
    if not _mostly_in(out.description, text):
        out.description = None
    if out.loss_type and not (out.description or P.keyword_loss_type(text) or P.is_substantive_description(text)):
        out.loss_type = None
    if out.injuries is not None and not P.mentions_injury(text):
        out.injuries = None
    return out


# ----------------------------------------------------------------------------------------- state
@dataclass
class FnolTurn:
    reply: str
    state: dict
    pending_action: dict | None = None


def new_state() -> dict:
    return {
        "active": True,
        "current_slot": "policy_number",
        "slots": {"policy_number": None, "date_of_loss": None, "location": None, "loss_type": None,
                  "description": None, "injuries": None},
        "fnol_id": None,
        "file": None,
        # private, never exposed: unvalidated candidates, the selected policy row, follow-up bookkeeping
        "_pending": {},
        "_policy": None,
        "_asked": None,
        "_suggested_policy": None,
        "_loss_type_asks": 0,
        "_fnol_id": None,
    }


def public_state(fs: dict) -> dict:
    return {"fnol": {k: v for k, v in fs.items() if not k.startswith("_")}}


class _Ctx:
    """Per-turn context: the signed-in customer and a lazily loaded, per-turn cache of their policies."""

    def __init__(self, customer_id: str) -> None:
        self.customer_id = customer_id
        self._policies: list[dict] | None = None

    def policies(self) -> list[dict]:
        if self._policies is None:
            self._policies = get_customer_policies(self.customer_id)["policies"]
        return self._policies

    def active(self) -> list[dict]:
        return [p for p in self.policies() if p["status"] == "Active"]


def _slot_value(fs: dict, slot: str):
    s = fs["slots"]
    if slot == "loss_type_and_description":
        return {"description": s["description"], "loss_type": s["loss_type"]} if s["description"] and s["loss_type"] else None
    return s[slot]


def _clear(fs: dict, slot: str) -> None:
    if slot == "loss_type_and_description":
        fs["slots"]["description"] = fs["slots"]["loss_type"] = None
    else:
        fs["slots"][slot] = None
    if slot == "policy_number":
        fs["_policy"] = None
        if fs["slots"]["date_of_loss"]:  # the date window depends on the policy: re-validate it
            fs["_pending"].setdefault("date_of_loss", fs["slots"]["date_of_loss"])
            fs["slots"]["date_of_loss"] = None


def _differs(old, new) -> bool:
    if isinstance(old, dict) and isinstance(new, dict):
        return any(v is not None and str(v).strip().lower() != str(old.get(k) or "").strip().lower()
                   for k, v in new.items() if not k.startswith("_"))
    return old != new


def _merge(old, new):
    if isinstance(old, dict) and isinstance(new, dict):
        merged = {**old, **{k: v for k, v in new.items() if v not in (None, "")}}
        if "_certain" in new and not new.get("loss_type"):  # certainty belongs to the loss_type it came with
            merged["_certain"] = old.get("_certain", False)
        return merged
    return new


# ------------------------------------------------------------------------------------------ turns
async def handle_turn(fs: dict, message: str, customer_id: str, llm: LLM, *, trigger: bool = False) -> FnolTurn:
    ctx = _Ctx(customer_id)
    text = (message or "").strip()
    if not trigger and P.is_cancel(text):
        fs.update(active=False, current_slot="cancelled", _pending={})
        return FnolTurn("Okay, I've cancelled this claim report. Nothing was submitted.", public_state(fs))
    if fs["current_slot"] == "confirm":
        return await _confirm(fs, text, ctx, llm)
    found, _ = await _absorb(fs, text, ctx, llm, trigger=trigger, editing=False)
    turn = _advance(fs, ctx)
    if not found and not trigger and text.endswith("?"):
        turn.reply = "Let's finish your claim report first (say \"cancel\" to stop). " + turn.reply
    return turn


def _needs_llm(fs: dict, text: str, *, trigger: bool, editing: bool) -> bool:
    """Skip the LLM when a short reply is fully handled by the deterministic parsers."""
    if trigger or editing:
        return True
    cur, words = fs["current_slot"], len(text.split())
    if cur == "policy_number":
        return not ((normalize_policy_number(text) and words <= 6) or (P.parse_yes_no(text) is True and words <= 3))
    if cur == "date_of_loss":
        d, err = P.find_date(text, config.today())
        return not ((d or err) and words <= 8)
    if cur == "location":
        return not (words <= 6 and P.find_city_state(text))
    if cur == "injuries":
        return P.parse_injuries(text, direct_answer=True) is None or words > 8
    return True


async def _absorb(fs: dict, text: str, ctx: _Ctx, llm: LLM, *, trigger: bool, editing: bool) -> tuple[bool, list[str]]:
    """Turn the message into candidate slot values. Returns (anything_found, slots_corrected)."""
    cur, today = fs["current_slot"], config.today()
    ex: FnolExtraction | None = None
    if _needs_llm(fs, text, trigger=trigger, editing=editing):
        try:
            ex = await _extract(fs, text, llm)
        except LLMError as e:  # degrade to the deterministic parsers rather than fail the turn
            log.warning("FNOL extraction unavailable, using deterministic parsers only: %s", e)
    cands: dict = {}

    # 1. policy number: regex is authoritative; a product reference ("the auto one") maps to a unique active policy
    pn = normalize_policy_number(text)
    if pn:
        cands["policy_number"] = pn
    elif cur == "policy_number" and _slot_value(fs, "policy_number") is None:
        active = ctx.active()
        product = (ex.policy_product if ex else None) or _product_hint(text)
        matches = [p for p in active if p["product"] == product] if product else []
        if trigger:  # never silently pick a policy from the opening message: suggest it, then ask
            pick = matches if product else active
            fs["_suggested_policy"] = pick[0]["policy_number"] if len(pick) == 1 else None
        elif product:
            cands["policy_number"] = {"product": product}
        elif P.parse_yes_no(text) is True and fs["_suggested_policy"]:
            cands["policy_number"] = fs["_suggested_policy"]

    # 2. date of loss: deterministic parser over the message, then over the LLM's date phrase
    d, err = P.find_date(text, today)
    if d is None and err is None and ex and ex.date_text:
        d, err = P.find_date(ex.date_text, today)
    if d is not None or err is not None:
        cands["date_of_loss"] = d.isoformat() if d else {"error": err}

    # 3. location
    loc = None
    if ex and (ex.city or ex.state or ex.zip):
        loc = {"city": ex.city, "state": ex.state, "zip": ex.zip, "street": ex.street}
    if (fb := P.find_city_state(text)) and not (loc and loc.get("city") and P.normalize_state(loc.get("state"))):
        loc = _merge(loc or {}, fb)
    if loc is None and cur == "location" and (st := P.normalize_state(text)):
        loc = {"state": st}
    if loc:
        if loc.get("state"):  # compare/merge in canonical form ("California" == "CA")
            loc["state"] = P.normalize_state(loc["state"]) or loc["state"]
        cands["location"] = {k: v for k, v in loc.items() if v not in (None, "")}

    # 4. description + loss type
    asked_type_only = fs["_asked"] == "loss_type"
    desc = None if asked_type_only else ((ex.description or "").strip() if ex else "") or None
    if cur == "loss_type_and_description" and not asked_type_only and not P.is_substantive_description(desc):
        desc = text if P.is_substantive_description(text) else desc
    if asked_type_only and P.is_substantive_description(text):
        # the answer to "what kind of loss?" adds detail: keep it in the description too
        prior = (fs["_pending"].get("loss_type_and_description") or {}).get("description")
        desc = f"{prior.rstrip(' .')}. {text}" if prior else text
    if editing and desc and not re.search(r"\b(descri\w*|what happened|happened|loss type|type of loss|it was)\b", text, re.I):
        desc = None  # at the confirmation step only change the description when the user is talking about it
    if desc and cur != "loss_type_and_description" and not asked_type_only and not P.keyword_loss_type(desc):
        desc = None  # volunteered early, a description must actually describe a loss ("the renters one" doesn't)
    # loss_type: the LLM's class is taken as *certain* only with lexical evidence in the user's words; otherwise
    # the keyword classifier decides; otherwise it stays uncertain and earns one targeted follow-up question.
    evidence_text = " ".join(x for x in (desc, text if (desc or cur == "loss_type_and_description" or asked_type_only) else "") if x)
    lt_llm = ex.loss_type if ex else None
    if lt_llm and lt_llm != "other" and P.loss_type_evidence(lt_llm, evidence_text):
        lt, certain = lt_llm, True
    elif kw := P.keyword_loss_type(evidence_text):
        lt, certain = kw, True
    else:
        lt, certain = lt_llm, False
    if desc or (lt and (cur == "loss_type_and_description" or asked_type_only)):
        cands["loss_type_and_description"] = {"description": desc, "loss_type": lt, "_certain": certain}

    # 5. injuries: only when the message actually talks about injuries
    inj = P.parse_injuries(text, direct_answer=(cur == "injuries"))
    if inj is None and ex and ex.injuries is not None and P.mentions_injury(text):
        inj = ex.injuries
    if inj is not None:
        cands["injuries"] = inj

    corrected: list[str] = []
    for slot, value in cands.items():
        current = _slot_value(fs, slot)
        if current is None:  # not yet validated: (merge into) the pending candidate
            fs["_pending"][slot] = _merge(fs["_pending"].get(slot), value)
        elif (editing or slot == cur or P.has_correction_cue(text)) and _differs(current, value):
            _clear(fs, slot)  # a correction to an accepted slot: re-open and re-validate it
            fs["_pending"][slot] = _merge(current, value)
            corrected.append(slot)
    return bool(cands), corrected


def _advance(fs: dict, ctx: _Ctx, prefix: str = "") -> FnolTurn:
    """Validate pending candidates strictly in slot order; ask for the first missing/invalid slot.
    Validators return None when the slot is accepted, or a (possibly empty) message when it is not."""
    for slot in COLLECT:
        if _slot_value(fs, slot) is not None:
            continue
        cand = fs["_pending"].pop(slot, None)
        if cand is None:
            return _ask(fs, slot, ctx, prefix)
        error = _VALIDATORS[slot](fs, cand, ctx)
        if error is not None:
            return _ask(fs, slot, ctx, prefix + (error + " " if error else ""))
    return _enter_confirm(fs, ctx, prefix)


def _ask(fs: dict, slot: str, ctx: _Ctx, prefix: str = "") -> FnolTurn:
    fs["current_slot"] = slot
    if fs["_asked"] != "loss_type" or slot != "loss_type_and_description":
        fs["_asked"] = slot
    question = QUESTIONS[slot]
    if slot == "policy_number":
        question = _policy_question(fs, ctx)
    elif slot == "loss_type_and_description" and fs["_asked"] == "loss_type":
        question = LOSS_TYPE_QUESTION
    elif slot == "location" and (partial := fs["_pending"].get("location")):
        question = (f"Which state is {partial['city']} in?" if partial.get("city")
                    else f"Which city in {partial.get('state')} did it happen in?")
    return FnolTurn((prefix + question).strip(), public_state(fs))


def _policy_question(fs: dict, ctx: _Ctx) -> str:
    active = ctx.active()
    if not active:
        return ("I don't see any active policies on your account, so I can't open a new claim. "
                "If you have another policy number, please share it, or say \"cancel\".")
    if (pn := fs["_suggested_policy"]) and (p := next((a for a in active if a["policy_number"] == pn), None)):
        return (f"Which policy is this claim for? It sounds like your {p['state']} {p['product']} policy {pn}: "
                f"reply \"yes\" to use it, or give a different policy number.")
    listing = "; ".join(f"{p['policy_number']} ({p['state']} {p['product']})" for p in active)
    return f"{QUESTIONS['policy_number']} Your active policies: {listing}."


# ------------------------------------------------------------------------------------- validators
def _validate_policy(fs: dict, cand, ctx: _Ctx) -> str | None:
    if isinstance(cand, dict):  # "the auto one"
        product = cand["product"]
        matches = [p for p in ctx.active() if p["product"] == product]
        if not matches:
            return f"I don't see an active {product} policy on your account."
        if len(matches) > 1:
            return f"You have more than one active {product} policy, so I need the policy number."
        cand = matches[0]["policy_number"]
    row = next((p for p in ctx.policies() if p["policy_number"] == cand), None)
    if row is None:  # unknown or someone else's: same message, no existence leak
        return f"I couldn't find policy {cand} on your account."
    if row["status"] != "Active":
        return f"Policy {cand} is {row['status'].lower()}, not active, so a new claim can't be filed on it."
    fs["slots"]["policy_number"] = cand
    fs["_policy"] = {k: row[k] for k in ("policy_number", "product", "state", "effective_date", "expiration_date")}
    return None


def _validate_date(fs: dict, cand, ctx: _Ctx) -> str | None:
    if isinstance(cand, dict):
        return f"{cand['error']} Please give the date as YYYY-MM-DD."
    pol = fs["_policy"]
    err = validate_date_of_loss(date.fromisoformat(cand), date.fromisoformat(pol["effective_date"]),
                                date.fromisoformat(pol["expiration_date"]), config.today())
    if err:
        return err
    fs["slots"]["date_of_loss"] = cand
    return None


def _validate_location(fs: dict, cand: dict, ctx: _Ctx) -> str | None:
    city = re.sub(r"\s+", " ", (cand.get("city") or "")).strip(" ,.")
    if city.islower():
        city = city.title()
    raw_state = cand.get("state")
    state = P.normalize_state(raw_state)
    zip_digits = re.sub(r"\D", "", str(cand.get("zip") or ""))[:5]
    partial = {k: v for k, v in {"city": city or None, "state": state, "zip": zip_digits or None,
                                 "street": cand.get("street")}.items() if v}
    if len(city) < 2 and not state:
        return ""
    if len(city) < 2 or not state:
        fs["_pending"]["location"] = partial  # keep what we have; ask only for the missing piece
        if raw_state and not state:
            return f"I didn't recognise \"{raw_state}\" as a US state."
        return ""
    loc = {"city": city, "state": state}
    if len(zip_digits) == 5:
        loc["zip"] = zip_digits
    if cand.get("street"):
        loc["street"] = str(cand["street"]).strip()
    fs["slots"]["location"] = loc
    return None


def _validate_loss(fs: dict, cand: dict, ctx: _Ctx) -> str | None:
    desc, lt = cand.get("description"), cand.get("loss_type")
    if not P.is_substantive_description(desc) or len(desc or "") < 10:
        if lt:
            fs["_pending"]["loss_type_and_description"] = {"description": None, "loss_type": lt,
                                                           "_certain": cand.get("_certain", False)}
        return "" if desc is None else "I need a little more detail."
    if lt not in LOSS_TYPES or lt == "other" or not cand.get("_certain"):  # ambiguous: one targeted follow-up
        if fs["_loss_type_asks"] >= 1:
            lt = lt if lt in LOSS_TYPES else "other"  # asked once already; don't loop
        else:
            fs["_loss_type_asks"] += 1
            fs["_asked"] = "loss_type"
            fs["_pending"]["loss_type_and_description"] = {"description": desc, "loss_type": None, "_certain": False}
            return ""
    fs["slots"]["description"], fs["slots"]["loss_type"] = desc, lt
    fs["_asked"] = None
    return None


def _validate_injuries(fs: dict, cand, ctx: _Ctx) -> str | None:
    if not isinstance(cand, bool):
        return "Please answer yes or no."
    fs["slots"]["injuries"] = cand
    return None


_VALIDATORS = {
    "policy_number": _validate_policy,
    "date_of_loss": _validate_date,
    "location": _validate_location,
    "loss_type_and_description": _validate_loss,
    "injuries": _validate_injuries,
}


# ------------------------------------------------------------------------------ confirmation gate
def build_record(fs: dict, customer_id: str) -> dict:
    s = fs["slots"]
    loc = {k: v for k, v in s["location"].items() if k in ("street", "city", "state", "zip")}
    return {
        "fnol_id": fs["_fnol_id"],
        "customer_id": customer_id,
        "policy_number": s["policy_number"],
        "date_of_loss": s["date_of_loss"],
        "location": loc,
        "loss_type": s["loss_type"],
        "description": s["description"],
        "injuries": s["injuries"],
        "channel": "chat",
    }


def summary(fs: dict) -> str:
    s, pol = fs["slots"], fs["_policy"]
    loc = s["location"]
    where = ", ".join(x for x in (loc.get("street"), loc["city"], loc["state"]) if x) + (f" {loc['zip']}" if loc.get("zip") else "")
    return ("Here's a summary of your claim:\n"
            f"- Policy: {s['policy_number']} ({pol['state']} {pol['product']})\n"
            f"- Date of loss: {s['date_of_loss']}\n"
            f"- Location: {where}\n"
            f"- Loss type: {s['loss_type'].replace('_', ' ')}\n"
            f"- Description: {s['description']}\n"
            f"- Injuries: {'Yes' if s['injuries'] else 'No'}\n\n"
            "Shall I submit it? Reply \"yes\" to submit, or tell me what to change.")


def _pending_action(fs: dict, customer_id: str) -> dict:
    return {"name": "submit_fnol", "args": {"record": build_record(fs, customer_id)}}


def _enter_confirm(fs: dict, ctx: _Ctx, prefix: str = "") -> FnolTurn:
    fs["current_slot"] = "confirm"
    fs["_asked"] = "confirm"
    fs["_fnol_id"] = fs["_fnol_id"] or new_fnol_id()
    return FnolTurn(prefix + summary(fs), public_state(fs), _pending_action(fs, ctx.customer_id))


async def _confirm(fs: dict, text: str, ctx: _Ctx, llm: LLM) -> FnolTurn:
    yn = P.parse_yes_no(text)
    if yn is True and not P.has_correction_cue(text):
        return _submit(fs, ctx)
    _, corrected = await _absorb(fs, text, ctx, llm, trigger=False, editing=True)
    if corrected:
        return _advance(fs, ctx, prefix="Updated. ")
    if yn is False or P.has_correction_cue(text):
        return FnolTurn("No problem. What would you like to change: the policy number, date, location, "
                        "description, or injuries?", public_state(fs), _pending_action(fs, ctx.customer_id))
    return FnolTurn("I haven't submitted anything yet. " + summary(fs), public_state(fs),
                    _pending_action(fs, ctx.customer_id))


def _submit(fs: dict, ctx: _Ctx) -> FnolTurn:
    record = build_record(fs, ctx.customer_id)
    record["reported_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        result = submit_fnol(record)
    except Exception as e:  # noqa: BLE001  (traced with status=error by the decorator)
        log.exception("submit_fnol failed")
        return FnolTurn(f"I couldn't submit the claim ({e}). Nothing was saved.", public_state(fs),
                        _pending_action(fs, ctx.customer_id))
    fs.update(active=False, current_slot="submitted", fnol_id=result["fnol_id"], file=result["path"], _pending={})
    return FnolTurn(f"Your claim has been submitted. Your claim reference number is {result['fnol_id']}. "
                    "A claims adjuster will follow up with you.", public_state(fs))
