"""Deterministic slot parsing for FNOL: dates, US states, yes/no, injuries, loss-type keywords, cancel/correction
cues. No LLM in here: these parsers are the ground truth that LLM extractions are checked against."""
from __future__ import annotations

import re
from datetime import date, timedelta

US_STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California", "CO": "Colorado",
    "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida", "GA": "Georgia",
    "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois", "IN": "Indiana", "IA": "Iowa", "KS": "Kansas",
    "KY": "Kentucky", "LA": "Louisiana", "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan",
    "MN": "Minnesota", "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York", "NC": "North Carolina",
    "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas",
    "UT": "Utah", "VT": "Vermont", "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming",
}
_STATE_BY_NAME = {v.lower(): k for k, v in US_STATES.items()}
_STATE_ALIASES = {"calif": "CA", "cali": "CA", "tex": "TX", "texas state": "TX", "new york state": "NY",
                  "ny state": "NY", "washington dc": "DC", "washington d c": "DC", "d c": "DC"}


def normalize_state(raw) -> str | None:
    """'CA' / 'ca' / 'California' / 'Calif.' -> 'CA'; anything else -> None."""
    if not raw:
        return None
    s = re.sub(r"[^a-z ]", " ", str(raw).lower())
    s = re.sub(r"\s+", " ", s).strip()
    if len(s.replace(" ", "")) == 2 and s.replace(" ", "").upper() in US_STATES:
        return s.replace(" ", "").upper()
    return _STATE_BY_NAME.get(s) or _STATE_ALIASES.get(s)


# ----------------------------------------------------------------------------------------------- dates
_MONTHS = {}
for _i, _names in enumerate([("jan", "january"), ("feb", "february"), ("mar", "march"), ("apr", "april"),
                             ("may",), ("jun", "june"), ("jul", "july"), ("aug", "august"),
                             ("sep", "sept", "september"), ("oct", "october"), ("nov", "november"),
                             ("dec", "december")], 1):
    for _n in _names:
        _MONTHS[_n] = _i
_MONTH_RX = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_WEEKDAYS = {d: i for i, d in enumerate(["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"])}
_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
              "eight": 8, "nine": 9, "ten": 10}

_ISO = re.compile(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b")
_US = re.compile(r"\b(\d{1,2})[/-](\d{1,2})[/-](\d{4}|\d{2})\b")
_US_SHORT = re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})(?![\d/])")
_MONTH_FIRST = re.compile(_MONTH_RX + r"\.?\s+(\d{1,2})(?:st|nd|rd|th)?\b(?:,?\s*(\d{4})\b)?")
_DAY_FIRST = re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MONTH_RX + r"\b\.?(?:,?\s*(\d{4})\b)?")
_AGO = re.compile(r"\b(\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten)\s+(day|week)s?\s+ago\b")
_WEEKDAY = re.compile(r"\b(?:(last|this past|past|this|next)\s+)?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b")
_ORDINAL_DAY = re.compile(r"\bthe\s+(\d{1,2})(?:st|nd|rd|th)\b")


def _mk(y: int, m: int, d: int, raw: str) -> tuple[date | None, str | None]:
    try:
        return date(y, m, d), None
    except ValueError:
        return None, f"\"{raw.strip()}\" isn't a valid calendar date."


def find_date(text: str, today: date) -> tuple[date | None, str | None]:
    """Find the date of loss in free text. Returns (date, None), (None, error) for a date-looking but
    impossible value (e.g. 2026-02-30), or (None, None) when no date is mentioned. Relative phrases are
    resolved against `today`; a month/day without a year means the current year."""
    t = text.lower()
    if m := _ISO.search(t):
        return _mk(int(m[1]), int(m[2]), int(m[3]), m[0])
    if m := _US.search(t):
        y = int(m[3]) + (2000 if len(m[3]) == 2 else 0)
        return _mk(y, int(m[1]), int(m[2]), m[0])
    if (m := _US_SHORT.search(t)) and 1 <= int(m[1]) <= 12:
        return _mk(today.year, int(m[1]), int(m[2]), m[0])
    if m := _MONTH_FIRST.search(t):
        return _mk(int(m[3]) if m[3] else today.year, _MONTHS[m[1][:3]], int(m[2]), m[0])
    if m := _DAY_FIRST.search(t):
        return _mk(int(m[3]) if m[3] else today.year, _MONTHS[m[2][:3]], int(m[1]), m[0])
    if re.search(r"\bday before yesterday\b", t):
        return today - timedelta(days=2), None
    if re.search(r"\b(yesterday|last night)\b", t):
        return today - timedelta(days=1), None
    if re.search(r"\b(today|this morning|this afternoon|this evening|tonight|earlier today|just now|an hour ago)\b", t):
        return today, None
    if re.search(r"\b(tomorrow)\b", t):
        return today + timedelta(days=1), None
    if m := _AGO.search(t):
        n = int(m[1]) if m[1].isdigit() else _NUM_WORDS[m[1]]
        return today - timedelta(days=n * (7 if m[2] == "week" else 1)), None
    if m := _WEEKDAY.search(t):
        qualifier, wd = m[1], _WEEKDAYS[m[2]]
        if qualifier == "next":
            return today + timedelta(days=((wd - today.weekday()) % 7) or 7), None
        delta = (today.weekday() - wd) % 7
        if delta == 0 and qualifier != "this":
            delta = 7
        return today - timedelta(days=delta), None
    if m := _ORDINAL_DAY.search(t):
        d = int(m[1])
        y, mo = today.year, today.month
        if d > today.day:  # "the 28th" said on the 9th means last month
            y, mo = (y, mo - 1) if mo > 1 else (y - 1, 12)
        return _mk(y, mo, d, m[0])
    return None, None


# ------------------------------------------------------------------------------------------ yes / no
_YES = re.compile(r"^\s*(please\s+)?(yes|yeah|yea|yep|yup|y|sure|correct|confirm(ed)?|ok(ay)?|affirmative|absolutely|"
                  r"definitely|please do|go ahead|do it|submit( it)?|send it|file it|that'?s (right|correct)|"
                  r"looks (good|right|correct|fine)|all good|right|true)\b", re.I)
_NO = re.compile(r"^\s*(no|nope|nah|n|negative|not really|incorrect|wrong|false|don'?t|do not|nobody|none|"
                 r"no one|no-one)\b", re.I)


def parse_yes_no(text: str) -> bool | None:
    if _NO.search(text):
        return False
    if _YES.search(text):
        return True
    return None


_NO_INJURY = re.compile(
    r"\b((nobody|no one|no-one|none of us)\s+(was|were|got|is|are)\s+(hurt|injured)|no\s+injur(y|ies)|"
    r"(was|were|is|are|wasn'?t|weren'?t)\s+not\s+(hurt|injured)|(wasn'?t|weren'?t|not)\s+(hurt|injured)|"
    r"(everyone|everybody|we|i)\s+(is|was|were|are|am|'s|'m)\s+(fine|ok|okay|alright|all right|unhurt|safe)|"
    r"uninjured|unhurt|without\s+injur\w*)\b", re.I)
_INJURY = re.compile(r"\b((was|were|got|is|are|am|been)\s+(hurt|injured)|injur(ed|y|ies)|hospital|ambulance|"
                     r"bleeding|concussion|whiplash|broken (arm|leg|bone|rib|wrist)|hurt (my|his|her|their))\b", re.I)


def parse_injuries(text: str, *, direct_answer: bool) -> bool | None:
    """`direct_answer`: the message replies to "Was anyone injured?", so a bare yes/no counts."""
    if _NO_INJURY.search(text):
        return False
    if direct_answer and (yn := parse_yes_no(text)) is not None:
        return yn
    if _INJURY.search(text):
        return True
    return None


def mentions_injury(text: str) -> bool:
    return bool(_NO_INJURY.search(text) or _INJURY.search(text) or re.search(r"\b(hurt|injur\w*|harm)\b", text, re.I))


# ------------------------------------------------------------------------------------------ loss type
_LOSS_KEYWORDS: list[tuple[str, re.Pattern]] = [  # order matters: first match wins
    ("theft", re.compile(r"\b(stol(e|en)|theft|thief|thieves|burglar\w*|broke in(to)?|break-in|robbed|robbery|"
                         r"took my|taken from|went missing)\b", re.I)),
    ("vandalism", re.compile(r"\b(vandal\w*|keyed|graffiti|slashed|spray[- ]painted|on purpose|deliberately|"
                             r"maliciously)\b", re.I)),
    ("glass", re.compile(r"\b(windshield|windscreen|glass|chipped|cracked window)\b", re.I)),
    ("hail", re.compile(r"\bhail\w*\b", re.I)),
    ("fire", re.compile(r"\b(fire|smoke|burn(ed|t|ing)?|flames?|caught fire|blaze)\b", re.I)),
    ("water_damage", re.compile(r"\b(pipe|leak\w*|burst|water damage|overflow\w*|sewer|sump|dishwasher|"
                                r"washing machine|water heater|plumbing|backed up|back-up)\b", re.I)),
    ("flood", re.compile(r"\b(flood\w*|storm surge|rising water|river overflow)\b", re.I)),
    ("collision", re.compile(r"\b(collision|collided|crash(ed)?|rear[- ]?ended|hit (me|my|a|another|the|by)|"
                             r"accident|fender[- ]bender|t-?boned|sideswiped|ran into|backed into|wreck)\b", re.I)),
]


def keyword_loss_type(text: str) -> str | None:
    for loss_type, rx in _LOSS_KEYWORDS:
        if rx.search(text or ""):
            return loss_type
    return None


def loss_type_evidence(loss_type: str | None, text: str) -> bool:
    """Does the text contain words that support this loss type? (Used to accept an LLM classification.)"""
    rx = dict(_LOSS_KEYWORDS).get(loss_type or "")
    return bool(rx and rx.search(text or ""))


_INTENT_PREAMBLE = re.compile(
    r"^\s*((hi|hello|hey)\b[,!.\s]*)?((i|we)\s*(want|need|would like|'d like|wish|have|am trying|'m trying)\s*to\s*)?"
    r"(report|file|make|open|start|submit|lodge)\s+(a|an|my|the)?\s*(new\s+)?(insurance\s+)?"
    r"(claim|fnol|first notice of loss|accident|loss|incident)?\b[\s,.:;-]*", re.I)
_NON_CONTENT = {"a", "an", "the", "my", "i", "me", "we", "to", "for", "on", "of", "about", "regarding", "claim",
                "claims", "accident", "loss", "incident", "report", "file", "new", "please", "want", "need",
                "policy", "insurance", "it", "this", "that", "help", "with", "fnol", "and", "just", "one"}


def is_substantive_description(desc: str | None) -> bool:
    """A real account of what happened, not just the request to file ('I want to report an accident')."""
    if not desc:
        return False
    rest = _INTENT_PREAMBLE.sub("", desc, count=1)
    rest = re.sub(r"P-[A-Z]{2}-[A-Z]{2}-\d{5}", " ", rest, flags=re.I).strip(" .,!-")
    content = [w for w in re.findall(r"[a-z][a-z'-]*", rest.lower()) if w not in _NON_CONTENT]
    return len(rest) >= 10 and len(content) >= 2


# ------------------------------------------------------------------------------- cancel / corrections
_CANCEL = re.compile(
    r"^\s*(please\s+)?(cancel|stop|abort|quit|exit|never\s*mind|nevermind|forget (it|about it))\b|"
    r"\b(cancel|stop|abort|scrap|discard)\s+(it|this|that|the|my)(\s+(claim|report|fnol|filing|request))?\b|"
    r"\b(don'?t|do not)\s+(want|need)\s+to\s+(file|report|submit|continue)\b", re.I)
_CORRECTION = re.compile(r"\b(actually|correction|change|changed|wrong|instead|i meant|should be|not\s+\w+\s*,|"
                         r"update|fix|mistake|typo)\b", re.I)


def is_cancel(text: str) -> bool:
    return bool(_CANCEL.search(text))


def has_correction_cue(text: str) -> bool:
    return bool(_CORRECTION.search(text))


# ------------------------------------------------------------------------------------------- location
_IDS = re.compile(r"\bP-[A-Z]{2}-[A-Z]{2}-\d{5}\b|\bFNOL-[A-Za-z0-9-]+\b", re.I)


def strip_ids(text: str) -> str:
    """Remove policy/FNOL ids so their letter codes ('P-CA-AU-…') can't be mistaken for a state."""
    return _IDS.sub(" ", text or "")


_STATE_ALT = "|".join(re.escape(n) for n in sorted(US_STATES.values(), key=len, reverse=True))
_CITY_STATE = re.compile(r"([A-Z][A-Za-z.'-]*(?:\s+[A-Z][A-Za-z.'-]*){0,3}),\s*((?i:" + _STATE_ALT + r")|[A-Z]{2})\b"
                         r"\.?(?:,?\s+(\d{5})(?:-\d{4})?)?")


def find_city_state(text: str) -> dict | None:
    """'... in San Jose, CA 95112' -> {'city': 'San Jose', 'state': 'CA', 'zip': '95112'} (fallback parser)."""
    for m in _CITY_STATE.finditer(strip_ids(text)):
        state = normalize_state(m[2])
        if state:
            city = re.sub(r"^(?:In|At|Near|On|From|Happened In)\s+", "", m[1].strip())
            return {"city": city, "state": state, "zip": m[3]}
    return None
