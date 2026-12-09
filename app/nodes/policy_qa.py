"""Policy Q&A node (route "rag", or "clarify" when the governing form is ambiguous).

1. Resolve which form(s) to search: state + product from the message, a policy number, the previous question
   (follow-ups), or the customer's own policies. Still ambiguous -> clarify, WITHOUT calling retrieve.
2. Edition: 2026 unless the user explicitly asks for 2022. Enforced as a Qdrant payload filter, not a prompt.
3. retrieve() per target (traced, filters visible), then one grounded LLM answer over numbered excerpts.
4. Every number in the answer must appear in the retrieved text; otherwise retry once, then fall back to quoting
   the most relevant excerpt.
5. Citations are built from the metadata of the excerpts the answer used, never from model output.
"""
from __future__ import annotations

import itertools
import logging
import re

from pydantic import BaseModel, Field

from app import config
from app.contract import Citation
from app.llm import LLM, LLMError
from app.nodes import NodeResult, usd
from app.rag.retrieve import edition_filters, retrieve
from app.router import Route
from app.tools.claims import get_customer_policies

log = logging.getLogger("policy_qa")
MAX_TARGETS = 4
EXTRACTIVE_PREFIX = "Here is the most relevant part of"  # marks the no-LLM / ungrounded fallback answer


class Answer(BaseModel):
    # Field order matters with constrained decoding: the model first copies its evidence, then answers, and only
    # then decides `found`. (With `found` first, a 7B model commits to a verdict before reading.)
    evidence: str = Field(description="Copy word for word the sentence(s) or table row(s) from the excerpts that "
                                      "answer the question. Empty string if none do.")
    answer: str = Field(description="1-3 sentences answering the question using only the evidence")
    sources: list[int] = Field(default_factory=list, description="the [n] numbers of the excerpts the evidence comes from")
    found: bool = Field(description="true if the evidence answers the question")


ANSWER_SYSTEM = """You answer questions about Meridian Mutual insurance policy forms using ONLY the numbered policy excerpts provided.
Rules:
- Every fact must come from the excerpts. Never use outside knowledge or assumptions.
- Copy dollar amounts, percentages, day counts, mile limits and other figures exactly as written in the excerpts.
- Answer only what was asked; do not list unrelated table rows or other coverages.
- Name the policy form you used, e.g. "Under the California Auto policy (2026 edition), ...".
- Deductibles in the excerpts are the form's standard deductibles: call them standard deductibles.
- An exclusion answers a coverage question: if an excerpt says the policy "does not apply to", "does not cover" or
  "excludes" something, or that it is "Excluded", the answer is that it is not covered (found = true).
- Keep the policy's own words for coverage status ("Excluded", "Excluded entirely", "Covered only when ...") and
  keep any form or endorsement number the evidence names (e.g. "Form RS-26").
- Excerpts from different states, products or editions are different policies: keep their figures separate.
- First copy the evidence verbatim, then write the answer from it.
- If no excerpt answers the question, leave evidence empty, set found to false and say the policy excerpts don't address it.
- sources: the [n] numbers of the excerpts the evidence comes from.
Keep the answer to 1-3 sentences."""


class _Policies:
    """The customer's policies, loaded at most once per turn (each load is a traced tool call)."""

    def __init__(self, customer_id: str | None) -> None:
        self.customer_id = customer_id
        self._rows: list[dict] | None = None

    def rows(self) -> list[dict]:
        if self._rows is None:
            self._rows = get_customer_policies(self.customer_id)["policies"] if self.customer_id else []
        return self._rows


async def handle(route: Route, text: str, customer_id: str | None, session: dict, llm: LLM) -> NodeResult:
    question = route.search_query or text
    pols = _Policies(customer_id)
    targets, clarify = resolve_targets(route, session, pols)
    if clarify:
        return clarify
    years = route.years or [config.CURRENT_EDITION_YEAR]
    chunks = gather(question, targets, years)
    memory = {"states": sorted({s for s, _ in targets}), "products": sorted({p for _, p in targets}),
              "years": years, "question": question}
    if not chunks:
        return NodeResult("I couldn't find anything relevant in the policy documents for that question.", "rag",
                          memory=memory)

    answer = None
    try:
        answer = await synthesize(question, chunks, llm)
    except LLMError as e:
        log.warning("answer synthesis unavailable: %s", e)
    if answer is None:  # LLM down or could not stay grounded: quote the best excerpt instead of guessing
        top = chunks[0]
        reply = (f"{EXTRACTIVE_PREFIX} {top['file_name']} (page {top['page']}, {top['section']}):\n\n"
                 f"{_trim(top['text'])}")
        return NodeResult(reply, "rag", citations=[_cite(top)], memory=memory)
    if not answer.found:
        forms = ", ".join(sorted({c["file_name"] for c in chunks}))
        return NodeResult(f"{answer.answer.strip()}\n\n(Searched: {forms}.)", "rag", memory=memory)

    used = select_citations(answer, chunks)
    citations = _dedupe([_cite(c) for c in used])
    reply = answer.answer.strip()
    if len(targets) == 1 and len(years) == 1:  # make sure the reply names the form it came from
        state, product = targets[0]
        names_state = config.STATE_NAMES[state].lower() in reply.lower() or re.search(rf"\b{state}\b", reply)
        if not names_state or product.lower() not in reply.lower():
            reply = f"Per the {config.STATE_NAMES[state]} {product} policy ({years[0]} edition): {reply}"
    reply += "\n\nSource: " + "; ".join(f"{c.source}, p. {c.page}" for c in citations)
    reply += _notes(text, targets, years, pols)
    return NodeResult(reply, "rag", citations=citations, memory=memory)


# --------------------------------------------------------------------------------------- targeting
def resolve_targets(route: Route, session: dict, pols: _Policies) -> tuple[list[tuple[str, str]], NodeResult | None]:
    states, products = list(route.states), list(route.products)
    if route.policy_number:
        if not pols.customer_id:
            return [], _clarify(route, states, products, note="I can't look up a policy number without a signed-in customer.")
        row = next((p for p in pols.rows() if p["policy_number"] == route.policy_number), None)
        if row is None:  # unknown or another customer's policy: same answer
            return [], _clarify(route, states, products, note=f"I couldn't find policy {route.policy_number} on your account.")
        states, products = [row["state"]], [row["product"]]
    last = session.get("last_rag")
    if last and route.is_follow_up:
        states, products = states or last["states"], products or last["products"]
    if not products and len(route.llm_products) == 1 and not route.first_person:
        products = route.llm_products  # topic-implied product ("rental car" -> Auto) for a general question
    if states and products:
        return list(itertools.product(states, products))[:MAX_TARGETS], None

    if pols.customer_id:  # "If the user has a policy in context, you may use it to disambiguate."
        rows = pols.rows()
        pool = [p for p in rows if p["status"] == "Active"] or rows
        matches = [p for p in pool if (not states or p["state"] in states) and (not products or p["product"] in products)]
        pairs = sorted({(p["state"], p["product"]) for p in matches})
        if len(pairs) == 1:
            return pairs, None
        if len(pairs) > 1:
            options = [(s, pr, [p["policy_number"] for p in matches if (p["state"], p["product"]) == (s, pr)])
                       for s, pr in pairs]
            return [], _clarify(route, states, products, options=options)
    return [], _clarify(route, states, products)


def _clarify(route: Route, states: list[str], products: list[str], *, options=None, note: str | None = None) -> NodeResult:
    if options:
        opts = " or ".join(f"your {s} {p} policy ({', '.join(pns)})" for s, p, pns in options)
        msg = f"Which policy is your question about: {opts}?"
    elif not states and not products:
        msg = ("Which state (California, Texas or New York) and which policy type (Auto, Homeowners, Renters or "
               "Umbrella) is your question about?")
    elif not states:
        msg = f"Which state's {' / '.join(products)} policy do you mean: California, Texas or New York?"
    else:
        msg = (f"Which {' / '.join(config.STATE_NAMES[s] for s in states)} policy type do you mean: Auto, Homeowners, "
               "Renters or Umbrella?")
    if note:
        msg = f"{note} {msg}"
    return NodeResult(msg, "clarify", state={"clarify": {"missing": [k for k, v in (("state", states), ("product", products)) if not v]}},
                      pending_clarify={"kind": "policy", "question": route.search_query, "states": states,
                                       "products": products, "years": route.years})


def gather(question: str, targets: list[tuple[str, str]], years: list[int]) -> list[dict]:
    per = 3 if len(targets) * len(years) == 1 else 2
    seen, chunks = set(), []
    for (state, product), year in itertools.product(targets, years):
        for hit in retrieve(question, edition_filters(state=state, product=product, year=year), top_k=per):
            if hit["chunk_id"] not in seen:
                seen.add(hit["chunk_id"])
                chunks.append(hit)
    return chunks


# ------------------------------------------------------------------------------- grounded answering
def _excerpts(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{i}] {c['file_name']} | {config.STATE_NAMES[c['state']]} {c['product']} policy, "
                       f"{c['year']} edition | page {c['page']} | {c['section']}\n{c['text']}"
                       for i, c in enumerate(chunks, 1))


async def synthesize(question: str, chunks: list[dict], llm: LLM) -> Answer | None:
    """Grounded answer, or None when no attempt keeps every figure grounded (caller then quotes the excerpt).
    Figures are a hard check; the evidence-is-a-quote check is soft (it triggers a retry, never a fallback,
    because table rows are legitimately paraphrased)."""
    user = f"Question: {question}\n\nPolicy excerpts:\n\n{_excerpts(chunks)}"
    first = _clean(await llm.structured(Answer, ANSWER_SYSTEM, user, num_predict=500))
    if not first.found or not (problems := _grounding_problems(first, chunks, question)):
        return first
    log.warning("ungrounded answer (%s): %r; retrying", problems, first.answer)
    retry = (f"{user}\n\nYour previous answer was not supported by the excerpts ({problems}). Copy the evidence "
             "verbatim from the excerpts and use only figures that appear in them.")
    second = _clean(await llm.structured(Answer, ANSWER_SYSTEM, retry, num_predict=500))
    for candidate in (second, first):
        if candidate.found and not ungrounded_numbers(_both(candidate), chunks, question):
            return candidate
    if not second.found:
        return second
    log.warning("answer still has ungrounded figures after retry; falling back to an extractive answer")
    return None


_EXCERPT_REF = re.compile(r"\s*\[\d{1,2}\]")


def _clean(answer: Answer) -> Answer:
    """Drop '[1]'-style excerpt labels the model sometimes copies into its text."""
    return answer.model_copy(update={"answer": _EXCERPT_REF.sub("", answer.answer).strip(),
                                     "evidence": _EXCERPT_REF.sub("", answer.evidence).strip()})


def _both(answer: Answer) -> str:
    return f"{answer.answer} {answer.evidence}"


def _grounding_problems(answer: Answer, chunks: list[dict], question: str) -> str:
    problems = []
    if bad := ungrounded_numbers(_both(answer), chunks, question):
        problems.append(f"figures not in the excerpts: {', '.join(bad)}")
    if answer.evidence and not _evidence_in(answer.evidence, chunks):
        problems.append("evidence is not a quote from the excerpts")
    return "; ".join(problems)


_EVIDENCE_STOP = {"the", "a", "an", "of", "on", "in", "is", "are", "to", "for", "and", "or", "by", "with", "this",
                  "that", "it", "be", "as", "at", "under", "per", "from"}


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9$%/]+", (s or "").lower())


def _evidence_in(evidence: str, chunks: list[dict]) -> bool:
    """Is the evidence (essentially) a quote of one excerpt as the model saw it (header + body)? Table rows
    get paraphrased into sentences, so this is a content-word overlap test, not an exact match; the figures
    themselves are checked exactly by ungrounded_numbers()."""
    ev = [w for w in _words(evidence) if len(w) > 1 and w not in _EVIDENCE_STOP]
    if not ev:
        return True
    for c in chunks:
        seen = set(_words(f"{config.STATE_NAMES[c['state']]} {c['product']} policy {c['year']} edition "
                          f"{c['section']} {c['text']}"))
        if sum(w in seen for w in ev) / len(ev) >= 0.7:
            return True
    return False


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _nums(s: str) -> set[str]:
    out = set()
    for tok in _NUM.findall(s or ""):
        t = tok.replace(",", "").rstrip(".")
        if "." in t:
            t = t.rstrip("0").rstrip(".")
        out.add(t.lstrip("0") or "0")
    return out


def ungrounded_numbers(answer: str, chunks: list[dict], question: str) -> list[str]:
    allowed = _nums(" ".join(c["text"] for c in chunks)) | _nums(question)
    allowed |= {str(c["page"]) for c in chunks} | {str(c["year"]) for c in chunks}
    for c in chunks:  # a table that declares its unit as "$000" may be read as thousands: 250/500 -> $250,000
        if "$000" in c["text"]:
            allowed |= {str(int(float(n) * 1000)) for n in _nums(c["text"]) if re.fullmatch(r"\d+(\.\d+)?", n)}
    return sorted(_nums(answer) - allowed)


_TERM = re.compile(r"[a-z][a-z-]{3,}")
_GENERIC = {"policy", "policies", "coverage", "covered", "covers", "california", "texas", "york", "edition", "form",
            "under", "with", "that", "this", "from", "your", "will", "have", "which", "page", "section", "meridian",
            "mutual", "insurance", "company", "auto", "homeowners", "renters", "umbrella", "standard", "excerpts",
            "excerpt", "does", "there", "their", "only", "also", "into", "than"}


def _terms(s: str) -> set[str]:
    return {t for t in _TERM.findall((s or "").lower()) if t not in _GENERIC}


def select_citations(answer: Answer, chunks: list[dict]) -> list[dict]:
    """Keep the excerpts the answer actually relies on: those it lists, re-scored by overlap with the quoted
    evidence and the answer's figures/terms, so a page that was merely retrieved (or listed by habit) is not cited."""
    listed = [chunks[i - 1] for i in dict.fromkeys(answer.sources) if 1 <= i <= len(chunks)]
    pool = listed or chunks
    basis = f"{answer.evidence} {answer.answer}"
    a_nums, a_terms = _nums(basis), _terms(basis)
    scored = [(3 * len(a_nums & _nums(c["text"])) + len(a_terms & _terms(c["text"])), c) for c in pool]
    best = max(s for s, _ in scored)
    if best == 0:
        return pool[:1]
    return [c for s, c in scored if s >= 0.6 * best]


def _cite(c: dict) -> Citation:
    return Citation(source=c["file_name"], page=c["page"], section=c.get("section") or None, chunk_id=c["chunk_id"])


def _dedupe(cites: list[Citation]) -> list[Citation]:
    seen, out = set(), []
    for c in cites:
        if (c.source, c.page) not in seen:
            seen.add((c.source, c.page))
            out.append(c)
    return out


def _trim(text: str, limit: int = 700) -> str:
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " ..."


def _notes(text: str, targets: list[tuple[str, str]], years: list[int], pols: _Policies) -> str:
    notes = []
    if any(y != config.CURRENT_EDITION_YEAR for y in years):
        notes.append(f"Note: the 2022 edition is superseded; current policies are governed by the "
                     f"{config.CURRENT_EDITION_YEAR} edition. It is shown only because you asked about it.")
    if pols.customer_id and re.search(r"\bdeductibles?\b", text, re.I):
        for p in pols.rows():
            if (p["state"], p["product"]) in targets and p["status"] == "Active" and p["elected_deductible"] is not None:
                notes.append(f"Your elected deductible on policy {p['policy_number']} is {usd(p['elected_deductible'])} "
                             "(from your account); the amount on your Declarations Page is the one that applies to you.")
    if pols.customer_id and pols._rows is not None:
        for p in pols.rows():
            if (p["state"], p["product"]) in targets and p["status"] != "Active" and not any(
                    q["status"] == "Active" and (q["state"], q["product"]) == (p["state"], p["product"]) for q in pols.rows()):
                notes.append(f"Note: your policy {p['policy_number']} is {p['status'].lower()}.")
    return ("\n\n" + "\n".join(notes)) if notes else ""
