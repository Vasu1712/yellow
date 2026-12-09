"""Phase 1 exit criteria: the index is complete, retrieval is edition-safe, tables are intact, the trace is honest.
Integration tests: need Qdrant with the index built (uv run python -m app.rag.ingest)."""
from __future__ import annotations

import pytest

from app import config
from app.contract import start_trace

retrieve_mod = pytest.importorskip("app.rag.retrieve")
from app.rag.retrieve import client, retrieve  # noqa: E402

try:
    client().get_collection(config.QDRANT_COLLECTION)
except Exception as e:  # noqa: BLE001
    pytest.skip(f"Qdrant index not available: {e}", allow_module_level=True)

CURRENT_FORMS = [(s, p) for s in config.STATES for p in config.PRODUCTS]


def test_index_has_every_page_of_every_pdf():
    c = client()
    assert c.count(config.QDRANT_COLLECTION, exact=True).count == 24 * 7
    for pdf in sorted(config.POLICY_DIR.glob("*.pdf")):
        n = c.count(config.QDRANT_COLLECTION, exact=True,
                    count_filter=retrieve_mod.to_qdrant_filter({"file_name": pdf.name})).count
        assert n == 7, pdf.name


def test_default_deductible_query_is_current_edition_page_4_with_intact_table():
    hits = retrieve("What is the standard collision deductible?", {"state": "CA", "product": "Auto"})
    assert hits and all(h["year"] == 2026 and h["file_name"] == "CA_Auto_2026.pdf" for h in hits)
    top = hits[0]
    assert top["page"] == 4
    assert "| Collision" in top["text"] and "$500" in top["text"]
    assert "| Full Glass (windshield repair or replacement) | $0" in top["text"].replace("  ", "")


@pytest.mark.parametrize("query", [
    "collision deductible", "rental car reimbursement per day", "mold sublimit", "jewelry theft limit",
    "retained limit umbrella", "how many days do I have to report a loss", "water back-up coverage",
])
def test_no_2022_chunks_unless_explicitly_requested(query):
    for flt in ({}, {"state": "TX"}, {"product": "Auto"}):
        hits = retrieve(query, flt, top_k=10)
        assert hits and all(h["year"] == 2026 for h in hits), (query, flt)


def test_explicit_2022_filter_returns_the_superseded_form():
    hits = retrieve("standard collision deductible", {"year": 2022, "state": "CA", "product": "Auto"})
    assert hits and all(h["file_name"] == "CA_Auto_2022.pdf" for h in hits)
    assert hits[0]["page"] == 4 and "$250" in hits[0]["text"]


def test_trace_records_the_exact_normalized_filter():
    trace = start_trace()
    retrieve("rental reimbursement", {"state": "CA", "product": "Auto"})
    assert len(trace) == 1 and trace[0].name == "retrieve" and trace[0].status == "ok"
    assert trace[0].args["filters"] == {"state": "CA", "product": "Auto", "year": 2026, "is_current": True}
    assert isinstance(trace[0].result, list) and trace[0].result[0]["file_name"] == "CA_Auto_2026.pdf"


def test_unknown_filter_fields_and_values_are_rejected():
    with pytest.raises(ValueError):
        retrieve("x", {"colour": "red"})
    with pytest.raises(ValueError):
        retrieve("x", {"state": "FL"})


def test_umbrella_table_wrapped_cell_is_rejoined():
    hits = retrieve("minimum underlying auto liability", {"state": "TX", "product": "Umbrella"})
    p4 = next(h for h in hits if h["page"] == 4)
    assert "(BI per person / per accident, $000)" in p4["text"] and "250/500" in p4["text"]


TOPICS = {  # (product, query) -> expected page
    ("Auto", "standard deductibles table"): 4,
    ("Auto", "rental car reimbursement per day"): 5,
    ("Auto", "towing distance roadside assistance"): 5,
    ("Auto", "rideshare transportation network company exclusion"): 6,
    ("Homeowners", "windstorm or hail deductible"): 4,
    ("Homeowners", "water back-up and sump discharge limit"): 5,
    ("Homeowners", "fungi mold wet or dry rot"): 6,
    ("Homeowners", "additional living expense months"): 5,
    ("Renters", "jewelry watches furs theft limit"): 5,
    ("Renters", "roomers or boarders"): 6,
    ("Umbrella", "retained limit self-insured retention"): 4,
    ("Umbrella", "business pursuits exclusion"): 6,
    ("Auto", "how many days to give notice of a loss"): 7,
    ("Renters", "loss of use limit percentage of coverage C"): 5,
}


@pytest.mark.parametrize("state", config.STATES)
@pytest.mark.parametrize("product,query", list(TOPICS))
def test_top1_page_accuracy(state, product, query):
    hits = retrieve(query, {"state": state, "product": product})
    assert hits[0]["page"] == TOPICS[(product, query)], [(h["page"], h["score"]) for h in hits]
