"""Build the policy index.   uv run python -m app.rag.ingest

* Docling parses each PDF (text layer, no OCR) with TableFormer on, so the page-4 deductible tables come
  out as intact Markdown tables (including wrapped cells).
* One chunk per page. Every PDF is the same 7-page layout and each page is one section, so a page is the
  natural boundary: a table is never split, and a citation's page number is exact by construction.
* Payload per point: file_name, state, product, year, is_current, page, section (+ form metadata).
  Metadata is derived from the file name AND from the document's own declarations; mismatches are logged.
* Idempotent: the collection is recreated and point ids are uuid5(file_name, page).
"""
from __future__ import annotations

import logging
import re
import sys
import time
import uuid
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from qdrant_client import QdrantClient, models

from app import config
from app.rag.embeddings import DENSE, SPARSE, dense_dim, embed_passages

log = logging.getLogger("ingest")

POLICY_DIR = config.POLICY_DIR
PAGES_PER_PDF = 7
STATE_CODES = {v: k for k, v in config.STATE_NAMES.items()}

FILENAME_RE = re.compile(r"^(?P<state>[A-Z]{2})_(?P<product>[A-Za-z]+)_(?P<year>\d{4})\.pdf$")
TITLE_RE = re.compile(r"(?P<state>California|Texas|New York)\s+(?P<product>Auto|Homeowners|Renters|Umbrella)\s+Policy")
FORM_RE = re.compile(r"Policy Form:\s*(?P<form>[A-Z]{2}-[A-Z]+-\d{2})\s+Edition:\s*(?P<year>\d{4})\s+"
                     r"Governing State:\s*(?P<state>California|Texas|New York)")
DATES_RE = re.compile(r"Form effective:\s*(\d{2}/\d{2}/\d{4})\s+Form expires:\s*(\d{2}/\d{2}/\d{4})")
SUPERSEDED_RE = re.compile(r"SUPERSEDED by form\s+([A-Z]{2}-[A-Z]+-\d{2})")


def _iso(us_date: str) -> str:
    return datetime.strptime(us_date, "%m/%d/%Y").date().isoformat()


def _converter():
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = False  # the PDFs have a text layer; OCR would only add latency and noise
    opts.do_table_structure = True
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def parse_pdf(conv, path: Path) -> list[dict]:
    """Return one chunk dict per page of `path`."""
    from docling_core.types.doc import DocItemLabel, TableItem

    doc = conv.convert(path).document
    bodies: dict[int, list[str]] = defaultdict(list)
    headings: dict[int, list[str]] = defaultdict(list)
    for item, _level in doc.iterate_items():  # body layer only: running headers/footers are excluded
        if not getattr(item, "prov", None):
            continue
        page = item.prov[0].page_no
        if isinstance(item, TableItem):
            bodies[page].append(item.export_to_markdown(doc=doc))
        elif item.label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE):
            headings[page].append(item.text)
            bodies[page].append(f"## {item.text}")
        elif getattr(item, "text", "").strip():
            bodies[page].append(item.text)

    meta = _document_metadata(path, "\n".join(bodies.get(1, [])))
    chunks = []
    for page in range(1, len(doc.pages) + 1):
        # The first page also carries the document title ("Meridian Mutual ... Policy"); skip it as a section name.
        heads = [h for h in headings.get(page, []) if "Meridian Mutual" not in h]
        section = heads[0] if heads else ""
        body = "\n\n".join(bodies.get(page, [])).strip()
        chunks.append({
            "chunk_id": f"{path.stem}-p{page}",
            "file_name": path.name,
            "state": meta["state"],
            "product": meta["product"],
            "year": meta["year"],
            "is_current": meta["year"] == config.CURRENT_EDITION_YEAR,
            "page": page,
            "section": section,
            "subsections": heads[1:],
            "form_id": meta["form_id"],
            "form_effective": meta["form_effective"],
            "form_expires": meta["form_expires"],
            "superseded_by": meta["superseded_by"],
            "text": body,
        })
    return chunks


def _document_metadata(path: Path, page1: str) -> dict:
    m = FILENAME_RE.match(path.name)
    if not m:
        raise ValueError(f"unexpected policy file name: {path.name}")
    from_name = {"state": m["state"], "product": m["product"], "year": int(m["year"])}

    form = FORM_RE.search(page1)
    title = TITLE_RE.search(page1)
    dates = DATES_RE.search(page1)
    superseded = SUPERSEDED_RE.search(page1)
    from_doc = {
        "state": STATE_CODES.get(form["state"]) if form else None,
        "product": title["product"] if title else None,
        "year": int(form["year"]) if form else None,
    }
    for key, doc_value in from_doc.items():
        if doc_value is None:
            log.warning("%s: could not read %s from the document; using the file name (%s)",
                        path.name, key, from_name[key])
        elif doc_value != from_name[key]:
            # The document is what governs coverage, so its own declaration wins over the file name.
            log.error("%s: METADATA MISMATCH for %s: file name says %r, document says %r (using document)",
                      path.name, key, from_name[key], doc_value)
    meta = {k: from_doc[k] if from_doc[k] is not None else from_name[k] for k in from_name}
    meta.update(
        form_id=form["form"] if form else None,
        form_effective=_iso(dates[1]) if dates else None,
        form_expires=_iso(dates[2]) if dates else None,
        superseded_by=superseded[1] if superseded else None,
    )
    if meta["year"] != config.CURRENT_EDITION_YEAR and not meta["superseded_by"]:
        log.warning("%s: non-current edition without a SUPERSEDED notice", path.name)
    return meta


def embedding_text(chunk: dict) -> str:
    """Text that gets embedded: a short context header + the page body, so 'California auto rental'
    style queries match even though the body itself rarely repeats the state or product."""
    head = (f"{config.STATE_NAMES[chunk['state']]} {chunk['product']} Policy | Form {chunk['form_id']} | "
            f"Edition {chunk['year']} | Page {chunk['page']} | {chunk['section']}")
    return f"{head}\n\n{chunk['text']}"


def point_id(chunk: dict) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"meridian-policy/{chunk['file_name']}#page={chunk['page']}"))


def build_collection(client: QdrantClient, chunks: list[dict]) -> None:
    name = config.QDRANT_COLLECTION
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=dense_dim(), distance=models.Distance.COSINE)},
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    for field, schema in (("year", models.PayloadSchemaType.INTEGER),
                          ("state", models.PayloadSchemaType.KEYWORD),
                          ("product", models.PayloadSchemaType.KEYWORD),
                          ("file_name", models.PayloadSchemaType.KEYWORD),
                          ("is_current", models.PayloadSchemaType.BOOL),
                          ("page", models.PayloadSchemaType.INTEGER)):
        client.create_payload_index(name, field_name=field, field_schema=schema)

    dense, sparse = embed_passages([embedding_text(c) for c in chunks])
    client.upsert(name, wait=True, points=[
        models.PointStruct(id=point_id(c), vector={DENSE: d, SPARSE: s}, payload=c)
        for c, d, s in zip(chunks, dense, sparse)
    ])


def run(policy_dir: Path = POLICY_DIR) -> list[dict]:
    pdfs = sorted(policy_dir.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"no policy PDFs found in {policy_dir}")
    log.info("found %d policy PDFs in %s", len(pdfs), policy_dir)

    t0 = time.time()
    conv = _converter()
    chunks: list[dict] = []
    for path in pdfs:
        t = time.time()
        pages = parse_pdf(conv, path)
        if len(pages) != PAGES_PER_PDF:
            log.warning("%s: expected %d pages, got %d", path.name, PAGES_PER_PDF, len(pages))
        empty = [c["page"] for c in pages if not c["text"]]
        if empty:
            log.warning("%s: empty pages %s", path.name, empty)
        log.info("parsed %-24s %d pages  %.1fs", path.name, len(pages), time.time() - t)
        chunks.extend(pages)
    log.info("parsed %d PDFs -> %d page chunks in %.1fs", len(pdfs), len(chunks), time.time() - t0)

    client = QdrantClient(url=config.QDRANT_URL, timeout=60)
    build_collection(client, chunks)
    count = client.count(config.QDRANT_COLLECTION, exact=True).count
    log.info("indexed %d points into %s at %s", count, config.QDRANT_COLLECTION, config.QDRANT_URL)
    if count != len(chunks):
        raise SystemExit(f"index has {count} points, expected {len(chunks)}")
    return chunks


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        stream=sys.stdout)
    for noisy in ("docling", "docling_core", "httpx", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    run()


if __name__ == "__main__":
    main()
