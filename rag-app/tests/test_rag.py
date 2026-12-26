import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from rag import config
from rag.api import create_app
from rag.chunking import HARD_WORDS, chunk_pages
from rag.embeddings import bm25_query, terms
from rag.generate import NOT_FOUND, build_messages, check_answer
from rag.store import MODES, Store

WORDS = "company record policy officer review board report branch client notice office audit form letter".split()


def filler(lines, seed):
    """Body text whose lines differ, so it is not mistaken for a running header."""
    return "".join(" ".join(WORDS[(seed * 31 + i * 7 + j * (i + 2)) % len(WORDS)] for j in range(13)) + "\n"
                   for i in range(lines))


def page(number, body):
    return f"Circular as on March 1, 2026\n{body}\n\n          Page {number} of 6\n"


PAGES = [
    page(1, "TABLE OF CONTENTS\n1. Payouts ........ 2"),
    page(2, "1. Redemption payouts\n\n1.1. Proceeds shall reach the investor within 3 working days.\n" + filler(14, 1)),
    page(3, "1.2. The payout rule continues on this page.\n" + filler(14, 2)),
    page(4, "2. Complaint handling\n\n2.1. Complaints shall be resolved within 21 calendar days.\n" + filler(6, 3)),
    page(5, "ANNEXURE A: FORMATS\n\n" + filler(8, 4)),
    page(6, filler(8, 5)),
]


class FakeEmbedder:
    """Hashes words into a small vector, so the tests need no model files."""

    def _one(self, text):
        v = np.full(64, 1e-3, dtype=np.float32)
        for i in bm25_query(text)[0]:
            v[i % 64] += 1
        return v / np.linalg.norm(v)

    def documents(self, texts):
        return np.stack([self._one(t) for t in texts])

    query = _one


class FakeGenerator:
    def stream(self, question, hits):
        yield "Within 3 working "
        yield "days [1]."

    def answer(self, question, hits):
        return "".join(self.stream(question, hits))


@pytest.fixture(scope="module")
def store():
    fake = FakeEmbedder()
    s = Store(QdrantClient(":memory:"), {"nomic": fake, "minilm": fake})
    chunks = chunk_pages("mf", PAGES) + chunk_pages("rta", [PAGES[3]] * 1)
    vectors = fake.documents([c.text for c in chunks])
    s.rebuild(chunks, {"nomic": vectors, "minilm": vectors})
    return s


@pytest.fixture
def client(store):
    with TestClient(create_app(store, FakeGenerator())) as c:
        yield c


def test_chunks_drop_contents_and_page_furniture():
    text = " ".join(c.text for c in chunk_pages("mf", PAGES))
    assert "TABLE OF CONTENTS" not in text and "Page 2 of 6" not in text and "Circular as on" not in text


def test_chunks_keep_pages_sections_and_size():
    chunks = chunk_pages("mf", PAGES)
    assert all(len(c.text.split()) <= HARD_WORDS for c in chunks)
    payout = next(c for c in chunks if "within 3 working days" in c.text)
    assert payout.page_start == 2 and payout.section == "1 Redemption payouts"
    assert next(c for c in chunks if "21 calendar days" in c.text).page_end == 4
    assert chunks[-1].section == "ANNEXURE A: FORMATS"


def test_every_word_survives_chunking():
    chunks = " ".join(c.text for c in chunk_pages("mf", PAGES))
    assert "The payout rule continues on this page." in chunks and "2.1. Complaints" in chunks


def test_terms_normalise_plurals_and_keep_decimals():
    assert terms("The policies cap fees at 2.5 days") == ["policy", "cap", "fee", "2.5", "day"]


@pytest.mark.parametrize("mode", MODES)
def test_each_retriever_finds_the_clause(store, mode):
    hits = store.search("complaints resolved within how many calendar days", 2, mode)
    assert "21 calendar days" in hits[0]["text"]


def test_document_filter(store):
    assert {h["doc"] for h in store.search("complaints", 5, doc="rta")} == {"rta"}


def test_unknown_retriever_is_rejected(store):
    with pytest.raises(ValueError):
        store.search("x", mode="magic")


HITS = [{"doc": "mf", "page_start": 2, "section": "1 Payouts", "text": "within 3 working days"},
        {"doc": "mf", "page_start": 9, "section": "", "text": "a cap of 1,51,000 rupees"}]


def test_prompt_numbers_the_passages():
    user = build_messages("How long?", HITS)[1]["content"]
    assert "[1] Master Circular for Mutual Funds, page 2" in user and user.endswith("Question: How long?")


def test_check_accepts_supported_answer():
    assert check_answer("It takes 3 days [1] and costs 1,51,000 [2].", HITS) == {
        "found": True, "citations": [1, 2], "invalid_citations": [], "unsupported_numbers": []}


def test_check_flags_bad_citation_and_unsupported_number():
    result = check_answer("It takes 7 days [1][5].", HITS)
    assert result["invalid_citations"] == [5] and result["unsupported_numbers"] == ["7"]


def test_check_recognises_refusal():
    assert check_answer(NOT_FOUND, HITS)["found"] is False


def test_ask_returns_answer_citations_and_links(client):
    body = client.post("/ask", json={"question": "When is redemption paid?", "top_k": 2}).json()
    assert body["check"]["citations"] == [1] and len(body["passages"]) == 2
    assert body["passages"][0]["url"].startswith("https://www.sebi.gov.in/") and "#page=" in body["passages"][0]["url"]


def test_stream_sends_passages_text_then_check(client):
    lines = [json.loads(l) for l in client.post("/ask/stream", json={"question": "When paid?"}).text.splitlines()]
    assert "passages" in lines[0] and "check" in lines[-1]
    assert "".join(l.get("text", "") for l in lines) == "Within 3 working days [1]."


def test_bad_input_is_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "valid?", "doc": "nope"}).status_code == 422


def test_health_reports_index_size(client, store):
    assert client.get("/health").json()["chunks"] == store.client.count(config.COLLECTION).count
