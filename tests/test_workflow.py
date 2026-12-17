"""Tests for the LangGraph CRAG workflow and SSE API, using in-memory fakes."""
from __future__ import annotations

import asyncio
import json
from typing import Dict, List

import pytest
from fastapi.testclient import TestClient

from app.api import main as api_main
from app.core.config import Settings
from app.core.interfaces import BaseDocumentEvaluator, BaseVectorRetriever, BaseWebSearch, Document
from app.workflow.engine import CRAGWorkflow


class FakeRetriever(BaseVectorRetriever):
    def __init__(self, docs: List[Document]) -> None:
        self._docs = docs

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        return self._docs

    def ingest_documents(self, data_dir: str) -> int:
        return len(self._docs)


class FakeWebSearch(BaseWebSearch):
    def search(self, query: str, max_results: int = 3) -> List[Document]:
        return [Document(page_content=f"web result for {query}", metadata={"source": "web"})]


class FakeEvaluator(BaseDocumentEvaluator):
    def __init__(self, relevance: Dict[str, bool]) -> None:
        self._relevance = relevance

    def grade_relevance(self, query: str, document: str) -> bool:
        return self._relevance.get(document, False)

    def rewrite_query(self, query: str) -> str:
        return f"optimized[{query}]"

    def generate_answer(self, query: str, contexts: List[str]) -> str:
        return f"ANSWER({query}|{len(contexts)})"


def _workflow(docs: List[Document], relevance: Dict[str, bool]) -> CRAGWorkflow:
    return CRAGWorkflow(
        retriever=FakeRetriever(docs),
        web_search=FakeWebSearch(),
        evaluator=FakeEvaluator(relevance),
        settings=Settings(openai_api_key="x", tavily_api_key="x"),
    )


KB_DOC = Document(page_content="kb chunk", metadata={"source": "kb"})
KB_DOC_2 = Document(page_content="other chunk", metadata={"source": "kb"})


def test_relevant_docs_skip_web_search() -> None:
    wf = _workflow([KB_DOC, KB_DOC_2], {"kb chunk": True})
    state = wf.run("What is CRAG?")

    assert state["trace"] == ["retrieve", "grade_documents", "generate"]
    assert state["web_search_needed"] is False
    assert [d.page_content for d in state["documents"]] == ["kb chunk"]
    assert state["generation"] == "ANSWER(What is CRAG?|1)"


def test_no_relevant_docs_falls_back_to_web_search() -> None:
    wf = _workflow([KB_DOC], {})
    state = wf.run("Mars news?")

    assert state["trace"] == [
        "retrieve",
        "grade_documents",
        "rewrite_query",
        "web_search",
        "generate",
    ]
    assert state["web_search_needed"] is True
    assert state["question"] == "optimized[Mars news?]"
    assert state["original_question"] == "Mars news?"
    assert state["documents"][0].page_content.startswith("web result for")
    # Final answer must target the ORIGINAL question, not the rewrite.
    assert state["generation"] == "ANSWER(Mars news?|1)"


def test_empty_retrieval_also_triggers_fallback() -> None:
    state = _workflow([], {}).run("anything")
    assert state["web_search_needed"] is True
    assert "web_search" in state["trace"]


def test_astream_yields_nodes_in_order() -> None:
    wf = _workflow([KB_DOC], {})

    async def collect() -> List[str]:
        return [name async for name, _ in wf.astream("q")]

    assert asyncio.run(collect()) == [
        "retrieve",
        "grade_documents",
        "rewrite_query",
        "web_search",
        "generate",
    ]


def _parse_sse(body: str) -> List[Dict[str, object]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines())
        events.append({"event": lines["event"], "data": json.loads(lines["data"])})
    return events


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    wf = _workflow([KB_DOC], {})
    monkeypatch.setattr(api_main.registry, "workflow", wf, raising=False)
    monkeypatch.setattr(api_main.registry, "retriever", FakeRetriever([KB_DOC]), raising=False)
    # Skip lifespan (it would build real OpenAI/Chroma clients).
    return TestClient(api_main.app)


def test_stream_endpoint_emits_sse_per_node(client: TestClient) -> None:
    response = client.post("/stream-rag", json={"question": "Mars news?"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(response.text)
    assert [e["event"] for e in events] == [
        "retrieve",
        "grade_documents",
        "rewrite_query",
        "web_search",
        "generate",
        "done",
    ]
    generate = events[4]["data"]
    assert generate["generation"] == "ANSWER(Mars news?|1)"


def test_rag_endpoint_returns_final_answer(client: TestClient) -> None:
    response = client.post("/rag", json={"question": "Mars news?"})
    assert response.status_code == 200
    body = response.json()
    assert body["used_web_search"] is True
    assert body["generation"] == "ANSWER(Mars news?|1)"
    assert body["trace"][-1] == "generate"


def test_rag_rejects_empty_question(client: TestClient) -> None:
    assert client.post("/rag", json={"question": ""}).status_code == 422
