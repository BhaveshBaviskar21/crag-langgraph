"""
Run the real FastAPI app with offline fakes, so you can test end-to-end
without OpenAI, Tavily or Chroma.

    python scripts/offline_server.py            # serves on http://localhost:8080

The LangGraph workflow, API routes and SSE streaming are the real code; only the
three external services are swapped:
  * retriever  - keyword-overlap search over the .txt files in ./data
  * evaluator  - "relevant" if the chunk shares enough words with the question
  * web search - returns a canned result that echoes the query
"""
from __future__ import annotations

import logging
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, List, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: E402

from app.api import main as api_main  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.core.interfaces import (  # noqa: E402
    BaseDocumentEvaluator,
    BaseVectorRetriever,
    BaseWebSearch,
    Document,
)
from app.services.vector_store import load_documents  # noqa: E402
from app.workflow.engine import CRAGWorkflow  # noqa: E402

_STOPWORDS = {
    "the", "a", "an", "is", "are", "of", "to", "and", "or", "in", "on", "for", "what",
    "how", "does", "do", "with", "it", "this", "that", "be", "by", "as", "at", "which",
    "who", "why", "when", "can", "i", "you", "me", "about", "tell", "explain",
}


def _words(text: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if w not in _STOPWORDS}


class KeywordRetriever(BaseVectorRetriever):
    def __init__(self, settings: Settings) -> None:
        self._chunks: List[Document] = []
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
        )

    def ingest_documents(self, data_dir: str) -> int:
        chunks = self._splitter.split_documents(load_documents(data_dir))
        self._chunks.extend(chunks)
        return len(chunks)

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        q = _words(query)
        scored = sorted(self._chunks, key=lambda d: len(q & _words(d.page_content)), reverse=True)
        return scored[:k]


class KeywordEvaluator(BaseDocumentEvaluator):
    def grade_relevance(self, query: str, document: str) -> bool:
        q = _words(query)
        return bool(q) and len(q & _words(document)) / len(q) >= 0.5

    def rewrite_query(self, query: str) -> str:
        return " ".join(sorted(_words(query))) or query

    def generate_answer(self, query: str, contexts: List[str]) -> str:
        if not contexts:
            return "[offline] No context available to answer this question."
        snippet = contexts[0].strip().replace("\n", " ")[:300]
        return f"[offline] Based on {len(contexts)} context chunk(s): {snippet}"


class CannedWebSearch(BaseWebSearch):
    def search(self, query: str, max_results: int = 3) -> List[Document]:
        return [
            Document(
                page_content=f"(fake web result) Information found online about: {query}",
                metadata={"source": "https://example.com/fake", "origin": "web_search"},
            )
        ]


@asynccontextmanager
async def offline_lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = Settings(openai_api_key="offline", tavily_api_key="offline")
    logging.basicConfig(level=settings.log_level)
    retriever = KeywordRetriever(settings)
    api_main.registry.settings = settings
    api_main.registry.retriever = retriever
    api_main.registry.workflow = CRAGWorkflow(
        retriever=retriever,
        web_search=CannedWebSearch(),
        evaluator=KeywordEvaluator(),
        settings=settings,
    )
    logging.getLogger(__name__).info("OFFLINE CRAG service ready (fake LLM/search/vector store)")
    yield


api_main.app.router.lifespan_context = offline_lifespan

if __name__ == "__main__":
    import os

    os.chdir(ROOT)  # so data_dir="data" resolves
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8080
    uvicorn.run(api_main.app, host="127.0.0.1", port=port)
