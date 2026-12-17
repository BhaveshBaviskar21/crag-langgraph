
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from langchain_core.documents import Document

__all__ = [
    "Document",
    "BaseVectorRetriever",
    "BaseWebSearch",
    "BaseDocumentEvaluator",
]


class BaseVectorRetriever(ABC):
    """Contract for an internal knowledge-base / vector database retriever."""

    @abstractmethod
    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        """Return the top-k most relevant chunks for the query."""

    @abstractmethod
    def ingest_documents(self, data_dir: str) -> int:
        """Load, chunk, embed and persist local files. Returns chunks ingested."""


class BaseWebSearch(ABC):
    """Contract for an external / real-time web search provider."""

    @abstractmethod
    def search(self, query: str, max_results: int = 3) -> List[Document]:
        """Return web results converted to `Document` objects."""


class BaseDocumentEvaluator(ABC):
    """Contract for LLM-backed grading, query rewriting and answer generation."""

    @abstractmethod
    def grade_relevance(self, query: str, document: str) -> bool:
        """Return True if the document helps answer the query."""

    @abstractmethod
    def rewrite_query(self, query: str) -> str:
        """Rewrite a query into a web-search-optimized query."""

    @abstractmethod
    def generate_answer(self, query: str, contexts: List[str]) -> str:
        """Synthesize a grounded answer from the supplied contexts."""
