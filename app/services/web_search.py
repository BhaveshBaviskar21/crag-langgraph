
from __future__ import annotations

import logging
from typing import Any, Dict, List

import httpx

from app.core.interfaces import BaseWebSearch, Document

logger = logging.getLogger(__name__)


class TavilyWebSearch(BaseWebSearch):
    """Web search backed by the Tavily Search API."""

    _ENDPOINT = "https://api.tavily.com/search"

    def __init__(self, api_key: str, timeout_seconds: float = 15.0) -> None:
        if not api_key:
            logger.warning("TavilyWebSearch created without an API key; calls will fail.")
        self._api_key = api_key
        self._timeout_seconds = timeout_seconds

    def search(self, query: str, max_results: int = 3) -> List[Document]:
        payload: Dict[str, Any] = {
            "query": query,
            "max_results": max_results,
            "search_depth": "advanced",
            "include_answer": False,
            "include_raw_content": False,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}

        with httpx.Client(timeout=self._timeout_seconds) as client:
            response = client.post(self._ENDPOINT, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

        documents: List[Document] = []
        for item in data.get("results", []):
            content = (item.get("content") or "").strip()
            if not content:
                continue
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": item.get("url", ""),
                        "title": item.get("title", ""),
                        "relevance_score": item.get("score", 0.0),
                        "origin": "web_search",
                    },
                )
            )

        logger.info("Tavily returned %d usable results for: %s", len(documents), query)
        return documents
