"""
Workflow state schema for the CRAG LangGraph.

LangGraph merges each node's returned dict into this state. Fields without a
reducer are overwritten; `trace` uses `operator.add`, so a node returns just
`{"trace": ["its_name"]}` and the list is appended automatically.
"""
from __future__ import annotations

import operator
from typing import Annotated, List, Optional

from typing_extensions import TypedDict

from app.core.interfaces import Document


class GraphState(TypedDict, total=False):
    question: str
    """Current working query; replaced by the rewrite node for web search."""

    original_question: str
    """The user's original question, used for the final answer."""

    documents: List[Document]
    """Current context chunks (retrieved, then filtered, or web results)."""

    web_search_needed: bool
    """True when no retrieved chunk passed relevance grading."""

    generation: Optional[str]
    """Final synthesized answer."""

    trace: Annotated[List[str], operator.add]
    """Ordered node names executed so far (appended via reducer)."""
