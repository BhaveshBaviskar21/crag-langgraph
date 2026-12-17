
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any, AsyncIterator, Dict, List, Tuple

from langgraph.graph import END, StateGraph

from app.core.config import Settings
from app.core.interfaces import BaseDocumentEvaluator, BaseVectorRetriever, BaseWebSearch, Document
from app.workflow.state import GraphState


class CRAGWorkflow:
    """Builds and runs the Corrective RAG graph."""

    def __init__(
        self,
        retriever: BaseVectorRetriever,
        web_search: BaseWebSearch,
        evaluator: BaseDocumentEvaluator,
        settings: Settings,
    ) -> None:
        self._retriever = retriever
        self._web_search = web_search
        self._evaluator = evaluator
        self._settings = settings
        self._graph = self._build_graph()

    # ------------------------------------------------------------------ #
    # Nodes: each returns a partial state update
    # ------------------------------------------------------------------ #
    def _node_retrieve(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents = self._retriever.retrieve(question, k=self._settings.retriever_top_k)
        return {
            "documents": documents,
            "original_question": state.get("original_question") or question,
            "trace": ["retrieve"],
        }

    def _node_grade_documents(self, state: GraphState) -> Dict[str, Any]:
        question = state["question"]
        documents: List[Document] = state.get("documents", [])

        relevant: List[Document] = []
        if documents:
            workers = max(1, min(self._settings.grading_max_workers, len(documents)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                verdicts = list(
                    pool.map(
                        lambda doc: self._evaluator.grade_relevance(question, doc.page_content),
                        documents,
                    )
                )
            relevant = [doc for doc, keep in zip(documents, verdicts) if keep]

        return {
            "documents": relevant,
            "web_search_needed": len(relevant) == 0,
            "trace": ["grade_documents"],
        }

    @staticmethod
    def _route_after_grading(state: GraphState) -> str:
        return "rewrite" if state.get("web_search_needed", False) else "generate"

    def _node_rewrite_query(self, state: GraphState) -> Dict[str, Any]:
        return {
            "question": self._evaluator.rewrite_query(state["question"]),
            "trace": ["rewrite_query"],
        }

    def _node_web_search(self, state: GraphState) -> Dict[str, Any]:
        results = self._web_search.search(
            state["question"], max_results=self._settings.web_search_max_results
        )
        return {"documents": results, "trace": ["web_search"]}

    def _node_generate(self, state: GraphState) -> Dict[str, Any]:
        contexts = [doc.page_content for doc in state.get("documents", [])]
        question = state.get("original_question") or state["question"]
        return {
            "generation": self._evaluator.generate_answer(question, contexts),
            "trace": ["generate"],
        }

    # ------------------------------------------------------------------ #
    # Graph assembly
    # ------------------------------------------------------------------ #
    def _build_graph(self) -> Any:
        graph = StateGraph(GraphState)

        graph.add_node("retrieve", self._node_retrieve)
        graph.add_node("grade_documents", self._node_grade_documents)
        graph.add_node("rewrite_query", self._node_rewrite_query)
        graph.add_node("web_search", self._node_web_search)
        graph.add_node("generate", self._node_generate)

        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "grade_documents")
        graph.add_conditional_edges(
            "grade_documents",
            self._route_after_grading,
            {"generate": "generate", "rewrite": "rewrite_query"},
        )
        graph.add_edge("rewrite_query", "web_search")
        graph.add_edge("web_search", "generate")
        graph.add_edge("generate", END)

        return graph.compile()

    @staticmethod
    def _initial_state(question: str) -> GraphState:
        return {
            "question": question,
            "original_question": question,
            "documents": [],
            "web_search_needed": False,
            "generation": None,
            "trace": [],
        }

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def run(self, question: str) -> GraphState:
        """Run synchronously and return the final state."""
        return self._graph.invoke(self._initial_state(question))

    async def arun(self, question: str) -> GraphState:
        """Run asynchronously and return the final state."""
        return await self._graph.ainvoke(self._initial_state(question))

    async def astream(self, question: str) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
        """Yield (node_name, state_update) as each node finishes."""
        async for chunk in self._graph.astream(
            self._initial_state(question), stream_mode="updates"
        ):
            for node_name, update in chunk.items():
                yield node_name, update
