"""
LLM-backed grader, query rewriter and answer generator built with LangChain.

Each capability is a small LCEL chain (`prompt | llm [| parser]`). Relevance
grading uses `with_structured_output` bound to a Pydantic schema, so the model
returns a validated "yes"/"no" instead of free text that needs parsing.
"""
from __future__ import annotations

import logging
from typing import List, Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.core.interfaces import BaseDocumentEvaluator

logger = logging.getLogger(__name__)


class GradeDocument(BaseModel):
    """Binary relevance score for a retrieved document."""

    binary_score: Literal["yes", "no"] = Field(
        description="'yes' if the document is relevant to the question, otherwise 'no'."
    )


_GRADER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a grader assessing the relevance of a retrieved document to a user "
            "question. If the document contains keywords or semantic meaning that helps "
            "answer the question, grade it 'yes'. This is not a stringent test: the goal "
            "is to filter out clearly unrelated documents. Give a binary score 'yes' or 'no'.",
        ),
        ("human", "Retrieved document:\n\n{document}\n\nUser question: {question}"),
    ]
)

_REWRITER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a query re-writer that converts an input question into a better "
            "version optimized for web search. Reason about the underlying semantic intent "
            "and produce a concise, keyword-rich search query. Respond with only the "
            "rewritten query: no quotes, no explanation.",
        ),
        ("human", "Initial question:\n\n{question}\n\nWrite an improved web search query."),
    ]
)

_GENERATOR_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant for question-answering tasks. Use only the provided "
            "context to answer. If the context does not contain enough information, say so "
            "explicitly rather than guessing. Keep the answer concise (at most four "
            "sentences) and grounded strictly in the context.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


class LangChainDocumentEvaluator(BaseDocumentEvaluator):
    """`BaseDocumentEvaluator` implemented with LangChain chains over ChatOpenAI."""

    def __init__(self, api_key: str, chat_model: str) -> None:
        llm = ChatOpenAI(model=chat_model, api_key=api_key or None, temperature=0)
        self._grader = _GRADER_PROMPT | llm.with_structured_output(GradeDocument)
        self._rewriter = _REWRITER_PROMPT | llm | StrOutputParser()
        self._generator = _GENERATOR_PROMPT | llm | StrOutputParser()

    def grade_relevance(self, query: str, document: str) -> bool:
        result = self._grader.invoke({"question": query, "document": document})
        if result is None:
            logger.warning("Grader returned no structured output; treating as irrelevant.")
            return False
        return result.binary_score == "yes"

    def rewrite_query(self, query: str) -> str:
        rewritten = self._rewriter.invoke({"question": query}).strip()
        return rewritten or query

    def generate_answer(self, query: str, contexts: List[str]) -> str:
        context = "\n\n---\n\n".join(contexts) if contexts else "No context was retrieved."
        return self._generator.invoke({"question": query, "context": context}).strip()
