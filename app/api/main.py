"""
HTTP API for the LangGraph-based CRAG service.

    GET  /health      liveness probe
    POST /ingest      ingest local documents into the vector store
    POST /rag         run the pipeline, return the final answer
    POST /stream-rag  run the pipeline, streaming each node's update as SSE
"""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.interfaces import Document
from app.services.llm_evaluator import LangChainDocumentEvaluator
from app.services.vector_store import ChromaVectorRetriever
from app.services.web_search import TavilyWebSearch
from app.workflow.engine import CRAGWorkflow

logger = logging.getLogger(__name__)


class ServiceRegistry:
    """Singleton service instances built once at startup."""

    settings: Settings
    retriever: ChromaVectorRetriever
    workflow: CRAGWorkflow


registry = ServiceRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logging.basicConfig(level=settings.log_level)

    retriever = ChromaVectorRetriever(settings)
    registry.settings = settings
    registry.retriever = retriever
    registry.workflow = CRAGWorkflow(
        retriever=retriever,
        web_search=TavilyWebSearch(api_key=settings.tavily_api_key),
        evaluator=LangChainDocumentEvaluator(
            api_key=settings.openai_api_key, chat_model=settings.openai_chat_model
        ),
        settings=settings,
    )
    logger.info("CRAG service ready (collection '%s')", settings.chroma_collection_name)
    yield


app = FastAPI(
    title="Corrective RAG (CRAG) Service",
    version="2.0.0",
    description="Corrective RAG orchestrated with LangGraph.",
    lifespan=lifespan,
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")


class IngestRequest(BaseModel):
    data_dir: str = Field(default="data", description="Directory of .txt/.pdf files")


class QueryResponse(BaseModel):
    question: str
    generation: str
    used_web_search: bool
    trace: List[str]
    sources: List[Dict[str, Any]]


def _sources(documents: List[Document]) -> List[Dict[str, Any]]:
    return [dict(doc.metadata) for doc in documents]


def _jsonable_update(update: Dict[str, Any]) -> Dict[str, Any]:
    """Convert a node's state update into a JSON-serializable payload."""
    payload: Dict[str, Any] = {}
    for key, value in update.items():
        if key == "documents":
            payload["document_count"] = len(value)
            payload["sources"] = _sources(value)
        else:
            payload[key] = value
    return payload


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.get("/health")
async def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest")
async def ingest(payload: IngestRequest) -> Dict[str, int]:
    try:
        count = await asyncio.to_thread(registry.retriever.ingest_documents, payload.data_dir)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"ingested_chunks": count}


@app.post("/rag", response_model=QueryResponse)
async def rag(payload: QueryRequest) -> QueryResponse:
    state = await registry.workflow.arun(payload.question)
    generation = state.get("generation")
    if generation is None:
        raise HTTPException(status_code=500, detail="Workflow produced no generation")
    return QueryResponse(
        question=state.get("original_question") or payload.question,
        generation=generation,
        used_web_search=state.get("web_search_needed", False),
        trace=state.get("trace", []),
        sources=_sources(state.get("documents", [])),
    )


async def _event_stream(question: str) -> AsyncIterator[str]:
    try:
        async for node_name, update in registry.workflow.astream(question):
            yield _sse(node_name, {"node": node_name, **_jsonable_update(update)})
    except Exception as exc:  # noqa: BLE001 - surfaced to the client as an SSE error event
        logger.exception("Streaming workflow failed")
        yield _sse("error", {"node": "error", "detail": str(exc)})
        return
    yield _sse("done", {"node": "done"})


@app.post("/stream-rag")
async def stream_rag(payload: QueryRequest) -> StreamingResponse:
    return StreamingResponse(
        _event_stream(payload.question),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
