
from __future__ import annotations

import logging
from pathlib import Path
from typing import List

import chromadb
from chromadb.api import ClientAPI
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app.core.config import Settings, get_settings
from app.core.interfaces import BaseVectorRetriever, Document

logger = logging.getLogger(__name__)

_SUPPORTED_EXTENSIONS = (".txt", ".pdf")
_ADD_BATCH_SIZE = 100


def load_documents(data_dir: str) -> List[Document]:
    """Load all .txt/.pdf files under `data_dir` as LangChain Documents."""
    directory = Path(data_dir)
    if not directory.is_dir():
        raise FileNotFoundError(f"Data directory '{data_dir}' does not exist")

    documents: List[Document] = []
    for path in sorted(p for p in directory.rglob("*") if p.is_file()):
        suffix = path.suffix.lower()
        if suffix not in _SUPPORTED_EXTENSIONS:
            continue

        if suffix == ".txt":
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                documents.append(Document(page_content=text, metadata={"source": str(path)}))
        else:
            reader = PdfReader(str(path))
            for page_number, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    documents.append(
                        Document(
                            page_content=text,
                            metadata={"source": str(path), "page": page_number},
                        )
                    )
    return documents


class ChromaVectorRetriever(BaseVectorRetriever):
    """`BaseVectorRetriever` implementation backed by LangChain's Chroma wrapper."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        embeddings = OpenAIEmbeddings(
            model=settings.openai_embedding_model,
            api_key=settings.openai_api_key or None,
        )
        self._store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=embeddings,
            client=self._build_client(),
            collection_metadata={"hnsw:space": "cosine"},
        )
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def _build_client(self) -> ClientAPI:
        if self._settings.chroma_host:
            logger.info(
                "Connecting to remote Chroma at %s:%s",
                self._settings.chroma_host,
                self._settings.chroma_port,
            )
            return chromadb.HttpClient(
                host=self._settings.chroma_host, port=self._settings.chroma_port
            )
        logger.info("Using local Chroma at %s", self._settings.chroma_persist_dir)
        return chromadb.PersistentClient(path=self._settings.chroma_persist_dir)

    def retrieve(self, query: str, k: int = 4) -> List[Document]:
        return self._store.similarity_search(query, k=k)

    def ingest_documents(self, data_dir: str) -> int:
        documents = load_documents(data_dir)
        if not documents:
            logger.warning("No .txt or .pdf content found in '%s'", data_dir)
            return 0

        chunks = self._splitter.split_documents(documents)
        for start in range(0, len(chunks), _ADD_BATCH_SIZE):
            self._store.add_documents(chunks[start : start + _ADD_BATCH_SIZE])

        logger.info("Ingested %d chunks from %d source documents", len(chunks), len(documents))
        return len(chunks)


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    target = sys.argv[1] if len(sys.argv) > 1 else "data"
    count = ChromaVectorRetriever(get_settings()).ingest_documents(target)
    print(f"Ingested {count} chunks from '{target}'.")
