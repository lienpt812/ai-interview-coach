from __future__ import annotations

from pathlib import Path

from cv_parser.cleaner import clean_cv_text
from cv_parser.pdf_reader import extract_text
from rag.chunker import chunk_cv
from rag.embedding import Embedder, embed_query, embed_texts
from rag.vector_store import JsonVectorStore, VectorRecord


VectorStore = JsonVectorStore


def index_cv_file(
    file_path: str | Path,
    cv_id: str | None = None,
    store: AnyVectorStore | None = None,
    embedder: Embedder | None = None,
) -> list[str]:
    path = Path(file_path)
    resolved_cv_id = cv_id or path.stem
    raw_text = extract_text(path)
    clean_text = clean_cv_text(raw_text)
    chunks = chunk_cv(clean_text)
    embeddings = embed_texts(chunks, embedder=embedder)
    vector_store = store or JsonVectorStore()
    vector_store.upsert_cv(chunks, embeddings, resolved_cv_id)
    return chunks


def index_cv_text(
    text: str,
    cv_id: str,
    store: AnyVectorStore | None = None,
    embedder: Embedder | None = None,
) -> list[str]:
    clean_text = clean_cv_text(text)
    chunks = chunk_cv(clean_text)
    embeddings = embed_texts(chunks, embedder=embedder)
    vector_store = store or JsonVectorStore()
    vector_store.upsert_cv(chunks, embeddings, cv_id)
    return chunks


def retrieve_context(
    query: str,
    top_k: int = 3,
    cv_id: str | None = None,
    store: AnyVectorStore | None = None,
    embedder: Embedder | None = None,
) -> list[str]:
    records = retrieve_records(
        query=query,
        top_k=top_k,
        cv_id=cv_id,
        store=store,
        embedder=embedder,
    )
    return [record.document for record in records]


def retrieve_records(
    query: str,
    top_k: int = 3,
    cv_id: str | None = None,
    store: AnyVectorStore | None = None,
    embedder: Embedder | None = None,
) -> list[VectorRecord]:
    vector_store = store or JsonVectorStore()
    query_embedding = embed_query(query, embedder=embedder)
    return vector_store.query(query_embedding, top_k=top_k, cv_id=cv_id)


class AnyVectorStore:
    def upsert_cv(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        cv_id: str,
        persist: bool = True,
    ) -> None:
        ...

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        cv_id: str | None = None,
    ) -> list[VectorRecord]:
        ...
