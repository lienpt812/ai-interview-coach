from __future__ import annotations

from pathlib import Path
from typing import Any

from rag.vector_store import VectorRecord


class ChromaVectorStore:
    def __init__(
        self,
        collection_name: str = "cv_collection",
        persist_directory: str | Path = "data/chroma",
    ) -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is required for ChromaVectorStore. Install it with: pip install chromadb"
            ) from exc

        self.client = chromadb.PersistentClient(path=str(persist_directory))
        self.collection = self.client.get_or_create_collection(collection_name)

    def upsert_cv(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        cv_id: str,
        persist: bool = True,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        existing = self.collection.get(where={"cv_id": cv_id})
        ids = existing.get("ids", [])
        if ids:
            self.collection.delete(ids=ids)

        self.collection.add(
            ids=[f"{cv_id}_{index}" for index in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=[
                {"cv_id": cv_id, "chunk_index": index} for index in range(len(chunks))
            ],
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        cv_id: str | None = None,
    ) -> list[VectorRecord]:
        where: dict[str, Any] | None = {"cv_id": cv_id} if cv_id else None
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        ids = results.get("ids", [[]])[0]
        documents = results.get("documents", [[]])[0]
        embeddings = results.get("embeddings") or [[]]
        metadatas = results.get("metadatas", [[]])[0]

        records: list[VectorRecord] = []
        for index, record_id in enumerate(ids):
            embedding = embeddings[0][index] if embeddings and embeddings[0] else []
            metadata = metadatas[index] if index < len(metadatas) else {}
            records.append(
                VectorRecord(
                    id=record_id,
                    document=documents[index],
                    embedding=embedding,
                    metadata=metadata,
                )
            )
        return records
