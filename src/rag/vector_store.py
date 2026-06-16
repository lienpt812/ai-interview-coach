from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class VectorRecord:
    id: str
    document: str
    embedding: list[float]
    metadata: dict[str, Any]


class JsonVectorStore:
    def __init__(self, store_path: str | Path = "data/vector_store/cv_chunks.json") -> None:
        self.store_path = Path(store_path)
        self.records: list[VectorRecord] = []
        self.load()

    def load(self) -> None:
        if not self.store_path.exists():
            self.records = []
            return

        raw_records = json.loads(self.store_path.read_text(encoding="utf-8"))
        self.records = [VectorRecord(**record) for record in raw_records]

    def persist(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(record) for record in self.records]
        self.store_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def upsert_cv(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        cv_id: str,
        persist: bool = True,
    ) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length.")

        self.records = [
            record for record in self.records if record.metadata.get("cv_id") != cv_id
        ]
        for index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            self.records.append(
                VectorRecord(
                    id=f"{cv_id}_{index}",
                    document=chunk,
                    embedding=embedding,
                    metadata={"cv_id": cv_id, "chunk_index": index},
                )
            )

        if persist:
            self.persist()

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 3,
        cv_id: str | None = None,
    ) -> list[VectorRecord]:
        candidates = self.records
        if cv_id is not None:
            candidates = [
                record for record in candidates if record.metadata.get("cv_id") == cv_id
            ]

        ranked = sorted(
            candidates,
            key=lambda record: _cosine_similarity(query_embedding, record.embedding),
            reverse=True,
        )
        return ranked[:top_k]


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right or len(left) != len(right):
        return 0.0

    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
