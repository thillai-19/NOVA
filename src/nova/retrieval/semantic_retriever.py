import json
import math
from typing import Any

from nova.storage.database import DatabaseManager
from nova.storage.memory import MemoryManager
from nova.retrieval import EmbeddingEngine
from .model import RetrievalResult


class SemanticRetriever:

    def __init__(
        self,
        db_manager: DatabaseManager,
        embedding_engine: EmbeddingEngine,
        similarity_threshold: float = 0.35,
    ):
        if not isinstance(db_manager, DatabaseManager):
            raise TypeError("Invalid DatabaseManager instance")

        if not isinstance(embedding_engine, EmbeddingEngine):
            raise TypeError("Invalid EmbeddingEngine instance")

        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, (int, float))
            or not math.isfinite(similarity_threshold)
            or not -1.0 <= similarity_threshold <= 1.0
        ):
            raise ValueError(
                "Similarity threshold must be between -1 and 1"
            )

        self.db = db_manager
        self.embedding_engine = embedding_engine
        self.similarity_threshold = float(similarity_threshold)

    @staticmethod
    def cosine_similarity(
        vector_a: tuple[float, ...],
        vector_b: tuple[float, ...],
    ) -> float:

        if len(vector_a) != len(vector_b):
            raise ValueError("Embedding dimensions do not match")

        if not vector_a:
            raise ValueError("Embeddings cannot be empty")

        dot_product = sum(
            a * b for a, b in zip(vector_a, vector_b)
        )

        norm_a = math.sqrt(sum(a * a for a in vector_a))
        norm_b = math.sqrt(sum(b * b for b in vector_b))

        if norm_a == 0 or norm_b == 0:
            raise ValueError("Zero-vector embeddings are invalid")

        return dot_product / (norm_a * norm_b)

    def index_memory(self, memory_id: str) -> None:
        """
        Generate and persist an embedding for one memory.
        """

        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("Invalid memory ID")

        memory_manager = MemoryManager(self.db)
        memory = memory_manager.get_memory(memory_id.strip())

        if not memory:
            raise ValueError(f"Memory {memory_id} does not exist")

        if memory["status"] != "active":
            raise ValueError("Only active memories can be indexed")

        result = self.embedding_engine.embed_text(
            memory["memory_content"]
        )

        if result.model != self.embedding_engine.model:
            raise ValueError("Embedding model mismatch")

        if result.dimensions != self.embedding_engine.dimensions:
            raise ValueError("Embedding dimension mismatch")

        embedding_json = json.dumps(result.embedding)

        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO memory_embeddings (
                    memory_id,
                    model,
                    dimensions,
                    embedding
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(memory_id)
                DO UPDATE SET
                    model = excluded.model,
                    dimensions = excluded.dimensions,
                    embedding = excluded.embedding,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (
                    memory_id.strip(),
                    result.model,
                    result.dimensions,
                    embedding_json,
                ),
            )

    def index_all_memories(self) -> int:
        """
        Index all active memories that do not have
        a current embedding.
        """

        memory_manager = MemoryManager(self.db)
        memories = memory_manager.get_active_memories()

        indexed = 0

        for memory in memories:
            with self.db.session() as conn:
                row = conn.execute(
                    """
                    SELECT model, dimensions
                    FROM memory_embeddings
                    WHERE memory_id = ?
                    """,
                    (memory["memory_id"],),
                ).fetchone()

            if (
                row
                and row["model"] == self.embedding_engine.model
                and row["dimensions"] == self.embedding_engine.dimensions
            ):
                continue

            self.index_memory(memory["memory_id"])
            indexed += 1

        return indexed

    def search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[RetrievalResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("Limit must be an integer")

        if limit <= 0:
            raise ValueError("Limit must be positive")

        query_result = self.embedding_engine.embed_text(query.strip())

        if query_result.model != self.embedding_engine.model:
            raise ValueError("Query embedding model mismatch")

        query_vector = query_result.embedding

        with self.db.session() as conn:
            rows = conn.execute(
                """
                SELECT
                    m.memory_id,
                    m.memory_content,
                    m.category,
                    m.importance,
                    m.confidence,
                    m.created_at,
                    e.model,
                    e.dimensions,
                    e.embedding
                FROM user_memories m
                JOIN memory_embeddings e
                    ON m.memory_id = e.memory_id
                WHERE m.status = 'active'
                    AND e.model = ?
                    AND e.dimensions = ?
                """,
                (
                    query_result.model,
                    query_result.dimensions,
                ),
            ).fetchall()

        results = []

        for row in rows:
            try:
                stored_vector = json.loads(row["embedding"])

                if not isinstance(stored_vector, list):
                    continue

                if len(stored_vector) != query_result.dimensions:
                    continue

                if any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    for value in stored_vector
                ):
                    continue

                similarity = self.cosine_similarity(
                    query_vector,
                    tuple(float(value) for value in stored_vector),
                )

            except (ValueError, TypeError, json.JSONDecodeError):
                continue

            if not math.isfinite(similarity):
                continue

            if similarity < self.similarity_threshold:
                continue

            results.append(
                RetrievalResult(
                    memory_id=row["memory_id"],
                    content=row["memory_content"],
                    category=row["category"],
                    importance=row["importance"],
                    confidence=row["confidence"],
                    created_at=row["created_at"],
                    score=similarity,
                    retrieval_method="semantic",
                )
            )

        results.sort(
            key=lambda result: result.score,
            reverse=True,
        )

        return [
            RetrievalResult(
                memory_id=result.memory_id,
                content=result.content,
                category=result.category,
                importance=result.importance,
                confidence=result.confidence,
                created_at=result.created_at,
                score=result.score,
                retrieval_method="semantic",
                semantic_rank=index,
            )
            for index, result in enumerate(results[:limit], start=1)
        ]
