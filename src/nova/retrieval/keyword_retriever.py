import re
from typing import Any

from nova.storage.database import DatabaseManager
from .model import RetrievalResult


class KeywordRetriever:
    def __init__(self, db_manager: DatabaseManager):
        if not isinstance(db_manager, DatabaseManager):
            raise TypeError("Invalid DatabaseManager instance")

        self.db = db_manager

    @staticmethod
    def _validate_query(query: str) -> str:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")

        query = query.strip()

        if not query:
            raise ValueError("Query cannot be empty")

        return query

    @staticmethod
    def _build_fts_query(query: str) -> str:
        # Extract searchable terms and avoid raw FTS syntax.
        terms = re.findall(r"\w+", query, flags=re.UNICODE)

        if not terms:
            return ""

        # OR allows partial matching of natural-language queries.
        return " OR ".join(f'"{term}"' for term in terms)

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("Limit must be an integer")

        if limit <= 0:
            raise ValueError("Limit must be positive")

    def search(
        self,
        query: str,
        limit: int = 10,
    ) -> list[RetrievalResult]:

        query = self._validate_query(query)
        self._validate_limit(limit)

        fts_query = self._build_fts_query(query)

        if not fts_query:
            return []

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
                    bm25(memories_fts) AS relevance
                FROM memories_fts
                JOIN user_memories m
                    ON memories_fts.rowid = m.rowid
                WHERE memories_fts MATCH ?
                    AND m.status = 'active'
                ORDER BY relevance ASC
                LIMIT ?
                """,
                (fts_query, limit),
            ).fetchall()

        return [
            RetrievalResult(
                memory_id=row["memory_id"],
                content=row["memory_content"],
                category=row["category"],
                importance=row["importance"],
                confidence=row["confidence"],
                created_at=row["created_at"],
                score=float(-row["relevance"]),
                retrieval_method="keyword",
                keyword_rank=index,
            )
            for index, row in enumerate(rows, start=1)
        ]
