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

    # Common English stop words that cause false-positive matches across natural queries
    STOP_WORDS = frozenset({
        "what", "is", "are", "was", "were", "be", "been", "being",
        "do", "does", "did", "have", "has", "had", "having",
        "a", "an", "the", "and", "or", "but", "if", "because",
        "as", "until", "while", "of", "at", "by", "for", "with",
        "about", "against", "between", "into", "through", "during",
        "before", "after", "above", "below", "to", "from", "up",
        "down", "in", "out", "on", "off", "over", "under", "again",
        "then", "once", "here", "there", "when", "where", "why",
        "how", "all", "any", "both", "each", "few", "more", "most",
        "other", "some", "such", "no", "nor", "not", "only", "own",
        "same", "so", "than", "too", "very", "s", "t", "can",
        "will", "just", "don", "should", "now", "my", "your",
        "his", "her", "its", "our", "their", "me", "him", "them",
        "i", "you", "he", "she", "it", "we", "they", "tell", "remember",
    })

    @staticmethod
    def _build_fts_query(query: str) -> str:
        # Extract searchable terms and avoid raw FTS syntax.
        terms = re.findall(r"\w+", query, flags=re.UNICODE)

        if not terms:
            return ""

        # Filter out low-information stop words to prevent spurious FTS hits
        filtered_terms = [
            term for term in terms if term.lower() not in KeywordRetriever.STOP_WORDS
        ]
        active_terms = filtered_terms if filtered_terms else terms

        # OR allows partial matching of natural-language queries.
        return " OR ".join(f'"{term}"' for term in active_terms)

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
