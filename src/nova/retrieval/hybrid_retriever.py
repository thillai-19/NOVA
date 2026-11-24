from nova.storage.database import DatabaseManager

from .model import RetrievalResult
from .keyword_retriever import KeywordRetriever
from .semantic_retriever import SemanticRetriever


class HybridRetriever:

    def __init__(
        self,
        db_manager: DatabaseManager,
        keyword_retriever: KeywordRetriever,
        semantic_retriever: SemanticRetriever,
        rrf_constant: int = 60,
    ):
        if not isinstance(db_manager, DatabaseManager):
            raise TypeError("Invalid DatabaseManager instance")

        if not isinstance(keyword_retriever, KeywordRetriever):
            raise TypeError("Invalid KeywordRetriever instance")

        if not isinstance(semantic_retriever, SemanticRetriever):
            raise TypeError("Invalid SemanticRetriever instance")

        if (
            isinstance(rrf_constant, bool)
            or not isinstance(rrf_constant, int)
            or rrf_constant <= 0
        ):
            raise ValueError("RRF constant must be a positive integer")

        if keyword_retriever.db is not db_manager:
            raise ValueError("Keyword retriever uses a different database")

        if semantic_retriever.db is not db_manager:
            raise ValueError("Semantic retriever uses a different database")

        self.db = db_manager
        self.keyword_retriever = keyword_retriever
        self.semantic_retriever = semantic_retriever
        self.rrf_constant = rrf_constant

    def search(
        self,
        query: str,
        limit: int = 10,
        candidate_limit: int = 20,
    ) -> list[RetrievalResult]:

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string")

        if isinstance(limit, bool) or not isinstance(limit, int):
            raise TypeError("Limit must be an integer")

        if isinstance(candidate_limit, bool) or not isinstance(
            candidate_limit, int
        ):
            raise TypeError("Candidate limit must be an integer")

        if limit <= 0 or candidate_limit <= 0:
            raise ValueError("Limits must be positive")

        keyword_results = self.keyword_retriever.search(
            query=query,
            limit=candidate_limit,
        )

        semantic_results = self.semantic_retriever.search(
            query=query,
            limit=candidate_limit,
        )

        combined = {}

        def add_results(
            results: list[RetrievalResult],
            method: str,
        ) -> None:

            for rank, result in enumerate(results, start=1):

                memory_id = result.memory_id

                if memory_id not in combined:
                    combined[memory_id] = {
                        "result": result,
                        "score": 0.0,
                        "keyword_rank": None,
                        "semantic_rank": None,
                        "methods": set(),
                    }

                entry = combined[memory_id]

                entry["score"] += (
                    1.0 / (self.rrf_constant + rank)
                )

                entry["methods"].add(method)

                if method == "keyword":
                    entry["keyword_rank"] = rank

                elif method == "semantic":
                    entry["semantic_rank"] = rank

        add_results(keyword_results, "keyword")
        add_results(semantic_results, "semantic")

        ranked_results = []

        for entry in combined.values():

            original = entry["result"]

            methods = entry["methods"]

            if len(methods) == 2:
                retrieval_method = "hybrid"
            else:
                retrieval_method = next(iter(methods))

            ranked_results.append(
                RetrievalResult(
                    memory_id=original.memory_id,
                    content=original.content,
                    category=original.category,
                    importance=original.importance,
                    confidence=original.confidence,
                    created_at=original.created_at,
                    score=entry["score"],
                    retrieval_method=retrieval_method,
                    keyword_rank=entry["keyword_rank"],
                    semantic_rank=entry["semantic_rank"],
                )
            )

        ranked_results.sort(
            key=lambda result: (
                result.score,
                result.importance,
                result.confidence,
            ),
            reverse=True,
        )

        return ranked_results[:limit]

    def retrieve_all_active(self, limit: int = 20) -> list[RetrievalResult]:
        """Return ALL active memories sorted by importance — used for broad personal-memory queries.

        This bypasses semantic similarity thresholds entirely so that queries like
        "Tell me everything you know about me" return a complete picture rather
        than only memories whose embedding happens to be close to the query vector.
        """
        with self.db.session() as conn:
            rows = conn.execute(
                """SELECT memory_id, memory_content, category, importance, confidence, created_at
                   FROM user_memories
                   WHERE status = 'active'
                   ORDER BY importance DESC, created_at DESC
                   LIMIT ?""",
                (limit,),
            ).fetchall()

        return [
            RetrievalResult(
                memory_id=row["memory_id"],
                content=row["memory_content"],
                category=row["category"],
                importance=row["importance"],
                confidence=row["confidence"],
                created_at=row["created_at"],
                score=float(row["importance"]) / 5.0,
                retrieval_method="broad_active",
            )
            for row in rows
        ]

    def retrieve_by_category(self, category: str, limit: int = 10) -> list[RetrievalResult]:
        """Return active memories filtered to a specific category.

        Used for category_recall intents such as "What are my preferences?"
        or "What technologies am I using?".
        """
        with self.db.session() as conn:
            rows = conn.execute(
                """SELECT memory_id, memory_content, category, importance, confidence, created_at
                   FROM user_memories
                   WHERE status = 'active' AND category = ?
                   ORDER BY importance DESC, created_at DESC
                   LIMIT ?""",
                (category, limit),
            ).fetchall()

        return [
            RetrievalResult(
                memory_id=row["memory_id"],
                content=row["memory_content"],
                category=row["category"],
                importance=row["importance"],
                confidence=row["confidence"],
                created_at=row["created_at"],
                score=float(row["importance"]) / 5.0,
                retrieval_method="category_filter",
            )
            for row in rows
        ]

    def retrieve(
        self,
        query: str,
        limit: int = 10,
    ) -> list[RetrievalResult]:
        """
        Alias for search() to conform to retriever protocol expected by ConversationManager.
        """
        return self.search(query=query, limit=limit)
