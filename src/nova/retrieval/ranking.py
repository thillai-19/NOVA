"""
Memory ranking and reranking for NOVA.

Combines:
- Retrieval relevance from hybrid retrieval
- Memory importance
- Memory confidence
- Memory recency

This module does not perform database queries or embedding generation.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import math
from typing import Sequence

from nova.retrieval.model import RetrievalResult


@dataclass(frozen=True)
class RankingWeights:
    """Weights used by the final ranking algorithm."""

    relevance: float = 0.55
    importance: float = 0.20
    confidence: float = 0.15
    recency: float = 0.10

    def __post_init__(self) -> None:
        values = (
            self.relevance,
            self.importance,
            self.confidence,
            self.recency,
        )

        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    "Ranking weights must be finite, non-negative numbers"
                )

        if not math.isclose(sum(values), 1.0, abs_tol=1e-9):
            raise ValueError("Ranking weights must sum to 1.0")


class MemoryRanker:
    """
    Rerank retrieved memories using relevance and memory metadata.

    The input is expected to contain results from HybridRetriever.
    """

    def __init__(
        self,
        weights: RankingWeights | None = None,
        recency_half_life_days: float = 90.0,
    ) -> None:

        if (
            isinstance(recency_half_life_days, bool)
            or not isinstance(recency_half_life_days, (int, float))
            or not math.isfinite(recency_half_life_days)
            or recency_half_life_days <= 0
        ):
            raise ValueError(
                "recency_half_life_days must be a positive finite number"
            )

        self.weights = weights or RankingWeights()
        self.recency_half_life_days = float(
            recency_half_life_days
        )

    @staticmethod
    def _validate_limit(limit: int) -> None:
        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise ValueError("limit must be a positive integer")

    @staticmethod
    def _normalize_relevance(
        scores: list[float],
    ) -> list[float]:
        """
        Normalize relevance scores to the range [0, 1].

        Higher input scores represent better relevance.
        """

        if not scores:
            return []

        minimum = min(scores)
        maximum = max(scores)

        if math.isclose(minimum, maximum):
            return [1.0] * len(scores)

        return [
            (score - minimum) / (maximum - minimum)
            for score in scores
        ]

    @staticmethod
    def _importance_score(importance: int) -> float:
        """Convert importance from the 1-5 scale to [0, 1]."""

        if (
            isinstance(importance, bool)
            or not isinstance(importance, int)
            or not 1 <= importance <= 5
        ):
            raise ValueError(
                "Memory importance must be an integer between 1 and 5"
            )

        return importance / 5.0

    @staticmethod
    def _confidence_score(confidence: float) -> float:
        """Validate and return memory confidence."""

        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise ValueError(
                "Memory confidence must be between 0.0 and 1.0"
            )

        return float(confidence)

    @staticmethod
    def _parse_datetime(value: str) -> datetime:
        """Parse SQLite timestamps and ISO-8601 timestamps."""

        if not isinstance(value, str) or not value.strip():
            raise ValueError("created_at must be a non-empty string")

        normalized = value.strip().replace("Z", "+00:00")

        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(
                f"Invalid memory timestamp: {value!r}"
            ) from exc

        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)

        return parsed.astimezone(timezone.utc)

    def _recency_score(
        self,
        created_at: str,
        current_time: datetime,
    ) -> float:
        """
        Calculate recency using exponential decay.

        A memory created one half-life ago receives a score of 0.5.
        Future timestamps are treated as current.
        """

        created = self._parse_datetime(created_at)

        age_seconds = max(
            0.0,
            (current_time - created).total_seconds(),
        )

        age_days = age_seconds / 86400.0

        return math.exp(
            -math.log(2) * age_days / self.recency_half_life_days
        )

    @staticmethod
    def _validate_results(
        results: Sequence[RetrievalResult],
    ) -> None:

        if isinstance(results, (str, bytes)):
            raise TypeError(
                "results must be a sequence of RetrievalResult objects"
            )

        for result in results:
            if not isinstance(result, RetrievalResult):
                raise TypeError(
                    "Every item must be a RetrievalResult"
                )

            if (
                isinstance(result.score, bool)
                or not isinstance(result.score, (int, float))
                or not math.isfinite(result.score)
            ):
                raise ValueError(
                    f"Invalid relevance score for memory {result.memory_id}"
                )

    def rank(
        self,
        results: Sequence[RetrievalResult],
        limit: int = 10,
        current_time: datetime | None = None,
    ) -> list[RetrievalResult]:
        """
        Rerank hybrid retrieval results.

        Returns RetrievalResult objects with their score replaced
        by the final ranking score.
        """

        self._validate_limit(limit)

        if not isinstance(results, Sequence):
            raise TypeError("results must be a sequence")

        self._validate_results(results)

        if not results:
            return []

        now = current_time or datetime.now(timezone.utc)

        if not isinstance(now, datetime):
            raise TypeError("current_time must be a datetime")

        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)

        now = now.astimezone(timezone.utc)

        # Remove duplicate memories while preserving the
        # highest-relevance occurrence.
        unique_results: dict[str, RetrievalResult] = {}

        for result in results:
            memory_id = result.memory_id

            if not isinstance(memory_id, str) or not memory_id.strip():
                raise ValueError("Invalid memory_id in retrieval result")

            existing = unique_results.get(memory_id)

            if existing is None or result.score > existing.score:
                unique_results[memory_id] = result

        candidates = list(unique_results.values())

        relevance_scores = self._normalize_relevance(
            [float(result.score) for result in candidates]
        )

        ranked_results: list[RetrievalResult] = []

        for result, relevance in zip(
            candidates,
            relevance_scores,
        ):
            importance = self._importance_score(
                result.importance
            )

            confidence = self._confidence_score(
                result.confidence
            )

            recency = self._recency_score(
                result.created_at,
                now,
            )

            final_score = (
                self.weights.relevance * relevance
                + self.weights.importance * importance
                + self.weights.confidence * confidence
                + self.weights.recency * recency
            )

            ranked_results.append(
                RetrievalResult(
                    memory_id=result.memory_id,
                    content=result.content,
                    category=result.category,
                    importance=result.importance,
                    confidence=result.confidence,
                    created_at=result.created_at,
                    score=final_score,
                    retrieval_method=result.retrieval_method,
                    keyword_rank=result.keyword_rank,
                    semantic_rank=result.semantic_rank,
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
