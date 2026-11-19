
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import time
from typing import Any

import httpx
import ollama

from nova.core.config import settings


@dataclass(frozen=True)
class EmbeddingResult:
    embedding: tuple[float, ...]
    model: str
    dimensions: int
    processing_time: float


@dataclass(frozen=True)
class EmbeddingBatchResult:
    embeddings: tuple[tuple[float, ...], ...]
    model: str
    dimensions: int
    processing_time: float


class EmbeddingEngine:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: int | float | None = None,
        dimensions: int | None = None,
    ):
        resolved_model = (
            settings.embedding_model if model is None else model
        )
        resolved_host = settings.llm_host if host is None else host
        resolved_timeout = (
            settings.embedding_timeout if timeout is None else timeout
        )
        resolved_dimensions = (
            settings.embedding_dimensions
            if dimensions is None
            else dimensions
        )

        self.model = self._validate_non_empty_str(
            resolved_model, "Model name"
        )
        self.host = self._validate_non_empty_str(
            resolved_host, "Host URL"
        )
        self.timeout = self._validate_number(
            resolved_timeout, "Timeout"
        )
        self.dimensions = self._validate_dimensions(
            resolved_dimensions
        )

        self._client = ollama.Client(
            host=self.host,
            timeout=self.timeout,
        )

    @staticmethod
    def _validate_non_empty_str(
        value: Any,
        field_name: str,
    ) -> str:
        if not isinstance(value, str):
            raise TypeError(
                f"{field_name} must be a string, "
                f"got {type(value).__name__}"
            )

        stripped = value.strip()

        if not stripped:
            raise ValueError(
                f"{field_name} must be a non-empty string"
            )

        return stripped

    @staticmethod
    def _validate_number(
        value: Any,
        field_name: str,
    ) -> float:
        if isinstance(value, bool) or not isinstance(
            value, (int, float)
        ):
            raise TypeError(
                f"{field_name} must be an int or float, "
                f"got {type(value).__name__}"
            )

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"{field_name} must be a positive finite number"
            )

        return float(value)

    @staticmethod
    def _validate_dimensions(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError("Dimensions must be an integer")

        if value <= 0:
            raise ValueError("Dimensions must be positive")

        return value

    @staticmethod
    def _extract_field(
        obj: Any,
        key: str,
        default: Any = None,
    ) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)

        return getattr(obj, key, default)

    @staticmethod
    def _validate_text(text: Any) -> str:
        if not isinstance(text, str):
            raise TypeError("Input text must be a string")

        if not text.strip():
            raise ValueError("Input text cannot be empty")

        return text.strip()

    def _validate_embedding(self, raw_embedding: Any) -> tuple[float, ...]:
        if not isinstance(raw_embedding, Sequence) or isinstance(
            raw_embedding, (str, bytes)
        ):
            raise ValueError("Ollama returned an invalid embedding")

        if len(raw_embedding) != self.dimensions:
            raise ValueError(
                f"Expected {self.dimensions} embedding dimensions, "
                f"got {len(raw_embedding)}"
            )

        embedding: list[float] = []

        for index, value in enumerate(raw_embedding):
            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError(
                    f"Invalid embedding value at index {index}"
                )

            if not math.isfinite(value):
                raise ValueError(
                    f"Non-finite embedding value at index {index}"
                )

            embedding.append(float(value))

        return tuple(embedding)

    def _extract_embeddings(
        self,
        raw_response: Any,
        expected_count: int,
    ) -> tuple[tuple[float, ...], ...]:
        if raw_response is None:
            raise ValueError("Ollama returned an empty response")

        raw_embeddings = self._extract_field(
            raw_response, "embeddings"
        )

        if not isinstance(raw_embeddings, Sequence) or isinstance(
            raw_embeddings, (str, bytes)
        ):
            raise ValueError(
                "Ollama response is missing valid embeddings"
            )

        if len(raw_embeddings) != expected_count:
            raise ValueError(
                f"Expected {expected_count} embeddings, "
                f"received {len(raw_embeddings)}"
            )

        return tuple(
            self._validate_embedding(embedding)
            for embedding in raw_embeddings
        )

    def _request_embeddings(
        self,
        texts: list[str],
    ) -> tuple[tuple[float, ...], ...]:
        try:
            raw_response = self._client.embed(
                model=self.model,
                input=texts,
            )

        except (httpx.TimeoutException, TimeoutError) as e:
            raise TimeoutError(
                f"Ollama embedding request timed out "
                f"after {self.timeout}s"
            ) from e

        except (
            httpx.ConnectError,
            ConnectionError,
            OSError,
        ) as e:
            raise ConnectionError(
                f"Ollama server unavailable at {self.host}: {e}"
            ) from e

        except ollama.ResponseError as e:
            status_code = getattr(e, "status_code", None)
            error_text = str(e)

            if (
                status_code == 404
                or "not found" in error_text.lower()
            ):
                raise LookupError(
                    f"Embedding model '{self.model}' is not "
                    f"installed in Ollama: {error_text}"
                ) from e

            raise RuntimeError(
                f"Ollama embedding API error "
                f"(status={status_code}): {error_text}"
            ) from e

        except httpx.HTTPError as e:
            raise RuntimeError(
                f"HTTP error communicating with Ollama: {e}"
            ) from e

        return self._extract_embeddings(
            raw_response,
            expected_count=len(texts),
        )

    def embed_text(self, text: str) -> EmbeddingResult:
        normalized_text = self._validate_text(text)

        start_time = time.perf_counter()

        embeddings = self._request_embeddings(
            [normalized_text]
        )

        processing_time = time.perf_counter() - start_time

        return EmbeddingResult(
            embedding=embeddings[0],
            model=self.model,
            dimensions=self.dimensions,
            processing_time=processing_time,
        )

    def embed_batch(
        self,
        texts: Sequence[str],
    ) -> EmbeddingBatchResult:
        if isinstance(texts, (str, bytes)):
            raise TypeError(
                "Batch input must be a sequence of strings"
            )

        if not isinstance(texts, Sequence):
            raise TypeError(
                "Batch input must be a sequence of strings"
            )

        if not texts:
            raise ValueError(
                "Batch input cannot be empty"
            )

        normalized_texts = [
            self._validate_text(text)
            for text in texts
        ]

        start_time = time.perf_counter()

        embeddings = self._request_embeddings(
            normalized_texts
        )

        processing_time = time.perf_counter() - start_time

        return EmbeddingBatchResult(
            embeddings=embeddings,
            model=self.model,
            dimensions=self.dimensions,
            processing_time=processing_time,
        )

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)

        if callable(close_fn):
            close_fn()
            return

        inner_http = getattr(self._client, "_client", None)
        inner_close = getattr(inner_http, "close", None)

        if callable(inner_close):
            inner_close()

    def __enter__(self) -> "EmbeddingEngine":
        return self

    def __exit__(
        self,
        exc_type: Any,
        exc_val: Any,
        exc_tb: Any,
    ) -> None:
        self.close()
