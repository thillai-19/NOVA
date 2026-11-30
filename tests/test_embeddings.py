import math
from unittest.mock import MagicMock, patch

import httpx
import ollama
import pytest

from nova.retrieval import (EmbeddingBatchResult,EmbeddingEngine,EmbeddingResult,)


def _cosine_similarity(vec_a: tuple[float, ...], vec_b: tuple[float, ...]) -> float:
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def _unit_vec(dims: int, values: dict[int, float]) -> tuple[float, ...]:
    vec = [0.0] * dims
    for idx, val in values.items():
        vec[idx] = val
    norm = math.sqrt(sum(x * x for x in vec))
    return tuple(x / norm for x in vec)


@pytest.fixture
def mock_ollama_client():
    with patch("nova.retrieval.embeddings.ollama.Client") as mock_client_cls:
        client_instance = MagicMock()
        mock_client_cls.return_value = client_instance
        yield client_instance


def test_valid_single_text_embedding_768_dimensions(mock_ollama_client):
    vec_768 = tuple([0.01] * 768)
    mock_ollama_client.embed.return_value = {"embeddings": [vec_768]}

    with EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    ) as engine:
        result = engine.embed_text("I am learning Python programming.")

    assert isinstance(result, EmbeddingResult)
    assert result.dimensions == 768
    assert len(result.embedding) == 768
    assert result.model == "nomic-embed-text"
    assert result.processing_time >= 0.0
    mock_ollama_client.embed.assert_called_once_with(
        model="nomic-embed-text",
        input=["I am learning Python programming."],
    )


def test_batch_embedding_returns_expected_vector_count(mock_ollama_client):
    texts = [
        "I am learning Python programming.",
        "Python is a programming language.",
        "The weather is sunny today.",
    ]
    mock_ollama_client.embed.return_value = {
        "embeddings": [
            tuple([0.1] * 768),
            tuple([0.2] * 768),
            tuple([0.3] * 768),
        ]
    }

    with EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    ) as engine:
        batch_result = engine.embed_batch(texts)

    assert isinstance(batch_result, EmbeddingBatchResult)
    assert batch_result.dimensions == 768
    assert len(batch_result.embeddings) == 3
    assert all(len(vec) == 768 for vec in batch_result.embeddings)
    assert batch_result.processing_time >= 0.0


@pytest.mark.parametrize("bad_text", ["", "   ", "\n\t", None, 123, ["text"]])
def test_empty_and_invalid_single_inputs_rejected(mock_ollama_client, bad_text):
    engine = EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    )

    with pytest.raises((TypeError, ValueError)):
        engine.embed_text(bad_text)  # type: ignore[arg-type]

    mock_ollama_client.embed.assert_not_called()


@pytest.mark.parametrize("bad_batch", [[], (), "single string", b"bytes", 42])
def test_invalid_or_empty_batch_inputs_rejected(mock_ollama_client, bad_batch):
    engine = EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    )

    with pytest.raises((TypeError, ValueError)):
        engine.embed_batch(bad_batch)  # type: ignore[arg-type]

    mock_ollama_client.embed.assert_not_called()


def test_incorrect_vector_dimensions_rejected(mock_ollama_client):
    mock_ollama_client.embed.return_value = {"embeddings": [tuple([0.5] * 512)]}

    engine = EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    )

    with pytest.raises(ValueError, match="Expected 768 embedding dimensions, got 512"):
        engine.embed_text("Dimension mismatch check")


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), float("-inf")])
def test_nan_and_infinite_vector_values_rejected(mock_ollama_client, bad_value):
    bad_vec = [0.1] * 768
    bad_vec[0] = bad_value
    mock_ollama_client.embed.return_value = {"embeddings": [bad_vec]}

    engine = EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    )

    with pytest.raises(ValueError, match="Non-finite embedding value"):
        engine.embed_text("Non-finite check")


def test_ollama_connection_failure_and_timeout_handled(mock_ollama_client):
    engine = EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=5.0,
        dimensions=768,
    )

    mock_ollama_client.embed.side_effect = httpx.ConnectError("Connection refused")
    with pytest.raises(ConnectionError, match="Ollama server unavailable"):
        engine.embed_text("Hello")

    mock_ollama_client.embed.side_effect = httpx.TimeoutException("Timed out")
    with pytest.raises(TimeoutError, match="timed out after 5.0s"):
        engine.embed_text("Hello")


def test_missing_embedding_model_handled(mock_ollama_client):
    engine = EmbeddingEngine(
        model="missing-embed-model",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    )

    response_err = ollama.ResponseError("model 'missing-embed-model' not found", status_code=404)
    mock_ollama_client.embed.side_effect = response_err

    with pytest.raises(LookupError, match="not installed in Ollama"):
        engine.embed_text("Hello")


def test_semantic_similarity_cosine_ordering(mock_ollama_client):
    s1 = "I am learning Python programming."
    s2 = "Python is a programming language."
    s3 = "The weather is sunny today."

    # Python/programming cluster vs. weather cluster in 768-d unit space
    vec_s1 = _unit_vec(768, {0: 0.9, 1: 0.4})
    vec_s2 = _unit_vec(768, {0: 0.85, 1: 0.5})
    vec_s3 = _unit_vec(768, {2: 1.0})

    mock_ollama_client.embed.return_value = {
        "embeddings": [vec_s1, vec_s2, vec_s3]
    }

    engine = EmbeddingEngine(
        model="nomic-embed-text",
        host="http://localhost:11434",
        timeout=10.0,
        dimensions=768,
    )

    batch = engine.embed_batch([s1, s2, s3])
    e1, e2, e3 = batch.embeddings

    sim_related = _cosine_similarity(e1, e2)
    sim_unrelated = _cosine_similarity(e1, e3)

    assert sim_related > sim_unrelated
    assert sim_related > 0.9
    assert sim_unrelated == pytest.approx(0.0)


# @pytest.mark.integration
# def test_live_ollama_semantic_similarity():
#     """Run with `pytest -m integration` when Ollama and the embedding model are running locally."""
#     s1 = "I am learning Python programming."
#     s2 = "Python is a programming language."
#     s3 = "The weather is sunny today."

#     with EmbeddingEngine(dimensions=768) as engine:
#         batch = engine.embed_batch([s1, s2, s3])

#     e1, e2, e3 = batch.embeddings
#     assert _cosine_similarity(e1, e2) > _cosine_similarity(e1, e3)