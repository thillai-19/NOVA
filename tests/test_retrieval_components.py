"""
Unit tests for NOVA's retrieval components:
- KeywordRetriever
- SemanticRetriever
- HybridRetriever
- MemoryRanker
- MemoryContextBuilder
"""

from datetime import datetime, timezone, timedelta
import math
from unittest.mock import MagicMock
import pytest

from nova.storage.database import DatabaseManager
from nova.storage.memory import MemoryManager
from nova.retrieval.model import RetrievalResult
from nova.retrieval.keyword_retriever import KeywordRetriever
from nova.retrieval.semantic_retriever import SemanticRetriever
from nova.retrieval.hybrid_retriever import HybridRetriever
from nova.retrieval.ranking import MemoryRanker, RankingWeights
from nova.retrieval.context_builder import MemoryContextBuilder
from nova.retrieval.embeddings import EmbeddingEngine, EmbeddingResult


@pytest.fixture
def migrated_db(tmp_path):
    """Database fixture with complete schema."""
    db_path = tmp_path / "test_retrieval.db"
    return DatabaseManager(db_path)


@pytest.fixture
def mock_embedding_engine():
    engine = MagicMock(spec=EmbeddingEngine)
    engine.model = "nomic-embed-text"
    engine.dimensions = 4
    # Mock embed_text to return a 4-dimensional normalized vector
    def _embed(text: str):
        if "python" in text.lower():
            vec = (1.0, 0.0, 0.0, 0.0)
        elif "dark" in text.lower():
            vec = (0.0, 1.0, 0.0, 0.0)
        else:
            vec = (0.5, 0.5, 0.5, 0.5)
        return EmbeddingResult(embedding=vec, model="nomic-embed-text", dimensions=4, processing_time=0.01)

    engine.embed_text.side_effect = _embed
    return engine


# ==========================================
# 1. KeywordRetriever Tests
# ==========================================

def test_keyword_retriever_initialization(migrated_db):
    retriever = KeywordRetriever(migrated_db)
    assert retriever.db is migrated_db

    with pytest.raises(TypeError):
        KeywordRetriever("invalid_db")


def test_keyword_retriever_search_finds_matching_memories(migrated_db):
    mem_mgr = MemoryManager(migrated_db)
    mem_id = mem_mgr.create_memory(
        category="preference",
        content="User loves Python and FastAPI development",
        importance=4,
    )

    retriever = KeywordRetriever(migrated_db)
    results = retriever.search("Python FastAPI")

    assert len(results) >= 1
    assert results[0].memory_id == mem_id
    assert results[0].retrieval_method == "keyword"
    assert results[0].keyword_rank == 1
    assert "Python" in results[0].content


def test_keyword_retriever_handles_empty_or_no_match(migrated_db):
    retriever = KeywordRetriever(migrated_db)

    with pytest.raises(ValueError):
        retriever.search("")

    with pytest.raises(TypeError):
        retriever.search(None)  # type: ignore

    results = retriever.search("nonexistentterm12345")
    assert results == []


# ==========================================
# 2. SemanticRetriever Tests
# ==========================================

def test_semantic_retriever_indexing_and_search(migrated_db, mock_embedding_engine):
    mem_mgr = MemoryManager(migrated_db)
    mem_id1 = mem_mgr.create_memory(category="tech_stack", content="Building backend with Python", importance=5)
    mem_id2 = mem_mgr.create_memory(category="preference", content="Prefers dark theme in all IDEs", importance=3)

    retriever = SemanticRetriever(
        db_manager=migrated_db,
        embedding_engine=mock_embedding_engine,
        similarity_threshold=0.1,
    )

    indexed = retriever.index_all_memories()
    assert indexed == 2

    # Query matching python
    results = retriever.search("Tell me about Python", limit=5)
    assert len(results) >= 1
    assert results[0].memory_id == mem_id1
    assert results[0].retrieval_method == "semantic"
    assert results[0].semantic_rank == 1


def test_semantic_retriever_threshold_filtering(migrated_db, mock_embedding_engine):
    mem_mgr = MemoryManager(migrated_db)
    mem_id = mem_mgr.create_memory(category="general", content="Prefers dark theme", importance=3)

    retriever = SemanticRetriever(
        db_manager=migrated_db,
        embedding_engine=mock_embedding_engine,
        similarity_threshold=0.99,
    )
    retriever.index_memory(mem_id)

    # Orthogonal query (cosine similarity will be 0.0, below threshold 0.99)
    results = retriever.search("Python programming")
    assert len(results) == 0


# ==========================================
# 3. HybridRetriever Tests
# ==========================================

def test_hybrid_retriever_combines_keyword_and_semantic(migrated_db, mock_embedding_engine):
    mem_mgr = MemoryManager(migrated_db)
    mem_id1 = mem_mgr.create_memory(category="tech_stack", content="Expert in Python backend", importance=5)
    mem_id2 = mem_mgr.create_memory(category="preference", content="Always uses dark mode", importance=3)

    keyword_retriever = KeywordRetriever(migrated_db)
    semantic_retriever = SemanticRetriever(migrated_db, mock_embedding_engine, similarity_threshold=0.1)
    semantic_retriever.index_all_memories()

    hybrid = HybridRetriever(
        db_manager=migrated_db,
        keyword_retriever=keyword_retriever,
        semantic_retriever=semantic_retriever,
        rrf_constant=60,
    )

    results = hybrid.search(query="Python backend", limit=5)
    assert len(results) >= 1
    # mem_id1 matches both keyword and semantic
    top = results[0]
    assert top.memory_id == mem_id1
    assert top.retrieval_method == "hybrid"
    assert top.keyword_rank is not None
    assert top.semantic_rank is not None


# ==========================================
# 4. MemoryRanker Tests
# ==========================================

def test_memory_ranker_reranks_using_weighted_formula():
    ranker = MemoryRanker(
        weights=RankingWeights(relevance=0.55, importance=0.20, confidence=0.15, recency=0.10),
        recency_half_life_days=90.0,
    )

    now = datetime.now(timezone.utc)
    old = (now - timedelta(days=180)).isoformat()
    recent = now.isoformat()

    res1 = RetrievalResult(
        memory_id="m1",
        content="High importance and recency",
        category="preference",
        importance=5,
        confidence=1.0,
        created_at=recent,
        score=0.9,
        retrieval_method="hybrid",
    )
    res2 = RetrievalResult(
        memory_id="m2",
        content="Lower importance and older",
        category="preference",
        importance=1,
        confidence=0.5,
        created_at=old,
        score=0.2,
        retrieval_method="hybrid",
    )

    ranked = ranker.rank([res2, res1], limit=10, current_time=now)
    assert len(ranked) == 2
    assert ranked[0].memory_id == "m1"
    assert ranked[0].score > ranked[1].score


# ==========================================
# 5. MemoryContextBuilder Tests
# ==========================================

def test_memory_context_builder_formatting():
    builder = MemoryContextBuilder(max_tokens=500, max_memories=5)

    memories = [
        RetrievalResult(
            memory_id="m1",
            content="User prefers dark theme",
            category="preference",
            importance=5,
            confidence=1.0,
            created_at=datetime.now(timezone.utc).isoformat(),
            score=0.95,
            retrieval_method="hybrid",
        ),
        RetrievalResult(
            memory_id="m2",
            content="Working on NOVA voice assistant in Python",
            category="project",
            importance=4,
            confidence=0.9,
            created_at=datetime.now(timezone.utc).isoformat(),
            score=0.85,
            retrieval_method="hybrid",
        ),
    ]

    context = builder.build(memories)
    assert context.memory_count == 2
    assert "<long_term_memory>" in context.content
    assert "</long_term_memory>" in context.content
    assert "- [preference] User prefers dark theme" in context.content
    assert "- [project] Working on NOVA voice assistant in Python" in context.content
    assert context.estimated_tokens > 0


def test_memory_context_builder_empty():
    builder = MemoryContextBuilder()
    context = builder.build([])
    assert context.content == ""
    assert context.memory_count == 0
    assert context.estimated_tokens == 0


# ==========================================
# 6. MemoryExtractor Tests
# ==========================================

from nova.retrieval.extractor import extract_memories_from_text


def test_extract_memories_from_text():
    # Name and study
    mems1 = extract_memories_from_text("hi im thillai and i study btech")
    assert any(c[0] == "general" and "Thillai" in c[1] for c in mems1)
    assert any(c[0] == "general" and ("b.tech" in c[1].lower() or "btec" in c[1].lower()) for c in mems1)

    # Formal introduction
    mems2 = extract_memories_from_text("Hello, I am Tilay. I am studying B.Tech.")
    assert any(c[0] == "general" and "Tilay" in c[1] for c in mems2)
    assert any(c[0] == "general" and "B.Tech" in c[1] for c in mems2)

    # Preferences
    mems3 = extract_memories_from_text("I prefer dark mode in all editors")
    assert any(c[0] == "preference" and "dark mode" in c[1] for c in mems3)

    # Projects
    mems4 = extract_memories_from_text("I am working on NOVA voice assistant")
    assert any(c[0] == "project" and "NOVA" in c[1] for c in mems4)
