"""
Phase 5 — Query Intent Classification and Retrieval Tests.

Validates:
1. classify_query_intent() returns the correct intent for all query categories.
2. is_broad_personal_memory_query() backward compatibility.
3. retrieve_all_active() returns all active memories.
4. retrieve_by_category() returns only the requested category.
5. ConversationManager routes broad/category/specific queries to the right path.
6. Edge cases: empty DB, inactive memories, missing embeddings, duplicates.
"""

import pytest
from unittest.mock import MagicMock

from nova.storage.database import DatabaseManager
from nova.storage.repository import ConversationRepository
from nova.storage.memory import MemoryManager
from nova.retrieval.model import RetrievalResult
from nova.retrieval.keyword_retriever import KeywordRetriever
from nova.retrieval.semantic_retriever import SemanticRetriever
from nova.retrieval.hybrid_retriever import HybridRetriever
from nova.retrieval.ranking import MemoryRanker
from nova.retrieval.embeddings import EmbeddingEngine, EmbeddingResult
from nova.retrieval.extractor import (
    classify_query_intent,
    is_broad_personal_memory_query,
    INTENT_BROAD_PERSONAL_RECALL,
    INTENT_CATEGORY_RECALL,
    INTENT_SPECIFIC_MEMORY_RECALL,
    INTENT_MEMORY_CREATION,
    INTENT_ORDINARY_CONVERSATION,
)
from nova.llm.conversation import ConversationManager
from nova.llm.models import LLMResponse
from nova.llm.client import LLMClient


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def integrated_db(tmp_path):
    return DatabaseManager(tmp_path / "phase5_nova.db")


@pytest.fixture
def mock_embedding_engine():
    engine = MagicMock(spec=EmbeddingEngine)
    engine.model = "nomic-embed-text"
    engine.dimensions = 4

    def _embed(text: str):
        t = text.lower()
        if "ram" in t or "remind" in t:
            vec = (1.0, 0.0, 0.0, 0.0)
        elif "thillai" in t or "thilai" in t or "tilay" in t or "name" in t:
            vec = (0.0, 1.0, 0.0, 0.0)
        elif "bullet" in t or "concise" in t or "prefer" in t:
            vec = (0.0, 0.0, 1.0, 0.0)
        elif "python" in t or "pyside" in t or "nova" in t or "whisper" in t:
            vec = (0.0, 0.0, 0.0, 1.0)
        else:
            vec = (0.25, 0.25, 0.25, 0.25)
        return EmbeddingResult(embedding=vec, model="nomic-embed-text", dimensions=4, processing_time=0.001)

    engine.embed_text.side_effect = _embed
    return engine


@pytest.fixture
def mock_llm_client():
    client = MagicMock(spec=LLMClient)
    client._captured = []

    def _chat(messages, model=None):
        client._captured.clear()
        client._captured.extend(messages)
        user_msgs = [m.content for m in messages if m.role == "user"]
        return LLMResponse(
            text=f"NOVA response to: {user_msgs[-1] if user_msgs else ''}",
            model="qwen3:8b",
            processing_time=0.1,
            input_tokens=20,
            output_tokens=10,
            done=True,
        )

    client.chat.side_effect = _chat
    return client


@pytest.fixture
def five_active_memories(integrated_db):
    mem = MemoryManager(integrated_db)
    ids = []
    ids.append(mem.create_memory("general",    "User's name is Thilai.",                                                             importance=5))
    ids.append(mem.create_memory("goal",       "User reminder: Text my friend Ram about the Nova project.",                          importance=5))
    ids.append(mem.create_memory("preference", "User prefers concise explanations with bullet points and important takeaways.",       importance=5))
    ids.append(mem.create_memory("tech_stack", "User is building NOVA, an AI voice assistant using Python, PySide6, Ollama, and Whisper.", importance=5))
    ids.append(mem.create_memory("general",    "User is passionate about artificial intelligence, voice interfaces, and ML.",         importance=4))
    return ids


def _get_memory_context(messages):
    for m in messages:
        if m.role == "system" and "<long_term_memory>" in m.content:
            return m.content
    return ""


# ---------------------------------------------------------------------------
# A. classify_query_intent() — broad personal recall
# ---------------------------------------------------------------------------

class TestClassifyBroadPersonalRecall:

    @pytest.mark.parametrize("query", [
        "Tell me everything you know about me.",
        "tell me everything that you know about me",
        "Tell me everything you remember about me.",
        "Tell me everything that you remember about me.",
        "What do you know about me?",
        "What do you remember about me?",
        "What can you remember about me?",
        "What can you recall about me?",
        "Show me everything you know about me.",
        "Give me all you know about me.",
        "Tell me about myself.",
        "What have you stored about me?",
        "What do you have on me?",
        "TELL ME EVERYTHING YOU KNOW ABOUT ME",
        "Show me all you know about me",
        "everything that you know about me",
        "everything you know about me",
        "everything that you know about me and the reminders",
        "summarize what you know",
        "my profile",
        "my stored memories",
    ])
    def test_broad_queries(self, query):
        intent, cat, reason = classify_query_intent(query)
        assert intent == INTENT_BROAD_PERSONAL_RECALL, \
            f"Query {query!r} classified as {intent} (reason: {reason}), expected broad_personal_recall"

    def test_backward_compat_is_broad(self):
        assert is_broad_personal_memory_query("Tell me everything you know about me.") is True
        assert is_broad_personal_memory_query("What is an octopus?") is False


# ---------------------------------------------------------------------------
# B. classify_query_intent() — category recall
# ---------------------------------------------------------------------------

class TestClassifyCategoryRecall:

    @pytest.mark.parametrize("query,expected_cat", [
        ("What are my preferences?", "preference"),
        ("What is my preference?", "preference"),
        ("What are my interests?", "general"),
        ("What technologies am I using?", "tech_stack"),
        ("What tech am I using?", "tech_stack"),
        ("Tell me about my goals.", "goal"),
        ("Tell me about my reminders.", "goal"),
        ("What tools am I using?", "tech_stack"),
    ])
    def test_category_queries(self, query, expected_cat):
        intent, cat, reason = classify_query_intent(query)
        assert intent == INTENT_CATEGORY_RECALL, \
            f"Query {query!r} classified as {intent}, expected category_recall"
        assert cat == expected_cat, \
            f"Query {query!r} → category {cat!r}, expected {expected_cat!r}"


# ---------------------------------------------------------------------------
# C. classify_query_intent() — specific memory recall
# ---------------------------------------------------------------------------

class TestClassifySpecificMemoryRecall:

    @pytest.mark.parametrize("query", [
        "What reminder did I ask you to remember?",
        "What did I ask you to remember?",
        "Do you remember my name?",
        "What was my name?",
    ])
    def test_specific_queries(self, query):
        intent, cat, reason = classify_query_intent(query)
        assert intent == INTENT_SPECIFIC_MEMORY_RECALL, \
            f"Query {query!r} classified as {intent}, expected specific_memory_recall"


# ---------------------------------------------------------------------------
# D. classify_query_intent() — memory creation
# ---------------------------------------------------------------------------

class TestClassifyMemoryCreation:

    @pytest.mark.parametrize("query", [
        "Remember I need to text Ram about the NOVA project.",
        "Remember that I have a meeting tomorrow.",
        "Don't forget that I need to buy milk.",
        "Remind me to call Mom.",
    ])
    def test_creation_queries(self, query):
        intent, cat, reason = classify_query_intent(query)
        assert intent == INTENT_MEMORY_CREATION, \
            f"Query {query!r} classified as {intent}, expected memory_creation"


# ---------------------------------------------------------------------------
# E. classify_query_intent() — ordinary conversation
# ---------------------------------------------------------------------------

class TestClassifyOrdinaryConversation:

    @pytest.mark.parametrize("query", [
        "What is an octopus?",
        "Explain supervised learning.",
        "What is the capital of France?",
        "What is machine learning?",
        "How does gravity work?",
    ])
    def test_ordinary_queries(self, query):
        intent, cat, reason = classify_query_intent(query)
        assert intent == INTENT_ORDINARY_CONVERSATION, \
            f"Query {query!r} classified as {intent}, expected ordinary_conversation"

    def test_empty_string(self):
        intent, _, _ = classify_query_intent("")
        assert intent == INTENT_ORDINARY_CONVERSATION

    def test_none_input(self):
        intent, _, _ = classify_query_intent(None)  # type: ignore[arg-type]
        assert intent == INTENT_ORDINARY_CONVERSATION


# ---------------------------------------------------------------------------
# F. retrieve_all_active()
# ---------------------------------------------------------------------------

class TestRetrieveAllActive:

    def _build_hybrid(self, db, engine):
        kw = KeywordRetriever(db)
        sem = SemanticRetriever(db, engine, similarity_threshold=0.48)
        return HybridRetriever(db, kw, sem)

    def test_returns_all_active(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_all_active(limit=20)
        assert len(results) == 5

    def test_all_method_broad_active(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        for r in hybrid.retrieve_all_active():
            assert isinstance(r, RetrievalResult)
            assert r.retrieval_method == "broad_active"

    def test_sorted_by_importance(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_all_active()
        importances = [r.importance for r in results]
        assert importances == sorted(importances, reverse=True)

    def test_respects_limit(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        assert len(hybrid.retrieve_all_active(limit=3)) == 3

    def test_excludes_inactive(self, integrated_db, mock_embedding_engine, five_active_memories):
        with integrated_db.session() as conn:
            conn.execute("UPDATE user_memories SET status='superseded' WHERE memory_id=?",
                         (five_active_memories[0],))
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_all_active()
        assert len(results) == 4
        assert five_active_memories[0] not in {r.memory_id for r in results}

    def test_empty_db(self, integrated_db, mock_embedding_engine):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        assert hybrid.retrieve_all_active() == []


# ---------------------------------------------------------------------------
# G. retrieve_by_category()
# ---------------------------------------------------------------------------

class TestRetrieveByCategory:

    def _build_hybrid(self, db, engine):
        kw = KeywordRetriever(db)
        sem = SemanticRetriever(db, engine, similarity_threshold=0.48)
        return HybridRetriever(db, kw, sem)

    def test_returns_only_matching_category(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_by_category("preference")
        assert len(results) == 1
        assert results[0].category == "preference"
        assert "concise" in results[0].content.lower()

    def test_returns_goal_memories(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_by_category("goal")
        assert len(results) == 1
        assert "Ram" in results[0].content

    def test_returns_tech_stack(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_by_category("tech_stack")
        assert len(results) == 1
        assert "Python" in results[0].content

    def test_returns_multiple_general(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        results = hybrid.retrieve_by_category("general")
        assert len(results) == 2  # name + interests

    def test_method_is_category_filter(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        for r in hybrid.retrieve_by_category("goal"):
            assert r.retrieval_method == "category_filter"

    def test_nonexistent_category(self, integrated_db, mock_embedding_engine, five_active_memories):
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        assert hybrid.retrieve_by_category("nonexistent") == []

    def test_excludes_inactive_in_category(self, integrated_db, mock_embedding_engine, five_active_memories):
        with integrated_db.session() as conn:
            conn.execute("UPDATE user_memories SET status='superseded' WHERE category='goal'")
        hybrid = self._build_hybrid(integrated_db, mock_embedding_engine)
        assert hybrid.retrieve_by_category("goal") == []


# ---------------------------------------------------------------------------
# H. ConversationManager routing — broad queries inject all memories
# ---------------------------------------------------------------------------

class TestConversationManagerRouting:

    def _build_manager(self, db, engine, llm):
        repo = ConversationRepository(db)
        kw = KeywordRetriever(db)
        sem = SemanticRetriever(db, engine, similarity_threshold=0.48)
        sem.index_all_memories()
        hybrid = HybridRetriever(db, kw, sem)
        ranker = MemoryRanker()
        manager = ConversationManager(repository=repo, llm=llm, hybrid_retriever=hybrid, ranker=ranker)
        return manager, repo

    def test_broad_query_injects_all_memories(self, integrated_db, mock_embedding_engine, mock_llm_client, five_active_memories):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Broad test")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert "Thilai" in mem_ctx
        assert "Ram" in mem_ctx
        assert "concise" in mem_ctx.lower() or "bullet" in mem_ctx.lower()
        assert "Python" in mem_ctx

    def test_broad_variant_everything_about_me(self, integrated_db, mock_embedding_engine, mock_llm_client, five_active_memories):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Fragment test")
        manager.process_message(conv_id, "everything that you know about me")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        lines = [l.strip() for l in mem_ctx.splitlines() if l.strip().startswith("- [")]
        assert len(lines) == 5, f"Expected 5 memory lines, got {len(lines)}: {lines}"

    def test_broad_with_trailing_phrase(self, integrated_db, mock_embedding_engine, mock_llm_client, five_active_memories):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Trailing phrase test")
        manager.process_message(conv_id, "everything that you know about me and the reminders")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert "Ram" in mem_ctx
        assert "Thilai" in mem_ctx

    def test_category_query_injects_only_matching(self, integrated_db, mock_embedding_engine, mock_llm_client, five_active_memories):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Category test")
        manager.process_message(conv_id, "What are my preferences?")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert "concise" in mem_ctx.lower() or "bullet" in mem_ctx.lower()
        # Should NOT contain unrelated memories
        assert "Ram" not in mem_ctx
        assert "Python" not in mem_ctx

    def test_specific_query_uses_hybrid(self, integrated_db, mock_embedding_engine, mock_llm_client, five_active_memories):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Specific test")
        manager.process_message(conv_id, "What reminder did I ask you to remember?")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert "Ram" in mem_ctx

    def test_broad_query_cross_conversation(self, integrated_db, mock_embedding_engine, mock_llm_client):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_a = repo.create_conversation("Conv A")
        manager.process_message(conv_a, "My name is Thilai and I study B.Tech.")
        conv_b = repo.create_conversation("Conv B")
        assert len(repo.get_recent_messages(conv_b, 10)) == 0
        manager.process_message(conv_b, "Tell me everything you know about me.")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert "Thilai" in mem_ctx
        user_turns = [m.content for m in mock_llm_client._captured if m.role == "user"]
        assert user_turns == ["Tell me everything you know about me."]

    def test_broad_query_empty_db(self, integrated_db, mock_embedding_engine, mock_llm_client):
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Empty DB")
        response = manager.process_message(conv_id, "Tell me everything you know about me.")
        assert response is not None
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert mem_ctx == ""

    def test_inactive_memories_excluded_from_broad(self, integrated_db, mock_embedding_engine, mock_llm_client, five_active_memories):
        with integrated_db.session() as conn:
            conn.execute("UPDATE user_memories SET status='superseded' WHERE memory_id=?",
                         (five_active_memories[0],))
        manager, repo = self._build_manager(integrated_db, mock_embedding_engine, mock_llm_client)
        conv_id = repo.create_conversation("Inactive test")
        manager.process_message(conv_id, "What do you know about me?")
        mem_ctx = _get_memory_context(mock_llm_client._captured)
        assert "Ram" in mem_ctx
        lines = [l.strip() for l in mem_ctx.splitlines() if l.strip().startswith("- [")]
        assert len(lines) == 4


# ---------------------------------------------------------------------------
# I. Database record count vs display (the 5-vs-4 bug fix verification)
# ---------------------------------------------------------------------------

class TestDatabaseCountMatchesDisplay:

    def test_all_active_memories_retrievable(self, integrated_db, mock_embedding_engine, five_active_memories):
        kw = KeywordRetriever(integrated_db)
        sem = SemanticRetriever(integrated_db, mock_embedding_engine, similarity_threshold=0.48)
        hybrid = HybridRetriever(integrated_db, kw, sem)
        mem = MemoryManager(integrated_db)
        active_in_db = mem.get_active_memories()
        all_active = hybrid.retrieve_all_active(limit=100)
        assert len(active_in_db) == len(all_active), \
            f"DB reports {len(active_in_db)} active, retrieve_all_active returns {len(all_active)}"
        assert len(all_active) == 5
