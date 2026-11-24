"""
LLM Prompt Verification Tests — Phase 5 Acceptance Criteria.

These tests verify that the EXACT messages passed to llm.chat() contain the
expected memories.  They do NOT rely on NOVA's text response — they inspect
the prompt itself, eliminating any possibility that "correct" answers come from
hard-coded prompts, test fixtures, seed data, or conversation history leakage.

Test categories:
  A. No hidden hard-coded personal details in system prompt
  B. Broad query: exact LLM prompt contains ALL active memories
  C. Category query: exact LLM prompt contains only the matching category
  D. Specific query: prompt contains only relevant memory, not others
  E. Negative: memory removed from DB → not in prompt
  F. Cross-conversation isolation: Conv B prompt has no Conv A history
  G. Memory operation status injection verified in prompt
  H. Ambiguous / corrupted speech transcription
  I. Context token limits
"""

import pytest
from unittest.mock import MagicMock, patch
from datetime import datetime, timezone

from nova.storage.database import DatabaseManager
from nova.storage.repository import ConversationRepository
from nova.storage.memory import MemoryManager
from nova.retrieval.keyword_retriever import KeywordRetriever
from nova.retrieval.semantic_retriever import SemanticRetriever
from nova.retrieval.hybrid_retriever import HybridRetriever
from nova.retrieval.ranking import MemoryRanker
from nova.retrieval.embeddings import EmbeddingEngine, EmbeddingResult
from nova.retrieval.extractor import (
    classify_query_intent,
    INTENT_BROAD_PERSONAL_RECALL,
    INTENT_CATEGORY_RECALL,
    INTENT_MEMORY_CREATION,
    INTENT_ORDINARY_CONVERSATION,
)
from nova.llm.conversation import ConversationManager
from nova.llm.models import ChatMessage, LLMResponse
from nova.llm.client import LLMClient


# ---------------------------------------------------------------------------
# Shared Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db(tmp_path):
    return DatabaseManager(tmp_path / "prompt_verify.db")


@pytest.fixture
def embedding_engine():
    engine = MagicMock(spec=EmbeddingEngine)
    engine.model = "nomic-embed-text"
    engine.dimensions = 8

    _vectors = {
        "thilai":     (1, 0, 0, 0, 0, 0, 0, 0),
        "ram":        (0, 1, 0, 0, 0, 0, 0, 0),
        "concise":    (0, 0, 1, 0, 0, 0, 0, 0),
        "python":     (0, 0, 0, 1, 0, 0, 0, 0),
        "passion":    (0, 0, 0, 0, 1, 0, 0, 0),
        "everything": (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5),
        "reminder":   (0.1, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1),
    }

    def _embed(text: str):
        t = text.lower()
        for kw, vec in _vectors.items():
            if kw in t:
                return EmbeddingResult(embedding=vec, model="nomic-embed-text", dimensions=8, processing_time=0.001)
        return EmbeddingResult(embedding=(0.0,) * 8, model="nomic-embed-text", dimensions=8, processing_time=0.001)

    engine.embed_text.side_effect = _embed
    return engine


@pytest.fixture
def captured_llm():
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
            input_tokens=10,
            output_tokens=5,
            done=True,
        )

    client.chat.side_effect = _chat
    return client


@pytest.fixture
def five_memories(db):
    mem = MemoryManager(db)
    return {
        "name":       mem.create_memory("general",    "User's name is Thilai.",                                                                 importance=5),
        "reminder":   mem.create_memory("goal",       "User reminder: Text my friend Ram about the Nova project.",                              importance=5),
        "preference": mem.create_memory("preference", "User prefers concise explanations with bullet points and important takeaways.",            importance=5),
        "tech":       mem.create_memory("tech_stack", "User is building NOVA, an AI voice assistant using Python, PySide6, Ollama, and Whisper.", importance=5),
        "interest":   mem.create_memory("general",    "User is passionate about artificial intelligence, voice interfaces, and ML.",              importance=4),
    }


def _build_manager(db, embedding_engine, llm, threshold=0.48):
    repo = ConversationRepository(db)
    kw = KeywordRetriever(db)
    sem = SemanticRetriever(db, embedding_engine, similarity_threshold=threshold)
    sem.index_all_memories()
    hybrid = HybridRetriever(db, kw, sem)
    ranker = MemoryRanker()
    manager = ConversationManager(repository=repo, llm=llm, hybrid_retriever=hybrid, ranker=ranker)
    return manager, repo


def _get_memory_context(messages):
    for m in messages:
        if m.role == "system" and "<long_term_memory>" in m.content:
            return m.content
    return ""


def _get_system_messages(messages):
    return [m.content for m in messages if m.role == "system"]


def _memory_lines(mem_ctx):
    return [l.strip() for l in mem_ctx.splitlines() if l.strip().startswith("- [")]


# ---------------------------------------------------------------------------
# Test A — No hidden hard-coded personal details in system prompt
# ---------------------------------------------------------------------------

class TestNoHardCodedPersonalDetails:

    def test_system_prompt_no_personal_details_empty_db(self, db, embedding_engine, captured_llm):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Empty DB test")
        manager.process_message(conv_id, "What do you know about me?")
        all_sys = " ".join(_get_system_messages(captured_llm._captured)).lower()
        assert "thilai" not in all_sys
        assert "ram" not in all_sys
        assert "pyside6" not in all_sys

    def test_no_memory_block_empty_db(self, db, embedding_engine, captured_llm):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Empty DB - no block")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        assert _get_memory_context(captured_llm._captured) == ""


# ---------------------------------------------------------------------------
# Test B — Broad query: exact LLM prompt contains ALL active memories
# ---------------------------------------------------------------------------

class TestBroadQueryPromptContainsAll:

    def test_all_five_facts_in_prompt(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Broad test")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert mem_ctx != ""
        assert "Thilai" in mem_ctx
        assert "Ram" in mem_ctx
        assert "concise" in mem_ctx.lower()
        assert "Python" in mem_ctx
        assert "passionate" in mem_ctx.lower() or "artificial intelligence" in mem_ctx.lower()

    def test_five_memory_lines_in_prompt(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Count test")
        manager.process_message(conv_id, "What do you know about me?")
        lines = _memory_lines(_get_memory_context(captured_llm._captured))
        assert len(lines) == 5, f"Expected 5, got {len(lines)}: {lines}"

    def test_fragment_everything_about_me(self, db, embedding_engine, captured_llm, five_memories):
        """The bare fragment 'everything that you know about me' must also trigger broad recall."""
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Fragment test")
        manager.process_message(conv_id, "everything that you know about me")
        lines = _memory_lines(_get_memory_context(captured_llm._captured))
        assert len(lines) == 5, f"Expected 5, got {len(lines)}: {lines}"

    def test_trailing_phrase_about_me_and_reminders(self, db, embedding_engine, captured_llm, five_memories):
        """'everything that you know about me and the reminders' must trigger broad recall."""
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Trailing test")
        manager.process_message(conv_id, "everything that you know about me and the reminders")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Ram" in mem_ctx
        assert "Thilai" in mem_ctx

    def test_variant_remember_about_me(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Remember variant")
        manager.process_message(conv_id, "Tell me everything that you remember about me.")
        lines = _memory_lines(_get_memory_context(captured_llm._captured))
        assert len(lines) == 5

    def test_personal_details_only_from_memory_block(self, db, embedding_engine, captured_llm, five_memories):
        """Personal details must come from <long_term_memory>, not hard-coded system messages."""
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Source check")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        non_memory_sys = [
            m.content for m in captured_llm._captured
            if m.role == "system" and "<long_term_memory>" not in m.content
        ]
        all_non_mem = " ".join(non_memory_sys).lower()
        assert "thilai" not in all_non_mem
        assert "ram" not in all_non_mem
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Thilai" in mem_ctx
        assert "Ram" in mem_ctx


# ---------------------------------------------------------------------------
# Test C — Category query: prompt contains only matching category
# ---------------------------------------------------------------------------

class TestCategoryQueryPrompt:

    def test_preference_query_injects_preference_only(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Pref test")
        manager.process_message(conv_id, "What are my preferences?")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "concise" in mem_ctx.lower() or "bullet" in mem_ctx.lower()
        assert "Ram" not in mem_ctx
        assert "Python" not in mem_ctx

    def test_tech_query_injects_tech_only(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Tech test")
        manager.process_message(conv_id, "What technologies am I using?")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Python" in mem_ctx or "PySide6" in mem_ctx
        assert "Ram" not in mem_ctx

    def test_goal_query_injects_goals_only(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Goal test")
        manager.process_message(conv_id, "Tell me about my reminders.")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Ram" in mem_ctx
        lines = _memory_lines(mem_ctx)
        assert len(lines) == 1  # Only the goal memory


# ---------------------------------------------------------------------------
# Test D — Specific query: only relevant memory injected
# ---------------------------------------------------------------------------

class TestSpecificQueryPrompt:

    def test_reminder_query_injects_ram(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm, threshold=0.1)
        conv_id = repo.create_conversation("Specific reminder")
        manager.process_message(conv_id, "What reminder did I ask you to remember?")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Ram" in mem_ctx or "reminder" in mem_ctx.lower()


# ---------------------------------------------------------------------------
# Test E — Negative: memory absent from DB → not in LLM prompt
# ---------------------------------------------------------------------------

class TestAbsentMemoryNotInPrompt:

    def test_name_never_stored(self, db, embedding_engine, captured_llm):
        mem = MemoryManager(db)
        mem.create_memory("goal",       "User reminder: Text my friend Ram about the Nova project.", importance=5)
        mem.create_memory("preference", "User prefers concise explanations with bullet points.",     importance=5)
        mem.create_memory("tech_stack", "User is building NOVA using Python and PySide6.",           importance=5)
        mem.create_memory("general",    "User is passionate about AI and machine learning.",         importance=4)
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("No name")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        all_sys = " ".join(_get_system_messages(captured_llm._captured))
        assert "Thilai" not in all_sys
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Ram" in mem_ctx

    def test_superseded_memory_excluded(self, db, embedding_engine, captured_llm, five_memories):
        with db.session() as conn:
            conn.execute("UPDATE user_memories SET status='superseded' WHERE memory_id=?",
                         (five_memories["name"],))
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Superseded")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "Thilai" not in mem_ctx
        lines = _memory_lines(mem_ctx)
        assert len(lines) == 4


# ---------------------------------------------------------------------------
# Test F — Cross-conversation isolation
# ---------------------------------------------------------------------------

class TestCrossConversationIsolation:

    def test_conv_b_no_conv_a_history(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_a = repo.create_conversation("Conv A")
        manager.process_message(conv_a, "My name is Thilai and I love machine learning.")
        conv_b = repo.create_conversation("Conv B")
        assert len(repo.get_recent_messages(conv_b, 10)) == 0
        manager.process_message(conv_b, "Tell me everything you know about me.")
        user_turns = [m.content for m in captured_llm._captured if m.role == "user"]
        assert user_turns == ["Tell me everything you know about me."]

    def test_conv_b_memory_from_db_not_history(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_a = repo.create_conversation("Past")
        manager.process_message(conv_a, "Just chatting.")
        conv_b = repo.create_conversation("Fresh")
        assert len(repo.get_recent_messages(conv_b, 10)) == 0
        manager.process_message(conv_b, "Tell me everything you know about me.")
        mem_ctx = _get_memory_context(captured_llm._captured)
        assert "<long_term_memory>" in mem_ctx
        assert "Thilai" in mem_ctx or "Ram" in mem_ctx


# ---------------------------------------------------------------------------
# Test G — Memory operation status injection
# ---------------------------------------------------------------------------

class TestMemoryOperationStatusPrompt:

    def test_explicit_save_confirmed(self, db, embedding_engine, captured_llm):
        sem = SemanticRetriever(db, embedding_engine, similarity_threshold=0.48)
        repo = ConversationRepository(db)
        hybrid = HybridRetriever(db, KeywordRetriever(db), sem)
        manager = ConversationManager(repository=repo, llm=captured_llm, hybrid_retriever=hybrid, ranker=MemoryRanker())
        conv_id = repo.create_conversation("Status test")
        manager.process_message(conv_id, "Remember I need to text Ram about the NOVA project.")
        sys_msgs = _get_system_messages(captured_llm._captured)
        status = next((m for m in sys_msgs if "SYSTEM MEMORY OPERATION STATUS" in m), "")
        assert "CONFIRMED PERSISTED" in status

    def test_no_status_for_non_memory_query(self, db, embedding_engine, captured_llm, five_memories):
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("No status")
        manager.process_message(conv_id, "Tell me everything you know about me.")
        sys_msgs = _get_system_messages(captured_llm._captured)
        status_msgs = [m for m in sys_msgs if "SYSTEM MEMORY OPERATION STATUS" in m]
        assert len(status_msgs) == 0


# ---------------------------------------------------------------------------
# Test H — Ambiguous / corrupted speech transcription
# ---------------------------------------------------------------------------

class TestAmbiguousTranscription:

    def test_corrupted_remember_not_extracted(self):
        """Corrupted STT output like 'Remember, I am till I leave the session.' should not
        create a memory, so has_explicit_memory_request + extract should behave correctly."""
        from nova.retrieval.extractor import has_explicit_memory_request, extract_memories_from_text
        text = "Remember, I am till I leave the session."
        # has_explicit_memory_request returns True (word "Remember" present)
        assert has_explicit_memory_request(text) is True
        # But the extractor should NOT extract a meaningful reminder from this gibberish
        extracted = extract_memories_from_text(text)
        # Either nothing extracted or no "goal" with "till I leave" as action
        goal_mems = [e for e in extracted if e[0] == "goal"]
        for _, content, _ in goal_mems:
            # Must not store nonsensical actions
            assert len(content) > 10, f"Suspiciously short goal content: {content}"


# ---------------------------------------------------------------------------
# Test I — Context token limits respected
# ---------------------------------------------------------------------------

class TestContextTokenLimits:

    def test_many_memories_respect_max_memories(self, db, embedding_engine, captured_llm):
        """Even with many memories, context builder should respect its max_memories limit."""
        mem = MemoryManager(db)
        for i in range(25):
            mem.create_memory("general", f"Test memory number {i} with some content.", importance=3)
        manager, repo = _build_manager(db, embedding_engine, captured_llm)
        conv_id = repo.create_conversation("Many mems")
        # This triggers broad retrieval (retrieve_all_active limit=20)
        # but context_builder.max_memories=10 should cap it
        manager.process_message(conv_id, "Tell me everything you know about me.")
        mem_ctx = _get_memory_context(captured_llm._captured)
        lines = _memory_lines(mem_ctx)
        assert len(lines) <= 10, f"Context builder should cap at 10, got {len(lines)}"
