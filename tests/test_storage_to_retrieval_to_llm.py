"""
Integration tests for Storage -> Retrieval -> LLM pipeline.

Validates:
1. Complete data flow from DatabaseManager & MemoryManager to Keyword, Semantic, and Hybrid Retrievers.
2. Ranking and Context Builder generation of LLM prompts.
3. ConversationManager integration with Repository and LLMClient.
4. Identification and handling of the `retrieve` vs `search` method discrepancy.
5. Conversation persistence in the repository across turns.
"""

from datetime import datetime, timezone
from unittest.mock import MagicMock
import pytest

from nova.storage.database import DatabaseManager
from nova.storage.repository import ConversationRepository
from nova.storage.memory import MemoryManager
from nova.retrieval.model import RetrievalResult
from nova.retrieval.keyword_retriever import KeywordRetriever
from nova.retrieval.semantic_retriever import SemanticRetriever
from nova.retrieval.hybrid_retriever import HybridRetriever
from nova.retrieval.ranking import MemoryRanker
from nova.retrieval.context_builder import MemoryContextBuilder
from nova.retrieval.embeddings import EmbeddingEngine, EmbeddingResult
from nova.llm.conversation import ConversationManager
from nova.llm.models import ChatMessage, LLMResponse
from nova.llm.client import LLMClient


@pytest.fixture
def integrated_db(tmp_path):
    """Database fixture with full V3 schema."""
    db_path = tmp_path / "integrated_nova.db"
    return DatabaseManager(db_path)


@pytest.fixture
def mock_embedding_engine():
    engine = MagicMock(spec=EmbeddingEngine)
    engine.model = "nomic-embed-text"
    engine.dimensions = 4

    def _embed(text: str):
        t = text.lower()
        if "audio" in t or "mic" in t:
            vec = (1.0, 0.0, 0.0, 0.0)
        elif "python" in t or "code" in t:
            vec = (0.0, 1.0, 0.0, 0.0)
        else:
            vec = (0.5, 0.5, 0.0, 0.0)
        return EmbeddingResult(embedding=vec, model="nomic-embed-text", dimensions=4, processing_time=0.005)

    engine.embed_text.side_effect = _embed
    return engine


@pytest.fixture
def mock_llm_client():
    client = MagicMock(spec=LLMClient)

    def _chat(messages, model=None):
        user_msgs = [m.content for m in messages if m.role == "user"]
        last_user = user_msgs[-1] if user_msgs else ""
        return LLMResponse(
            text=f"NOVA response to: {last_user}",
            model="qwen3:8b",
            processing_time=0.15,
            input_tokens=25,
            output_tokens=15,
            done=True,
        )

    client.chat.side_effect = _chat
    return client


def test_storage_to_retrieval_flow(integrated_db, mock_embedding_engine):
    """Verify that stored memories can be retrieved via Keyword, Semantic, and Hybrid retrievers."""
    mem_mgr = MemoryManager(integrated_db)

    # 1. Store memories in Database
    m1 = mem_mgr.create_memory(
        category="preference",
        content="User uses external USB microphone for recording audio",
        importance=5,
    )
    m2 = mem_mgr.create_memory(
        category="tech_stack",
        content="NOVA is developed in Python using PySide6 and Ollama",
        importance=4,
    )

    # 2. Index memories for semantic search
    semantic_retriever = SemanticRetriever(
        db_manager=integrated_db,
        embedding_engine=mock_embedding_engine,
        similarity_threshold=0.1,
    )
    indexed_count = semantic_retriever.index_all_memories()
    assert indexed_count == 2

    # 3. Test Keyword search
    keyword_retriever = KeywordRetriever(integrated_db)
    kw_results = keyword_retriever.search("microphone audio")
    assert len(kw_results) >= 1
    assert kw_results[0].memory_id == m1

    # 4. Test Semantic search
    sem_results = semantic_retriever.search("microphone hardware")
    assert len(sem_results) >= 1
    assert sem_results[0].memory_id == m1

    # 5. Test Hybrid search
    hybrid_retriever = HybridRetriever(
        db_manager=integrated_db,
        keyword_retriever=keyword_retriever,
        semantic_retriever=semantic_retriever,
    )
    hybrid_results = hybrid_retriever.search("microphone audio")
    assert len(hybrid_results) >= 1
    assert hybrid_results[0].memory_id == m1

    # 6. Test Ranker
    ranker = MemoryRanker()
    ranked_results = ranker.rank(hybrid_results, limit=5)
    assert len(ranked_results) >= 1
    assert ranked_results[0].memory_id == m1

    # 7. Test Context Builder
    builder = MemoryContextBuilder(max_tokens=800, max_memories=5)
    context = builder.build(ranked_results)
    assert "<long_term_memory>" in context.content
    assert "User uses external USB microphone" in context.content


def test_conversation_manager_direct_hybrid_retriever_injects_memory(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """
    Verifies that HybridRetriever directly integrates with ConversationManager
    without needing an adapter, properly injecting ranked long-term memory into LLM.
    """
    mem_mgr = MemoryManager(integrated_db)
    mem_mgr.create_memory(
        category="preference",
        content="User prefers concise answers",
        importance=5,
    )

    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Direct Integration Test")

    keyword_retriever = KeywordRetriever(integrated_db)
    semantic_retriever = SemanticRetriever(
        integrated_db, mock_embedding_engine, similarity_threshold=0.1
    )
    semantic_retriever.index_all_memories()

    hybrid_retriever = HybridRetriever(
        integrated_db, keyword_retriever, semantic_retriever
    )
    ranker = MemoryRanker()

    manager = ConversationManager(
        repository=repo,
        llm=mock_llm_client,
        hybrid_retriever=hybrid_retriever,
        ranker=ranker,
    )

    response = manager.process_message(conv_id, "How should you answer?")
    assert response.text == "NOVA response to: How should you answer?"

    calls = mock_llm_client.chat.call_args_list
    messages_sent = calls[0].kwargs["messages"]
    system_contents = [m.content for m in messages_sent if m.role == "system"]
    assert any("<long_term_memory>" in c for c in system_contents)
    assert any("User prefers concise answers" in c for c in system_contents)


def test_conversation_manager_with_retriever_adapter_injects_memory(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """
    Verifies that when the retriever provides the expected `retrieve` method (or an adapter wrapping `search`),
    the long-term memory is properly extracted, ranked, formatted, and injected into the LLM prompt,
    and the exchange is persisted into SQLite.
    """
    mem_mgr = MemoryManager(integrated_db)
    mem_mgr.create_memory(
        category="preference",
        content="User prefers concise bullet points",
        importance=5,
    )

    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Adapter Test")

    keyword_retriever = KeywordRetriever(integrated_db)
    semantic_retriever = SemanticRetriever(
        integrated_db, mock_embedding_engine, similarity_threshold=0.1
    )
    semantic_retriever.index_all_memories()

    hybrid_retriever = HybridRetriever(
        integrated_db, keyword_retriever, semantic_retriever
    )

    # Provide adapter that aliases search to retrieve
    class RetrieverAdapter:
        def __init__(self, inner):
            self.inner = inner

        def retrieve(self, query):
            return self.inner.search(query)

    adapter = RetrieverAdapter(hybrid_retriever)
    ranker = MemoryRanker()

    manager = ConversationManager(
        repository=repo,
        llm=mock_llm_client,
        hybrid_retriever=adapter,
        ranker=ranker,
    )

    response = manager.process_message(conv_id, "How should you answer?")
    assert response.text == "NOVA response to: How should you answer?"

    # Check that memory context was injected into LLM messages!
    calls = mock_llm_client.chat.call_args_list
    messages_sent = calls[0].kwargs["messages"]
    system_contents = [m.content for m in messages_sent if m.role == "system"]
    assert any("<long_term_memory>" in c for c in system_contents)
    assert any("User prefers concise bullet points" in c for c in system_contents)

    # Check that exchange was saved in repository
    history = repo.get_messages(conv_id)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[0]["content"] == "How should you answer?"
    assert history[1]["role"] == "assistant"
    assert history[1]["content"] == "NOVA response to: How should you answer?"


def test_multi_turn_history_preservation(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """Verifies that multi-turn exchanges maintain context across multiple user interactions."""
    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Multi-turn Session")

    class SimpleRetriever:
        def retrieve(self, query):
            return []

    manager = ConversationManager(
        repository=repo,
        llm=mock_llm_client,
        hybrid_retriever=SimpleRetriever(),
        ranker=MemoryRanker(),
    )

    # Turn 1
    manager.process_message(conv_id, "Turn 1: My name is Alice.")
    # Turn 2
    manager.process_message(conv_id, "Turn 2: What was my name?")

    # Verify history in database
    history = repo.get_messages(conv_id)
    assert len(history) == 4
    assert history[0]["content"] == "Turn 1: My name is Alice."
    assert history[1]["content"] == "NOVA response to: Turn 1: My name is Alice."
    assert history[2]["content"] == "Turn 2: What was my name?"
    assert history[3]["content"] == "NOVA response to: Turn 2: What was my name?"

    # Verify messages sent to LLM on Turn 2 included Turn 1 history
    turn2_messages = mock_llm_client.chat.call_args_list[1].kwargs["messages"]
    roles_and_contents = [(m.role, m.content) for m in turn2_messages]
    assert ("user", "Turn 1: My name is Alice.") in roles_and_contents
    assert ("assistant", "NOVA response to: Turn 1: My name is Alice.") in roles_and_contents
    assert ("user", "Turn 2: What was my name?") in roles_and_contents


def test_user_identity_extraction_and_subsequent_recall(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """
    Verifies that when a user states their name and studies in Turn 1,
    the memory is automatically extracted, stored, and indexed,
    and subsequently retrieved and provided as context in Turn 2.
    """
    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Identity Session")

    keyword_retriever = KeywordRetriever(integrated_db)
    semantic_retriever = SemanticRetriever(
        integrated_db, mock_embedding_engine, similarity_threshold=0.1
    )
    hybrid_retriever = HybridRetriever(
        integrated_db, keyword_retriever, semantic_retriever
    )
    ranker = MemoryRanker()

    manager = ConversationManager(
        repository=repo,
        llm=mock_llm_client,
        hybrid_retriever=hybrid_retriever,
        ranker=ranker,
    )

    # Turn 1: User introduces themselves
    manager.process_message(conv_id, "hi im thillai and i study btech")

    # Verify that memories were extracted and stored in user_memories
    mem_mgr = MemoryManager(integrated_db)
    active_mems = mem_mgr.get_active_memories()
    contents = [m["memory_content"] for m in active_mems]
    assert any("Thillai" in c for c in contents)
    assert any("b.tech" in c.lower() or "btec" in c.lower() for c in contents)

    # Turn 2: User asks in a NEW conversation if NOVA remembers their name
    new_conv_id = repo.create_conversation("Separate Conversation")
    manager.process_message(new_conv_id, "Do you remember my name?")

    # Verify that the LLM received the extracted memory even in a different conversation!
    turn2_call = mock_llm_client.chat.call_args_list[-1]
    turn2_messages = turn2_call.kwargs["messages"]
    system_contents = [m.content for m in turn2_messages if m.role == "system"]
    assert any("Thillai" in c for c in system_contents)


def test_clean_cross_conversation_recall_isolation(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """
    Rigorously verifies that Conversation B recalls long-term memory
    WITHOUT having any messages in Conversation B's message history.
    """
    repo = ConversationRepository(integrated_db)
    conv_a = repo.create_conversation("Conversation A - Storing Facts")
    conv_b = repo.create_conversation("Conversation B - Fresh Session")

    keyword_retriever = KeywordRetriever(integrated_db)
    semantic_retriever = SemanticRetriever(
        integrated_db, mock_embedding_engine, similarity_threshold=0.1
    )
    hybrid_retriever = HybridRetriever(
        integrated_db, keyword_retriever, semantic_retriever
    )
    ranker = MemoryRanker()

    manager = ConversationManager(
        repository=repo,
        llm=mock_llm_client,
        hybrid_retriever=hybrid_retriever,
        ranker=ranker,
    )

    # 1. State facts in Conversation A
    manager.process_message(conv_a, "Hello, I am Thillai. I study B.Tech and I love apples.")

    # 2. In Conversation B, check that history is completely clean
    history_b = repo.get_recent_messages(conv_b, 10)
    assert len(history_b) == 0  # Zero prior messages in Conversation B!

    # 3. Ask question in Conversation B
    manager.process_message(conv_b, "What is my name?")

    # 4. Inspect the exact messages passed to LLM for this turn
    last_call = mock_llm_client.chat.call_args_list[-1]
    sent_msgs = last_call.kwargs["messages"]

    # History in sent_msgs should only have the current user question, no prior user messages from Conv A
    user_turns = [m.content for m in sent_msgs if m.role == "user"]
    assert user_turns == ["What is my name?"]

    # Memory context MUST contain the extracted fact
    system_msgs = [m.content for m in sent_msgs if m.role == "system"]
    memory_msg = next((m for m in system_msgs if "<long_term_memory>" in m), "")
    assert "Thillai" in memory_msg


def test_negative_control_unknown_fact(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """
    Verifies that asking about unrecorded facts does NOT inject false memories.
    """
    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Negative Control Session")

    keyword_retriever = KeywordRetriever(integrated_db)
    semantic_retriever = SemanticRetriever(
        integrated_db, mock_embedding_engine, similarity_threshold=0.1
    )
    hybrid_retriever = HybridRetriever(
        integrated_db, keyword_retriever, semantic_retriever
    )
    ranker = MemoryRanker()

    manager = ConversationManager(
        repository=repo,
        llm=mock_llm_client,
        hybrid_retriever=hybrid_retriever,
        ranker=ranker,
    )

    manager.process_message(conv_id, "What is my pet's name?")

    last_call = mock_llm_client.chat.call_args_list[-1]
    sent_msgs = last_call.kwargs["messages"]
    system_msgs = [m.content for m in sent_msgs if m.role == "system"]
    memory_msg = next((m for m in system_msgs if "<long_term_memory>" in m), "")
    # Should not contain any pet memory
    assert "pet" not in memory_msg.lower()


def test_entity_deduplication_and_superseding(integrated_db):
    """
    Verifies that name updates consolidate variants or supersede older records,
    ensuring only one active name memory exists.
    """
    mem_mgr = MemoryManager(integrated_db)

    # 1. Store initial name
    id1 = mem_mgr.create_memory("general", "User's name is Tilay.", importance=5)
    active = mem_mgr.get_active_memories(category="general")
    assert len(active) == 1
    assert "Tilay" in active[0]["memory_content"]

    # 2. Store variant Thillai -> consolidates to Thillai (Tilay)
    id2 = mem_mgr.create_memory("general", "User's name is Thillai.", importance=5)
    assert id2 == id1  # Updated in-place
    active = mem_mgr.get_active_memories(category="general")
    assert len(active) == 1
    assert "Thillai (Tilay)" in active[0]["memory_content"]

    # 3. User explicitly changes name to "Ramky" -> supersedes previous
    id3 = mem_mgr.create_memory("general", "User's name is Ramky.", importance=5)
    assert id3 != id1
    active = mem_mgr.get_active_memories(category="general")
    # Only Ramky is active!
    active_names = [m for m in active if "name is" in m["memory_content"]]
    assert len(active_names) == 1
    assert "Ramky" in active_names[0]["memory_content"]

    # Check that previous is marked 'superseded'
    old_mem = mem_mgr.get_memory(id1)
    assert old_mem["status"] == "superseded"
