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
        elif "ram" in t or "remind" in t or "remember" in t or "project" in t:
            vec = (0.0, 0.0, 1.0, 0.0)
        elif "france" in t or "paris" in t or "capital" in t:
            vec = (0.0, 0.0, 0.0, 1.0)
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


def test_reminder_extraction_and_storage():
    """
    Verifies that reminder and task commitments are extracted with proper category,
    importance, recipient, action, subject, and timing.
    """
    from nova.retrieval.extractor import extract_memories_from_text

    text = "The next time we speak, remember me to text my friend Ram about the project."
    extracted = extract_memories_from_text(text)
    assert len(extracted) == 1
    category, content, importance = extracted[0]
    assert category == "goal"
    assert importance == 5
    assert "Ram" in content
    assert "text" in content.lower()
    assert "project" in content.lower()
    assert "next time we speak" in content.lower()


def test_cross_conversation_reminder_recall_isolation(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """
    Verifies complete end-to-end cross-conversation recall for reminders:
    1. Turn in Conversation A records the reminder.
    2. Conversation B is created fresh with 0 prior messages.
    3. Conversation B asks 'Did I ask you to remember something?'.
    4. Retrieval finds the reminder, ranks it, and injects it into LLM prompt.
    5. No prior conversation history from Conversation A leaks into Conversation B.
    6. Negative control on an unrelated query does not inject the reminder.
    """
    repo = ConversationRepository(integrated_db)
    conv_a = repo.create_conversation("Conversation A - Recording Reminder")
    conv_b = repo.create_conversation("Conversation B - Clean Recall")
    conv_c = repo.create_conversation("Conversation C - Negative Control")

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

    # 1. State the reminder in Conversation A
    manager.process_message(
        conv_a,
        "The next time we speak, remember me to text my friend Ram about the project.",
    )

    # Verify memory is stored in SQLite
    mem_mgr = MemoryManager(integrated_db)
    active_mems = mem_mgr.get_active_memories(category="goal")
    assert len(active_mems) >= 1
    assert any("Ram" in m["memory_content"] for m in active_mems)

    # 2. In Conversation B, verify strict history isolation (zero prior messages)
    history_b = repo.get_recent_messages(conv_b, 10)
    assert len(history_b) == 0

    # 3. Ask reminder question in Conversation B
    manager.process_message(conv_b, "Did I ask you to remember something?")

    # Inspect messages sent to LLM for Conversation B
    b_call = mock_llm_client.chat.call_args_list[-1]
    b_sent_msgs = b_call.kwargs["messages"]

    # History in sent_msgs should only have the current user question in Conv B
    b_user_msgs = [m.content for m in b_sent_msgs if m.role == "user"]
    assert b_user_msgs == ["Did I ask you to remember something?"]

    # Injected system context must include the long-term memory about Ram
    b_system_msgs = [m.content for m in b_sent_msgs if m.role == "system"]
    b_memory_context = next(
        (m for m in b_system_msgs if "<long_term_memory>" in m), ""
    )
    assert "Ram" in b_memory_context
    assert "User reminder:" in b_memory_context

    # 4. Negative control in Conversation C: unrelated query should not inject reminder
    # Override mock embedding for negative control to avoid mock similarity
    manager.process_message(conv_c, "What is the capital of France?")
    c_call = mock_llm_client.chat.call_args_list[-1]
    c_sent_msgs = c_call.kwargs["messages"]
    c_system_msgs = [m.content for m in c_sent_msgs if m.role == "system"]
    c_memory_context = next(
        (m for m in c_system_msgs if "<long_term_memory>" in m), ""
    )
    # The reminder should not match the capital of France
    assert "User reminder:" not in c_memory_context


def test_reminder_deduplication(integrated_db):
    """
    Verifies that near-duplicate or repeated reminder utterances consolidate
    into the active reminder memory rather than creating redundant duplicates.
    """
    mem_mgr = MemoryManager(integrated_db)

    # 1. Store first reminder
    id1 = mem_mgr.create_memory(
        category="goal",
        content="User reminder: Text friend Ram about the project.",
        importance=5,
    )
    active = mem_mgr.get_active_memories(category="goal")
    assert len(active) == 1
    assert "Ram" in active[0]["memory_content"]

    # 2. Store more specific reminder with timing
    id2 = mem_mgr.create_memory(
        category="goal",
        content="User reminder: Text friend Ram about the project the next time we speak.",
        importance=5,
    )
    # Should update existing memory in place or consolidate
    assert id2 == id1
    active = mem_mgr.get_active_memories(category="goal")
    assert len(active) == 1
    assert "the next time we speak" in active[0]["memory_content"]


def test_explicit_reminder_extraction_test_a():
    """Test A — Explicit reminder extraction across various phrasing."""
    from nova.retrieval.extractor import extract_memories_from_text, has_explicit_memory_request

    # 1. Direct explicit statement
    t1 = "Remember I need to text Ram about the NOVA project."
    assert has_explicit_memory_request(t1) is True
    ext1 = extract_memories_from_text(t1)
    assert len(ext1) == 1
    cat1, content1, imp1 = ext1[0]
    assert cat1 == "goal"
    assert imp1 == 5
    assert "Ram" in content1
    assert "text" in content1.lower()
    assert "project" in content1.lower()

    # 2. Multi-sentence directive
    t2 = "Remember this for the future conversation. I need to text my friend Ram about Nova project next time we talk."
    assert has_explicit_memory_request(t2) is True
    ext2 = extract_memories_from_text(t2)
    assert len(ext2) == 1
    cat2, content2, imp2 = ext2[0]
    assert cat2 == "goal"
    assert imp2 == 5
    assert "Ram" in content2
    assert "next time we speak" in content2.lower()

    # 3. Phrasing with "Don't forget that I have to..."
    t3 = "Don't forget that I have to contact Ram."
    assert has_explicit_memory_request(t3) is True
    ext3 = extract_memories_from_text(t3)
    assert len(ext3) == 1
    assert ext3[0][0] == "goal"
    assert "Contact Ram" in ext3[0][1]


def test_reminder_persistence_test_b(integrated_db):
    """Test B — Reminder persistence and verification in SQLite."""
    mem_mgr = MemoryManager(integrated_db)

    # 1. Create reminder
    content = "User reminder: Text Ram about the NOVA project."
    mid, status = mem_mgr.create_memory_with_status(
        category="goal",
        content=content,
        importance=5,
        source_type="extracted",
    )
    assert status == "created"
    assert mid is not None

    # 2. Verify record in database
    record = mem_mgr.get_memory(mid)
    assert record is not None
    assert record["category"] == "goal"
    assert record["memory_content"] == content
    assert record["importance"] == 5
    assert record["status"] == "active"

    # 3. Subsequent near-duplicate returns 'updated' or 'already_present'
    mid2, status2 = mem_mgr.create_memory_with_status(
        category="goal",
        content="User reminder: Text Ram about the NOVA project the next time we speak.",
        importance=5,
        source_type="extracted",
    )
    assert mid2 == mid
    assert status2 == "updated"


def test_cross_conversation_reminder_recall_test_c(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """Test C — Cross-conversation reminder recall with verified history isolation."""
    repo = ConversationRepository(integrated_db)
    conv_a = repo.create_conversation("Conversation A - Save Reminder")
    conv_b = repo.create_conversation("Conversation B - Fresh Recall")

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

    # 1. Submit reminder in Conv A
    manager.process_message(
        conv_a,
        "Remember I need to text Ram about the NOVA project next time we talk.",
    )

    # 2. Verify Conv B has 0 prior messages
    history_b = repo.get_recent_messages(conv_b, limit_messages=10)
    assert len(history_b) == 0

    # 3. Ask question in clean Conv B
    manager.process_message(conv_b, "What reminder did I ask you to remember?")

    # 4. Verify memory context was injected into LLM
    last_call = mock_llm_client.chat.call_args_list[-1]
    messages_sent = last_call.kwargs["messages"]
    system_msgs = [m.content for m in messages_sent if m.role == "system"]
    mem_ctx = next((m for m in system_msgs if "<long_term_memory>" in m), "")
    assert "Ram" in mem_ctx
    assert "NOVA project" in mem_ctx or "nova" in mem_ctx.lower()

    # 5. Verify no messages from Conv A were leaked
    user_turns = [m.content for m in messages_sent if m.role == "user"]
    assert user_turns == ["What reminder did I ask you to remember?"]


def test_duplicate_preference_prevention_test_d(integrated_db):
    """Test D — Duplicate preference prevention."""
    mem_mgr = MemoryManager(integrated_db)

    # Submit preference 1
    id1, status1 = mem_mgr.create_memory_with_status(
        category="preference",
        content="User prefers concise explanations with bullet points and key takeaways.",
        importance=5,
    )
    assert status1 == "created"

    # Submit preference 2 (slightly different wording)
    id2, status2 = mem_mgr.create_memory_with_status(
        category="preference",
        content="User prefers concise explanation with bullet points and important takeaways.",
        importance=4,
    )
    assert status2 == "updated"
    assert id2 == id1

    # Verify only 1 active preference memory exists in SQLite
    active_prefs = mem_mgr.get_active_memories(category="preference")
    assert len(active_prefs) == 1


def test_irrelevant_memory_filtering_test_e(integrated_db, mock_llm_client):
    """Test E — Irrelevant memory filtering for technical / unrelated queries."""
    from unittest.mock import MagicMock
    from nova.retrieval.embeddings import EmbeddingEngine, EmbeddingResult

    # Mock engine with orthogonal embeddings
    mock_engine = MagicMock(spec=EmbeddingEngine)
    mock_engine.model = "nomic-embed-text"
    mock_engine.dimensions = 4

    def _embed(text: str):
        t = text.lower()
        if "ram" in t or "remind" in t:
            vec = (1.0, 0.0, 0.0, 0.0)
        elif "tillai" in t or "name" in t:
            vec = (0.0, 1.0, 0.0, 0.0)
        elif "bullet" in t or "concise" in t:
            vec = (0.0, 0.0, 1.0, 0.0)
        elif "python" in t or "pyside" in t:
            vec = (0.0, 0.0, 0.0, 1.0)
        else:
            vec = (0.0, 0.0, 0.0, 0.0)  # Orthogonal / 0 similarity
        return EmbeddingResult(embedding=vec, model="nomic-embed-text", dimensions=4, processing_time=0.001)

    mock_engine.embed_text.side_effect = _embed

    mem_mgr = MemoryManager(integrated_db)
    mem_mgr.create_memory("general", "User's name is Tillai.", importance=5)
    mem_mgr.create_memory("preference", "User prefers concise explanations with bullet points and key takeaways.", importance=5)
    mem_mgr.create_memory("tech_stack", "User is building NOVA, an AI voice assistant using Python, PySide6, Ollama, and Whisper.", importance=5)
    mem_mgr.create_memory("goal", "User reminder: Text Ram about the NOVA project the next time we speak.", importance=5)

    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Unrelated Queries Session")

    keyword_retriever = KeywordRetriever(integrated_db)
    # Use realistic threshold (0.45)
    semantic_retriever = SemanticRetriever(
        integrated_db, mock_engine, similarity_threshold=0.45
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

    # 1. Query: Octopus
    manager.process_message(conv_id, "What is an octopus?")
    call1 = mock_llm_client.chat.call_args_list[-1]
    system_msgs1 = [m.content for m in call1.kwargs["messages"] if m.role == "system"]
    mem_ctx1 = next((m for m in system_msgs1 if "<long_term_memory>" in m), "")
    assert mem_ctx1 == ""  # Zero memory injection for octopus!

    # 2. Query: Supervised learning
    manager.process_message(conv_id, "Explain supervised learning.")
    call2 = mock_llm_client.chat.call_args_list[-1]
    system_msgs2 = [m.content for m in call2.kwargs["messages"] if m.role == "system"]
    mem_ctx2 = next((m for m in system_msgs2 if "<long_term_memory>" in m), "")
    assert "Ram" not in mem_ctx2
    assert "bullet points" not in mem_ctx2


def test_failed_persistence_handling_test_f(
    integrated_db, mock_embedding_engine, mock_llm_client
):
    """Test F — Failed persistence is honestly communicated and not falsely acknowledged."""
    from unittest.mock import patch
    import sqlite3

    repo = ConversationRepository(integrated_db)
    conv_id = repo.create_conversation("Failed Storage Session")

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

    # Simulate database failure during memory creation
    with patch.object(
        manager.memory_manager,
        "create_memory_with_status",
        side_effect=sqlite3.OperationalError("database is locked"),
    ):
        response = manager.process_message(
            conv_id,
            "Remember I need to text Ram about the project.",
        )

    # Verify that the LLM was given explicit instruction about the failure
    call = mock_llm_client.chat.call_args_list[-1]
    system_msgs = [m.content for m in call.kwargs["messages"] if m.role == "system"]
    status_msg = next((m for m in system_msgs if m.startswith("SYSTEM MEMORY OPERATION STATUS:")), "")
    assert "FAILED" in status_msg
    assert "database is locked" in status_msg
