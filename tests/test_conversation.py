"""
Unit tests for ConversationManager in nova.llm.conversation.
"""

from unittest.mock import MagicMock
import pytest

from nova.llm.conversation import ConversationManager
from nova.llm.models import ChatMessage, LLMResponse
from nova.retrieval.context_builder import ContextResult
from nova.retrieval.model import RetrievalResult


@pytest.fixture
def mock_repository():
    repo = MagicMock()
    repo.get_recent_messages.return_value = []
    repo.save_exchange.return_value = ("user-msg-id", "asst-msg-id")
    return repo


@pytest.fixture
def mock_llm():
    client = MagicMock()
    client.chat.return_value = LLMResponse(
        text="Hello! How can I help you?",
        model="qwen3:8b",
        processing_time=0.2,
        input_tokens=10,
        output_tokens=8,
        done=True,
    )
    return client


@pytest.fixture
def mock_retriever():
    retriever = MagicMock()
    retriever.retrieve.return_value = []
    return retriever


@pytest.fixture
def mock_ranker():
    ranker = MagicMock()
    ranker.rank.return_value = []
    return ranker


def test_conversation_manager_initialization(
    mock_repository, mock_llm, mock_retriever, mock_ranker
):
    manager = ConversationManager(
        repository=mock_repository,
        llm=mock_llm,
        hybrid_retriever=mock_retriever,
        ranker=mock_ranker,
    )
    assert manager.repository is mock_repository
    assert manager.llm is mock_llm
    assert manager.hybrid_retriever is mock_retriever
    assert manager.ranker is mock_ranker
    assert manager.context_builder is not None


@pytest.mark.parametrize(
    "bad_user_message",
    ["", "   ", None, 123, [], {}],
)
def test_conversation_manager_rejects_invalid_message(
    mock_repository, mock_llm, mock_retriever, mock_ranker, bad_user_message
):
    manager = ConversationManager(
        repository=mock_repository,
        llm=mock_llm,
        hybrid_retriever=mock_retriever,
        ranker=mock_ranker,
    )
    with pytest.raises((ValueError, TypeError)):
        manager.process_message("conv-1", bad_user_message)  # type: ignore


def test_conversation_manager_successful_flow(
    mock_repository, mock_llm, mock_retriever, mock_ranker
):
    manager = ConversationManager(
        repository=mock_repository,
        llm=mock_llm,
        hybrid_retriever=mock_retriever,
        ranker=mock_ranker,
    )

    response = manager.process_message("conv-1", "Hello assistant")

    assert response.text == "Hello! How can I help you?"
    mock_retriever.retrieve.assert_called_once_with("Hello assistant")
    mock_repository.get_recent_messages.assert_called_once_with("conv-1", limit_messages=10)
    mock_llm.chat.assert_called_once()
    mock_repository.save_exchange.assert_called_once_with(
        conversation_id="conv-1",
        user_content="Hello assistant",
        assistant_content="Hello! How can I help you?",
    )


def test_conversation_manager_handles_retrieval_failure_gracefully(
    mock_repository, mock_llm, mock_retriever, mock_ranker
):
    mock_retriever.retrieve.side_effect = RuntimeError("Retrieval engine offline")

    manager = ConversationManager(
        repository=mock_repository,
        llm=mock_llm,
        hybrid_retriever=mock_retriever,
        ranker=mock_ranker,
    )

    # Should not raise exception because retrieve failure is logged and handled
    response = manager.process_message("conv-1", "Continue please")
    assert response.text == "Hello! How can I help you?"
    mock_llm.chat.assert_called_once()


def test_conversation_manager_injects_memory_and_history(
    mock_repository, mock_llm, mock_retriever, mock_ranker
):
    # Mock retrieval returning memories
    sample_result = RetrievalResult(
        memory_id="m1",
        content="User loves concise answers",
        category="preference",
        importance=5,
        confidence=1.0,
        created_at="2026-11-19T10:00:00Z",
        score=0.9,
        retrieval_method="hybrid",
    )
    mock_retriever.retrieve.return_value = [sample_result]
    mock_ranker.rank.return_value = [sample_result]

    # Mock history in repo
    mock_repository.get_recent_messages.return_value = [
        {"role": "user", "content": "Prior question"},
        {"role": "assistant", "content": "Prior answer"},
    ]

    manager = ConversationManager(
        repository=mock_repository,
        llm=mock_llm,
        hybrid_retriever=mock_retriever,
        ranker=mock_ranker,
    )

    manager.process_message("conv-1", "Current question")

    sent_messages = mock_llm.chat.call_args.kwargs["messages"]
    roles_and_contents = [(m.role, m.content) for m in sent_messages]

    # Expected order:
    # 1. System prompt
    # 2. System prompt with <long_term_memory>
    # 3. Prior user turn
    # 4. Prior assistant turn
    # 5. Current user message
    assert len(sent_messages) == 5
    assert roles_and_contents[0][0] == "system"
    assert "You are NOVA" in roles_and_contents[0][1]

    assert roles_and_contents[1][0] == "system"
    assert "<long_term_memory>" in roles_and_contents[1][1]
    assert "User loves concise answers" in roles_and_contents[1][1]

    assert roles_and_contents[2] == ("user", "Prior question")
    assert roles_and_contents[3] == ("assistant", "Prior answer")
    assert roles_and_contents[4] == ("user", "Current question")
