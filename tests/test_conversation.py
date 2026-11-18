from unittest.mock import MagicMock
import pytest
from nova.llm import ConversationManager, LLMResponse


@pytest.fixture
def mock_client():
    client = MagicMock()

    def mock_chat(messages):
        user_msg = messages[-1]["content"]
        return LLMResponse(
            text=f"Echo: {user_msg}",
            model="qwen3:8b",
            processing_time=0.1,
            input_tokens=10,
            output_tokens=5,
            done=True,
        )

    client.chat.side_effect = mock_chat
    return client


@pytest.fixture
def mock_repository():
    repo = MagicMock()
    repo.create_conversation.return_value = "mock-conv-id-123"
    repo.get_conversation.return_value = {"conversation_id": "mock-conv-id-123", "title": "Test"}
    repo.get_messages.return_value = []
    repo.get_recent_messages.return_value = []
    return repo


def test_manager_initialization(mock_client, mock_repository):
    manager = ConversationManager(
        client=mock_client,
        repository=mock_repository,
        system_prompt="You are helpful.",
        max_history_turns=5,
    )
    assert manager.system_prompt == "You are helpful."
    assert manager.max_history_turns == 5
    assert manager.get_history() == []
    assert manager.get_context() == [
        {"role": "system", "content": "You are helpful."}
    ]


@pytest.mark.parametrize(
    "bad_prompt",
    [
        "",
        "   ",
        123,
        None,
        ["prompt"],
    ],
)
def test_invalid_system_prompt(mock_client, mock_repository, bad_prompt):
    with pytest.raises((ValueError, TypeError)):
        ConversationManager(client=mock_client, repository=mock_repository, system_prompt=bad_prompt)  # type: ignore


@pytest.mark.parametrize(
    "bad_limit",
    [
        0,
        -1,
        "10",
        10.5,
        True,
        False,
        None,
    ],
)
def test_invalid_history_limit(mock_client, mock_repository, bad_limit):
    with pytest.raises((ValueError, TypeError)):
        ConversationManager(
            client=mock_client,
            repository=mock_repository,
            system_prompt="Valid prompt",
            max_history_turns=bad_limit,
        )  # type: ignore


def test_successful_message(mock_client, mock_repository):
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System prompt"
    )
    response = manager.send_message("Hello AI")

    assert isinstance(response, LLMResponse)
    assert response.text == "Echo: Hello AI"

    mock_repository.save_exchange.assert_called_once_with(
        "mock-conv-id-123", "Hello AI", "Echo: Hello AI"
    )

    history = manager.get_history()
    assert len(history) == 2
    assert history[0] == {"role": "user", "content": "Hello AI"}
    assert history[1] == {"role": "assistant", "content": "Echo: Hello AI"}


def test_multiple_messages_include_context(mock_client, mock_repository):
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System prompt"
    )
    manager.send_message("First message")
    manager.send_message("Second message")

    history = manager.get_history()
    assert len(history) == 4
    assert history[0] == {"role": "user", "content": "First message"}
    assert history[1] == {"role": "assistant", "content": "Echo: First message"}
    assert history[2] == {"role": "user", "content": "Second message"}
    assert history[3] == {
        "role": "assistant",
        "content": "Echo: Second message",
    }


def test_system_prompt_always_first_in_llm_request(mock_client, mock_repository):
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="You are a strict validator."
    )
    manager.send_message("Check this")

    mock_client.chat.assert_called_once()
    called_messages = (
        mock_client.chat.call_args.kwargs.get("messages")
        or mock_client.chat.call_args[0][0]
    )

    assert called_messages[0] == {
        "role": "system",
        "content": "You are a strict validator.",
    }
    assert called_messages[1] == {"role": "user", "content": "Check this"}


def test_original_llm_response_returned(mock_client, mock_repository):
    expected_response = LLMResponse(
        text="Custom response",
        model="custom-model",
        processing_time=0.42,
        input_tokens=15,
        output_tokens=12,
        done=True,
    )
    mock_client.chat.side_effect = None
    mock_client.chat.return_value = expected_response

    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System prompt"
    )
    response = manager.send_message("Test")

    assert response is expected_response


@pytest.mark.parametrize(
    "exception_to_raise",
    [
        TimeoutError("Request timed out"),
        ConnectionError("Connection refused"),
        ValueError("Bad request"),
    ],
)
def test_llm_failure_does_not_commit_messages(mock_client, mock_repository, exception_to_raise):
    mock_client.chat.side_effect = exception_to_raise
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System prompt"
    )

    with pytest.raises(type(exception_to_raise)):
        manager.send_message("Will fail")

    mock_repository.save_exchange.assert_not_called()
    assert manager.get_history() == []


def test_failed_request_after_successful_turns_preserves_history(mock_client, mock_repository):
    manager = ConversationManager(client=mock_client, repository=mock_repository, system_prompt="System")
    manager.send_message("Turn 1")

    initial_history = manager.get_history()
    assert len(initial_history) == 2

    mock_client.chat.side_effect = TimeoutError("Timeout")
    with pytest.raises(TimeoutError):
        manager.send_message("Turn 2 that fails")

    assert manager.get_history() == initial_history


def test_database_persistence_failure_leaves_history_unchanged(mock_client, mock_repository):
    manager = ConversationManager(client=mock_client, repository=mock_repository, system_prompt="System")
    mock_repository.save_exchange.side_effect = RuntimeError("Database disk full / write error")

    with pytest.raises(RuntimeError, match="Database disk full"):
        manager.send_message("This succeeds in LLM but fails to persist")

    assert manager.get_history() == []


def test_get_history_excludes_system_prompt(mock_client, mock_repository):
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System prompt here"
    )
    manager.send_message("Hello")

    history = manager.get_history()
    for msg in history:
        assert msg["role"] != "system"
    assert len(history) == 2


def test_get_context_includes_system_prompt(mock_client, mock_repository):
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System prompt here"
    )
    manager.send_message("Hello")

    context = manager.get_context()
    assert context[0] == {"role": "system", "content": "System prompt here"}
    assert len(context) == 3


def test_reset_clears_conversation_and_preserves_system_prompt(mock_client, mock_repository):
    manager = ConversationManager(client=mock_client, repository=mock_repository, system_prompt="Keep me")
    manager.send_message("Msg 1")
    manager.send_message("Msg 2")

    assert len(manager.get_history()) == 4

    manager.reset()

    assert manager.get_history() == []
    assert manager.system_prompt == "Keep me"
    assert manager.get_context() == [{"role": "system", "content": "Keep me"}]


def test_context_trimming_removes_oldest_exchange_and_preserves_order(
    mock_client,
    mock_repository,
):
    manager = ConversationManager(
        client=mock_client, repository=mock_repository, system_prompt="System", max_history_turns=2
    )

    manager.send_message("Turn 1 User")
    manager.send_message("Turn 2 User")

    history_before = manager.get_history()
    assert len(history_before) == 4
    assert history_before[0]["content"] == "Turn 1 User"

    manager.send_message("Turn 3 User")

    history_after = manager.get_history()
    assert len(history_after) == 4
    assert history_after[0]["content"] == "Turn 2 User"
    assert history_after[1]["content"] == "Echo: Turn 2 User"
    assert history_after[2]["content"] == "Turn 3 User"
    assert history_after[3]["content"] == "Echo: Turn 3 User"


def test_defensive_copying_prevents_external_mutation(mock_client, mock_repository):
    manager = ConversationManager(client=mock_client, repository=mock_repository, system_prompt="System")
    manager.send_message("Hello")

    history = manager.get_history()
    history.append({"role": "user", "content": "Injected malicious message"})
    history[0]["content"] == "Mutated content"

    fresh_history = manager.get_history()
    assert len(fresh_history) == 2
    assert fresh_history[0]["content"] == "Hello"


def test_conversation_restoration_and_invalid_id(mock_client, mock_repository):
    # Valid existing conversation restoration
    mock_repository.get_conversation.return_value = {"conversation_id": "existing-123", "title": "Old"}
    mock_repository.get_recent_messages.return_value = [
        {"role": "user", "content": "Previous Q"},
        {"role": "assistant", "content": "Previous A"}
    ]

    manager = ConversationManager(
        client=mock_client,
        repository=mock_repository,
        system_prompt="System",
        conversation_id="existing-123"
    )
    assert manager.conversation_id == "existing-123"
    assert len(manager.get_history()) == 2

    # Invalid non-existent conversation ID
    mock_repository.get_conversation.return_value = None
    with pytest.raises(ValueError, match="does not exist"):
        ConversationManager(
            client=mock_client,
            repository=mock_repository,
            system_prompt="System",
            conversation_id="non-existent-id"
        )


@pytest.mark.parametrize(
    "bad_user_msg",
    [
        "",
        "   ",
        123,
        None,
        ["hello"],
    ],
)
def test_invalid_user_message_rejected_before_llm_call(
    mock_client, mock_repository, bad_user_msg
):
    manager = ConversationManager(client=mock_client, repository=mock_repository, system_prompt="System")

    with pytest.raises((ValueError, TypeError)):
        manager.send_message(bad_user_msg)  # type: ignore

    mock_client.chat.assert_not_called()