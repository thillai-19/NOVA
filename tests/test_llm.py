from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock, patch
import httpx
import ollama
import pytest
from nova.core.config import settings
from nova.llm import ChatMessage, LLMClient, LLMResponse

REAL_OLLAMA_CLIENT = ollama.Client


@patch("nova.llm.client.ollama.Client")
def test_uses_centralized_settings_by_default(mock_ollama_cls: MagicMock):
    client = LLMClient()

    assert client.model == settings.llm_model
    assert client.host == settings.llm_host
    assert client.timeout == settings.llm_timeout
    assert client.temperature == settings.llm_temperature
    mock_ollama_cls.assert_called_once_with(
        host=settings.llm_host,
        timeout=settings.llm_timeout,
    )


@patch("nova.llm.client.ollama.Client")
def test_valid_message_successful_response(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.return_value = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "  Hello! How can I help? \n"},
        "done": True,
        "prompt_eval_count": 18,
        "eval_count": 9,
    }

    client = LLMClient(model="qwen3:8b", temperature=0.5)
    result = client.chat([{"role": "user", "content": "Hello"}])

    assert isinstance(result, LLMResponse)
    assert result.text == "Hello! How can I help?"
    assert result.model == "qwen3:8b"
    assert result.processing_time >= 0.0
    assert result.input_tokens == 18
    assert result.output_tokens == 9
    assert result.done is True


@patch("nova.llm.client.ollama.Client")
def test_system_and_user_messages_structure(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.return_value = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "42"},
        "done": True,
        "prompt_eval_count": 20,
        "eval_count": 2,
    }

    client = LLMClient(model="qwen3:8b", temperature=0.2)
    result = client.generate(prompt="What is 6 * 7?", system_prompt="Be concise.")

    assert result.text == "42"
    mock_sdk.chat.assert_called_once_with(
        model="qwen3:8b",
        messages=[
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "What is 6 * 7?"},
        ],
        options={"temperature": 0.2},
        stream=False,
    )


@patch("nova.llm.client.ollama.Client")
def test_conversation_history_all_messages_passed(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.return_value = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "Your name is Thillai."},
        "done": True,
        "prompt_eval_count": 45,
        "eval_count": 7,
    }

    history = [
        ChatMessage(role="system", content="You are NOVA."),
        ChatMessage(role="user", content="My name is Thillai."),
        ChatMessage(role="assistant", content="Nice to meet you, Thillai!"),
        {"role": "user", "content": "What is my name?"},
    ]

    client = LLMClient(model="qwen3:8b", temperature=0.3)
    result = client.chat(history)

    assert result.text == "Your name is Thillai."
    mock_sdk.chat.assert_called_once_with(
        model="qwen3:8b",
        messages=[
            {"role": "system", "content": "You are NOVA."},
            {"role": "user", "content": "My name is Thillai."},
            {"role": "assistant", "content": "Nice to meet you, Thillai!"},
            {"role": "user", "content": "What is my name?"},
        ],
        options={"temperature": 0.3},
        stream=False,
    )


@patch("nova.llm.client.ollama.Client")
def test_model_override_used_and_validated(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.return_value = {
        "model": "llama3.2:3b",
        "message": {"role": "assistant", "content": "Overridden response"},
        "done": True,
    }

    client = LLMClient(model="qwen3:8b")
    result = client.chat(
        [{"role": "user", "content": "Hi"}],
        model="  llama3.2:3b  ",
    )

    assert result.model == "llama3.2:3b"
    assert mock_sdk.chat.call_args.kwargs["model"] == "llama3.2:3b"

    with pytest.raises(TypeError, match="Model override must be a string"):
        client.chat([{"role": "user", "content": "Hi"}], model=123)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="non-empty string"):
        client.chat([{"role": "user", "content": "Hi"}], model="   ")


@pytest.mark.parametrize(
    "bad_prompt_tokens, bad_eval_tokens",
    [
        (None, None),
        (True, False),
        (-5, -1),
        ("20", 12.5),
    ],
)
@patch("nova.llm.client.ollama.Client")
def test_missing_or_invalid_token_metadata_returns_none(
    mock_ollama_cls: MagicMock,
    bad_prompt_tokens: object,
    bad_eval_tokens: object,
):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.return_value = {
        "model": "qwen3:8b",
        "message": {"role": "assistant", "content": "Valid text"},
        "done": True,
        "prompt_eval_count": bad_prompt_tokens,
        "eval_count": bad_eval_tokens,
    }

    client = LLMClient()
    result = client.generate("Hello")

    assert result.text == "Valid text"
    assert result.input_tokens is None
    assert result.output_tokens is None
    assert result.done is True


def test_message_validation_errors():
    client = LLMClient()

    # Empty messages
    with pytest.raises(ValueError, match="cannot be empty"):
        client.chat([])

    # Invalid string role
    with pytest.raises(ValueError, match="Invalid role"):
        client.chat([{"role": "moderator", "content": "Hello"}])

    # Unhashable non-string role (list / dict)
    with pytest.raises(ValueError, match="Invalid role type"):
        client.chat([{"role": ["user"], "content": "Hello"}])  # type: ignore[list-item]

    with pytest.raises(ValueError, match="Invalid role type"):
        client.chat([{"role": {"role": "user"}, "content": "Hello"}])  # type: ignore[list-item]

    # Invalid content
    with pytest.raises(ValueError, match="non-empty string"):
        client.chat([{"role": "user", "content": "   "}])


@pytest.mark.parametrize(
    "kwargs, expected_exc",
    [
        ({"timeout": "60"}, TypeError),
        ({"timeout": True}, TypeError),
        ({"timeout": False}, TypeError),
        ({"timeout": 0}, ValueError),
        ({"timeout": -5.0}, ValueError),
        ({"timeout": float("nan")}, ValueError),
        ({"timeout": float("inf")}, ValueError),
        ({"temperature": "0.7"}, TypeError),
        ({"temperature": True}, TypeError),
        ({"temperature": False}, TypeError),
        ({"temperature": -0.1}, ValueError),
        ({"temperature": float("nan")}, ValueError),
        ({"model": ""}, ValueError),
        ({"model": 123}, TypeError),
        ({"host": "   "}, ValueError),
    ],
)
def test_invalid_configuration_raises_validation_error(
    kwargs: dict, expected_exc: type[Exception]
):
    with pytest.raises(expected_exc):
        LLMClient(**kwargs)


@patch("nova.llm.client.ollama.Client")
def test_ollama_unavailable_raises_connection_error(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.side_effect = httpx.ConnectError("Connection refused")

    client = LLMClient()
    with pytest.raises(ConnectionError, match="Ollama server unavailable"):
        client.generate("Hello")


@patch("nova.llm.client.ollama.Client")
def test_model_unavailable_raises_lookup_error(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.side_effect = ollama.ResponseError(
        "model 'qwen3:8b' not found", status_code=404
    )

    client = LLMClient(model="qwen3:8b")
    with pytest.raises(LookupError, match="not installed in Ollama"):
        client.generate("Hello")


@patch("nova.llm.client.ollama.Client")
def test_request_timeout_raises_timeout_error(mock_ollama_cls: MagicMock):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.side_effect = httpx.ReadTimeout("Read timed out")

    client = LLMClient(timeout=15.0)
    with pytest.raises(TimeoutError, match="timed out after 15.0s"):
        client.generate("Hello")


@pytest.mark.parametrize(
    "bad_payload",
    [
        None,
        {},
        {"message": None, "done": True},
        {"message": {"role": "assistant", "content": "   \n\t  "}, "done": True},
        {"message": {"role": "assistant", "content": 123}, "done": True},
        {"message": {"role": "assistant", "content": "Hi"}},  # missing 'done'
        {"message": {"role": "assistant", "content": "Hi"}, "done": "true"},  # non-bool 'done'
    ],
)
@patch("nova.llm.client.ollama.Client")
def test_empty_or_invalid_response_raises_value_error(
    mock_ollama_cls: MagicMock, bad_payload: object
):
    mock_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = mock_sdk
    mock_sdk.chat.return_value = bad_payload

    client = LLMClient()
    with pytest.raises(ValueError):
        client.generate("Hello")


@patch("nova.llm.client.ollama.Client")
def test_close_releases_sdk_or_underlying_http_client(mock_ollama_cls: MagicMock):
    # Case 1: Installed SDK exposes close() directly (constrained to real ollama.Client spec)
    spec_sdk = MagicMock(spec=REAL_OLLAMA_CLIENT)
    mock_ollama_cls.return_value = spec_sdk

    with LLMClient() as client:
        pass

    if hasattr(REAL_OLLAMA_CLIENT, "close"):
        spec_sdk.close.assert_called_once()

    # Case 2: Fallback when SDK client does not expose close(), closing inner httpx.Client
    class LegacySDKWithoutClose:
        def __init__(self) -> None:
            self._client = MagicMock(spec=httpx.Client)

    legacy_sdk = LegacySDKWithoutClose()
    mock_ollama_cls.return_value = legacy_sdk

    client_legacy = LLMClient()
    client_legacy.close()
    legacy_sdk._client.close.assert_called_once()


def test_llm_response_is_immutable():
    response = LLMResponse(
        text="Hello",
        model="qwen3:8b",
        processing_time=0.5,
        input_tokens=10,
        output_tokens=5,
        done=True,
    )
    with pytest.raises(FrozenInstanceError):
        response.text = "Mutated"  # type: ignore[misc]