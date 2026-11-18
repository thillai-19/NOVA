from typing import Optional, Protocol, runtime_checkable, Any
from .models import LLMResponse


@runtime_checkable
class LLMClientProtocol(Protocol):
    def chat(self, messages: list[dict[str, str]]) -> LLMResponse:
        ...


@runtime_checkable
class ConversationRepositoryProtocol(Protocol):
    def create_conversation(self, title: str = "New Conversation") -> str:
        ...

    def get_conversation(self, conversation_id: str) -> Optional[dict[str, Any]]:
        ...

    def save_exchange(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        user_metadata: Optional[str] = None,
        assistant_metadata: Optional[str] = None,
    ) -> tuple[str, str]:
        ...

    def get_messages(self, conversation_id: str) -> list[dict[str, Any]]:
        ...

    def get_recent_messages(self, conversation_id: str, limit_messages: int) -> list[dict[str, Any]]:
        ...


class ConversationManager:
    def __init__(
        self,
        client: LLMClientProtocol,
        repository: ConversationRepositoryProtocol,
        system_prompt: str,
        max_history_turns: int = 10,
        conversation_id: Optional[str] = None,
    ):
        if not isinstance(client, LLMClientProtocol):
            raise TypeError("client must implement chat() protocol")
        if not isinstance(repository, ConversationRepositoryProtocol):
            raise TypeError("repository must implement ConversationRepositoryProtocol")
        if not isinstance(system_prompt, str):
            raise TypeError(
                f"system_prompt must be a string, got {type(system_prompt).__name__}"
            )
        if not system_prompt.strip():
            raise ValueError("system_prompt must be a non-empty string")

        if isinstance(max_history_turns, bool) or not isinstance(max_history_turns, int):
            raise TypeError(
                f"max_history_turns must be an integer, got {type(max_history_turns).__name__}"
            )
        if max_history_turns <= 0:
            raise ValueError(
                f"max_history_turns must be a positive integer, got {max_history_turns}"
            )

        self._client = client
        self._repo = repository
        self._system_prompt = system_prompt.strip()
        self._max_history_turns = max_history_turns

        if conversation_id is None:
            self._conv_id = self._repo.create_conversation()
            self._history = []
        else:
            if not isinstance(conversation_id, str) or not conversation_id.strip():
                raise ValueError("conversation_id cannot be empty or invalid")
            conv_exists = self._repo.get_conversation(conversation_id.strip())
            if not conv_exists:
                raise ValueError(f"Conversation ID '{conversation_id}' does not exist in repository")
            self._conv_id = conversation_id.strip()
            self._history = self._load_recent_history_from_repo()

    @property
    def conversation_id(self) -> str:
        return self._conv_id

    @property
    def system_prompt(self) -> str:
        return self._system_prompt

    @property
    def max_history_turns(self) -> int:
        return self._max_history_turns

    def _load_recent_history_from_repo(self) -> list[dict[str, str]]:
        max_messages = self._max_history_turns * 2
        db_msgs = self._repo.get_recent_messages(self._conv_id, max_messages)
        return [{"role": m["role"], "content": m["content"]} for m in db_msgs if m["role"] != "system"]

    def send_message(self, user_message: str) -> LLMResponse:
        if not isinstance(user_message, str):
            raise TypeError(
                f"user_message must be a string, got {type(user_message).__name__}"
            )
        stripped_message = user_message.strip()
        if not stripped_message:
            raise ValueError("user_message must be a non-empty string")

        max_messages = self._max_history_turns * 2
        effective_history = self._history[-max_messages:] if len(self._history) > max_messages else list(self._history)

        # Prepare messages for LLM request
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt}
        ]
        messages.extend(effective_history)
        messages.append({"role": "user", "content": stripped_message})

        # 1. Call LLM client - if this fails, exception propagates and in-memory/DB state remains untouched
        response = self._client.chat(messages=messages)

        # 2. Database atomic exchange save - if this fails, exception propagates and in-memory history remains untouched
        self._repo.save_exchange(self._conv_id, stripped_message, response.text)

        # 3. Successful commit: update in-memory history and enforce window trimming
        self._history.append({"role": "user", "content": stripped_message})
        self._history.append({"role": "assistant", "content": response.text})

        if len(self._history) > max_messages:
            self._history = self._history[-max_messages:]

        return response

    def get_history(self) -> list[dict[str, str]]:
        return [dict(msg) for msg in self._history]

    def get_context(self) -> list[dict[str, str]]:
        max_messages = self._max_history_turns * 2
        effective_history = self._history[-max_messages:] if len(self._history) > max_messages else list(self._history)
        
        context: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt}
        ]
        context.extend([dict(msg) for msg in effective_history])
        return context

    def reset(self) -> None:
        """Starts a new active conversation. Note: This does not delete the previous conversation from the repository."""
        self._history.clear()
        self._conv_id = self._repo.create_conversation()