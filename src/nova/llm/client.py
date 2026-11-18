from collections.abc import Mapping, Sequence
import math
import time
from typing import Any
import httpx
import ollama
from nova.core.config import settings
from .models import ChatMessage, LLMResponse


VALID_ROLES = frozenset({"system", "user", "assistant"})
_MISSING = object()


class LLMClient:
    def __init__(
        self,
        model: str | None = None,
        host: str | None = None,
        timeout: int | float | None = None,
        temperature: int | float | None = None,
    ):
        resolved_model = settings.llm_model if model is None else model
        resolved_host = settings.llm_host if host is None else host
        resolved_timeout = settings.llm_timeout if timeout is None else timeout
        resolved_temperature = settings.llm_temperature if temperature is None else temperature

        self.model = self._validate_non_empty_str(resolved_model, "Model name")
        self.host = self._validate_non_empty_str(resolved_host, "Host URL")
        self.timeout = self._validate_number(resolved_timeout, "Timeout", allow_zero=False)
        self.temperature = self._validate_number(resolved_temperature, "Temperature", allow_zero=True)
        self._client = ollama.Client(host=self.host, timeout=self.timeout)

    @staticmethod
    def _validate_non_empty_str(value: Any, field_name: str) -> str:
        if not isinstance(value, str):
            raise TypeError(
                f"{field_name} must be a string, got {type(value).__name__}"
            )
        stripped = value.strip()
        if not stripped:
            raise ValueError(f"{field_name} must be a non-empty string")
        return stripped

    @staticmethod
    def _validate_number(
        value: Any, field_name: str, *, allow_zero: bool
    ) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(
                f"{field_name} must be an int or float, got {type(value).__name__}"
            )
        if not math.isfinite(value):
            raise ValueError(
                f"{field_name} must be a finite number, got {value}"
            )
        if allow_zero:
            if value < 0:
                raise ValueError(
                    f"{field_name} must be a non-negative finite number, got {value}"
                )
        else:
            if value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive finite number, got {value}"
                )
        return float(value)

    @staticmethod
    def _parse_token_count(value: Any) -> int | None:
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        if value < 0:
            return None
        return value

    def _normalize_messages(
        self, messages: Sequence[ChatMessage | Mapping[str, str]]
    ) -> list[dict[str, str]]:
        if not messages:
            raise ValueError("Messages sequence cannot be empty")

        normalized: list[dict[str, str]] = []
        for idx, msg in enumerate(messages):
            if isinstance(msg, ChatMessage):
                role = msg.role
                content = msg.content
            elif isinstance(msg, Mapping):
                role = msg.get("role", "")
                content = msg.get("content", "")
            else:
                raise TypeError(
                    f"Message at index {idx} must be a ChatMessage or mapping, got {type(msg).__name__}"
                )

            if not isinstance(role, str):
                raise ValueError(
                    f"Invalid role type at index {idx}: expected str, got {type(role).__name__}"
                )
            if role not in VALID_ROLES:
                raise ValueError(
                    f"Invalid role at index {idx}: {role!r}. Expected one of {sorted(VALID_ROLES)}"
                )
            if not isinstance(content, str) or not content.strip():
                raise ValueError(
                    f"Message content at index {idx} must be a non-empty string"
                )

            normalized.append({"role": role, "content": content})

        return normalized

    @staticmethod
    def _extract_field(obj: Any, key: str, default: Any = None) -> Any:
        if isinstance(obj, Mapping):
            return obj.get(key, default)
        return getattr(obj, key, default)

    def _parse_response(
        self, raw_response: Any, processing_time: float, fallback_model: str
    ) -> LLMResponse:
        if raw_response is None:
            raise ValueError("Ollama returned an empty response object")

        message = self._extract_field(raw_response, "message")
        if message is None:
            raise ValueError("Ollama response is missing the 'message' field")

        raw_content = self._extract_field(message, "content")
        if not isinstance(raw_content, str):
            raise ValueError("Ollama response message has invalid 'content' type")

        text = raw_content.strip()
        if not text:
            raise ValueError("Ollama returned an empty text response")

        done_raw = self._extract_field(raw_response, "done", _MISSING)
        if done_raw is _MISSING:
            raise ValueError("Ollama response is missing the required 'done' field")
        if not isinstance(done_raw, bool):
            raise ValueError(
                f"Ollama response 'done' field must be bool, got {type(done_raw).__name__}"
            )

        response_model_raw = self._extract_field(raw_response, "model")
        if isinstance(response_model_raw, str) and response_model_raw.strip():
            response_model = response_model_raw.strip()
        else:
            response_model = fallback_model

        input_tokens = self._parse_token_count(
            self._extract_field(raw_response, "prompt_eval_count")
        )
        output_tokens = self._parse_token_count(
            self._extract_field(raw_response, "eval_count")
        )

        return LLMResponse(
            text=text,
            model=response_model,
            processing_time=processing_time,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            done=done_raw,
        )

    def chat(
        self,
        messages: Sequence[ChatMessage | Mapping[str, str]],
        model: str | None = None,
    ) -> LLMResponse:
        if model is None:
            target_model = self.model
        else:
            target_model = self._validate_non_empty_str(model, "Model override")

        normalized_messages = self._normalize_messages(messages)
        options = {"temperature": self.temperature}

        start_time = time.perf_counter()
        try:
            raw_response = self._client.chat(
                model=target_model,
                messages=normalized_messages,
                options=options,
                stream=False,
            )
        except (httpx.TimeoutException, TimeoutError) as e:
            raise TimeoutError(
                f"Ollama request timed out after {self.timeout}s"
            ) from e
        except (httpx.ConnectError, ConnectionError, OSError) as e:
            raise ConnectionError(
                f"Ollama server unavailable at {self.host}: {e}"
            ) from e
        except ollama.ResponseError as e:
            status_code = getattr(e, "status_code", None)
            err_text = str(e)
            if status_code == 404 or "not found" in err_text.lower():
                raise LookupError(
                    f"Requested model '{target_model}' is not installed in Ollama: {err_text}"
                ) from e
            raise RuntimeError(
                f"Ollama API error (status={status_code}): {err_text}"
            ) from e
        except httpx.HTTPError as e:
            raise RuntimeError(f"HTTP error communicating with Ollama: {e}") from e

        processing_time = time.perf_counter() - start_time
        return self._parse_response(
            raw_response,
            processing_time=processing_time,
            fallback_model=target_model,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        model: str | None = None,
    ) -> LLMResponse:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt must be a non-empty string")

        messages: list[ChatMessage] = []
        if system_prompt is not None:
            if not isinstance(system_prompt, str) or not system_prompt.strip():
                raise ValueError(
                    "System prompt must be a non-empty string when provided"
                )
            messages.append(ChatMessage(role="system", content=system_prompt))

        messages.append(ChatMessage(role="user", content=prompt))
        return self.chat(messages=messages, model=model)

    def close(self) -> None:
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()
            return

        inner_http = getattr(self._client, "_client", None)
        inner_close = getattr(inner_http, "close", None)
        if callable(inner_close):
            inner_close()

    def __enter__(self) -> "LLMClient":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()