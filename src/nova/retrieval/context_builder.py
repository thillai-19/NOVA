
from dataclasses import dataclass
import re
from typing import Any, Iterable


@dataclass(frozen=True)
class ContextResult:
    content: str
    memory_count: int
    estimated_tokens: int


class MemoryContextBuilder:
    """
    Converts ranked memory retrieval results into an LLM-ready
    context section.

    Expected memory fields:
        content or memory_content
        category (optional)
        score (optional)
        importance (optional)
    """

    def __init__(
        self,
        max_tokens: int = 1200,
        max_memories: int = 10,
    ):
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise ValueError("max_tokens must be a positive integer")

        if (
            isinstance(max_memories, bool)
            or not isinstance(max_memories, int)
            or max_memories <= 0
        ):
            raise ValueError("max_memories must be a positive integer")

        self.max_tokens = max_tokens
        self.max_memories = max_memories

    @staticmethod
    def _get_field(
        memory: Any,
        field: str,
        default: Any = None,
    ) -> Any:
        if isinstance(memory, dict):
            return memory.get(field, default)

        return getattr(memory, field, default)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """
        Approximation only. Replace with the model tokenizer
        if exact token counting becomes necessary.
        """
        return max(1, (len(text) + 3) // 4)

    @staticmethod
    def _normalize_content(content: str) -> str:
        return re.sub(r"\s+", " ", content).strip().casefold()

    def _format_memory(self, memory: Any) -> str | None:
        content = self._get_field(memory, "content")

        if content is None:
            content = self._get_field(memory, "memory_content")

        if not isinstance(content, str) or not content.strip():
            return None

        category = self._get_field(memory, "category", "general")

        if not isinstance(category, str) or not category.strip():
            category = "general"

        return f"- [{category.strip()}] {content.strip()}"

    def build(
        self,
        memories: Iterable[Any],
    ) -> ContextResult:
        if memories is None:
            raise ValueError("memories cannot be None")

        seen: set[str] = set()
        selected: list[str] = []

        header = (
            "Relevant long-term memories about the user:\n"
            "Use these as supporting context when relevant. "
            "Do not assume every memory applies to the current request."
        )

        used_tokens = self._estimate_tokens(header)

        for memory in memories:
            if len(selected) >= self.max_memories:
                break

            formatted = self._format_memory(memory)

            if formatted is None:
                continue

            content = formatted.split("] ", 1)[-1]
            normalized = self._normalize_content(content)

            if normalized in seen:
                continue

            candidate_tokens = self._estimate_tokens(formatted)

            if used_tokens + candidate_tokens > self.max_tokens:
                continue

            selected.append(formatted)
            seen.add(normalized)
            used_tokens += candidate_tokens

        if not selected:
            return ContextResult(
                content="",
                memory_count=0,
                estimated_tokens=0,
            )

        context = (
            "<long_term_memory>\n"
            + header
            + "\n"
            + "\n".join(selected)
            + "\n</long_term_memory>"
        )

        return ContextResult(
            content=context,
            memory_count=len(selected),
            estimated_tokens=self._estimate_tokens(context),
        )
