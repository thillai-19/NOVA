from dataclasses import dataclass
from typing import Literal


RoleType = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class ChatMessage:
    role: RoleType
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    processing_time: float
    input_tokens: int | None
    output_tokens: int | None
    done: bool