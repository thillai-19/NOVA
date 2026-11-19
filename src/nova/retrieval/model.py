from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class RetrievalResult:
    memory_id: str
    content: str
    category: str
    importance: int
    confidence: float
    created_at: str
    score: float
    retrieval_method: str

    # Original ranks are useful for hybrid retrieval.
    keyword_rank: Optional[int] = None
    semantic_rank: Optional[int] = None
