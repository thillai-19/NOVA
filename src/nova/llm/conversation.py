
import logging

from nova.storage.database import DatabaseManager
from nova.storage.memory import MemoryManager
from nova.retrieval.context_builder import MemoryContextBuilder
from nova.retrieval.extractor import extract_memories_from_text
from nova.llm.models import ChatMessage


logger = logging.getLogger(__name__)


class ConversationManager:

    def __init__(
        self,
        repository,
        llm,
        hybrid_retriever,
        ranker,
        memory_manager=None,
    ):
        self.repository = repository
        self.llm = llm
        self.hybrid_retriever = hybrid_retriever
        self.ranker = ranker

        if memory_manager is not None:
            self.memory_manager = memory_manager
        elif hasattr(repository, "db") and isinstance(repository.db, DatabaseManager):
            self.memory_manager = MemoryManager(repository.db)
        else:
            self.memory_manager = None

        self.context_builder = MemoryContextBuilder(
            max_tokens=1200,
            max_memories=10,
        )

    def process_message(
        self,
        conversation_id: str,
        user_message: str,
    ):
        if not isinstance(user_message, str) or not user_message.strip():
            raise ValueError("User message must be a non-empty string")

        user_message = user_message.strip()

        # 1. Extract and store any new personal facts/memories from the user message.
        if self.memory_manager:
            try:
                extracted_facts = extract_memories_from_text(user_message)
                for category, content, importance in extracted_facts:
                    mid = self.memory_manager.create_memory(
                        category=category,
                        content=content,
                        importance=importance,
                        source_type="extracted",
                        conversation_id=conversation_id,
                    )
                    semantic_retriever = getattr(
                        self.hybrid_retriever, "semantic_retriever", None
                    )
                    if semantic_retriever and hasattr(
                        semantic_retriever, "index_memory"
                    ):
                        semantic_retriever.index_memory(mid)
            except Exception:
                logger.exception("Memory extraction failed")

        # 2. Retrieve and rank relevant long-term memories.
        memory_context = None

        try:
            if hasattr(self.hybrid_retriever, "retrieve"):
                retrieved = self.hybrid_retriever.retrieve(user_message)
            elif hasattr(self.hybrid_retriever, "search"):
                retrieved = self.hybrid_retriever.search(user_message)
            else:
                retrieved = []

            ranked = self.ranker.rank(
                retrieved,
                limit=10,
            )

            memory_context = self.context_builder.build(ranked)

        except Exception:
            # Continue the conversation even if memory retrieval fails.
            logger.exception("Memory retrieval failed")

        # 2. Load recent conversation history.
        recent_messages = self.repository.get_recent_messages(
            conversation_id,
            limit_messages=10,
        )

        # 3. Construct the LLM context.
        system_instruction = (
            "You are NOVA, a helpful personal AI assistant.\n"
            "Grounding guidelines:\n"
            "1. Use the provided long-term memories and conversation history to answer personal questions about the user.\n"
            "2. If asked about personal facts, preferences, or details about the user that are NOT present in the conversation history or long-term memories, state politely that you do not have that information recorded rather than guessing or fabricating."
        )
        messages = [
            ChatMessage(
                role="system",
                content=system_instruction,
            )
        ]

        # 4. Inject relevant long-term memories.
        if memory_context and memory_context.content:
            messages.append(
                ChatMessage(
                    role="system",
                    content=memory_context.content,
                )
            )

        # 5. Add recent conversation history.
        for item in recent_messages:
            if item["role"] in ("user", "assistant"):
                messages.append(
                    ChatMessage(
                        role=item["role"],
                        content=item["content"],
                    )
                )

        # 6. Add the current user message.
        messages.append(
            ChatMessage(
                role="user",
                content=user_message,
            )
        )

        # 7. Generate the response.
        response = self.llm.chat(messages=messages)

        # 8. Persist the exchange after successful generation.
        self.repository.save_exchange(
            conversation_id=conversation_id,
            user_content=user_message,
            assistant_content=response.text,
        )

        return response
