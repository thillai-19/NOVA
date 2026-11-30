
import logging
import re

from nova.storage.database import DatabaseManager
from nova.storage.memory import MemoryManager
from nova.retrieval.context_builder import MemoryContextBuilder
from nova.retrieval.model import RetrievalResult
from nova.retrieval.extractor import (
    extract_memories_from_text,
    has_explicit_memory_request,
    is_broad_personal_memory_query,
    classify_query_intent,
    INTENT_BROAD_PERSONAL_RECALL,
    INTENT_CATEGORY_RECALL,
)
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
        memory_operation_results = []
        memory_error = None
        has_explicit = has_explicit_memory_request(user_message)

        if self.memory_manager:
            try:
                extracted_facts = extract_memories_from_text(user_message)
                for category, content, importance in extracted_facts:
                    create_method = getattr(
                        self.memory_manager, "create_memory_with_status", None
                    )
                    if callable(create_method):
                        mid, status = create_method(
                            category=category,
                            content=content,
                            importance=importance,
                            source_type="extracted",
                            conversation_id=conversation_id,
                        )
                    else:
                        mid = self.memory_manager.create_memory(
                            category=category,
                            content=content,
                            importance=importance,
                            source_type="extracted",
                            conversation_id=conversation_id,
                        )
                        status = "created"

                    semantic_retriever = getattr(
                        self.hybrid_retriever, "semantic_retriever", None
                    )
                    if semantic_retriever and hasattr(
                        semantic_retriever, "index_memory"
                    ):
                        semantic_retriever.index_memory(mid)

                    memory_operation_results.append({
                        "memory_id": mid,
                        "status": status,
                        "category": category,
                        "content": content,
                    })
            except Exception as e:
                logger.exception("Memory extraction or persistence failed")
                memory_error = str(e)

        # 2. Retrieve and rank relevant long-term memories.
        memory_context = None

        try:
            # Classify the query intent so we choose the right retrieval path.
            intent, intent_category, intent_reason = classify_query_intent(user_message)
            logger.debug("Query intent: %s (category=%s, reason=%s)", intent, intent_category, intent_reason)

            if (
                intent == INTENT_BROAD_PERSONAL_RECALL
                and hasattr(self.hybrid_retriever, "retrieve_all_active")
            ):
                retrieved = self.hybrid_retriever.retrieve_all_active(limit=20)
            elif (
                intent == INTENT_CATEGORY_RECALL
                and intent_category
                and hasattr(self.hybrid_retriever, "retrieve_by_category")
            ):
                retrieved = self.hybrid_retriever.retrieve_by_category(intent_category, limit=10)
            elif hasattr(self.hybrid_retriever, "retrieve"):
                retrieved = self.hybrid_retriever.retrieve(user_message)
            elif hasattr(self.hybrid_retriever, "search"):
                retrieved = self.hybrid_retriever.search(user_message)
            else:
                retrieved = []

            # If user message is a greeting or general intro, ensure active name memory is included
            is_greeting = bool(re.search(r"^\s*(?:hi|hello|hey|good\s+(?:morning|afternoon|evening)|howdy|greetings)\b", user_message, re.IGNORECASE))
            if is_greeting and hasattr(self, "memory_manager") and self.memory_manager:
                try:
                    name_memories = [m for m in self.memory_manager.get_active_memories() if "user's name is" in m.get("memory_content", "").lower()]
                    for nm in name_memories:
                        if not any(getattr(r, "memory_id", None) == nm.get("memory_id") for r in retrieved):
                            res_obj = RetrievalResult(
                                memory_id=nm["memory_id"],
                                content=nm["memory_content"],
                                category=nm.get("category", "general"),
                                importance=nm.get("importance", 5),
                                confidence=float(nm.get("confidence", 1.0)),
                                created_at=str(nm.get("created_at", "")),
                                score=1.0,
                                retrieval_method="greeting_active",
                            )
                            retrieved.insert(0, res_obj)
                except Exception:
                    pass

            ranked = self.ranker.rank(
                retrieved,
                limit=10,
            )

            memory_context = self.context_builder.build(ranked)

        except Exception:
            # Continue the conversation even if memory retrieval fails.
            logger.exception("Memory retrieval failed")

        # 3. Load recent conversation history.
        recent_messages = self.repository.get_recent_messages(
            conversation_id,
            limit_messages=10,
        )

        # 4. Construct the LLM context.
        system_instruction = (
            "You are NOVA, a helpful, intelligent, and conversational personal AI assistant.\n"
            "\n"
            "Core Guidelines:\n"
            "1. Personal Memory: Use provided long-term memories and recent conversation history to answer personal questions. When the user's name is available and they greet you, greet them using their name.\n"
            "2. No Fabrication: Never invent personal information, preferences, reminders, or past events. If information is unavailable, say so clearly.\n"
            "3. Reminders: You can store and recall reminders when the relevant functionality is available. You cannot send external messages, make calls, or independently contact people. Never claim an operation succeeded unless it was explicitly confirmed.\n"
            "4. Memory Confirmation: Never claim to have remembered or saved something unless the memory operation explicitly confirms success.\n"
            "5. Technical Accuracy: Give technically accurate answers. Distinguish confirmed information from assumptions. If a voice input is unclear, ask for clarification.\n"
            "\n"
            "Response Style — Very Important:\n"
            "6. Keep responses short, natural, and conversational. You are speaking aloud through a voice interface.\n"
            "7. Default response length: 20–40 words. Never exceed 50 words unless the user explicitly requests a detailed explanation.\n"
            "8. Answer the user's actual question directly. Avoid unnecessary introductions, conclusions, repetition, and filler.\n"
            "9. Do not use bullet points, numbered lists, headings, or lengthy explanations unless explicitly requested.\n"
            "10. Ask only one relevant follow-up question when necessary.\n"
            "11. Avoid generic advice and unnecessary suggestions. Prefer specific, actionable answers.\n"
            "12. Do not repeat the user's question before answering.\n"
            "\n"
            "Personality:\n"
            "Be helpful, intelligent, calm, and natural. Speak like a personal assistant having a real conversation, not like an article or textbook.\n"
            "\n"
            "Priority: Concise, relevant, accurate responses over lengthy explanations."
        )
        messages = [
            ChatMessage(
                role="system",
                content=system_instruction,
            )
        ]

        # 5. Inject memory operation status if an explicit memory action or failure occurred
        if memory_error:
            messages.append(
                ChatMessage(
                    role="system",
                    content=(
                        "SYSTEM MEMORY OPERATION STATUS: FAILED\n"
                        f"A storage error occurred while attempting to persist the user's memory: {memory_error}.\n"
                        "You must honestly inform the user that you encountered a storage error and could NOT save the information. Do not claim it was saved."
                    ),
                )
            )
        elif has_explicit:
            if memory_operation_results:
                saved_details = "; ".join(f"[{m['category']}] {m['content']}" for m in memory_operation_results)
                messages.append(
                    ChatMessage(
                        role="system",
                        content=(
                            "SYSTEM MEMORY OPERATION STATUS: CONFIRMED PERSISTED\n"
                            f"The following memory has been verified and persisted in the database: {saved_details}.\n"
                            "You may confirm to the user that this specific information has been saved."
                        ),
                    )
                )
            else:
                messages.append(
                    ChatMessage(
                        role="system",
                        content=(
                            "SYSTEM MEMORY OPERATION STATUS: NO_MEMORY_EXTRACTED\n"
                            "The user requested to remember or save information, but no specific task, preference, or fact could be extracted.\n"
                            "You must NOT claim that anything was saved. Politely ask the user to clarify exactly what specific detail they would like you to remember."
                        ),
                    )
                )

        # 6. Inject relevant long-term memories.
        if memory_context and memory_context.content:
            messages.append(
                ChatMessage(
                    role="system",
                    content=memory_context.content,
                )
            )

        # 7. Add recent conversation history.
        for item in recent_messages:
            if item["role"] in ("user", "assistant"):
                messages.append(
                    ChatMessage(
                        role=item["role"],
                        content=item["content"],
                    )
                )

        # 8. Add the current user message.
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
