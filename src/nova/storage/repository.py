import uuid
from typing import Any, Optional, Tuple

from .database import DatabaseManager


class ConversationRepository:
    VALID_ROLES = {"system", "user", "assistant", "tool"}

    def __init__(self, db_manager: DatabaseManager):
        if not isinstance(db_manager, DatabaseManager):
            raise TypeError(
                "db_manager must be a valid DatabaseManager instance"
            )

        self.db = db_manager

    def create_conversation(
        self,
        title: str = "New Conversation",
    ) -> str:

        if not isinstance(title, str) or not title.strip():
            raise ValueError(
                "Conversation title must be a non-empty string"
            )

        conv_id = str(uuid.uuid4())

        with self.db.session() as conn:
            conn.execute(
                """
                INSERT INTO conversations (conversation_id, title)
                VALUES (?, ?)
                """,
                (conv_id, title.strip()),
            )

        return conv_id

    def get_conversation(
        self,
        conversation_id: str,
    ) -> Optional[dict[str, Any]]:

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            return None

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                SELECT
                    conversation_id,
                    title,
                    created_at,
                    updated_at,
                    last_message_at,
                    metadata
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id.strip(),),
            )

            row = cursor.fetchone()

            return dict(row) if row else None

    def update_conversation_title(
        self,
        conversation_id: str,
        title: str,
    ) -> None:

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("Invalid conversation ID")

        if not isinstance(title, str) or not title.strip():
            raise ValueError("Title must be a non-empty string")

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                UPDATE conversations
                SET title = ?, updated_at = CURRENT_TIMESTAMP
                WHERE conversation_id = ?
                """,
                (title.strip(), conversation_id.strip()),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Conversation {conversation_id} does not exist"
                )

    def delete_message(self, message_id: str) -> None:
        """Deleting individual messages can leave gaps in sequence numbers."""

        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("Invalid message ID")

        with self.db.session() as conn:
            cursor = conn.execute(
                "DELETE FROM messages WHERE message_id = ?",
                (message_id.strip(),),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Message ID '{message_id}' does not exist."
                )

    def list_conversations(
        self,
        limit: int = 50,
    ) -> list[dict[str, Any]]:

        if (
            isinstance(limit, bool)
            or not isinstance(limit, int)
            or limit <= 0
        ):
            raise ValueError("Limit must be a positive integer")

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                SELECT
                    conversation_id,
                    title,
                    created_at,
                    updated_at,
                    last_message_at
                FROM conversations
                ORDER BY last_message_at DESC
                LIMIT ?
                """,
                (limit,),
            )

            return [dict(row) for row in cursor.fetchall()]

    def get_messages(
        self,
        conversation_id: str,
    ) -> list[dict[str, Any]]:

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("Invalid conversation ID")

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                SELECT
                    message_id,
                    role,
                    content,
                    sequence_number,
                    created_at,
                    metadata
                FROM messages
                WHERE conversation_id = ?
                ORDER BY sequence_number ASC
                """,
                (conversation_id.strip(),),
            )

            return [dict(row) for row in cursor.fetchall()]

    def get_recent_messages(
        self,
        conversation_id: str,
        limit_messages: int,
    ) -> list[dict[str, Any]]:
        """Retrieve only the latest required messages for active context."""

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("Invalid conversation ID")

        if (
            isinstance(limit_messages, bool)
            or not isinstance(limit_messages, int)
            or limit_messages <= 0
        ):
            raise ValueError(
                "limit_messages must be a positive integer"
            )

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                SELECT
                    message_id,
                    role,
                    content,
                    sequence_number,
                    created_at,
                    metadata
                FROM messages
                WHERE conversation_id = ?
                ORDER BY sequence_number DESC
                LIMIT ?
                """,
                (conversation_id.strip(), limit_messages),
            )

            rows = cursor.fetchall()

            # Return messages in chronological order.
            return [dict(row) for row in reversed(rows)]

    def save_exchange(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        user_metadata: Optional[str] = None,
        assistant_metadata: Optional[str] = None,
    ) -> Tuple[str, str]:

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("Invalid conversation ID")

        if not isinstance(user_content, str) or not user_content.strip():
            raise ValueError(
                "User message content must be a non-empty string"
            )

        if not isinstance(assistant_content, str) or not assistant_content.strip():
            raise ValueError(
                "Assistant response content must be a non-empty string"
            )

        if user_metadata is not None and not isinstance(user_metadata, str):
            raise ValueError(
                "user_metadata must be a string if provided"
            )

        if assistant_metadata is not None and not isinstance(
            assistant_metadata,
            str,
        ):
            raise ValueError(
                "assistant_metadata must be a string if provided"
            )

        user_msg_id = str(uuid.uuid4())
        asst_msg_id = str(uuid.uuid4())

        conn = self.db._get_connection()

        try:
            # Serialize sequence allocation across concurrent writers.
            conn.execute("BEGIN IMMEDIATE;")

            conv_row = conn.execute(
                """
                SELECT 1
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id.strip(),),
            ).fetchone()

            if not conv_row:
                conn.execute(
                    """
                    INSERT INTO conversations (conversation_id, title)
                    VALUES (?, ?)
                    """,
                    (conversation_id.strip(), "New Conversation"),
                )

            cursor = conn.execute(
                """
                SELECT MAX(sequence_number)
                FROM messages
                WHERE conversation_id = ?
                """,
                (conversation_id.strip(),),
            )

            max_seq = cursor.fetchone()[0]
            next_seq = 1 if max_seq is None else max_seq + 1

            conn.execute(
                """
                INSERT INTO messages (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    sequence_number,
                    metadata
                )
                VALUES (?, ?, 'user', ?, ?, ?)
                """,
                (
                    user_msg_id,
                    conversation_id.strip(),
                    user_content.strip(),
                    next_seq,
                    user_metadata,
                ),
            )

            conn.execute(
                """
                INSERT INTO messages (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    sequence_number,
                    metadata
                )
                VALUES (?, ?, 'assistant', ?, ?, ?)
                """,
                (
                    asst_msg_id,
                    conversation_id.strip(),
                    assistant_content.strip(),
                    next_seq + 1,
                    assistant_metadata,
                ),
            )

            conn.execute(
                """
                UPDATE conversations
                SET
                    updated_at = CURRENT_TIMESTAMP,
                    last_message_at = CURRENT_TIMESTAMP
                WHERE conversation_id = ?
                """,
                (conversation_id.strip(),),
            )

            conn.commit()

        except Exception:
            conn.rollback()
            raise

        finally:
            conn.close()

        return user_msg_id, asst_msg_id

    def clear_all_conversations(self) -> None:
        """
        Delete all conversations and their messages.

        Memory records remain in user_memories.
        Associated memory_sources records are deleted through
        the ON DELETE CASCADE foreign-key relationships.
        """

        with self.db.session() as conn:
            conn.execute("DELETE FROM conversations;")

    def reset_all_data(self) -> None:
        """
        Completely reset database: clears all conversations, messages, and memories.
        """
        self.db.clear_all_data()

    def get_user_name(self) -> Optional[str]:
        """Returns the user's active name from memories if present."""
        import re
        with self.db.session() as conn:
            row = conn.execute(
                "SELECT memory_content FROM user_memories WHERE status = 'active' AND memory_content LIKE 'User''s name is%' ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            if row:
                content = row["memory_content"]
                m = re.search(r"user's name is\s+([^.]+)", content, re.IGNORECASE)
                if m:
                    return m.group(1).strip()
        return None

    def delete_conversation(self, conversation_id: str) -> None:

        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise ValueError("Invalid conversation ID")

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                DELETE FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id.strip(),),
            )

            if cursor.rowcount == 0:
                raise ValueError(
                    f"Conversation ID '{conversation_id}' does not exist."
                )

    def search_messages(
        self,
        query: str,
    ) -> list[dict[str, Any]]:

        if not isinstance(query, str) or not query.strip():
            return []

        with self.db.session() as conn:
            cursor = conn.execute(
                """
                SELECT
                    m.message_id,
                    m.conversation_id,
                    m.role,
                    m.content,
                    m.sequence_number,
                    m.created_at
                FROM messages_fts f
                JOIN messages m ON f.rowid = m.rowid
                WHERE messages_fts MATCH ?
                ORDER BY rank
                """,
                (query.strip(),),
            )

            return [dict(row) for row in cursor.fetchall()]
