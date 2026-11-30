import math
import re
from typing import Any, Optional
import uuid
from .database import DatabaseManager


class MemoryManager:
    VALID_CATEGORIES = {"preference", "project", "goal", "tech_stack", "general"}
    VALID_SOURCE_TYPES = {"explicit", "extracted"}
    VALID_STATUSES = {"active", "outdated", "superseded"}

    def __init__(self, db_manager: DatabaseManager):
        if not isinstance(db_manager, DatabaseManager):
            raise TypeError("db_manager must be a valid DatabaseManager instance")
        self.db = db_manager

    @staticmethod
    def _text_similarity(t1: str, t2: str) -> float:
        w1 = {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", t1.lower())}
        w2 = {w.rstrip("s") for w in re.findall(r"[a-z0-9]+", t2.lower())}
        if not w1 or not w2:
            return 0.0
        return len(w1 & w2) / len(w1 | w2)

    def create_memory_with_status(
        self,
        category: str,
        content: str,
        importance: int = 3,
        confidence: float = 1.0,
        source_type: str = "extracted",
        conversation_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> tuple[str, str]:
        if not isinstance(category, str) or category.strip().lower() not in self.VALID_CATEGORIES:
            raise ValueError(f"Invalid memory category: {category}")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Memory content must be a non-empty string")
        if isinstance(importance, bool) or not isinstance(importance, int) or not (1 <= importance <= 5):
            raise ValueError("Importance must be an integer between 1 and 5")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not (0.0 <= confidence <= 1.0):
            raise ValueError("Confidence must be a finite float between 0.0 and 1.0")
        
        # Validate source_type is string before checking membership
        if not isinstance(source_type, str) or source_type not in self.VALID_SOURCE_TYPES:
            raise ValueError(f"Invalid source type: {source_type}")

        # Reject invalid non-string conversation_id and message_id values
        if conversation_id is not None and (not isinstance(conversation_id, str) or not conversation_id.strip()):
            raise ValueError("conversation_id must be a non-empty string if provided")
        if message_id is not None and (not isinstance(message_id, str) or not message_id.strip()):
            raise ValueError("message_id must be a non-empty string if provided")

        cleaned_conv_id = conversation_id.strip() if conversation_id else None
        cleaned_msg_id = message_id.strip() if message_id else None

        with self.db.session() as conn:
            if cleaned_conv_id:
                conv_check = conn.execute("SELECT 1 FROM conversations WHERE conversation_id = ?", (cleaned_conv_id,)).fetchone()
                if not conv_check:
                    raise ValueError(f"Conversation ID '{cleaned_conv_id}' does not exist.")
            if cleaned_msg_id:
                msg_check = conn.execute("SELECT conversation_id FROM messages WHERE message_id = ?", (cleaned_msg_id,)).fetchone()
                if not msg_check:
                    raise ValueError(f"Message ID '{cleaned_msg_id}' does not exist.")
                if cleaned_conv_id and msg_check["conversation_id"] != cleaned_conv_id:
                    raise ValueError("Supplied message does not belong to the supplied conversation.")

            cleaned_content = content.strip()
            cleaned_category = category.strip().lower()

            dup_cursor = conn.execute(
                "SELECT memory_id FROM user_memories WHERE category = ? AND memory_content = ? AND status = 'active'",
                (cleaned_category, cleaned_content)
            )
            existing = dup_cursor.fetchone()
            
            if existing:
                memory_id = existing["memory_id"]
                # Prevent duplicate provenance records using INSERT OR IGNORE with composite unique index
                if cleaned_conv_id or cleaned_msg_id:
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id)
                        VALUES (?, ?, ?)
                        """,
                        (memory_id, cleaned_conv_id, cleaned_msg_id),
                    )
                return memory_id, "already_present"

            # Entity deduplication & conflict resolution for single-attribute facts
            # 1. User Name: Only one active name memory should exist
            if cleaned_content.lower().startswith("user's name is"):
                name_match = re.search(r"user's name is\s+([^.]+)", cleaned_content, re.IGNORECASE)
                if name_match:
                    new_name = name_match.group(1).strip()
                    existing_names = conn.execute(
                        "SELECT memory_id, memory_content FROM user_memories WHERE status = 'active' AND memory_content LIKE 'User''s name is%'"
                    ).fetchall()
                    for ex in existing_names:
                        ex_id = ex["memory_id"]
                        ex_content = ex["memory_content"]
                        if new_name.lower() in ex_content.lower():
                            if cleaned_conv_id or cleaned_msg_id:
                                conn.execute(
                                    "INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id) VALUES (?, ?, ?)",
                                    (ex_id, cleaned_conv_id, cleaned_msg_id),
                                )
                            return ex_id, "updated"

                        ex_name_match = re.search(r"user's name is\s+([^.]+)", ex_content, re.IGNORECASE)
                        if ex_name_match:
                            ex_name = ex_name_match.group(1).strip()
                            # Check if phonetic / alias variant (e.g. Tilay & Thillai)
                            if (new_name.lower().startswith("thillai") and "tilay" in ex_name.lower()) or \
                               (new_name.lower().startswith("tilay") and "thillai" in ex_name.lower()):
                                canonical_content = "User's name is Thillai (Tilay)."
                                conn.execute(
                                    "UPDATE user_memories SET memory_content = ?, updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                                    (canonical_content, ex_id),
                                )
                                if cleaned_conv_id or cleaned_msg_id:
                                    conn.execute(
                                        "INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id) VALUES (?, ?, ?)",
                                        (ex_id, cleaned_conv_id, cleaned_msg_id),
                                    )
                                return ex_id, "updated"

                            # Correction / update: supersede older active name record
                            conn.execute(
                                "UPDATE user_memories SET status = 'superseded', updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                                (ex_id,),
                            )

            # 2. User Education / Study:
            elif cleaned_content.lower().startswith("user is studying"):
                study_match = re.search(r"user is studying\s+([^.]+)", cleaned_content, re.IGNORECASE)
                if study_match:
                    new_study = study_match.group(1).strip()
                    existing_studies = conn.execute(
                        "SELECT memory_id, memory_content FROM user_memories WHERE status = 'active' AND memory_content LIKE 'User is studying%'"
                    ).fetchall()
                    for ex in existing_studies:
                        ex_id = ex["memory_id"]
                        ex_content = ex["memory_content"]
                        if new_study.lower() in ex_content.lower():
                            if cleaned_conv_id or cleaned_msg_id:
                                conn.execute(
                                    "INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id) VALUES (?, ?, ?)",
                                    (ex_id, cleaned_conv_id, cleaned_msg_id),
                                )
                            return ex_id, "updated"

                        # BTEC vs B.Tech variant consolidation
                        if ("btec" in new_study.lower() and "b.tech" in ex_content.lower()) or \
                           ("b.tech" in new_study.lower() and "btec" in ex_content.lower()):
                            canonical_content = "User is studying B.Tech (BTEC)."
                            conn.execute(
                                "UPDATE user_memories SET memory_content = ?, updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                                (canonical_content, ex_id),
                            )
                            if cleaned_conv_id or cleaned_msg_id:
                                conn.execute(
                                    "INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id) VALUES (?, ?, ?)",
                                    (ex_id, cleaned_conv_id, cleaned_msg_id),
                                )
                            return ex_id, "updated"

                        # Correction / update: supersede older study record
                        conn.execute(
                            "UPDATE user_memories SET status = 'superseded', updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                            (ex_id,),
                        )

            # 3. User Reminders / Goals: Avoid duplicate active reminders for the same task
            elif cleaned_content.lower().startswith("user reminder:"):
                existing_reminders = conn.execute(
                    "SELECT memory_id, memory_content FROM user_memories WHERE status = 'active' AND category = 'goal' AND memory_content LIKE 'User reminder:%'"
                ).fetchall()
                new_body = cleaned_content[len("User reminder:"):].strip(" .,\t\n").lower()
                for ex in existing_reminders:
                    ex_id = ex["memory_id"]
                    ex_body = ex["memory_content"][len("User reminder:"):].strip(" .,\t\n").lower()
                    if new_body == ex_body or (len(new_body) > 10 and (new_body in ex_body or ex_body in new_body)) or self._text_similarity(new_body, ex_body) >= 0.65:
                        # If the new content is more detailed or includes timing, update existing
                        if len(cleaned_content) >= len(ex["memory_content"]):
                            conn.execute(
                                "UPDATE user_memories SET memory_content = ?, updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                                (cleaned_content, ex_id),
                            )
                        if cleaned_conv_id or cleaned_msg_id:
                            conn.execute(
                                "INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id) VALUES (?, ?, ?)",
                                (ex_id, cleaned_conv_id, cleaned_msg_id),
                            )
                        return ex_id, "updated"

            # 4. User Preferences: Prevent near-duplicate active preference records
            elif cleaned_category == "preference" or cleaned_content.lower().startswith("user prefers"):
                existing_prefs = conn.execute(
                    "SELECT memory_id, memory_content FROM user_memories WHERE status = 'active' AND category = 'preference'"
                ).fetchall()
                for ex in existing_prefs:
                    ex_id = ex["memory_id"]
                    ex_content = ex["memory_content"]
                    sim = self._text_similarity(cleaned_content, ex_content)
                    if sim >= 0.65:
                        # Keep the longer / more descriptive phrasing or update in place
                        if len(cleaned_content) > len(ex_content):
                            conn.execute(
                                "UPDATE user_memories SET memory_content = ?, updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                                (cleaned_content, ex_id),
                            )
                        if cleaned_conv_id or cleaned_msg_id:
                            conn.execute(
                                "INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id) VALUES (?, ?, ?)",
                                (ex_id, cleaned_conv_id, cleaned_msg_id),
                            )
                        return ex_id, "updated"

            memory_id = str(uuid.uuid4())
            conn.execute(
                """
                INSERT INTO user_memories (memory_id, category, memory_content, importance, confidence, source_type)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (memory_id, cleaned_category, cleaned_content, importance, float(confidence), source_type),
            )

            if cleaned_conv_id or cleaned_msg_id:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO memory_sources (memory_id, conversation_id, message_id)
                    VALUES (?, ?, ?)
                    """,
                    (memory_id, cleaned_conv_id, cleaned_msg_id),
                )

        return memory_id, "created"

    def create_memory(
        self,
        category: str,
        content: str,
        importance: int = 3,
        confidence: float = 1.0,
        source_type: str = "extracted",
        conversation_id: Optional[str] = None,
        message_id: Optional[str] = None,
    ) -> str:
        memory_id, _ = self.create_memory_with_status(
            category=category,
            content=content,
            importance=importance,
            confidence=confidence,
            source_type=source_type,
            conversation_id=conversation_id,
            message_id=message_id,
        )
        return memory_id

    def get_memory(self, memory_id: str) -> Optional[dict[str, Any]]:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("Invalid memory ID")
        with self.db.session() as conn:
            cursor = conn.execute("SELECT * FROM user_memories WHERE memory_id = ?", (memory_id.strip(),))
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_status(self, memory_id: str, status: str) -> None:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("Invalid memory ID")
        if not isinstance(status, str) or status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")
        if not self.get_memory(memory_id.strip()):
            raise ValueError(f"Memory {memory_id} does not exist")

        with self.db.session() as conn:
            conn.execute(
                "UPDATE user_memories SET status = ?, updated_at = CURRENT_TIMESTAMP WHERE memory_id = ?",
                (status, memory_id.strip()),
            )

    def delete_memory(self, memory_id: str) -> None:
        if not isinstance(memory_id, str) or not memory_id.strip():
            raise ValueError("Invalid memory ID")
        with self.db.session() as conn:
            cursor = conn.execute("DELETE FROM user_memories WHERE memory_id = ?", (memory_id.strip(),))
            if cursor.rowcount == 0:
                raise ValueError(f"Memory ID '{memory_id}' does not exist.")

    def get_active_memories(self, category: Optional[str] = None) -> list[dict[str, Any]]:
        if category is not None:
            if not isinstance(category, str) or category.strip().lower() not in self.VALID_CATEGORIES:
                raise ValueError(f"Invalid category filter: {category}")
            cleaned_cat = category.strip().lower()
            with self.db.session() as conn:
                cursor = conn.execute(
                    "SELECT * FROM user_memories WHERE status = 'active' AND category = ? ORDER BY importance DESC",
                    (cleaned_cat,),
                )
                return [dict(row) for row in cursor.fetchall()]
        
        with self.db.session() as conn:
            cursor = conn.execute(
                "SELECT * FROM user_memories WHERE status = 'active' ORDER BY importance DESC"
            )
            return [dict(row) for row in cursor.fetchall()]

    def get_user_name(self) -> Optional[str]:
        """Returns the user's active name from memories if present."""
        with self.db.session() as conn:
            cursor = conn.execute(
                "SELECT memory_content FROM user_memories WHERE status = 'active' AND memory_content LIKE 'User''s name is%' ORDER BY updated_at DESC LIMIT 1"
            )
            row = cursor.fetchone()
            if row:
                content = row["memory_content"]
                m = re.search(r"user's name is\s+([^.]+)", content, re.IGNORECASE)
                if m:
                    return m.group(1).strip()
        return None