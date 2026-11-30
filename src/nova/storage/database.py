import math
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Generator


class DatabaseManager:
    CURRENT_SCHEMA_VERSION = 3

    def __init__(
        self,
        db_path: str | Path = "~/.nova/nova.db",
        timeout: float = 30.0,
    ):
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("Timeout must be a positive finite number")

        self.db_path = Path(db_path).expanduser()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.timeout = float(timeout)

        self._initialize_database()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=self.timeout,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(
            f"PRAGMA busy_timeout = {int(self.timeout * 1000)};"
        )
        return conn

    @contextmanager
    def session(self) -> Generator[sqlite3.Connection, None, None]:
        conn = self._get_connection()

        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _initialize_database(self) -> None:
        # Enable WAL mode and close the initialization connection.
        conn = self._get_connection()

        try:
            journal_mode = conn.execute(
                "PRAGMA journal_mode = WAL;"
            ).fetchone()[0]

            if journal_mode.lower() != "wal":
                raise RuntimeError(
                    f"Failed to set WAL mode, got {journal_mode}"
                )
        finally:
            conn.close()

        # Schema creation and migrations run inside one transaction.
        with self.session() as conn:
            conn.execute("BEGIN IMMEDIATE;")

            version_row = conn.execute(
                "PRAGMA user_version;"
            ).fetchone()

            current_version = version_row[0] if version_row else 0

            if current_version > self.CURRENT_SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database schema version {current_version} "
                    f"is newer than application supports "
                    f"({self.CURRENT_SCHEMA_VERSION})."
                )

            if current_version == 0:
                self._create_base_schema(conn)

                conn.execute(
                    f"PRAGMA user_version = {self.CURRENT_SCHEMA_VERSION};"
                )

            elif current_version < self.CURRENT_SCHEMA_VERSION:
                self._run_migrations(
                    conn,
                    current_version,
                    self.CURRENT_SCHEMA_VERSION,
                )

                conn.execute(
                    f"PRAGMA user_version = {self.CURRENT_SCHEMA_VERSION};"
                )

            # Rebuild FTS5 to synchronize its contents with messages and memories.
            conn.execute(
                "INSERT INTO messages_fts(messages_fts) VALUES('rebuild');"
            )
            conn.execute(
                "INSERT INTO memories_fts(memories_fts) VALUES('rebuild');"
            )

    def clear_all_data(self) -> None:
        """Completely clears all conversations, messages, memories, and rebuilds FTS indexes."""
        with self.session() as conn:
            conn.execute("DELETE FROM messages;")
            conn.execute("DELETE FROM conversations;")
            conn.execute("DELETE FROM memory_sources;")
            conn.execute("DELETE FROM user_memories;")
            conn.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild');")
            conn.execute("INSERT INTO memories_fts(memories_fts) VALUES('rebuild');")

        conn = self._get_connection()
        try:
            conn.execute("VACUUM;")
        finally:
            conn.close()

    def _create_base_schema(
        self,
        conn: sqlite3.Connection,
    ) -> None:

        statements = [
            """
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                last_message_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                metadata TEXT
            )
            """,

            """
            CREATE TABLE IF NOT EXISTS messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL,
                role TEXT NOT NULL
                    CHECK(role IN ('system', 'user', 'assistant', 'tool')),
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                sequence_number INTEGER NOT NULL,
                metadata TEXT,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE,
                UNIQUE(conversation_id, sequence_number)
            )
            """,

            """
            CREATE TABLE IF NOT EXISTS user_memories (
                memory_id TEXT PRIMARY KEY,
                category TEXT NOT NULL,
                memory_content TEXT NOT NULL,
                importance INTEGER DEFAULT 3
                    CHECK(importance BETWEEN 1 AND 5),
                confidence REAL DEFAULT 1.0
                    CHECK(confidence BETWEEN 0.0 AND 1.0),
                source_type TEXT NOT NULL
                    CHECK(source_type IN ('explicit', 'extracted')),
                status TEXT DEFAULT 'active'
                    CHECK(status IN ('active', 'outdated', 'superseded')),
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,

            """
            CREATE TABLE IF NOT EXISTS memory_sources (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                conversation_id TEXT,
                message_id TEXT,

                CHECK(
                    conversation_id IS NOT NULL
                    OR message_id IS NOT NULL
                ),

                FOREIGN KEY (memory_id)
                    REFERENCES user_memories(memory_id)
                    ON DELETE CASCADE,

                FOREIGN KEY (conversation_id)
                    REFERENCES conversations(conversation_id)
                    ON DELETE CASCADE,

                FOREIGN KEY (message_id)
                    REFERENCES messages(message_id)
                    ON DELETE CASCADE
            )
            """,

            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_sources_both
            ON memory_sources(memory_id, conversation_id, message_id)
            WHERE conversation_id IS NOT NULL
              AND message_id IS NOT NULL
            """,

            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_sources_conversation
            ON memory_sources(memory_id, conversation_id)
            WHERE conversation_id IS NOT NULL
              AND message_id IS NULL
            """,

            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_sources_message
            ON memory_sources(memory_id, message_id)
            WHERE conversation_id IS NULL
              AND message_id IS NOT NULL
            """,

            """
            CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts
            USING fts5(
                content,
                content='messages',
                content_rowid='rowid'
            )
            """,

            """
            CREATE TRIGGER IF NOT EXISTS messages_ai
            AFTER INSERT ON messages
            BEGIN
                INSERT INTO messages_fts(rowid, content)
                VALUES (new.rowid, new.content);
            END
            """,

            """
            CREATE TRIGGER IF NOT EXISTS messages_ad
            AFTER DELETE ON messages
            BEGIN
                INSERT INTO messages_fts(
                    messages_fts,
                    rowid,
                    content
                )
                VALUES ('delete', old.rowid, old.content);
            END
            """,

            """
            CREATE TRIGGER IF NOT EXISTS messages_au
            AFTER UPDATE ON messages
            BEGIN
                INSERT INTO messages_fts(
                    messages_fts,
                    rowid,
                    content
                )
                VALUES ('delete', old.rowid, old.content);

                INSERT INTO messages_fts(rowid, content)
                VALUES (new.rowid, new.content);
            END
            """,

            """
            CREATE INDEX IF NOT EXISTS idx_messages_conv_seq
            ON messages(conversation_id, sequence_number)
            """,

            """
            CREATE INDEX IF NOT EXISTS idx_conversations_updated
            ON conversations(updated_at DESC)
            """,

            """
            CREATE INDEX IF NOT EXISTS idx_memories_status
            ON user_memories(status, category)
            """,

            """
            CREATE INDEX IF NOT EXISTS idx_memory_sources_mem
            ON memory_sources(memory_id)
            """,

            """
            CREATE INDEX IF NOT EXISTS idx_memory_sources_conv
            ON memory_sources(conversation_id)
            """,

            """
            CREATE INDEX IF NOT EXISTS idx_memory_sources_msg
            ON memory_sources(message_id)
            """,

            """
            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (memory_id)
                    REFERENCES user_memories(memory_id)
                    ON DELETE CASCADE
            )
            """,

            """
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
            USING fts5(
                memory_content,
                content='user_memories',
                content_rowid='rowid'
            )
            """,

            """
            CREATE TRIGGER IF NOT EXISTS memories_ai
            AFTER INSERT ON user_memories
            BEGIN
                INSERT INTO memories_fts(rowid, memory_content)
                VALUES (new.rowid, new.memory_content);
            END
            """,

            """
            CREATE TRIGGER IF NOT EXISTS memories_ad
            AFTER DELETE ON user_memories
            BEGIN
                INSERT INTO memories_fts(
                    memories_fts,
                    rowid,
                    memory_content
                )
                VALUES ('delete', old.rowid, old.memory_content);
            END
            """,

            """
            CREATE TRIGGER IF NOT EXISTS memories_au
            AFTER UPDATE OF memory_content ON user_memories
            BEGIN
                INSERT INTO memories_fts(
                    memories_fts,
                    rowid,
                    memory_content
                )
                VALUES ('delete', old.rowid, old.memory_content);

                INSERT INTO memories_fts(rowid, memory_content)
                VALUES (new.rowid, new.memory_content);
            END
            """,
        ]

        for statement in statements:
            conn.execute(statement)

    def _migrate_1_to_2(
        self,
        conn: sqlite3.Connection,
    ) -> None:
        """
        Migration 1 -> 2:

        - Remove duplicate memory-source relationships.
        - Replace nullable composite uniqueness with partial unique indexes.
        - Prevent source records without either a conversation or message.
        """
        
        # Remove invalid legacy records that have no source reference.
        conn.execute(
            """
            DELETE FROM memory_sources
            WHERE conversation_id IS NULL
            AND message_id IS NULL
            """
        )

        # Remove duplicate records. GROUP BY treats NULL values
        # as belonging to the same group.
        conn.execute(
            """
            DELETE FROM memory_sources
            WHERE source_id NOT IN (
                SELECT MIN(source_id)
                FROM memory_sources
                GROUP BY memory_id, conversation_id, message_id
            )
            """
        )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_sources_both
            ON memory_sources(memory_id, conversation_id, message_id)
            WHERE conversation_id IS NOT NULL
              AND message_id IS NOT NULL
            """
        )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_sources_conversation
            ON memory_sources(memory_id, conversation_id)
            WHERE conversation_id IS NOT NULL
              AND message_id IS NULL
            """
        )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS uq_memory_sources_message
            ON memory_sources(memory_id, message_id)
            WHERE conversation_id IS NULL
              AND message_id IS NOT NULL
            """
        )

        # Existing version-1 tables cannot gain a CHECK constraint
        # without rebuilding the table, so enforce it with triggers.
        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memory_sources_validate_insert
            BEFORE INSERT ON memory_sources
            WHEN NEW.conversation_id IS NULL
             AND NEW.message_id IS NULL
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'A memory source requires a conversation or message'
                );
            END
            """
        )

        conn.execute(
            """
            CREATE TRIGGER IF NOT EXISTS memory_sources_validate_update
            BEFORE UPDATE ON memory_sources
            WHEN NEW.conversation_id IS NULL
             AND NEW.message_id IS NULL
            BEGIN
                SELECT RAISE(
                    ABORT,
                    'A memory source requires a conversation or message'
                );
            END
            """
        )
        
    
    def _migrate_2_to_3(self, conn: sqlite3.Connection) -> None:
        """
        Migration 2 -> 3:
        - Add persistent memory embeddings.
        - Add FTS5 indexing for user memories.
        """

        conn.execute("""
            CREATE TABLE IF NOT EXISTS memory_embeddings (
                memory_id TEXT PRIMARY KEY,
                model TEXT NOT NULL,
                dimensions INTEGER NOT NULL,
                embedding TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (memory_id)
                    REFERENCES user_memories(memory_id)
                    ON DELETE CASCADE
            )
        """)

        conn.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
            USING fts5(
                memory_content,
                content='user_memories',
                content_rowid='rowid'
            )
        """)

        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS memories_ai
            AFTER INSERT ON user_memories
            BEGIN
                INSERT INTO memories_fts(rowid, memory_content)
                VALUES (new.rowid, new.memory_content);
            END
        """)

        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS memories_ad
            AFTER DELETE ON user_memories
            BEGIN
                INSERT INTO memories_fts(
                    memories_fts, rowid, memory_content
                )
                VALUES ('delete', old.rowid, old.memory_content);
            END
        """)

        conn.execute("""
            CREATE TRIGGER IF NOT EXISTS memories_au
            AFTER UPDATE OF memory_content ON user_memories
            BEGIN
                INSERT INTO memories_fts(
                    memories_fts, rowid, memory_content
                )
                VALUES ('delete', old.rowid, old.memory_content);

                INSERT INTO memories_fts(rowid, memory_content)
                VALUES (new.rowid, new.memory_content);
            END
        """)

        conn.execute("""
            INSERT INTO memories_fts(memories_fts)
            VALUES ('rebuild')
        """)


    def _run_migrations(
        self,
        conn: sqlite3.Connection,
        from_version: int,
        to_version: int,
    ) -> None:

        migrations = {
            2: self._migrate_1_to_2,
            3: self._migrate_2_to_3,
        }

        for version in range(from_version + 1, to_version + 1):
            migration = migrations.get(version)

            if migration is None:
                raise RuntimeError(
                    f"No migration available for schema version {version}"
                )

            migration(conn)
