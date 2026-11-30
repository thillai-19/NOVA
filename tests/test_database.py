import sqlite3

import pytest

from nova.storage.database import DatabaseManager


def test_database_initializes_schema_and_wal(tmp_path):
    db_path = tmp_path / "nova.db"
    db = DatabaseManager(db_path)

    assert db.db_path == db_path

    with db.session() as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == 3
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1

        tables = {
            row["name"]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')"
            )
        }

        assert {
            "conversations",
            "messages",
            "user_memories",
            "memory_sources",
        } <= tables

        assert "messages_fts" in tables

    with sqlite3.connect(db_path) as conn:
        assert (
            conn.execute("PRAGMA journal_mode").fetchone()[0].lower()
            == "wal"
        )


def test_database_rejects_invalid_timeout(tmp_path):
    for timeout in (0, -1, float("inf"), float("nan"), True, "30"):
        with pytest.raises(ValueError):
            DatabaseManager(tmp_path / "invalid.db", timeout=timeout) # type: ignore[arg-type]


def test_foreign_keys_are_enabled_for_each_connection(db_manager):
    with db_manager.session() as conn:
        assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1


def test_migration_1_to_2_removes_invalid_and_duplicate_sources(tmp_path):
    db_path = tmp_path / "legacy.db"

    # Construct a simplified version-1 database.
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE conversations (
                conversation_id TEXT PRIMARY KEY
            )
        """)

        conn.execute("""
            CREATE TABLE messages (
                message_id TEXT PRIMARY KEY,
                conversation_id TEXT,
                role TEXT,
                content TEXT,
                created_at TIMESTAMP,
                sequence_number INTEGER,
                metadata TEXT
            )
        """)

        conn.execute("""
            CREATE TABLE user_memories (
                memory_id TEXT PRIMARY KEY,
                memory_content TEXT
            )
        """)

        # Version 1 did not have the new validation constraint.
        conn.execute("""
            CREATE TABLE memory_sources (
                source_id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                conversation_id TEXT,
                message_id TEXT
            )
        """)

        conn.execute("""
            CREATE VIRTUAL TABLE messages_fts
            USING fts5(
                content,
                content='messages',
                content_rowid='rowid'
            )
        """)

        conn.execute(
            "INSERT INTO conversations VALUES (?)",
            ("conversation-1",),
        )

        conn.execute(
            """
            INSERT INTO messages (
                message_id,
                conversation_id,
                role,
                content,
                sequence_number
            )
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "message-1",
                "conversation-1",
                "user",
                "Hello NOVA",
                1,
            ),
        )

        conn.execute(
            "INSERT INTO user_memories (memory_id, memory_content) VALUES (?, ?)",
            ("memory-1", "user content"),
        )

        # Invalid: neither source ID is present.
        conn.execute(
            """
            INSERT INTO memory_sources (
                memory_id,
                conversation_id,
                message_id
            )
            VALUES (?, NULL, NULL)
            """,
            ("memory-1",),
        )

        # Valid conversation source.
        conn.execute(
            """
            INSERT INTO memory_sources (
                memory_id,
                conversation_id,
                message_id
            )
            VALUES (?, ?, NULL)
            """,
            ("memory-1", "conversation-1"),
        )

        # Duplicate valid source.
        conn.execute(
            """
            INSERT INTO memory_sources (
                memory_id,
                conversation_id,
                message_id
            )
            VALUES (?, ?, NULL)
            """,
            ("memory-1", "conversation-1"),
        )

        # Valid message source.
        conn.execute(
            """
            INSERT INTO memory_sources (
                memory_id,
                conversation_id,
                message_id
            )
            VALUES (?, NULL, ?)
            """,
            ("memory-1", "message-1"),
        )

        conn.execute("PRAGMA user_version = 1")

    # Opening the database should execute migration 1 -> 2.
    DatabaseManager(db_path)

    with sqlite3.connect(db_path) as conn:
        sources = conn.execute(
            """
            SELECT memory_id, conversation_id, message_id
            FROM memory_sources
            ORDER BY source_id
            """
        ).fetchall()

        assert len(sources) == 2

        assert (
            "memory-1",
            "conversation-1",
            None,
        ) in sources

        assert (
            "memory-1",
            None,
            "message-1",
        ) in sources

        assert conn.execute(
            "PRAGMA user_version"
        ).fetchone()[0] == 3


def test_migration_triggers_reject_invalid_source_records(db_manager):
    with db_manager.session() as conn:
        conn.execute(
            """
            INSERT INTO user_memories (
                memory_id,
                category,
                memory_content,
                source_type
            )
            VALUES (?, ?, ?, ?)
            """,
            (
                "memory-trigger-test",
                "general",
                "Test memory",
                "explicit",
            ),
        )

        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO memory_sources (
                    memory_id,
                    conversation_id,
                    message_id
                )
                VALUES (?, NULL, NULL)
                """,
                ("memory-trigger-test",),
            )


def test_clear_all_data(db_manager):
    with db_manager.session() as conn:
        conn.execute("INSERT INTO conversations (conversation_id, title) VALUES ('c1', 'Title')")
        conn.execute("INSERT INTO messages (message_id, conversation_id, role, content, sequence_number) VALUES ('m1', 'c1', 'user', 'hi', 1)")
        conn.execute("INSERT INTO user_memories (memory_id, category, memory_content, source_type) VALUES ('mem1', 'general', 'User likes Python', 'explicit')")
        conn.execute("INSERT INTO memory_sources (memory_id, conversation_id) VALUES ('mem1', 'c1')")

    db_manager.clear_all_data()

    with db_manager.session() as conn:
        assert conn.execute("SELECT COUNT(*) FROM conversations").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM user_memories").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM memory_sources").fetchone()[0] == 0
