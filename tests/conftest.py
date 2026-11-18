import pytest

from nova.storage.database import DatabaseManager
from nova.storage.repository import ConversationRepository
from nova.storage.memory import MemoryManager


@pytest.fixture
def db_manager(tmp_path):
    """Use an isolated SQLite database for every test."""
    return DatabaseManager(tmp_path / "test_nova.db")


@pytest.fixture
def repository(db_manager):
    return ConversationRepository(db_manager)


@pytest.fixture
def memory_manager(db_manager):
    return MemoryManager(db_manager)
