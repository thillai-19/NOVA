import pytest


def test_create_and_retrieve_memory(memory_manager):
    memory_id = memory_manager.create_memory(
        category="preference",
        content="Prefers Python for AI projects",
        importance=4,
        confidence=0.95,
        source_type="explicit",
    )

    memory = memory_manager.get_memory(memory_id)
    assert memory is not None
    assert memory["category"] == "preference"
    assert memory["memory_content"] == "Prefers Python for AI projects"
    assert memory["importance"] == 4
    assert memory["confidence"] == pytest.approx(0.95)
    assert memory["status"] == "active"


def test_duplicate_active_memory_reuses_id(memory_manager):
    first_id = memory_manager.create_memory(
        "project", "Building NOVA", source_type="explicit"
    )
    second_id = memory_manager.create_memory(
        "project", "Building NOVA", source_type="extracted"
    )

    assert first_id == second_id
    assert len(memory_manager.get_active_memories("project")) == 1


def test_memory_provenance_is_saved_and_deduplicated(
    repository, memory_manager, db_manager
):
    conversation_id = repository.create_conversation()
    user_message_id, _ = repository.save_exchange(
        conversation_id, "I am building NOVA", "Understood"
    )

    memory_id = memory_manager.create_memory(
        category="project",
        content="Building NOVA",
        conversation_id=conversation_id,
        message_id=user_message_id,
    )
    # Repeating the same source should not create another provenance row.
    memory_manager.create_memory(
        category="project",
        content="Building NOVA",
        conversation_id=conversation_id,
        message_id=user_message_id,
    )

    with db_manager.session() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM memory_sources WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()[0]
    assert count == 1


def test_deleting_source_conversation_preserves_memory_but_removes_provenance(
    repository, memory_manager, db_manager
):
    conversation_id = repository.create_conversation()
    message_id, _ = repository.save_exchange(
        conversation_id, "I am building NOVA", "Understood"
    )
    memory_id = memory_manager.create_memory(
        "project",
        "Building NOVA",
        conversation_id=conversation_id,
        message_id=message_id,
    )

    repository.delete_conversation(conversation_id)

    assert memory_manager.get_memory(memory_id) is not None
    with db_manager.session() as conn:
        count = conn.execute(
            "SELECT COUNT(*) FROM memory_sources WHERE memory_id = ?",
            (memory_id,),
        ).fetchone()[0]
    assert count == 0


def test_memory_status_update_and_active_filter(memory_manager):
    memory_id = memory_manager.create_memory(
        "goal", "Learn PyTorch", importance=5
    )
    memory_manager.update_status(memory_id, "outdated")

    assert memory_manager.get_memory(memory_id)["status"] == "outdated"
    assert all(
        item["memory_id"] != memory_id
        for item in memory_manager.get_active_memories()
    )


def test_delete_memory(memory_manager):
    memory_id = memory_manager.create_memory("general", "Temporary memory")
    memory_manager.delete_memory(memory_id)
    assert memory_manager.get_memory(memory_id) is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"category": "invalid", "content": "x"},
        {"category": "general", "content": " "},
        {"category": "general", "content": "x", "importance": True},
        {"category": "general", "content": "x", "importance": 6},
        {"category": "general", "content": "x", "confidence": float("nan")},
        {"category": "general", "content": "x", "confidence": 1.1},
        {"category": "general", "content": "x", "source_type": "unknown"},
        {"category": "general", "content": "x", "conversation_id": 123},
        {"category": "general", "content": "x", "message_id": ""},
    ],
)
def test_create_memory_rejects_invalid_input(memory_manager, kwargs):
    with pytest.raises(ValueError):
        memory_manager.create_memory(**kwargs)
