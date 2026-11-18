import pytest


def test_create_get_update_and_list_conversations(repository):
    conversation_id = repository.create_conversation("  NOVA test  ")

    conversation = repository.get_conversation(conversation_id)
    assert conversation is not None
    assert conversation["title"] == "NOVA test"

    repository.update_conversation_title(conversation_id, "Updated title")
    assert repository.get_conversation(conversation_id)["title"] == "Updated title"

    listed = repository.list_conversations()
    assert any(item["conversation_id"] == conversation_id for item in listed)


def test_save_exchange_assigns_sequential_numbers(repository):
    conversation_id = repository.create_conversation()

    first_ids = repository.save_exchange(
        conversation_id, "Hello", "Hi there"
    )
    second_ids = repository.save_exchange(
        conversation_id, "What is NOVA?", "NOVA is your assistant."
    )

    messages = repository.get_messages(conversation_id)
    assert [m["sequence_number"] for m in messages] == [1, 2, 3, 4]
    assert [m["role"] for m in messages] == [
        "user", "assistant", "user", "assistant"
    ]
    assert messages[0]["message_id"] == first_ids[0]
    assert messages[1]["message_id"] == first_ids[1]
    assert messages[2]["message_id"] == second_ids[0]
    assert messages[3]["message_id"] == second_ids[1]


def test_get_recent_messages_returns_chronological_order(repository):
    conversation_id = repository.create_conversation()
    for index in range(4):
        repository.save_exchange(
            conversation_id, f"user {index}", f"assistant {index}"
        )

    recent = repository.get_recent_messages(conversation_id, 3)
    assert [m["content"] for m in recent] == [
        "assistant 2", "user 3", "assistant 3"
    ]


def test_save_exchange_is_atomic_when_second_insert_fails(db_manager, repository):
    conversation_id = repository.create_conversation()

    with db_manager.session() as conn:
        conn.execute("""
            CREATE TRIGGER reject_assistant_message
            BEFORE INSERT ON messages
            WHEN NEW.role = 'assistant'
            BEGIN
                SELECT RAISE(ABORT, 'simulated assistant insert failure');
            END
        """)

    with pytest.raises(Exception):
        repository.save_exchange(conversation_id, "user text", "assistant text")

    assert repository.get_messages(conversation_id) == []


def test_delete_conversation_cascades_messages(repository):
    conversation_id = repository.create_conversation()
    repository.save_exchange(conversation_id, "Hello", "Hi")

    repository.delete_conversation(conversation_id)

    assert repository.get_conversation(conversation_id) is None
    with pytest.raises(ValueError):
        repository.get_messages("")


def test_fts_search_finds_inserted_message(repository):
    conversation_id = repository.create_conversation()
    repository.save_exchange(
        conversation_id,
        "Explain vector databases",
        "A vector database stores embeddings.",
    )

    results = repository.search_messages("embeddings")
    assert any("embeddings" in result["content"] for result in results)


def test_fts_search_tracks_message_deletion(repository):
    conversation_id = repository.create_conversation()
    _, assistant_id = repository.save_exchange(
        conversation_id, "Question", "Distinctive searchable phrase"
    )

    assert repository.search_messages("Distinctive")
    repository.delete_message(assistant_id)
    assert repository.search_messages("Distinctive") == []


@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "10"])
def test_list_conversations_rejects_invalid_limit(repository, limit):
    with pytest.raises(ValueError):
        repository.list_conversations(limit)
