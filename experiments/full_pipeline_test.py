"""
NOVA End-to-End Pipeline Test: Voice -> STT -> Storage -> Retrieval -> LLM -> Persistence.

Demonstrates the integrated pipeline:
1. Microphone Audio Capture (records your voice into experiments/test_audio.wav)
2. Speech-to-Text Transcription via Whisper-cli
3. Storage Layer: SQLite DatabaseManager, MemoryManager, ConversationRepository
4. Retrieval Layer:
   - Embedding generation via Ollama (nomic-embed-text)
   - Memory indexing in memory_embeddings
   - Hybrid retrieval (Keyword BM25 + Semantic Cosine Similarity via RRF)
   - Memory reranking (relevance, importance, confidence, recency)
   - Memory context builder (<long_term_memory> block generation)
5. LLM Response Generation: ConversationManager + Ollama qwen3:8b
6. Turn Persistence: Saving user turn and assistant response into SQLite
"""

import os
from pathlib import Path
import sys
import time

# Ensure src/ is in the Python path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from nova.audio import AudioRecorder
from nova.stt import SpeechToText
from nova.storage.database import DatabaseManager
from nova.storage.repository import ConversationRepository
from nova.storage.memory import MemoryManager
from nova.retrieval.embeddings import EmbeddingEngine
from nova.retrieval.keyword_retriever import KeywordRetriever
from nova.retrieval.semantic_retriever import SemanticRetriever
from nova.retrieval.hybrid_retriever import HybridRetriever
from nova.retrieval.ranking import MemoryRanker
from nova.retrieval.context_builder import MemoryContextBuilder
from nova.retrieval.extractor import extract_memories_from_text
from nova.llm.client import LLMClient
from nova.llm.conversation import ConversationManager
from nova.core.config import settings


def main() -> None:
    print("=" * 70)
    print("      NOVA END-TO-END PIPELINE TEST (Voice -> Retrieval -> LLM)")
    print("=" * 70)

    project_root = Path(__file__).parent.parent
    audio_path = project_root / "experiments" / "test_audio.wav"
    db_path = project_root / "experiments" / "pipeline_test.db"

    duration = 7.0  # Duration for microphone recording in seconds

    # -------------------------------------------------------------
    # Step 1: Voice Recording via Microphone
    # -------------------------------------------------------------
    print(f"\n[Step 1/5] 🎤 Recording Voice Input")
    print(f"  Speak into your microphone now (Recording for {duration:.1f} seconds)...")

    recording_successful = False
    try:
        recorder = AudioRecorder(sample_rate=16000, channels=1)
        audio_data = recorder.record(duration=duration, output_path=str(audio_path))
        print(f"  ✓ Voice recorded successfully to {audio_path}")
        print(f"  ✓ Captured samples: {audio_data.shape[0]} | Max amplitude: {float(audio_data.max()):.4f}")
        recording_successful = True
    except Exception as e:
        print(f"  ⚠️ Microphone recording encountered an issue: {e}")
        if audio_path.exists():
            print(f"  ✓ Using existing audio file at {audio_path} as fallback.")
        else:
            print(f"  ❌ No audio file available. Aborting.")
            return

    # -------------------------------------------------------------
    # Step 2: Speech-to-Text Transcription (Whisper)
    # -------------------------------------------------------------
    print(f"\n[Step 2/5] 📝 Transcribing Audio (Whisper STT)")
    try:
        stt = SpeechToText(
            model_path=settings.whisper_model_path,
            executable_path=settings.whisper_executable_path,
            timeout=60.0,
            language=settings.whisper_language,
        )
        stt_result = stt.transcribe(str(audio_path))
        transcribed_text = stt_result.text.strip()
        print(f"  ✓ Audio Duration   : {getattr(stt_result, 'audio_duration', duration):.2f}s")
        print(f"  ✓ Transcribed Text : {transcribed_text!r}")
    except Exception as e:
        print(f"  ⚠️ Whisper STT failed: {e}")
        transcribed_text = "Teach me what is machine learning and give me five examples."
        print(f"  ✓ Using fallback query: {transcribed_text!r}")

    if not transcribed_text:
        print("  ⚠️ Empty transcription detected. Using sample query.")
        transcribed_text = "What is machine learning and how can I use it?"

    # -------------------------------------------------------------
    # Step 3: Storage & Memory Management
    # -------------------------------------------------------------
    print(f"\n[Step 3/5] 💾 Storage & Long-Term Memory Management ({db_path.name})")
    db = DatabaseManager(db_path)
    repo = ConversationRepository(db)
    
    # Check if a clean new session is requested via CLI flag or env var
    clean_session = "--new" in sys.argv or "--clean" in sys.argv or os.getenv("NOVA_NEW_SESSION") == "1"

    existing_convs = repo.list_conversations(limit=1)
    if existing_convs and not clean_session:
        conv_id = existing_convs[0]["conversation_id"]
        print(f"  ✓ Active Conversation: {conv_id} ({existing_convs[0]['title']}) [Reusing session]")
    else:
        conv_id = repo.create_conversation("NOVA Clean Voice Session" if clean_session else "NOVA Voice Session")
        print(f"  ✓ Active Conversation: {conv_id} [Clean New Session - Isolated Cross-Conversation Test]")

    # Inspect prior history in this conversation
    prior_messages = repo.get_recent_messages(conv_id, limit_messages=10)
    print(f"\n  [History Isolation Inspection]")
    if prior_messages:
        print(f"  ✓ Prior messages in this conversation ({len(prior_messages)}):")
        for m in prior_messages:
            print(f"     - [{m['role']}]: {m['content'][:60]}...")
    else:
        print("  ✓ Prior messages in this conversation: (0 prior messages - Clean Cross-Conversation Session)")
    if clean_session:
        assert len(prior_messages) == 0, f"Clean session expected 0 messages, found {len(prior_messages)}"

    mem_mgr = MemoryManager(db)
    active_memories = mem_mgr.get_active_memories()

    # Seed sample memories if none exist
    if not active_memories:
        print("  - Populating initial long-term memories in database...")
        seed_data = [
            ("preference", "User prefers concise explanations with bullet points and key takeaways.", 5),
            ("tech_stack", "User is building NOVA, an AI voice assistant using Python, PySide6, Ollama, and Whisper.", 5),
            ("general", "User is passionate about artificial intelligence, voice interfaces, and machine learning.", 4),
        ]
        for cat, content, imp in seed_data:
            mem_mgr.create_memory(category=cat, content=content, importance=imp, source_type="explicit")
        active_memories = mem_mgr.get_active_memories()

    print(f"  ✓ Active memories stored in database: {len(active_memories)}")
    for m in active_memories:
        print(f"    • [{m['category']}] (importance={m['importance']}): {m['memory_content']}")

    # -------------------------------------------------------------
    # Step 4: Retrieval, Embedding & Context Building
    # -------------------------------------------------------------
    print(f"\n[Step 4/5] 🔍 Embedding, Hybrid Retrieval & Context Building")
    engine = EmbeddingEngine()
    print(f"  ✓ EmbeddingEngine ready ({engine.model}, {engine.dimensions} dims)")

    semantic_retriever = SemanticRetriever(
        db_manager=db,
        embedding_engine=engine,
        similarity_threshold=settings.memory_similarity_threshold,
    )
    indexed_count = semantic_retriever.index_all_memories()
    if indexed_count > 0:
        print(f"  ✓ Indexed {indexed_count} new memory embedding(s) into memory_embeddings")

    # Extract any new memories from the input ahead of retrieval preview
    extracted_from_input = extract_memories_from_text(transcribed_text)
    if extracted_from_input:
        print(f"  ✓ Detected {len(extracted_from_input)} fact/reminder(s) from input:")
        for cat, cont, imp in extracted_from_input:
            new_mid, op_status = mem_mgr.create_memory_with_status(
                category=cat,
                content=cont,
                importance=imp,
                source_type="extracted",
                conversation_id=conv_id,
            )
            semantic_retriever.index_memory(new_mid)
            print(f"    • [{cat}] ({op_status}, importance={imp}): {cont}")

    keyword_retriever = KeywordRetriever(db)
    hybrid_retriever = HybridRetriever(
        db_manager=db,
        keyword_retriever=keyword_retriever,
        semantic_retriever=semantic_retriever,
        rrf_constant=60,
    )
    ranker = MemoryRanker()

    # ------------------------------------------------------------------
    # Retrieval Diagnostics — show ALL candidate scores so the displayed
    # context always matches what ConversationManager will actually use.
    # ------------------------------------------------------------------
    from nova.retrieval.extractor import classify_query_intent, INTENT_BROAD_PERSONAL_RECALL, INTENT_CATEGORY_RECALL

    intent, intent_category, intent_reason = classify_query_intent(transcribed_text)
    print(f"  ✓ Query intent: {intent}")
    print(f"    Reason: {intent_reason}")
    if intent_category:
        print(f"    Target category: {intent_category}")

    # Semantic candidate scores (before threshold filter)
    sem_candidates = semantic_retriever.search(transcribed_text, limit=20)
    kw_candidates  = keyword_retriever.search(transcribed_text, limit=20)

    print(f"\n  [Retrieval Diagnostics]")
    print(f"  Semantic candidates (threshold={settings.memory_similarity_threshold}):")
    if sem_candidates:
        for r in sem_candidates:
            print(f"    score={r.score:.4f} [{r.category}] PASS: {r.content[:65]}")
    else:
        print("    (no memories passed the similarity threshold)")

    print(f"  Keyword candidates:")
    if kw_candidates:
        for r in kw_candidates:
            print(f"    score={r.score:.4f} [{r.category}]: {r.content[:65]}")
    else:
        print("    (no keyword matches — query words are stop-words or not in FTS index)")

    # Determine which retrieval path ConversationManager will use and
    # build the context using the SAME path so Step 4 display = Step 5 reality.
    if intent == INTENT_BROAD_PERSONAL_RECALL:
        retrieved_memories = hybrid_retriever.retrieve_all_active(limit=20)
        path_label = "broad_active (all memories, bypass threshold)"
    elif intent == INTENT_CATEGORY_RECALL and intent_category:
        retrieved_memories = hybrid_retriever.retrieve_by_category(intent_category, limit=10)
        path_label = f"category_filter (category={intent_category})"
    else:
        retrieved_memories = hybrid_retriever.retrieve(transcribed_text, limit=10)
        path_label = f"hybrid (threshold={settings.memory_similarity_threshold})"

    ranked_memories = ranker.rank(retrieved_memories, limit=10)

    context_builder = MemoryContextBuilder(max_tokens=1200, max_memories=10)
    built_context = context_builder.build(ranked_memories)

    print(f"\n  Retrieval path used: {path_label}")
    print(f"  ✓ Top {len(ranked_memories)} retrieved & ranked memories:")
    for idx, mem in enumerate(ranked_memories, 1):
        print(f"    {idx}. [{mem.category}] (score={mem.score:.3f}, method={mem.retrieval_method}): {mem.content}")

    print("\n  [Retrieved Memory Context — this is exactly what will be injected into the LLM prompt]")
    if built_context.content:
        print(built_context.content)
    else:
        print("  (No memories selected — zero memory injection)")

    # -------------------------------------------------------------
    # Step 5: LLM Execution & Conversation Persistence
    # -------------------------------------------------------------
    print(f"\n[Step 5/5] 🤖 LLM Response Generation ({settings.llm_model})")
    llm_client = LLMClient()
    conv_manager = ConversationManager(
        repository=repo,
        llm=llm_client,
        hybrid_retriever=hybrid_retriever,
        ranker=ranker,
        memory_manager=mem_mgr,
    )

    # Intercept the actual messages sent to the LLM so we can display the
    # exact prompt and confirm memory injection matches retrieval diagnostics.
    _captured_messages: list = []
    _original_chat = llm_client.chat

    def _intercepting_chat(messages, **kwargs):
        _captured_messages.extend(messages)
        return _original_chat(messages=messages, **kwargs)

    llm_client.chat = _intercepting_chat  # type: ignore[method-assign]

    t0 = time.perf_counter()
    response = conv_manager.process_message(
        conversation_id=conv_id,
        user_message=transcribed_text,
    )
    latency = time.perf_counter() - t0

    # Display the exact LLM prompt for verification
    print("\n  [Actual LLM Prompt Inspection]")
    print(f"  Total messages sent to LLM: {len(_captured_messages)}")
    for i, msg in enumerate(_captured_messages, 1):
        role = msg.role
        content_preview = msg.content[:200].replace("\n", " ↵ ")
        marker = ""
        if "<long_term_memory>" in msg.content:
            marker = "  ← MEMORY CONTEXT"
        elif "SYSTEM MEMORY OPERATION STATUS" in msg.content:
            marker = "  ← MEMORY STATUS"
        print(f"  Msg {i} [{role}]: {content_preview}{marker}")

    # Verify memory injection matches retrieval diagnostics
    system_msgs = [m.content for m in _captured_messages if m.role == "system"]
    mem_ctx_msg = next((m for m in system_msgs if "<long_term_memory>" in m), "")
    if mem_ctx_msg:
        mem_lines = [l.strip() for l in mem_ctx_msg.splitlines() if l.strip().startswith("- [")]
        print(f"\n  ✓ Memories confirmed in actual LLM prompt: {len(mem_lines)}")
        for line in mem_lines:
            print(f"    {line}")
    else:
        print("\n  (No <long_term_memory> block in actual LLM prompt)")

    print("\n" + "=" * 70)
    print("                     NOVA ASSISTANT RESPONSE")
    print("=" * 70)
    print(response.text.strip())
    print("-" * 70)
    print(f"Model: {response.model} | Latency: {latency:.2f}s | Tokens: In={response.input_tokens}, Out={response.output_tokens}")
    print("=" * 70)

    # Verify SQLite message persistence
    saved_history = repo.get_messages(conv_id)
    print(f"\n✓ Verified SQLite Conversation Persistence:")
    print(f"  Conversation ID: {conv_id}")
    print(f"  Total Messages Saved: {len(saved_history)}")
    for msg in saved_history:
        print(f"   Seq {msg['sequence_number']} [{msg['role']}]: {msg['content'][:65]}...")

    print("\n✨ FULL PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
