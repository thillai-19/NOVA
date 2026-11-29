"""
Interactive and automated CLI verification for NOVA Sequential Voice Pipeline (Phase 7).

Demonstrates the live hardware-level voice interaction cycle:
Microphone Recording -> STT (Whisper) -> Storage & Retrieval -> LLM (Ollama) -> TTS (Qwen3-TTS) -> Playback (AudioPlayer).

Usage:
  # Single turn with live microphone:
  .venv/bin/python experiments/test_voice_pipeline.py --new

  # Continue conversation:
  .venv/bin/python experiments/test_voice_pipeline.py --conv-id <UUID>

  # Replay pre-recorded WAV file:
  .venv/bin/python experiments/test_voice_pipeline.py --input experiments/test_audio.wav
"""

import argparse
import os
import sys
import time
from pathlib import Path

# Add src/ to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nova.core.pipeline import VoicePipeline, PipelineState
from nova.storage.database import DatabaseManager
from nova.storage.repository import ConversationRepository
from nova.storage.memory import MemoryManager
from nova.core.config import settings


def parse_args():
    parser = argparse.ArgumentParser(description="NOVA Voice Pipeline Hardware Verification")
    parser.add_argument("--new", action="store_true", help="Start a clean new conversation")
    parser.add_argument("--conv-id", type=str, default=None, help="Continue specific conversation ID")
    parser.add_argument("--duration", type=float, default=6.0, help="Microphone record duration in seconds")
    parser.add_argument("--input", type=str, default=None, help="Path to pre-recorded WAV input file")
    parser.add_argument("--interactive", action="store_true", help="Run multi-turn conversational interview")
    return parser.parse_args()


def print_banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_turn_summary(turn_num: int, result, repo: ConversationRepository) -> None:
    print("\n" + "-" * 70)
    print(f"📊 Turn {turn_num} Summary (Status: {result.state.value})")
    print("-" * 70)
    print(f"• Conversation ID    : {result.conversation_id}")
    print(f"• User Spoken Input  : {result.user_text!r}")
    print(f"• Assistant Response : {result.assistant_text!r}")
    print(f"• Recorded Audio     : {result.recorded_audio_path}")
    print(f"• Generated Speech   : {result.generated_audio_path}")
    print(f"• Timings:")
    print(f"    - Recording      : {result.timing.record_duration:.2f}s")
    print(f"    - STT (Whisper)  : {result.timing.stt_duration:.2f}s")
    print(f"    - LLM (Ollama)   : {result.timing.llm_duration:.2f}s")
    print(f"    - TTS (Qwen3)    : {result.timing.tts_duration:.2f}s")
    print(f"    - Audio Playback : {result.timing.playback_duration:.2f}s")
    print(f"    - Total Turn Time: {result.timing.total_duration:.2f}s")

    # Verify database persistence
    stored_messages = repo.get_recent_messages(result.conversation_id, limit_messages=5)
    print(f"• Database Verification: {len(stored_messages)} message(s) stored in SQLite for this conversation.")
    for m in stored_messages[-2:]:
        print(f"    [{m['role']}]: {m['content'][:75]}...")
    print("-" * 70)


def main():
    args = parse_args()
    print_banner("NOVA Phase 7: Complete Sequential Voice Pipeline Verification")

    db_path = Path("experiments/pipeline_test.db")
    db = DatabaseManager(db_path)
    repo = ConversationRepository(db)
    mem_mgr = MemoryManager(db)

    # Initialize VoicePipeline with default components
    print("\n[Step 1] Initializing Voice Pipeline & TTS Engine...")
    t0 = time.perf_counter()
    pipeline = VoicePipeline.create_default(
        db_path=db_path,
        voice_audio_path="experiments/test_audio.wav",
        voice_transcript="Tell me everything that you remember about me.",
        audio_dir="experiments/pipeline_audio",
    )
    if pipeline.tts:
        pipeline.tts.initialize()
    print(f"✓ Pipeline initialized in {time.perf_counter() - t0:.2f}s")

    # Active memories check
    active_mems = mem_mgr.get_active_memories()
    print(f"✓ Active long-term memories in DB: {len(active_mems)}")
    for m in active_mems[:3]:
        print(f"    • [{m['category']}]: {m['memory_content']}")

    # Determine conversation ID
    conversation_id = args.conv_id
    if args.new or not conversation_id:
        conversation_id = repo.create_conversation("Voice Pipeline Session")
        print(f"✓ Created new conversation: {conversation_id}")
    else:
        print(f"✓ Continuing conversation: {conversation_id}")

    try:
        # Run interaction
        print(f"\n[Step 2] Executing Voice Interaction...")
        if args.input:
            print(f"Using audio input file: {args.input}")
            res = pipeline.run_interaction(
                conversation_id=conversation_id,
                input_audio_path=args.input,
            )
        else:
            print(f"🎤 Speak into the microphone now ({args.duration:.1f}s)...")
            res = pipeline.run_interaction(
                conversation_id=conversation_id,
                record_duration=args.duration,
            )

        if res.success:
            print_turn_summary(1, res, repo)
        else:
            print(f"\n❌ Interaction failed with error: {res.error}")

    finally:
        print("\nShutting down pipeline resources...")
        pipeline.shutdown()
        print("Done.")


if __name__ == "__main__":
    main()
