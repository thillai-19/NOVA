"""
End-to-End hardware and threading validation for Phase 8 Desktop UI Worker.
Tests PipelineWorker inside a QThread with live Ollama LLM and backend orchestration.
"""

import os
import sys
import time
from PySide6.QtCore import QCoreApplication, QThread, QTimer

from nova.core.pipeline import VoicePipeline, PipelineState
from nova.ui.worker import PipelineWorker

os.environ["QT_QPA_PLATFORM"] = "offscreen"


def run_e2e():
    app = QCoreApplication.instance() or QCoreApplication(sys.argv)

    print("=== Phase 8 Desktop UI Worker End-to-End Test ===")
    print("1. Creating VoicePipeline and PipelineWorker...")
    pipeline = VoicePipeline.create_default()
    worker = PipelineWorker(pipeline=pipeline)

    thread = QThread()
    worker.moveToThread(thread)

    events = []
    assistant_replies = []
    finished_results = []
    conversations = []

    worker.sig_state_changed.connect(lambda s: events.append(f"State: {s}"))
    worker.sig_assistant_text_ready.connect(lambda t: assistant_replies.append(t))
    worker.sig_interaction_finished.connect(lambda r: finished_results.append(r))
    worker.sig_conversations_listed.connect(lambda c: conversations.append(c))

    def on_ready():
        print("[E2E] Worker backend initialized and ready.")
        print("\nStarting text interaction: 'Hello NOVA, how are you today?'")
        worker.start_text_interaction(None, "Hello NOVA, how are you today?")

    def on_finished(res):
        print(f"\n[E2E] Interaction completed! Success={res.success}")
        print(f"[E2E] User Text: {res.user_text}")
        print(f"[E2E] Assistant Text: {res.assistant_text}")
        print(f"[E2E] Total Duration: {res.timing.total_duration:.2f}s")
        print(f"[E2E] LLM Duration: {res.timing.llm_duration:.2f}s")
        print(f"[E2E] TTS Duration: {res.timing.tts_duration:.2f}s")
        print(f"[E2E] Audio Path: {res.generated_audio_path}")

        # Now list conversations
        print("\n2. Requesting conversation list...")
        worker.list_conversations()

    def on_convs_listed(convs):
        print(f"[E2E] Listed {len(convs)} conversation sessions.")
        print("\n3. Testing safe worker shutdown...")
        worker.request_shutdown()

    def on_shutdown():
        print("[E2E] Worker shutdown completed. Quitting application...")
        thread.quit()
        app.quit()

    worker.sig_ready.connect(on_ready)
    worker.sig_interaction_finished.connect(on_finished)
    worker.sig_conversations_listed.connect(on_convs_listed)
    worker.sig_shutdown_completed.connect(on_shutdown)

    thread.started.connect(worker.initialize_backend)
    thread.start()

    app.exec()

    thread.wait(3000)

    print("\n=== Validation Results ===")
    print(f"Events captured: {len(events)}")
    print(f"Assistant replies captured progressively: {len(assistant_replies)}")
    assert len(assistant_replies) > 0, "No assistant text captured!"
    assert len(finished_results) > 0, "No finished result captured!"
    assert finished_results[0].success is True, "Interaction failed!"
    assert finished_results[0].generated_audio_path is not None, "No audio generated!"
    print("ALL VALIDATION CRITERIA MET SUCCESSFULLY!")


if __name__ == "__main__":
    run_e2e()
