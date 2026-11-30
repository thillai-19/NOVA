# NOVA — Verification & Test Plan

## 1. Overview

This document details the test strategy, verification categories, and automated test execution for NOVA (Neural Operated Voice Assistant).

## 2. Testing Objectives

- Verify microphone audio capture, audio validation, and device listing.
- Verify speech-to-text accuracy and handling of empty or silent inputs.
- Verify local LLM generation, system instruction grounding, and conversational history.
- Verify long-term memory extraction, conflict resolution, deduplication, and RRF hybrid retrieval.
- Verify Text-to-Speech (Gradium Phonon TTS) model reuse, streaming generator closure, and Native macOS fallback.
- Verify AudioPlayer file playback and real-time chunk streaming.
- Verify PySide6 desktop UI components, worker signal/slot communication, history loading, database reset, and non-blocking shutdown.

## 3. Test Suite Architecture

NOVA includes **306+ automated tests** structured across subsystem boundaries:

| Test File | Component | What is Verified |
|---|---|---|
| `tests/test_audio_devices.py` | Audio Capture & Devices | Device enumeration, default input selection, sample rate validation, recording start/stop. |
| `tests/test_stt.py` | Speech-to-Text | Whisper CLI execution, output parsing, timeout handling, and audio validation. |
| `tests/test_llm.py` | Ollama LLM Client | Prompt serialization, token generation, error recovery, temperature and model configuration. |
| `tests/test_llm_prompt_verification.py` | Context & Prompt Grounding | Strict `<long_term_memory>` injection, no hard-coded personal details, category-only queries, cross-conversation isolation. |
| `tests/test_conversation.py` | Conversation Manager | Multi-turn dialogue context, message sequencing, persistence delegation. |
| `tests/test_broad_memory_retrieval.py` | Intent Classification | Classifying broad personal recall, category recall, and specific queries. |
| `tests/test_retrieval_components.py` | Retrieval Components | BM25 keyword matching, dense vector retrieval, and MemoryRanker scoring. |
| `tests/test_memory.py` | Memory Manager | Extraction, deduplication, conflict resolution, status transitions, and user name retrieval. |
| `tests/test_database.py` | Database Storage | SQLite schema migrations, foreign key constraints, WAL journal mode, atomic clear_all_data. |
| `tests/test_repository.py` | Repository Layer | Session creation, exchange persistence, recent message querying, search, and deletion. |
| `tests/test_phonon_tts.py` | Phonon TTS Engine | Model initialization, single-instance reuse, chunk streaming, early cancellation generator closing, AudioPlayer streaming playback, and error propagation. |
| `tests/test_native_tts.py` | Native TTS Fallback | macOS `say` and `afconvert` execution, rate control, voice names, text cleaning. |
| `tests/test_tts.py` | Shared TTS Models & Player | VoiceReference validation, TTSResult data structures, AudioPlayer file error handling. |
| `tests/test_pipeline.py` | Sequential Pipeline | Orchestration of Recording -> STT -> Memory + LLM -> Phonon Streaming TTS -> Persistence. |
| `tests/test_ui.py` | Desktop GUI Widgets | MainWindow creation, ChatView message additions, Markdown bubble rendering, status bar transitions, input bar. |
| `tests/test_ui_workers.py` | Threading & Workers | Asynchronous execution on QThread, signal propagation, history loading, conversation deletion, database reset, and clean shutdown. |

## 4. Running Tests

### Standard Offline Test Suite
Runs all 306+ offline tests without requiring external network access or live servers:
```bash
.venv/bin/pytest
```

### Integration Test Suite (Optional)
Runs live integration tests verifying live Ollama server connections and embedding generation:
```bash
.venv/bin/pytest -m integration
```

### Offscreen GUI Verification
To run GUI tests in headless continuous integration:
```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest
```
