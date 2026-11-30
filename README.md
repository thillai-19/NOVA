# NOVA — Neural Operated Voice Assistant

NOVA is a local-first, voice-enabled AI companion built for macOS (Apple Silicon). It provides natural, conversational interaction with local speech recognition, persistent long-term memory retrieval, local large language model inference, personalized zero-shot voice cloning, and a desktop interface built with PySide6.

All processing runs entirely on-device, requiring no external APIs or cloud services.

---

## Architecture & Interaction Pipeline

NOVA executes a sequential interaction pipeline that coordinates specialized local subsystems:

```
[ User Voice ] ──> Audio Recorder ──> Whisper STT ──┐
                                                    │ (User Text)
[ Text Input ] ─────────────────────────────────────┼──> Intent Classifier
                                                    │          │
                                                    │          ▼
                                                    │    Hybrid Retrieval
                                                    │    (FTS5 + Embeddings)
                                                    │          │
                                                    │          ▼
                                                    ├──> Ollama (qwen3:8b)
                                                    │          │
                                                    │    (Assistant Text)
                                                    ▼          │
                                             Progressive UI    ▼
                                             (Message Bubbles) Fast Native TTS
                                                               │ (24kHz Audio)
                                                               ▼
                                                          Audio Playback
```

### Pipeline Stages
1. **Audio Capture:** Records 16kHz mono audio using `sounddevice` with format, duration, and silence validation.
2. **Speech-to-Text (STT):** Transcribes audio using local Whisper (`ggml-small.en`).
3. **Intent Classification & Retrieval:** Classifies query intent (broad personal recall, category-specific, or targeted) and retrieves memories from SQLite using Reciprocal Rank Fusion (RRF) across BM25 keyword matching (FTS5) and dense semantic embeddings (`nomic-embed-text`).
4. **LLM Generation:** Sends structured context with injected long-term memory to local Ollama running `qwen3:8b`.
5. **Speech Synthesis (TTS):** Rapidly synthesizes natural 24kHz speech using local macOS system synthesis in 1–2 seconds with zero model/GPU overhead.
6. **Synchronized Playback & UI Delivery:** Renders the assistant message in the chat view at the exact moment speech playback begins through `sounddevice`.

---

## Key Technology Decisions

| Subsystem | Technology | Architectural Rationale |
|---|---|---|
| **Platform** | macOS (Apple Silicon M-Series) | Unified memory architecture allows co-hosting LLM, embedding, and TTS models concurrently on Metal/MLX. |
| **Language & Core** | Python 3.11 | Broad ecosystem for machine learning, audio processing, and desktop GUI frameworks. |
| **Desktop UI** | PySide6 (Qt for Python) | Native desktop performance, custom dark-themed QSS interface, and clean asynchronous signal/slot threading. |
| **LLM Inference** | Ollama (`qwen3:8b`) | Fast, local GGUF inference with structured prompt handling and zero cloud dependency. |
| **Speech-to-Text** | Whisper CLI (`small.en`) | Accurate, robust offline English speech recognition with sub-second processing for typical conversational turns. |
| **Text-to-Speech** | Native macOS Speech Synthesizer (`say` + `afconvert`) | Sub-second local speech synthesis (1-2s total) producing clean 24kHz WAV audio with natural system voices (e.g. Samantha) and zero GPU/model memory overhead. (Qwen3-TTS engine remains optionally available via `NOVA_TTS_ENGINE=qwen3`). |
| **TTS Isolation** | Dedicated Virtualenv (`.venv-tts`) | Runs MLX and Qwen3-TTS in an isolated environment to prevent dependency conflicts with the main application; communicates via a line-buffered JSON-lines IPC protocol. |
| **Memory Storage** | SQLite + FTS5 | Lightweight, embedded ACID persistence for conversations, entity memories, and full-text keyword indexing. |
| **Vector Retrieval** | `nomic-embed-text` (768-d) | Local embedding model queried through Ollama, combined with BM25 keyword search via Reciprocal Rank Fusion (RRF). |
| **Threading Model** | `PipelineWorker(QObject)` on `QThread` | Keeps the main GUI event loop entirely non-blocking. Audio I/O and model inference execute strictly on a worker thread. |

---

## Repository Structure

```text
NOVA/
├── docs/
│   ├── architecture.md           # Detailed system and threading architecture
│   ├── PRD.md                    # Product requirements and scope
│   ├── technology_decisions.md   # Architectural decisions and tradeoffs
│   └── test_plan.md              # Subsystem verification specifications
├── src/nova/
│   ├── audio/                    # Recording, validation, playback, and device management
│   ├── core/                     # Configuration, pipeline state machine, and orchestration
│   ├── llm/                      # Ollama client and ConversationManager
│   ├── retrieval/                # Intent classification, embeddings, BM25, and hybrid ranking
│   ├── storage/                  # SQLite schema, migrations, and repository layer
│   ├── stt/                      # Whisper speech-to-text integration
│   ├── tts/                      # Qwen3-TTS client, IPC protocol, and worker daemon
│   └── ui/                       # PySide6 desktop application, components, and dark theme
├── tests/                        # Automated unit, integration, and worker test suites
├── assets/                       # Audio references and static resources
└── data/                         # Persistent SQLite database and audio storage
```

---

## Prerequisites

- **Operating System:** macOS 13.0+ (Apple Silicon recommended: M1/M2/M3 with 16GB+ unified memory).
- **Python:** 3.11.x.
- **Ollama:** Installed and running locally:
  ```bash
  ollama pull qwen3:8b
  ollama pull nomic-embed-text
  ```
- **Whisper:** `whisper-cli` with `ggml-small.en.bin` placed in the configured model path.

---

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd "Prj NOVA"
   ```

2. **Set up the main application environment:**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Set up the isolated TTS environment:**
   ```bash
   python3.11 -m venv .venv-tts
   source .venv-tts/bin/activate
   pip install mlx mlx-lm soundfile
   pip install git+https://github.com/odiak/Qwen3-TTS-MLX.git
   deactivate
   ```

4. **Configure environment (optional):**
   Settings can be overridden via environment variables or a `.env` file (e.g., `NOVA_AUDIO_DEVICE_INDEX`, `NOVA_OLLAMA_MODEL`, `NOVA_TTS_MODEL`).

---

## Running NOVA

### Desktop Application (GUI)
Launch the PySide6 desktop application from the main virtual environment:
```bash
.venv/bin/python -m nova.ui.app
```
Features available in the interface:
- **Voice Mode:** Click the microphone button to speak. User and assistant bubbles render progressively as processing milestones complete.
- **Text Mode:** Type in the input field and press Enter or click Send to converse via text while retaining speech playback.
- **Session Selector:** Switch between previous conversations or start a new conversation using the session dropdown and `＋ New Chat` button.
- **Clean Shutdown:** Closing the window triggers an asynchronous shutdown that terminates background worker processes cleanly.

---

## Testing

Run the automated test suite offscreen (excluding live Ollama/device integration tests):
```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/ -m "not integration" -v
```

Run tests including live Ollama and TTS daemon integration:
```bash
QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/ -v
```
