# NOVA — Neural Operated Voice Assistant

NOVA is a local-first, voice-enabled AI companion built for macOS (Apple Silicon). It provides natural, conversational interaction with local speech recognition, persistent long-term memory retrieval, local large language model inference, low-latency streaming speech synthesis, and an intuitive desktop interface built with PySide6.

All processing runs entirely on-device, requiring zero cloud dependencies or external API subscriptions.

---

## Key Features

- **Push-to-Talk Voice Interaction:** One click starts recording microphone audio; a second click stops and begins processing.
- **Offline Speech-to-Text:** Robust, offline English transcription using Whisper (`small.en`).
- **Hybrid Long-Term Memory:** Reciprocal Rank Fusion (RRF) combining dense vector embeddings (`nomic-embed-text`) and BM25 full-text keyword indexing (SQLite FTS5).
- **Personalized Context & Recall:** Remembers user identity, preferences, studies, and reminders across sessions, with automatic name recognition on onboarding.
- **Ultra-Fast Streaming TTS:** Powered by **Gradium Phonon TTS** (`phonon-31m-en`) yielding ~13ms time-to-first-audio and ~0.06x real-time factor, streaming audio chunks directly to macOS speakers while generating.
- **Rich Desktop Interface:** PySide6 dark-themed UI with clean Markdown rendering (headers, bold accents, bullet points, syntax-highlighted code blocks), session history management, and a one-click database reset.

---

## Architecture & Interaction Pipeline

NOVA coordinates specialized local subsystems in a clean, sequential lifecycle:

```
[ User Voice ] ──> Audio Recorder ──> Whisper STT ──┐
                                                    │ (User Text)
[ Text Input ] ─────────────────────────────────────┼──> Intent Classifier
                                                    │          │
                                                    │          ▼
                                                    │    Hybrid Retrieval
                                                    │    (FTS5 + nomic-embed-text)
                                                    │          │
                                                    │          ▼
                                                    ├──> Ollama (qwen3:8b)
                                                    │          │
                                                    │    (Assistant Text)
                                                    ▼          │
                                             Progressive UI    ▼
                                             (Message Bubbles) Gradium Phonon TTS
                                                               │ (24kHz Audio Stream)
                                                               ▼
                                                          AudioPlayer (Speakers)
```

### Pipeline Lifecycle
1. **Audio Capture:** Records 16kHz mono audio via `sounddevice` with format, duration, and silence validation.
2. **Speech-to-Text (STT):** Whisper CLI transcribes audio to text with millisecond timing.
3. **Intent Classification & Retrieval:** Identifies broad personal recall, category recall, or general queries, retrieving relevant memories from SQLite via Reciprocal Rank Fusion.
4. **LLM Generation:** Sends structured context with injected memories to local Ollama running `qwen3:8b`.
5. **Speech Synthesis (TTS):** Synthesizes high-fidelity 24kHz mono audio with Gradium Phonon TTS, streaming 80ms chunks directly to speakers with ~13ms time-to-first-audio.
6. **Persistence:** Asynchronously commits conversational exchanges and newly extracted entity facts to SQLite (`data/nova.db`).

---

## Key Technology Decisions

| Subsystem | Technology | Architectural Rationale |
|---|---|---|
| **Platform** | macOS (Apple Silicon M-Series) | Unified memory architecture allows co-hosting LLM, embedding, and TTS models concurrently on Metal. |
| **Language & Core** | Python 3.11 | Broad ecosystem for machine learning, audio processing, and desktop GUI frameworks. |
| **Desktop UI** | PySide6 (Qt for Python) | Native desktop performance, custom dark-themed QSS interface, and clean asynchronous signal/slot threading. |
| **LLM Inference** | Ollama (`qwen3:8b`) | Fast, local GGUF inference with structured prompt handling and zero cloud dependency. |
| **Speech-to-Text** | Whisper CLI (`small.en`) | Accurate, robust offline English speech recognition with sub-second processing. |
| **Text-to-Speech** | Gradium Phonon TTS (`phonon-31m-en`) | Ultra-fast local synthesis (~13ms TTFA, 0.06x RTF) with streaming chunk playback directly through `AudioPlayer`. Native macOS synthesis remains available via `NOVA_TTS_ENGINE=native`. |
| **Memory Storage** | SQLite + FTS5 | Lightweight, embedded ACID persistence for conversations, entity memories, and full-text keyword indexing. |
| **Vector Retrieval** | `nomic-embed-text` (768-d) | Local embedding model queried through Ollama, combined with BM25 keyword search via Reciprocal Rank Fusion (RRF). |
| **Threading Model** | `PipelineWorker(QObject)` on `QThread` | Keeps the main GUI event loop entirely non-blocking. Audio I/O and model inference execute strictly on a worker thread. |

---

## Repository Structure

```text
NOVA/
├── docs/
│   ├── architecture.md           # System and threading architecture documentation
│   ├── PRD.md                    # Product requirements and scope
│   ├── technology_decisions.md   # Architectural decisions and tradeoffs
│   └── test_plan.md              # Subsystem verification specifications
├── src/nova/
│   ├── audio/                    # Recording, validation, streaming playback, and device management
│   ├── core/                     # Configuration, pipeline state machine, and orchestration
│   ├── llm/                      # Ollama client and ConversationManager
│   ├── retrieval/                # Intent classification, embeddings, BM25, and hybrid ranking
│   ├── storage/                  # SQLite schema, migrations, and repository layer
│   ├── stt/                      # Whisper speech-to-text integration
│   ├── tts/                      # Phonon TTS client and native macOS fallback engine
│   └── ui/                       # PySide6 desktop application, components, and dark theme
├── tests/                        # Automated unit, integration, and worker test suites
├── assets/                       # Audio references and static resources
├── data/                         # Persistent SQLite database (nova.db) and audio storage
├── requirements.txt              # Core Python package dependencies
├── setup.sh                      # Automated system and environment installation script
└── pyproject.toml                # Project packaging and pytest configuration
```

---

## Prerequisites

- **Operating System:** macOS 13.0+ (Apple Silicon M1/M2/M3/M4 with 16GB+ unified memory recommended).
- **Homebrew:** Package manager for macOS (`/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`).
- **Python:** 3.11.x.

---

## Quick Start (Automated Setup)

Run the included automated setup script to install all system packages, Whisper models, Ollama models, and the Python virtual environment:

```bash
chmod +x setup.sh
./setup.sh
```

---

## Manual Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd "Prj NOVA"
   ```

2. **Install system audio codecs:**
   ```bash
   brew install portaudio ffmpeg whisper-cpp
   ```

3. **Download Whisper Model:**
   ```bash
   curl -L -o ggml-small.en.bin "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin"
   ```

4. **Install and launch Ollama:**
   ```bash
   brew install --cask ollama
   open -a Ollama
   ollama pull qwen3:8b
   ollama pull nomic-embed-text
   ```

5. **Set up Python 3.11 virtual environment:**
   ```bash
   python3.11 -m venv .venv
   source .venv/bin/activate
   pip install --upgrade pip setuptools wheel
   pip install -r requirements.txt
   pip install -e .
   ```

6. **Configure environment:**
   ```bash
   cp .env.example .env
   ```

---

## Running NOVA

Launch the PySide6 desktop application from the virtual environment:

```bash
.venv/bin/python -m nova.ui.app
```

### Desktop Interface Features:
- **Push-to-Talk Voice Mode:** Click the microphone icon once to start recording; click it again when finished to trigger transcription, reasoning, and speech playback.
- **Text Mode:** Type any message in the input bar and press Enter to chat while still hearing the spoken response.
- **Session Management:** Switch between past conversations with the dropdown selector, or click **`＋ New Chat`** to begin a fresh conversation turn.
- **Delete Chat:** Safely remove any active conversation and its message history.
- **🔄 Reset All Data:** Wipe all conversations, messages, and memories with a single click to start completely fresh.
- **Personalized Onboarding:** When the database is fresh, NOVA introduces itself and asks for your name. Once stored, it greets you by name whenever you say hello.

---

## Testing

Run the automated test suite (all 306+ unit and offline integration tests):

```bash
.venv/bin/pytest
```

Run including live Ollama external server tests:

```bash
.venv/bin/pytest -m integration
```
