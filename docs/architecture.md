# NOVA — System Architecture

## 1. Overview

NOVA follows a modular architecture where each component handles a specific responsibility.

The application processes user input through five main stages:

**Audio Capture → Speech-to-Text → LLM → Text-to-Speech → Audio Playback**

The desktop UI coordinates these components and displays the conversation.

## 2. System Architecture

```text
              ┌──────────────────┐
              │   Desktop UI     │
              │    (PySide6)     │
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │ Audio Capture    │
              │   Microphone     │
              └────────┬─────────┘
                       │ Audio
                       ▼
              ┌──────────────────┐
              │ Speech-to-Text   │
              │     (STT)        │
              └────────┬─────────┘
                       │ Text
                       ▼
              ┌──────────────────┐
              │ Conversation     │
              │    Manager       │
              └────────┬─────────┘
                       │
                       ▼
              ┌──────────────────┐
              │   LLM Provider   │
              │     (Ollama)     │
              └────────┬─────────┘
                       │ Response
                       ▼
              ┌──────────────────┐
              │ Text-to-Speech   │
              │     (TTS)        │
              └────────┬─────────┘
                       │ Audio
                       ▼
              ┌──────────────────┐
              │  Audio Playback  │
              └──────────────────┘
```

## 3. Core Components

| Component | Responsibility |
|---|---|
| UI | Display conversations and control interactions |
| Audio Capture | Record user speech |
| STT | Convert audio into text |
| Conversation Manager | Maintain conversation context |
| LLM Provider | Generate AI responses |
| TTS | Convert responses into speech |
| Audio Playback | Play generated audio |

Each component should be independent so that individual technologies can be replaced without redesigning the entire application.

## 4. Application Workflow

1. User presses the microphone button.
2. NOVA records the user's voice.
3. STT converts the recording into text.
4. The recognized text is sent to the Conversation Manager.
5. The Conversation Manager sends the conversation context to the LLM.
6. The LLM generates a response.
7. The response is displayed in the UI.
8. TTS converts the response into audio.
9. NOVA plays the audio through the speaker.

## 5. Conversation Management

- Maintain conversation history during the current session.
- Include previous messages when requesting LLM responses.
- Retain context for at least 10 conversation turns.
- Clear session history when starting a new conversation.

Persistent memory across application restarts is not part of the MVP.

## 6. UI and Background Processing

The UI must remain responsive while NOVA performs time-consuming tasks.

- Audio recording, speech recognition, LLM requests, and speech generation should run outside the main UI thread.
- The UI should display the current application state:
  - Idle
  - Recording
  - Processing
  - Speaking
- Errors should be communicated clearly without crashing the application.

## 7. Project Structure

```text
NOVA/
│
├── docs/
│   ├── PRD.md
│   ├── architecture.md
│   ├── technology_decisions.md
│   └── test_plan.md
│
├── src/
│   └── nova/
│       ├── audio/
│       ├── core/
│       ├── llm/
│       ├── stt/
│       ├── tts/
│       └── ui/
│
├── tests/
├── assets/
├── experiments/
│
├── requirements.txt
├── README.md
└── .gitignore
```

### Directory Responsibilities

- `audio/` — Microphone recording and audio playback.
- `core/` — Conversation management and application logic.
- `llm/` — LLM integration and provider handling.
- `stt/` — Speech recognition.
- `tts/` — Speech generation (Qwen3-TTS on MLX via isolated daemon IPC).
- `ui/` — Desktop application interface.
- `tests/` — Automated tests.
- `assets/` — Application resources (including voice references).
- `experiments/` — Experimental code and prototypes.

### TTS Engine Architecture (Phase 6)

NOVA uses `Qwen/Qwen3-TTS-12Hz-1.7B-Base` running on Apple Silicon via MLX (`Qwen3-TTS-MLX`).
To protect the main NOVA application environment from library incompatibilities:
1. **Isolated Runtime (`.venv-tts`):** MLX, `mlx-lm`, and `qwen-tts` run in a dedicated virtualenv. The main environment (`.venv`) remains free of MLX dependencies.
2. **Persistent Worker Daemon (`worker.py`):** Spun up on demand and kept warm in `.venv-tts`. Communicates over a robust line-buffered JSON-lines protocol using duplicated file descriptors (protecting IPC from third-party stdout logs).
3. **Client Abstraction Layer (`client.py`):** `Qwen3TTSClient` conforms to the `TTSEngine` protocol. Handles process lifecycle, command serialization, prompt embedding caching, and crash recovery.
4. **Voice Cloning & Playback:** Caches speaker embeddings and reference codebooks from reference recordings (e.g., `experiments/test_audio.wav`). Synthesizes 24kHz float32 audio via autoregressive sampling (`do_sample=True`) and plays generated speech seamlessly through `AudioPlayer`.

### Sequential Voice Pipeline Orchestration (Phase 7)

`VoicePipeline` (`src/nova/core/pipeline.py`) coordinates all subsystem boundaries in a clean sequential lifecycle:
- **Audio Capture & Validation:** AudioRecorder captures microphone input; AudioValidator checks format, sample rate (16kHz), duration, and silence threshold.
- **Speech-to-Text:** WhisperTranscriber converts audio to text, verifying non-empty transcription.
- **Conversation & Memory:** ConversationManager handles memory extraction, intent classification, hybrid retrieval, ranking, prompt building, LLM generation (Ollama `qwen3:8b`), and exchange persistence in SQLite.
- **Speech Synthesis:** Qwen3TTSClient synthesizes the assistant's response in the user's cloned voice.
- **Audio Playback:** AudioPlayer plays the generated WAV file through macOS speakers.
- **State Machine:** Governed by `PipelineState` (`IDLE` -> `RECORDING` -> `TRANSCRIBING` -> `THINKING` -> `GENERATING_SPEECH` -> `PLAYING` -> `COMPLETED`).
- **Concurrency & Failure Protection:** Guarded by `threading.Lock`. Downstream failures (e.g., TTS or audio player failure) preserve the stored conversation turn in SQLite without duplicating database records or re-running the LLM.

### Desktop Application UI Architecture (Phase 8)

The desktop UI transforms NOVA into an intuitive graphical interface using **PySide6**:

1. **Threading Model:**
   - **Main GUI Thread:** Owns the `QApplication` event loop, `MainWindow`, and all PySide6 widgets (`ChatView`, `InputBar`, `StatusBar`). Performs zero disk I/O, audio streaming, Whisper transcription, Ollama HTTP requests, or TTS processing.
   - **Worker QThread:** Hosts `PipelineWorker(QObject)`, which executes `VoicePipeline.run_interaction()` and `VoicePipeline.run_text_interaction()`.
   - **Communication:** Purely event-driven via queued Qt signals and slots across thread boundaries (`sig_state_changed`, `sig_user_text_ready`, `sig_assistant_text_ready`, `sig_interaction_finished`, `sig_interaction_error`, `sig_history_loaded`, `sig_conversations_listed`, `sig_shutdown_completed`).

2. **Progressive Message Milestones:**
   - In voice interactions, user speech is transcribed and emitted immediately via `on_user_text`, rendering the user message bubble in `ChatView` without waiting for the LLM.
   - Assistant text is emitted immediately via `on_assistant_text` as soon as Ollama finishes generating, displaying the assistant message bubble while Qwen3-TTS synthesizes audio and AudioPlayer plays it.

3. **Dual Interaction Modes:**
   - **Voice Mode:** Triggered by the microphone button; captures microphone audio, runs STT, queries LLM/memory, synthesizes speech, and plays audio.
   - **Text Mode:** Triggered by typing and pressing Enter or Send; skips audio capture and STT, sending text directly to `ConversationManager`, synthesizing speech, and playing response audio.

4. **Session Management:**
   - Session selector dropdown in the header lists recent conversations.
   - "＋ New Chat" button starts a fresh conversation turn.
   - All session and message retrieval operates through `ConversationRepository`, preventing direct SQLite database access from UI widgets.

5. **Asynchronous Non-Blocking Shutdown:**
   - Closing the window intercepts `closeEvent`, informs the user in `StatusBar`, requests asynchronous worker shutdown, terminates the backend pipeline and isolated TTS worker daemon, stops the `QThread`, and accepts the close event. Synchronous `stop_worker()` is also provided for headless test execution.

6. **Component Breakdown (`src/nova/ui/`):**
   - `app.py`: CLI entrypoint and application factory (`create_app()`, `main()`).
   - `main_window.py`: Root `QMainWindow` orchestrating widgets, worker thread, and session switching.
   - `worker.py`: `PipelineWorker(QObject)` executing backend jobs on worker thread.
   - `components/chat_view.py`: `ChatView(QScrollArea)` managing scrollable `MessageBubble` widgets.
   - `components/message_bubble.py`: Styled user vs assistant chat bubbles with timestamps.
   - `components/input_bar.py`: `InputBar(QFrame)` housing text input, Send button, and reactive Microphone button.
   - `components/status_bar.py`: `StatusBar(QFrame)` with color badges reacting to `PipelineState`.
   - `styles/theme.py`: Custom dark QSS stylesheet and color palette.

## 8. Design Principles

1. **Modularity:** Keep components independent.
2. **Replaceability:** Allow different AI and speech providers.
3. **Responsiveness:** Never block the UI during processing.
4. **Maintainability:** Keep code organized and readable.
5. **Reliability:** Handle errors gracefully.

## 9. Future Architecture Improvements

The architecture may later support persistent memory, cloud AI providers, desktop automation, and advanced AI agents.

These capabilities will be introduced incrementally after the MVP is working.