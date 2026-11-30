# NOVA — Technology Decisions

## 1. Overview

This document records the technologies selected for NOVA and the reasons behind those choices.

## 2. Technology Stack

| Component | Technology | Reason |
|---|---|---|
| Programming Language | Python | Strong AI/ML ecosystem |
| Desktop UI | PySide6 | Native desktop application development |
| LLM Runtime | Ollama | Run local language models |
| Speech-to-Text | Whisper-based solution | Reliable speech recognition |
| Text-to-Speech | Gradium Phonon TTS (`phonon-31m-en`) | Ultra-fast local synthesis (~13ms TTFA, 0.06x RTF) with streaming playback |
| Audio Processing | sounddevice, NumPy | Microphone and audio handling |
| Version Control | Git and GitHub | Track and manage project changes |
| Testing | Pytest | Automated testing |

## 3. Key Decisions

### Python
Python is selected because of its extensive support for AI, machine learning, audio processing, and application development.

### PySide6
PySide6 will be used to build NOVA's desktop interface, including the conversation window and microphone controls.

### Ollama
Ollama will initially provide local LLM inference. This allows NOVA to run language models locally without depending entirely on cloud APIs.

### Whisper
A Whisper-based solution will handle speech recognition. The exact implementation will be finalized during development.

### Gradium Phonon TTS on Apple Silicon
`gradium/phonon-31m-en` running directly via `ptts` provides ultra-fast, lightweight (~185MB RSS), and fully local speech generation with native Apple Silicon Metal GPU acceleration and ARM NEON SIMD vectorization. Phonon streams 80ms audio chunks directly to `AudioPlayer` with a ~13ms time-to-first-audio latency, achieving an empirical 0.06x real-time factor (>16x faster than real-time). Native macOS synthesis remains supported as a zero-dependency fallback.

### Modular Design
AI, STT, and TTS integrations should be replaceable. This will allow us to experiment with different providers without rewriting the application.

## 4. Future Considerations

- Compare local and cloud LLM performance.
- Evaluate alternative speech recognition engines.
- Integrate more natural-sounding TTS.
- Optimize response latency and resource usage.

## 5. Decision Status

These are the initial technology choices for the MVP. Changes will be documented as development progresses.