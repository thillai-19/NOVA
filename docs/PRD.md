# NOVA — Product Requirements Document

**Project:** NOVA (Neural Operated Voice Assistant)  
**Platform:** macOS Desktop (Apple Silicon M-Series)  
**Status:** Completed Production-Ready Implementation  
**Version:** 1.0

## 1. Overview

NOVA is a personal, fully local AI voice assistant designed to provide natural, low-latency conversational interactions through a desktop application.

Users can speak to NOVA via microphone or type queries, receive AI-generated responses grounded in long-term personal memory, and hear those responses through high-speed, local streaming speech synthesis.

## 2. Problem Statement

Most conventional AI interfaces primarily depend on text-based web apps. This introduces friction when users want to interact while multitasking or when speaking is more convenient than typing. Cloud-based voice solutions also introduce privacy concerns and network latency.

NOVA addresses this by providing an entirely on-device desktop application that integrates local speech recognition, language-model reasoning, hybrid vector memory, and streaming speech synthesis into one continuous voice pipeline.

## 3. Objectives & Core Capabilities

- **Voice Input:** Push-to-talk microphone recording (start/stop toggle) with silence and audio validation.
- **Speech Recognition:** Offline conversion of speech into text using local Whisper (`small.en`).
- **Contextual Reasoning:** Low-latency response generation using local Ollama (`qwen3:8b`).
- **Long-Term Memory:** Automatic extraction, persistence, and Reciprocal Rank Fusion (RRF) retrieval across BM25 keyword matching and dense embeddings (`nomic-embed-text`).
- **Streaming Speech Synthesis:** Ultra-fast local speech generation using Gradium Phonon TTS (`phonon-31m-en`) streaming 80ms audio chunks directly to speakers with ~13ms time-to-first-audio.
- **Desktop Interface:** Modern dark-themed PySide6 application with Markdown rendering, conversation history, onboarding greeting flow, and database reset tools.
- **Zero Cloud Dependence:** 100% local execution with ACID SQLite persistence.

## 4. Final Technology Stack

| Component | Selected Technology | Architectural Rationale |
|---|---|---|
| Programming Language | Python 3.11 | Extensive ML, audio, and GUI ecosystem |
| Desktop UI | PySide6 (Qt for Python) | Native macOS performance with non-blocking QThread architecture |
| Local LLM | Ollama (`qwen3:8b`) | Fast, local GGUF inference |
| Speech-to-Text | Whisper CLI (`small.en`) | Accurate, robust offline English speech recognition |
| Text-to-Speech | Gradium Phonon TTS (`phonon-31m-en`) | Native Rust runtime with Apple Silicon Metal/NEON acceleration (~185MB RSS, 0.06x RTF) |
| Fallback TTS | macOS Native (`say` + `afconvert`) | Zero-dependency instantaneous system fallback |
| Vector & Keyword Storage | SQLite + FTS5 | ACID embedded storage with BM25 full-text search and embeddings |
| Audio Handling | `sounddevice`, `soundfile`, NumPy | Low-latency audio recording and streaming chunk playback |

## 5. Success Criteria & Verification

The project is complete and verified against all criteria:
- [x] Push-to-talk voice recording captures and validates microphone input.
- [x] Local Whisper accurately transcribes speech with sub-second latency.
- [x] Ollama generates grounded responses using retrieved long-term memories.
- [x] Phonon streams speech to speakers with ~13ms TTFA and no playback stutter.
- [x] Conversations and memories persist in SQLite across restarts.
- [x] UI remains non-blocking and provides session history management, one-click database reset, and name onboarding.
- [x] 100% of automated unit, integration, and worker test suites pass (306+ tests).
