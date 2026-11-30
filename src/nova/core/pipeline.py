"""
Sequential Voice Pipeline Orchestrator for NOVA.

Coordinates Audio Recording -> Audio Validation -> Speech-to-Text ->
Conversation Manager (Memory + LLM) -> Text-to-Speech -> Audio Playback.
"""

from __future__ import annotations

import enum
import logging
import os
import shutil
import threading
import time
import uuid
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from nova.audio.player import AudioPlayer
from nova.audio.recorder import AudioRecorder
from nova.audio.validator import AudioValidator
from nova.core.config import settings
from nova.llm.conversation import ConversationManager
from nova.stt.transcriber import SpeechToText
from nova.tts.client import Qwen3TTSClient
from nova.tts.models import VoiceReference, TTSEngine

logger = logging.getLogger(__name__)


class PipelineState(str, enum.Enum):
    """Lifecycle states for a voice interaction."""

    IDLE = "IDLE"
    RECORDING = "RECORDING"
    TRANSCRIBING = "TRANSCRIBING"
    THINKING = "THINKING"
    GENERATING_SPEECH = "GENERATING_SPEECH"
    PLAYING = "PLAYING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class PipelineTiming:
    """Execution timing breakdown for each pipeline stage in seconds."""

    record_duration: float = 0.0
    stt_duration: float = 0.0
    llm_duration: float = 0.0
    tts_duration: float = 0.0
    playback_duration: float = 0.0
    total_duration: float = 0.0


@dataclass
class InteractionResult:
    """Structured result returned by a single voice interaction cycle."""

    success: bool
    conversation_id: str
    state: PipelineState
    user_text: Optional[str] = None
    assistant_text: Optional[str] = None
    recorded_audio_path: Optional[str] = None
    generated_audio_path: Optional[str] = None
    timing: PipelineTiming = field(default_factory=PipelineTiming)
    error: Optional[str] = None


class VoicePipeline:
    """Sequential voice pipeline orchestrator for NOVA.

    Provides a clean interface connecting all subsystems:
    Microphone Recording -> STT -> ConversationManager (Memory + LLM) -> TTS -> Playback.
    """

    def __init__(
        self,
        recorder: Optional[AudioRecorder] = None,
        validator: Optional[AudioValidator] = None,
        stt: Optional[SpeechToText] = None,
        conversation_manager: Optional[ConversationManager] = None,
        tts: Optional[TTSEngine] = None,
        player: Optional[AudioPlayer] = None,
        audio_dir: Optional[str | Path] = None,
        state_callback: Optional[Callable[[PipelineState], None]] = None,
        on_user_text: Optional[Callable[[str], None]] = None,
        on_assistant_text: Optional[Callable[[str], None]] = None,
    ):
        self.recorder = recorder or AudioRecorder(sample_rate=16000, channels=1)
        self.validator = validator or AudioValidator(
            expected_sample_rate=16000,
            expected_channels=1,
            min_duration=0.1,
            silence_threshold=1e-4,
        )
        self.stt = stt or SpeechToText()
        self.conversation_manager = conversation_manager
        self.tts = tts
        self.player = player or AudioPlayer()

        self.audio_dir = Path(audio_dir) if audio_dir else Path(getattr(settings, "audio_dir", "data/audio"))
        self.audio_dir.mkdir(parents=True, exist_ok=True)

        self.state_callback = state_callback
        self.on_user_text = on_user_text
        self.on_assistant_text = on_assistant_text

        self._state = PipelineState.IDLE
        self._lock = threading.Lock()

    def _set_state(
        self,
        state: PipelineState,
        callback: Optional[Callable[[PipelineState], None]] = None,
    ) -> None:
        """Updates internal state and notifies callback if configured."""
        self._state = state
        cb = callback or self.state_callback
        if cb:
            try:
                cb(state)
            except Exception as e:
                logger.debug(f"State callback notification error: {e}")

    @property
    def state(self) -> PipelineState:
        """Current operational state of the pipeline."""
        return self._state

    @classmethod
    def create_default(
        cls,
        db_path: Optional[str | Path] = None,
        voice_audio_path: Optional[str] = None,
        voice_transcript: Optional[str] = None,
        audio_dir: Optional[str | Path] = None,
    ) -> "VoicePipeline":
        """Factory method to assemble a fully wired pipeline using project defaults."""
        from nova.llm.client import LLMClient
        from nova.retrieval.embeddings import EmbeddingEngine
        from nova.retrieval.hybrid_retriever import HybridRetriever
        from nova.retrieval.keyword_retriever import KeywordRetriever
        from nova.retrieval.ranking import MemoryRanker
        from nova.retrieval.semantic_retriever import SemanticRetriever
        from nova.storage.database import DatabaseManager
        from nova.storage.memory import MemoryManager
        from nova.storage.repository import ConversationRepository

        # 1. Database & storage
        db_target = Path(db_path) if db_path else Path(getattr(settings, "db_path", "data/nova.db"))
        db_target.parent.mkdir(parents=True, exist_ok=True)
        db = DatabaseManager(db_target)
        repo = ConversationRepository(db)
        mem_mgr = MemoryManager(db)

        # 2. Retrieval & embeddings
        embedding_engine = EmbeddingEngine()
        semantic_retriever = SemanticRetriever(
            db_manager=db,
            embedding_engine=embedding_engine,
            similarity_threshold=settings.memory_similarity_threshold,
        )
        semantic_retriever.index_all_memories()

        keyword_retriever = KeywordRetriever(db_manager=db)
        hybrid_retriever = HybridRetriever(
            db_manager=db,
            keyword_retriever=keyword_retriever,
            semantic_retriever=semantic_retriever,
        )
        ranker = MemoryRanker()

        # 3. LLM & Conversation Manager
        llm = LLMClient()
        conv_manager = ConversationManager(
            repository=repo,
            llm=llm,
            hybrid_retriever=hybrid_retriever,
            ranker=ranker,
            memory_manager=mem_mgr,
        )

        # 4. Audio capture, validation & playback
        recorder = AudioRecorder(sample_rate=16000, channels=1)
        validator = AudioValidator(
            expected_sample_rate=16000,
            expected_channels=1,
            min_duration=0.1,
            silence_threshold=1e-4,
        )
        stt = SpeechToText()
        player = AudioPlayer()

        # 5. TTS Engine Selection: phonon (default), native, or legacy Qwen3
        target_audio_dir = audio_dir or getattr(settings, "audio_dir", "data/audio")
        tts_engine_type = getattr(settings, "tts_engine", "phonon")
        if tts_engine_type == "phonon":
            from nova.tts.phonon_client import PhononTTSClient
            tts = PhononTTSClient(
                model_name=getattr(settings, "phonon_model_name", "gradium/phonon-31m-en"),
                device=getattr(settings, "phonon_device", "auto"),
                voice=getattr(settings, "phonon_voice", None),
                output_dir=target_audio_dir,
            )
        elif tts_engine_type == "native":
            from nova.tts.native_client import NativeTTSClient
            tts = NativeTTSClient(
                voice_name=getattr(settings, "tts_voice_name", "Samantha"),
                rate=getattr(settings, "tts_rate", 165),
                output_dir=target_audio_dir,
            )
        else:
            from nova.tts.client import Qwen3TTSClient
            from nova.tts.models import VoiceReference
            ref_audio = voice_audio_path or settings.tts_voice_audio_path
            if not Path(ref_audio).is_file() and Path("assets/voice_reference.wav").is_file():
                ref_audio = "assets/voice_reference.wav"

            ref_text = voice_transcript or settings.tts_voice_transcript
            if not ref_text and ref_audio == "assets/voice_reference.wav":
                ref_text = "Tell me everything that you remember about me."

            default_voice = None
            if Path(ref_audio).is_file():
                default_voice = VoiceReference(
                    audio_path=str(Path(ref_audio).resolve()),
                    transcript=ref_text,
                )

            tts = Qwen3TTSClient(
                model_name=settings.tts_model_name,
                venv_python_path=settings.tts_python_path,
                default_voice=default_voice,
                worker_timeout=settings.tts_timeout,
            )

        return cls(
            recorder=recorder,
            validator=validator,
            stt=stt,
            conversation_manager=conv_manager,
            tts=tts,
            player=player,
            audio_dir=audio_dir,
        )

    def run_interaction(
        self,
        conversation_id: Optional[str] = None,
        record_duration: float = 7.0,
        input_audio_path: Optional[str] = None,
        on_user_text: Optional[Callable[[str], None]] = None,
        on_assistant_text: Optional[Callable[[str], None]] = None,
        state_callback: Optional[Callable[[PipelineState], None]] = None,
    ) -> InteractionResult:
        """Executes a single sequential voice interaction cycle.

        Args:
            conversation_id: UUID of an existing conversation. If None, creates a new one.
            record_duration: Duration in seconds to capture microphone input.
            input_audio_path: Optional pre-recorded WAV file to use instead of live microphone.
            on_user_text: Optional callback invoked immediately when STT completes.
            on_assistant_text: Optional callback invoked immediately when LLM completes.
            state_callback: Optional callback invoked on state transitions.

        Returns:
            InteractionResult with success status, transcription, response, and timings.
        """
        # Enforce single active interaction
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("An interaction is already in progress.")

        t_start = time.perf_counter()
        timing = PipelineTiming()
        cid = conversation_id or ""
        rec_path: Optional[str] = None
        gen_path: Optional[str] = None
        user_text: Optional[str] = None
        assistant_text: Optional[str] = None

        try:
            # 0. Conversation setup
            if self.conversation_manager is None:
                raise RuntimeError("ConversationManager is not configured on this pipeline.")

            if not cid:
                repo = getattr(self.conversation_manager, "repository", None)
                if repo is not None and hasattr(repo, "create_conversation"):
                    cid = repo.create_conversation("Voice Interaction")
                else:
                    cid = str(uuid.uuid4())
                logger.info(f"Started new conversation: {cid}")
            else:
                logger.info(f"Continuing existing conversation: {cid}")

            # -------------------------------------------------------------
            # Stage 1: Audio Capture
            # -------------------------------------------------------------
            self._set_state(PipelineState.RECORDING, state_callback)
            logger.info(f"Pipeline Stage: RECORDING (duration={record_duration}s)...")
            t_rec = time.perf_counter()

            if input_audio_path:
                in_p = Path(input_audio_path)
                if not in_p.is_file():
                    raise FileNotFoundError(f"Input audio file not found: {input_audio_path}")
                rec_path = str(in_p.resolve())
                logger.info(f"Using pre-recorded audio input: {rec_path}")
            else:
                stamp = int(time.time() * 1000)
                rec_file = self.audio_dir / f"user_{stamp}_{uuid.uuid4().hex[:6]}.wav"
                self.recorder.record(duration=record_duration, output_path=str(rec_file))
                rec_path = str(rec_file.resolve())

            timing.record_duration = time.perf_counter() - t_rec

            # Pre-flight audio validation
            is_valid, validation_errors = self.validator.validate(rec_path)
            if not is_valid:
                err_detail = "; ".join(validation_errors)
                raise ValueError(f"Recorded audio failed validation: {err_detail}")

            # -------------------------------------------------------------
            # Stage 2: Speech-to-Text Transcription
            # -------------------------------------------------------------
            self._set_state(PipelineState.TRANSCRIBING, state_callback)
            logger.info("Pipeline Stage: TRANSCRIBING with Whisper STT...")
            t_stt = time.perf_counter()

            stt_result = self.stt.transcribe(rec_path)
            user_text = stt_result.text.strip()
            timing.stt_duration = time.perf_counter() - t_stt

            if not user_text:
                raise ValueError("Whisper transcription resulted in empty text.")

            logger.info(f"Transcription successful ({timing.stt_duration:.2f}s): '{user_text}'")

            # Progressive user text milestone
            cb_user = on_user_text or self.on_user_text
            if cb_user:
                try:
                    cb_user(user_text)
                except Exception as e:
                    logger.debug(f"on_user_text callback error: {e}")

            # -------------------------------------------------------------
            # Stage 3: Conversation & Memory Processing (LLM)
            # -------------------------------------------------------------
            self._set_state(PipelineState.THINKING, state_callback)
            logger.info(f"Pipeline Stage: THINKING (Conversation ID: {cid})...")
            t_llm = time.perf_counter()

            llm_response = self.conversation_manager.process_message(
                conversation_id=cid,
                user_message=user_text,
            )
            assistant_text = llm_response.text.strip()
            timing.llm_duration = time.perf_counter() - t_llm

            if not assistant_text:
                raise ValueError("LLM generated an empty response text.")

            logger.info(f"LLM generation successful ({timing.llm_duration:.2f}s): '{assistant_text[:60]}...'")

            # -------------------------------------------------------------
            # Stage 4: Text-to-Speech Generation
            # -------------------------------------------------------------
            self._set_state(PipelineState.GENERATING_SPEECH, state_callback)
            logger.info("Pipeline Stage: GENERATING_SPEECH...")
            t_tts = time.perf_counter()

            if self.tts is None:
                raise RuntimeError("TTS engine is not configured on this pipeline.")

            stamp = int(time.time() * 1000)
            gen_file = self.audio_dir / f"nova_{stamp}_{uuid.uuid4().hex[:6]}.wav"

            from nova.tts.phonon_client import PhononTTSClient

            is_streaming = (
                (isinstance(self.tts, PhononTTSClient) or getattr(self.tts, "__class__", None).__name__ == "PhononTTSClient")
                and getattr(settings, "phonon_streaming", True)
            )

            if is_streaming:
                self._set_state(PipelineState.PLAYING, state_callback)
                logger.info("Pipeline Stage: PLAYING streaming audio via AudioPlayer...")

                cb_asst = on_assistant_text or self.on_assistant_text
                if cb_asst:
                    try:
                        cb_asst(assistant_text)
                    except Exception as e:
                        logger.debug(f"on_assistant_text callback error: {e}")

                collected_chunks = []

                def _recording_chunk_gen():
                    for chunk in self.tts.stream_chunks(assistant_text):
                        collected_chunks.append(chunk)
                        yield chunk

                t_play = time.perf_counter()
                success, play_err = self.player.play_stream(
                    _recording_chunk_gen(),
                    sample_rate=getattr(self.tts, "sample_rate", 24000),
                )
                timing.playback_duration = time.perf_counter() - t_play
                timing.tts_duration = time.perf_counter() - t_tts

                if not success:
                    raise RuntimeError(f"Streaming audio playback failed: {play_err}")

                if collected_chunks:
                    import soundfile as sf
                    full_audio = np.concatenate(collected_chunks, axis=0)
                    sf.write(str(gen_file), full_audio, getattr(self.tts, "sample_rate", 24000))
                gen_path = str(gen_file)
            else:
                tts_result = self.tts.generate(
                    text=assistant_text,
                    output_path=str(gen_file),
                )
                gen_path = tts_result.audio_path
                timing.tts_duration = time.perf_counter() - t_tts
                logger.info(f"TTS synthesis successful ({timing.tts_duration:.2f}s, Audio: {tts_result.duration:.2f}s)")

                # Stage 5: Audio Playback & Assistant Message Display
                self._set_state(PipelineState.PLAYING, state_callback)
                logger.info(f"Pipeline Stage: PLAYING audio via AudioPlayer ({gen_path})...")

                cb_asst = on_assistant_text or self.on_assistant_text
                if cb_asst:
                    try:
                        cb_asst(assistant_text)
                    except Exception as e:
                        logger.debug(f"on_assistant_text callback error: {e}")

                t_play = time.perf_counter()
                success, play_err = self.player.play(gen_path)
                timing.playback_duration = time.perf_counter() - t_play

                if not success:
                    raise RuntimeError(f"Audio playback failed: {play_err}")

            # -------------------------------------------------------------
            # Pipeline Success Completion
            # -------------------------------------------------------------
            timing.total_duration = time.perf_counter() - t_start
            self._set_state(PipelineState.COMPLETED, state_callback)
            logger.info(f"Interaction COMPLETED successfully in {timing.total_duration:.2f}s")

            return InteractionResult(
                success=True,
                conversation_id=cid,
                state=PipelineState.COMPLETED,
                user_text=user_text,
                assistant_text=assistant_text,
                recorded_audio_path=rec_path,
                generated_audio_path=gen_path,
                timing=timing,
            )

        except Exception as e:
            timing.total_duration = time.perf_counter() - t_start
            self._set_state(PipelineState.FAILED, state_callback)
            logger.error(f"Pipeline interaction FAILED in stage {self._state}: {e}")

            # Safe cleanup of active playback
            try:
                self.player.stop()
            except Exception:
                pass

            return InteractionResult(
                success=False,
                conversation_id=cid,
                state=PipelineState.FAILED,
                user_text=user_text,
                assistant_text=assistant_text,
                recorded_audio_path=rec_path,
                generated_audio_path=gen_path,
                timing=timing,
                error=str(e),
            )

        finally:
            self._set_state(PipelineState.IDLE, state_callback)
            self._lock.release()

    def run_text_interaction(
        self,
        conversation_id: Optional[str] = None,
        text: str = "",
        on_assistant_text: Optional[Callable[[str], None]] = None,
        state_callback: Optional[Callable[[PipelineState], None]] = None,
    ) -> InteractionResult:
        """Executes a text-based interaction reusing the existing backend.

        Skips audio capture and STT, sending typed text to ConversationManager,
        synthesizing speech via Qwen3TTSClient, and playing via AudioPlayer.

        Args:
            conversation_id: UUID of conversation. If None, creates a new one.
            text: Typed user message text.
            on_assistant_text: Optional callback invoked immediately when LLM completes.
            state_callback: Optional callback invoked on state transitions.

        Returns:
            InteractionResult with success status, text, and timings.
        """
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty or whitespace-only.")

        clean_text = text.strip()

        # Enforce single active interaction
        if not self._lock.acquire(blocking=False):
            raise RuntimeError("An interaction is already in progress.")

        t_start = time.perf_counter()
        timing = PipelineTiming()
        cid = conversation_id or ""
        gen_path: Optional[str] = None
        assistant_text: Optional[str] = None

        try:
            if self.conversation_manager is None:
                raise RuntimeError("ConversationManager is not configured on this pipeline.")

            if not cid:
                repo = getattr(self.conversation_manager, "repository", None)
                if repo is not None and hasattr(repo, "create_conversation"):
                    cid = repo.create_conversation("Text Interaction")
                else:
                    cid = str(uuid.uuid4())
                logger.info(f"Started new conversation for text: {cid}")
            else:
                logger.info(f"Continuing conversation for text: {cid}")

            # Stage: Conversation & Memory Processing (LLM)
            self._set_state(PipelineState.THINKING, state_callback)
            logger.info(f"Pipeline Stage: THINKING (Conversation ID: {cid})...")
            t_llm = time.perf_counter()

            llm_response = self.conversation_manager.process_message(
                conversation_id=cid,
                user_message=clean_text,
            )
            assistant_text = llm_response.text.strip()
            timing.llm_duration = time.perf_counter() - t_llm

            if not assistant_text:
                raise ValueError("LLM generated an empty response text.")

            logger.info(f"LLM generation successful ({timing.llm_duration:.2f}s): '{assistant_text[:60]}...'")

            # Stage: Text-to-Speech Generation
            self._set_state(PipelineState.GENERATING_SPEECH, state_callback)
            logger.info("Pipeline Stage: GENERATING_SPEECH...")
            t_tts = time.perf_counter()

            if self.tts is not None:
                stamp = int(time.time() * 1000)
                gen_file = self.audio_dir / f"nova_{stamp}_{uuid.uuid4().hex[:6]}.wav"

                from nova.tts.phonon_client import PhononTTSClient

                is_streaming = (
                    (isinstance(self.tts, PhononTTSClient) or getattr(self.tts, "__class__", None).__name__ == "PhononTTSClient")
                    and getattr(settings, "phonon_streaming", True)
                )

                if is_streaming:
                    self._set_state(PipelineState.PLAYING, state_callback)
                    logger.info("Pipeline Stage: PLAYING streaming audio via AudioPlayer...")

                    cb_asst = on_assistant_text or self.on_assistant_text
                    if cb_asst:
                        try:
                            cb_asst(assistant_text)
                        except Exception as e:
                            logger.debug(f"on_assistant_text callback error: {e}")

                    collected_chunks = []

                    def _recording_chunk_gen():
                        for chunk in self.tts.stream_chunks(assistant_text):
                            collected_chunks.append(chunk)
                            yield chunk

                    t_play = time.perf_counter()
                    success, play_err = self.player.play_stream(
                        _recording_chunk_gen(),
                        sample_rate=getattr(self.tts, "sample_rate", 24000),
                    )
                    timing.playback_duration = time.perf_counter() - t_play
                    timing.tts_duration = time.perf_counter() - t_tts

                    if not success:
                        raise RuntimeError(f"Streaming audio playback failed: {play_err}")

                    if collected_chunks:
                        import soundfile as sf
                        full_audio = np.concatenate(collected_chunks, axis=0)
                        sf.write(str(gen_file), full_audio, getattr(self.tts, "sample_rate", 24000))
                    gen_path = str(gen_file)
                else:
                    tts_result = self.tts.generate(
                        text=assistant_text,
                        output_path=str(gen_file),
                    )
                    gen_path = tts_result.audio_path
                    timing.tts_duration = time.perf_counter() - t_tts
                    logger.info(f"TTS synthesis successful ({timing.tts_duration:.2f}s, Audio: {tts_result.duration:.2f}s)")

                    # Stage 5: Audio Playback & Assistant Message Display
                    self._set_state(PipelineState.PLAYING, state_callback)
                    logger.info(f"Pipeline Stage: PLAYING audio via AudioPlayer ({gen_path})...")

                    cb_asst = on_assistant_text or self.on_assistant_text
                    if cb_asst:
                        try:
                            cb_asst(assistant_text)
                        except Exception as e:
                            logger.debug(f"on_assistant_text callback error: {e}")

                    t_play = time.perf_counter()
                    success, play_err = self.player.play(gen_path)
                    timing.playback_duration = time.perf_counter() - t_play

                    if not success:
                        raise RuntimeError(f"Audio playback failed: {play_err}")
            else:
                # No TTS configured: display text immediately
                cb_asst = on_assistant_text or self.on_assistant_text
                if cb_asst:
                    try:
                        cb_asst(assistant_text)
                    except Exception as e:
                        logger.debug(f"on_assistant_text callback error: {e}")

            # Pipeline Success Completion
            timing.total_duration = time.perf_counter() - t_start
            self._set_state(PipelineState.COMPLETED, state_callback)
            logger.info(f"Text interaction COMPLETED successfully in {timing.total_duration:.2f}s")

            return InteractionResult(
                success=True,
                conversation_id=cid,
                state=PipelineState.COMPLETED,
                user_text=clean_text,
                assistant_text=assistant_text,
                recorded_audio_path=None,
                generated_audio_path=gen_path,
                timing=timing,
            )

        except Exception as e:
            timing.total_duration = time.perf_counter() - t_start
            self._set_state(PipelineState.FAILED, state_callback)
            logger.error(f"Text interaction FAILED in stage {self._state}: {e}")

            try:
                self.player.stop()
            except Exception:
                pass

            return InteractionResult(
                success=False,
                conversation_id=cid,
                state=PipelineState.FAILED,
                user_text=clean_text,
                assistant_text=assistant_text,
                recorded_audio_path=None,
                generated_audio_path=gen_path,
                timing=timing,
                error=str(e),
            )

        finally:
            self._set_state(PipelineState.IDLE, state_callback)
            self._lock.release()

    def shutdown(self) -> None:
        """Gracefully shuts down pipeline components and releases resources."""
        logger.info("Shutting down VoicePipeline...")
        try:
            if self.player:
                self.player.stop()
        except Exception as e:
            logger.warning(f"Error stopping player: {e}")

        try:
            if self.tts:
                self.tts.shutdown()
        except Exception as e:
            logger.warning(f"Error shutting down TTS client: {e}")

        self._state = PipelineState.IDLE
        logger.info("VoicePipeline shutdown complete.")
