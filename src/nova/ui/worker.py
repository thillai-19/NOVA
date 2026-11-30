"""
Background Worker QObject for managing VoicePipeline execution off the main GUI thread.
Communicates strictly via PySide6 signals and slots.
"""

from typing import Any, Optional
import time
import uuid
import logging
from PySide6.QtCore import QObject, Signal, Slot

from nova.core.pipeline import VoicePipeline, PipelineState, InteractionResult
from nova.storage.repository import ConversationRepository

logger = logging.getLogger(__name__)


class PipelineWorker(QObject):
    """Worker object that executes backend operations inside a dedicated QThread."""

    # State and progress signals (Queued to main GUI thread)
    sig_state_changed = Signal(str)
    sig_user_text_ready = Signal(str)
    sig_assistant_text_ready = Signal(str)
    sig_interaction_finished = Signal(object)  # InteractionResult
    sig_interaction_error = Signal(str, str)   # stage, error_message

    # Conversation management signals
    sig_history_loaded = Signal(str, list)     # conversation_id, list[dict]
    sig_conversations_listed = Signal(list)    # list[dict]
    sig_database_reset = Signal(bool)          # success
    sig_db_status = Signal(bool, str)          # has_data, user_name

    # Lifecycle signals
    sig_ready = Signal()
    sig_shutdown_completed = Signal()

    def __init__(
        self,
        pipeline: Optional[VoicePipeline] = None,
        repository: Optional[ConversationRepository] = None,
        parent: Optional[QObject] = None,
    ):
        super().__init__(parent)
        self.pipeline = pipeline
        self.repository = repository
        self._is_shutting_down = False
        self._active_voice_conv_id: Optional[str] = None

    @Slot()
    def initialize_backend(self) -> None:
        """Initializes backend components on the worker thread if not provided."""
        logger.info("Initializing PipelineWorker backend on worker thread...")
        try:
            if self.pipeline is None:
                self.pipeline = VoicePipeline.create_default()

            if self.pipeline.tts and hasattr(self.pipeline.tts, "initialize"):
                try:
                    self.pipeline.tts.initialize()
                except Exception as e:
                    logger.warning(f"Worker TTS pre-warm notice: {e}")

            if self.repository is None and self.pipeline.conversation_manager:
                self.repository = getattr(self.pipeline.conversation_manager, "repository", None)

            self.sig_ready.emit()
            self.sig_state_changed.emit(PipelineState.IDLE.value)
        except Exception as e:
            logger.exception("Failed to initialize backend in PipelineWorker")
            self.sig_interaction_error.emit("INITIALIZATION", str(e))

    @Slot(str)
    def start_recording(self, conversation_id: Optional[str] = None) -> None:
        """Starts live microphone audio recording stream."""
        if self._is_shutting_down or self.pipeline is None:
            self.sig_interaction_error.emit("RECORDING", "Pipeline is unavailable or shutting down.")
            return

        self._active_voice_conv_id = conversation_id
        self.sig_state_changed.emit(PipelineState.RECORDING.value)
        try:
            self.pipeline.recorder.start_recording()
        except Exception as e:
            logger.exception("Failed to start voice recording")
            self.sig_interaction_error.emit("RECORDING", str(e))
            self.sig_state_changed.emit(PipelineState.FAILED.value)

    @Slot()
    def stop_recording(self) -> None:
        """Stops live microphone recording and triggers full sequential voice pipeline."""
        if self._is_shutting_down or self.pipeline is None:
            return

        try:
            stamp = int(time.time() * 1000)
            rec_file = self.pipeline.audio_dir / f"user_{stamp}_{uuid.uuid4().hex[:6]}.wav"
            self.pipeline.recorder.stop_recording(output_path=str(rec_file))

            cid = self._active_voice_conv_id
            self._active_voice_conv_id = None

            # Process the recorded audio through the voice pipeline
            self.start_voice_interaction(
                conversation_id=cid,
                record_duration=0.0,
                input_audio_path=str(rec_file),
            )
        except Exception as e:
            logger.exception("Failed to stop voice recording and process audio")
            self.sig_interaction_error.emit("RECORDING", str(e))
            self.sig_state_changed.emit(PipelineState.FAILED.value)

    @Slot(str, float, str)
    def start_voice_interaction(
        self,
        conversation_id: Optional[str] = None,
        record_duration: float = 7.0,
        input_audio_path: Optional[str] = None,
    ) -> None:
        """Executes a voice interaction with real-time progressive milestone callbacks."""
        if self._is_shutting_down or self.pipeline is None:
            self.sig_interaction_error.emit("VOICE", "Pipeline is unavailable or shutting down.")
            return

        def _state_cb(state: PipelineState) -> None:
            self.sig_state_changed.emit(state.value)

        def _user_text_cb(text: str) -> None:
            self.sig_user_text_ready.emit(text)

        def _asst_text_cb(text: str) -> None:
            self.sig_assistant_text_ready.emit(text)

        try:
            result = self.pipeline.run_interaction(
                conversation_id=conversation_id,
                record_duration=record_duration,
                input_audio_path=input_audio_path if input_audio_path else None,
                on_user_text=_user_text_cb,
                on_assistant_text=_asst_text_cb,
                state_callback=_state_cb,
            )

            if result.success:
                self.sig_interaction_finished.emit(result)
            else:
                self.sig_interaction_error.emit(result.state.value, result.error or "Unknown error")
                self.sig_interaction_finished.emit(result)

        except Exception as e:
            logger.exception("Unexpected error in voice interaction worker")
            self.sig_interaction_error.emit("FAILED", str(e))
            self.sig_state_changed.emit(PipelineState.FAILED.value)

    @Slot(str, str)
    def start_text_interaction(
        self,
        conversation_id: Optional[str] = None,
        text: str = "",
    ) -> None:
        """Executes a text interaction reusing ConversationManager and the configured TTS engine."""
        if self._is_shutting_down or self.pipeline is None:
            self.sig_interaction_error.emit("TEXT", "Pipeline is unavailable or shutting down.")
            return

        def _state_cb(state: PipelineState) -> None:
            self.sig_state_changed.emit(state.value)

        def _asst_text_cb(reply: str) -> None:
            self.sig_assistant_text_ready.emit(reply)

        try:
            result = self.pipeline.run_text_interaction(
                conversation_id=conversation_id,
                text=text,
                on_assistant_text=_asst_text_cb,
                state_callback=_state_cb,
            )

            if result.success:
                self.sig_interaction_finished.emit(result)
            else:
                self.sig_interaction_error.emit(result.state.value, result.error or "Unknown error")
                self.sig_interaction_finished.emit(result)

        except Exception as e:
            logger.exception("Unexpected error in text interaction worker")
            self.sig_interaction_error.emit("FAILED", str(e))
            self.sig_state_changed.emit(PipelineState.FAILED.value)

    @Slot(str)
    def load_history(self, conversation_id: str) -> None:
        """Loads message history for a conversation from ConversationRepository."""
        try:
            repo = self.repository
            if repo is None and self.pipeline and self.pipeline.conversation_manager:
                repo = getattr(self.pipeline.conversation_manager, "repository", None)

            if repo and conversation_id:
                messages = repo.get_messages(conversation_id)
                self.sig_history_loaded.emit(conversation_id, messages)
            else:
                self.sig_history_loaded.emit(conversation_id, [])
        except Exception as e:
            logger.exception(f"Error loading history for {conversation_id}: {e}")
            self.sig_interaction_error.emit("HISTORY", str(e))

    @Slot()
    def list_conversations(self) -> None:
        """Lists recent conversations from ConversationRepository."""
        try:
            repo = self.repository
            if repo is None and self.pipeline and self.pipeline.conversation_manager:
                repo = getattr(self.pipeline.conversation_manager, "repository", None)

            if repo:
                convs = repo.list_conversations(limit=25)
                self.sig_conversations_listed.emit(convs)
            else:
                self.sig_conversations_listed.emit([])
        except Exception as e:
            logger.exception(f"Error listing conversations: {e}")
            self.sig_conversations_listed.emit([])

    @Slot(str)
    def delete_conversation(self, conversation_id: str) -> None:
        """Deletes conversation and its messages from database, then refreshes list."""
        try:
            repo = self.repository
            if repo is None and self.pipeline and self.pipeline.conversation_manager:
                repo = getattr(self.pipeline.conversation_manager, "repository", None)

            if repo and conversation_id:
                try:
                    repo.delete_conversation(conversation_id)
                    logger.info(f"Deleted conversation from repository: {conversation_id}")
                except Exception as e:
                    logger.warning(f"Error deleting conversation {conversation_id}: {e}")

            self.list_conversations()
        except Exception as e:
            logger.exception(f"Error handling delete_conversation: {e}")
            self.sig_interaction_error.emit("DELETE", str(e))

    @Slot()
    def reset_database(self) -> None:
        """Erases all conversations, messages, and memories from the database."""
        try:
            repo = self.repository
            if repo is None and self.pipeline and self.pipeline.conversation_manager:
                repo = getattr(self.pipeline.conversation_manager, "repository", None)

            if repo:
                repo.reset_all_data()
            elif self.pipeline and self.pipeline.conversation_manager and hasattr(self.pipeline.conversation_manager, "db"):
                self.pipeline.conversation_manager.db.clear_all_data()

            if self.pipeline and self.pipeline.conversation_manager:
                hr = getattr(self.pipeline.conversation_manager, "hybrid_retriever", None)
                if hr and hasattr(hr, "semantic_retriever"):
                    try:
                        hr.semantic_retriever.index_all_memories()
                    except Exception:
                        pass

            logger.info("Database completely reset.")
            self.sig_database_reset.emit(True)
            self.list_conversations()
        except Exception as e:
            logger.exception(f"Error resetting database: {e}")
            self.sig_interaction_error.emit("RESET", str(e))
            self.sig_database_reset.emit(False)

    @Slot()
    def check_db_status(self) -> None:
        """Checks if database has existing conversations or an active user name."""
        try:
            repo = self.repository
            if repo is None and self.pipeline and self.pipeline.conversation_manager:
                repo = getattr(self.pipeline.conversation_manager, "repository", None)

            user_name = ""
            has_data = False
            if repo:
                convs = repo.list_conversations(limit=1)
                has_data = len(convs) > 0
                u_name = repo.get_user_name()
                if u_name:
                    user_name = u_name
                    has_data = True

            self.sig_db_status.emit(has_data, user_name)
        except Exception as e:
            logger.debug(f"Error checking db status: {e}")
            self.sig_db_status.emit(False, "")

    @Slot()
    def request_shutdown(self) -> None:
        """Cleanly halts background operations, player, and TTS worker process."""
        self._is_shutting_down = True
        logger.info("PipelineWorker processing shutdown request...")
        try:
            if self.pipeline:
                self.pipeline.shutdown()
        except Exception as e:
            logger.warning(f"Error during worker pipeline shutdown: {e}")
        finally:
            self.sig_shutdown_completed.emit()
