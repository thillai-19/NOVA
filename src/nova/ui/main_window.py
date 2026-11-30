"""
MainWindow for NOVA Desktop Application using PySide6.
"""

from typing import Any, Optional
import logging
from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from nova.core.pipeline import PipelineState, InteractionResult, VoicePipeline
from nova.storage.repository import ConversationRepository
from .components.chat_view import ChatView
from .components.input_bar import InputBar
from .components.status_bar import StatusBar
from .styles.theme import DARK_THEME_QSS
from .worker import PipelineWorker

logger = logging.getLogger(__name__)


class MainWindow(QMainWindow):
    """Main application window for NOVA desktop voice assistant."""

    # Internal signals to trigger worker slots safely across threads
    _sig_worker_init = Signal()
    _sig_start_voice = Signal(str, float, str)
    _sig_start_recording = Signal(str)
    _sig_stop_recording = Signal()
    _sig_start_text = Signal(str, str)
    _sig_load_history = Signal(str)
    _sig_list_conversations = Signal()
    _sig_delete_conversation = Signal(str)
    _sig_reset_database = Signal()
    _sig_check_db_status = Signal()
    _sig_request_shutdown = Signal()

    def __init__(
        self,
        pipeline: Optional[VoicePipeline] = None,
        repository: Optional[ConversationRepository] = None,
        start_worker_thread: bool = True,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.setWindowTitle("NOVA - AI Companion")
        self.resize(900, 700)
        self.setMinimumSize(600, 500)

        self.current_conversation_id: Optional[str] = None
        self._is_recording = False
        self._is_closing = False
        self._is_shutdown_done = False

        self.setup_ui()
        self.setStyleSheet(DARK_THEME_QSS)

        # Worker & Thread initialization
        self.worker_thread = QThread(self)
        self.worker = PipelineWorker(pipeline=pipeline, repository=repository)
        self.worker.moveToThread(self.worker_thread)

        self._connect_signals()

        if start_worker_thread:
            self.worker_thread.start()
            self._sig_worker_init.emit()
            self._sig_list_conversations.emit()

    def setup_ui(self) -> None:
        central_widget = QWidget()
        central_widget.setObjectName("CentralWidget")
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # 1. Header Bar
        header = QFrame()
        header.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(16, 8, 16, 8)
        header_layout.setSpacing(12)

        title_box = QVBoxLayout()
        title_box.setSpacing(2)
        app_title = QLabel("NOVA")
        app_title.setObjectName("AppTitle")
        app_subtitle = QLabel("Your Personal AI Companion")
        app_subtitle.setObjectName("AppSubtitle")
        title_box.addWidget(app_title)
        title_box.addWidget(app_subtitle)
        header_layout.addLayout(title_box)

        header_layout.addStretch()

        # Session selector dropdown
        self.session_selector = QComboBox()
        self.session_selector.setObjectName("SessionSelector")
        self.session_selector.setToolTip("Select or switch previous conversations")
        self.session_selector.currentIndexChanged.connect(self._on_session_changed)
        header_layout.addWidget(self.session_selector)

        # New conversation button
        self.new_chat_btn = QPushButton("＋ New Chat")
        self.new_chat_btn.setObjectName("HeaderButton")
        self.new_chat_btn.setToolTip("Start a fresh conversation")
        self.new_chat_btn.clicked.connect(self._on_new_chat)
        header_layout.addWidget(self.new_chat_btn)

        # Delete conversation button
        self.delete_chat_btn = QPushButton("🗑 Delete Chat")
        self.delete_chat_btn.setObjectName("HeaderDeleteButton")
        self.delete_chat_btn.setToolTip("Delete currently active chat")
        self.delete_chat_btn.clicked.connect(self._on_delete_chat)
        header_layout.addWidget(self.delete_chat_btn)

        # Reset all data button
        self.reset_db_btn = QPushButton("🔄 Reset All Data")
        self.reset_db_btn.setObjectName("HeaderResetButton")
        self.reset_db_btn.setToolTip("Erase all conversations, messages, and memories to start completely fresh")
        self.reset_db_btn.clicked.connect(self._on_reset_db)
        header_layout.addWidget(self.reset_db_btn)

        main_layout.addWidget(header)

        # 2. Chat View (Conversation Container)
        self.chat_view = ChatView()
        main_layout.addWidget(self.chat_view, stretch=1)

        # 3. Status Bar
        self.status_bar = StatusBar()
        main_layout.addWidget(self.status_bar)

        # 4. Input Bar
        self.input_bar = InputBar()
        self.input_bar.sig_send_clicked.connect(self._on_send_text)
        self.input_bar.sig_mic_clicked.connect(self._on_mic_clicked)
        main_layout.addWidget(self.input_bar)

        self.setCentralWidget(central_widget)

    def _connect_signals(self) -> None:
        # Main -> Worker triggers
        self._sig_worker_init.connect(self.worker.initialize_backend)
        self._sig_start_voice.connect(self.worker.start_voice_interaction)
        self._sig_start_recording.connect(self.worker.start_recording)
        self._sig_stop_recording.connect(self.worker.stop_recording)
        self._sig_start_text.connect(self.worker.start_text_interaction)
        self._sig_load_history.connect(self.worker.load_history)
        self._sig_list_conversations.connect(self.worker.list_conversations)
        self._sig_delete_conversation.connect(self.worker.delete_conversation)
        self._sig_reset_database.connect(self.worker.reset_database)
        self._sig_check_db_status.connect(self.worker.check_db_status)
        self._sig_request_shutdown.connect(self.worker.request_shutdown)

        # Worker -> Main responses (Queued)
        self.worker.sig_state_changed.connect(self._on_state_changed)
        self.worker.sig_user_text_ready.connect(self._on_user_text)
        self.worker.sig_assistant_text_ready.connect(self._on_assistant_text)
        self.worker.sig_interaction_finished.connect(self._on_interaction_finished)
        self.worker.sig_interaction_error.connect(self._on_interaction_error)
        self.worker.sig_history_loaded.connect(self._on_history_loaded)
        self.worker.sig_conversations_listed.connect(self._on_conversations_listed)
        self.worker.sig_database_reset.connect(self._on_database_reset)
        self.worker.sig_db_status.connect(self._on_db_status)
        self.worker.sig_shutdown_completed.connect(self._on_shutdown_completed)

    # -------------------------------------------------------------
    # User Actions (Slots on Main Thread)
    # -------------------------------------------------------------
    def _on_new_chat(self) -> None:
        self.current_conversation_id = None
        self.chat_view.clear_messages()
        self.status_bar.set_state(PipelineState.IDLE, "Started new conversation.")
        self.input_bar.set_busy(False)
        self.session_selector.blockSignals(True)
        self.session_selector.setCurrentIndex(-1)
        self.session_selector.setPlaceholderText("💬 New Conversation")
        self.session_selector.blockSignals(False)
        self._sig_check_db_status.emit()

    def _on_delete_chat(self) -> None:
        if not self.current_conversation_id:
            self.chat_view.clear_messages()
            self.status_bar.set_state(PipelineState.IDLE)
            return

        current_title = self.session_selector.currentText() or "this chat"
        confirm = QMessageBox.question(
            self,
            "Delete Conversation",
            f"Are you sure you want to permanently delete:\n{current_title}?\n\nThis will remove its message history.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            cid_to_delete = self.current_conversation_id
            self.current_conversation_id = None
            self.chat_view.clear_messages()
            self.status_bar.set_state(PipelineState.IDLE, "Conversation deleted.")
            self.session_selector.blockSignals(True)
            self.session_selector.setCurrentIndex(-1)
            self.session_selector.setPlaceholderText("💬 New Conversation")
            self.session_selector.blockSignals(False)
            self._sig_delete_conversation.emit(cid_to_delete)

    def _on_reset_db(self) -> None:
        confirm = QMessageBox.warning(
            self,
            "Reset All Data",
            "Are you sure you want to erase everything in the database?\n\n"
            "This will permanently delete:\n"
            "• All conversations and chat history\n"
            "• All stored user memories and preferences\n\n"
            "You will be able to start completely fresh.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if confirm == QMessageBox.StandardButton.Yes:
            self.current_conversation_id = None
            self.chat_view.clear_messages()
            self.status_bar.set_state(PipelineState.IDLE, "Erasing database...")
            self.input_bar.set_busy(True)
            self._sig_reset_database.emit()

    def _on_session_changed(self, index: int) -> None:
        if index < 0:
            return
        conv_id = self.session_selector.itemData(index)
        if conv_id and conv_id != self.current_conversation_id:
            self.current_conversation_id = conv_id
            self.chat_view.clear_messages()
            self.status_bar.set_state(PipelineState.IDLE, "Loading history...")
            self._sig_load_history.emit(conv_id)

    def _on_send_text(self, text: str) -> None:
        self.chat_view.add_user_message(text)
        self.input_bar.set_busy(True, is_recording=False)
        self._sig_start_text.emit(self.current_conversation_id or "", text)

    def _on_mic_clicked(self) -> None:
        if not self._is_recording:
            # First click: Start recording stream
            self._is_recording = True
            self.input_bar.set_busy(True, is_recording=True)
            self.status_bar.set_state(PipelineState.RECORDING, "Click Stop when finished speaking")
            self._sig_start_recording.emit(self.current_conversation_id or "")
        else:
            # Second click: Stop recording and trigger pipeline
            self._is_recording = False
            self.input_bar.set_busy(True, is_recording=False)
            self.status_bar.set_state(PipelineState.TRANSCRIBING, "Processing your voice...")
            self._sig_stop_recording.emit()

    # -------------------------------------------------------------
    # Worker Milestone & Progress Slots (Main Thread)
    # -------------------------------------------------------------
    @Slot(str)
    def _on_state_changed(self, state_str: str) -> None:
        self.status_bar.set_state(state_str)
        is_rec = state_str == PipelineState.RECORDING.value
        if is_rec:
            self._is_recording = True
        elif state_str in (
            PipelineState.IDLE.value,
            PipelineState.COMPLETED.value,
            PipelineState.FAILED.value,
        ):
            self._is_recording = False

        is_busy = state_str not in (
            PipelineState.IDLE.value,
            PipelineState.COMPLETED.value,
            PipelineState.FAILED.value,
        )
        self.input_bar.set_busy(is_busy, is_recording=self._is_recording)

    @Slot(str)
    def _on_user_text(self, text: str) -> None:
        """Progressive display: user message appears as soon as STT finishes."""
        self.chat_view.add_user_message(text)

    @Slot(str)
    def _on_assistant_text(self, text: str) -> None:
        """Progressive display: assistant message appears as soon as LLM finishes."""
        self.chat_view.add_assistant_message(text)

    @Slot(object)
    def _on_interaction_finished(self, result: InteractionResult) -> None:
        if result and result.conversation_id:
            self.current_conversation_id = result.conversation_id

        self._is_recording = False
        self.input_bar.set_busy(False)
        self.status_bar.set_state(PipelineState.IDLE)
        # Refresh session dropdown
        self._sig_list_conversations.emit()

    @Slot(str, str)
    def _on_interaction_error(self, stage: str, error_msg: str) -> None:
        logger.error(f"Interaction error in stage {stage}: {error_msg}")
        self._is_recording = False
        self.status_bar.set_state(PipelineState.FAILED, error_msg)
        self.input_bar.set_busy(False)

    @Slot(str, list)
    def _on_history_loaded(self, conversation_id: str, messages: list[dict[str, Any]]) -> None:
        if conversation_id == self.current_conversation_id:
            self.chat_view.load_messages(messages)
            self.status_bar.set_state(PipelineState.IDLE)

    @Slot(list)
    def _on_conversations_listed(self, convs: list[dict[str, Any]]) -> None:
        self.session_selector.blockSignals(True)
        self.session_selector.clear()
        selected_idx = -1

        for idx, c in enumerate(convs):
            cid = c["conversation_id"]
            title = c.get("title") or f"Session {cid[:8]}"
            display_title = f"💬 {title}"
            self.session_selector.addItem(display_title, cid)
            if cid == self.current_conversation_id:
                selected_idx = idx

        if selected_idx >= 0:
            self.session_selector.setCurrentIndex(selected_idx)
        elif not self.current_conversation_id:
            self.session_selector.setCurrentIndex(-1)
            self.session_selector.setPlaceholderText("💬 New Conversation")

        self.session_selector.blockSignals(False)
        self._sig_check_db_status.emit()

    @Slot(bool)
    def _on_database_reset(self, success: bool) -> None:
        self.input_bar.set_busy(False)
        if success:
            self.current_conversation_id = None
            self.chat_view.clear_messages()
            welcome_text = (
                "👋 Hello! I'm NOVA, your personal AI voice companion.\n\n"
                "Everything has been reset and we are starting fresh! What should I call you?\n"
                "(Speak or type your name to get started)"
            )
            self.chat_view.set_placeholder_text(welcome_text)
            self.status_bar.set_state(PipelineState.IDLE, "Database cleared. Starting completely fresh!")
            self._sig_list_conversations.emit()
            self._sig_check_db_status.emit()
        else:
            self.status_bar.set_state(PipelineState.FAILED, "Failed to reset database.")

    @Slot(bool, str)
    def _on_db_status(self, has_data: bool, user_name: str) -> None:
        if not has_data or not user_name:
            welcome_text = (
                "👋 Hello! I'm NOVA, your personal AI voice companion.\n\n"
                "It looks like we are starting fresh! What should I call you?\n"
                "(Speak or type your name to get started)"
            )
            self.chat_view.set_placeholder_text(welcome_text)
            if not self.current_conversation_id and self.chat_view.count() == 0:
                self.status_bar.set_state(PipelineState.IDLE, "Welcome to NOVA! Tell me your name to begin.")
        else:
            welcome_text = (
                f"👋 Welcome back, {user_name}!\n\n"
                "Click the microphone or type a message below to talk to NOVA."
            )
            self.chat_view.set_placeholder_text(welcome_text)

    # -------------------------------------------------------------
    # Safe Asynchronous & Synchronous Shutdown
    # -------------------------------------------------------------
    def stop_worker(self, timeout_ms: int = 3000) -> None:
        """Synchronously stop worker thread and backend components."""
        if hasattr(self, "worker_thread") and self.worker_thread.isRunning():
            if hasattr(self, "worker") and self.worker:
                try:
                    self.worker.request_shutdown()
                except Exception as e:
                    logger.warning(f"Error during worker shutdown: {e}")
            self.worker_thread.quit()
            self.worker_thread.wait(timeout_ms)
        self._is_shutdown_done = True

    @Slot()
    def _on_shutdown_completed(self) -> None:
        self._is_shutdown_done = True
        logger.info("Worker reported shutdown complete. Terminating worker thread...")
        if self.worker_thread.isRunning():
            self.worker_thread.quit()
            self.worker_thread.wait(3000)
        self.close()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensures clean background shutdown without blocking GUI or leaving orphan daemons."""
        if self._is_shutdown_done or not self.worker_thread.isRunning():
            event.accept()
            return

        import sys
        if "pytest" in sys.modules:
            self.stop_worker(timeout_ms=1000)
            event.accept()
            return

        if not self._is_closing:
            self._is_closing = True
            event.ignore()
            logger.info("Closing MainWindow: requesting asynchronous worker shutdown...")
            self.input_bar.setEnabled(False)
            self.status_bar.set_state(PipelineState.IDLE, "Shutting down pipeline & TTS...")
            self._sig_request_shutdown.emit()
        else:
            event.ignore()

    def __del__(self) -> None:
        try:
            if hasattr(self, "worker_thread") and self.worker_thread.isRunning():
                self.worker_thread.quit()
                self.worker_thread.wait(1000)
        except Exception:
            pass
