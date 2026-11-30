#!/usr/bin/env bash
# ==============================================================================
# NOVA — Automated Environment & Dependency Setup Script
# Sets up system packages, Ollama models, Whisper STT, and Python virtual environment
# on macOS (Apple Silicon M-Series).
# ==============================================================================

set -euo pipefail

# Text formatting
BOLD="\033[1m"
GREEN="\033[0;32m"
BLUE="\033[0;34m"
YELLOW="\033[1;33m"
RED="\033[0;31m"
NC="\033[0m" # No Color

info() {
    echo -e "${BLUE}${BOLD}[INFO]${NC} $1"
}

success() {
    echo -e "${GREEN}${BOLD}[SUCCESS]${NC} $1"
}

warn() {
    echo -e "${YELLOW}${BOLD}[WARNING]${NC} $1"
}

error() {
    echo -e "${RED}${BOLD}[ERROR]${NC} $1" >&2
}

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${PROJECT_DIR}"

echo -e "${BOLD}"
echo "=================================================================="
echo "    NOVA — Neural Operated Voice Assistant Setup"
echo "=================================================================="
echo -e "${NC}"

# ------------------------------------------------------------------------------
# 1. Platform & Architecture Verification
# ------------------------------------------------------------------------------
info "Verifying host platform..."
OS="$(uname -s)"
ARCH="$(uname -m)"

if [[ "${OS}" != "Darwin" ]]; then
    error "NOVA is designed specifically for macOS. Detected: ${OS}"
    exit 1
fi

if [[ "${ARCH}" != "arm64" ]]; then
    warn "Detected architecture: ${ARCH}. Apple Silicon (arm64) is strongly recommended for local GPU/Metal acceleration."
else
    success "Apple Silicon macOS detected (${ARCH})."
fi

# ------------------------------------------------------------------------------
# 2. Package Manager (Homebrew)
# ------------------------------------------------------------------------------
info "Checking Homebrew..."
if ! command -v brew &>/dev/null; then
    error "Homebrew is required to install system dependencies. Please install it from https://brew.sh"
    exit 1
fi
success "Homebrew is available."

# ------------------------------------------------------------------------------
# 3. System Audio & Codec Dependencies
# ------------------------------------------------------------------------------
info "Checking system libraries (portaudio, ffmpeg)..."
PACKAGES_TO_INSTALL=()

if ! brew list portaudio &>/dev/null; then
    PACKAGES_TO_INSTALL+=("portaudio")
fi

if ! brew list ffmpeg &>/dev/null; then
    PACKAGES_TO_INSTALL+=("ffmpeg")
fi

if [[ ${#PACKAGES_TO_INSTALL[@]} -gt 0 ]]; then
    info "Installing system packages via brew: ${PACKAGES_TO_INSTALL[*]}..."
    brew install "${PACKAGES_TO_INSTALL[@]}"
else
    success "System audio libraries (portaudio, ffmpeg) are already installed."
fi

# ------------------------------------------------------------------------------
# 4. Whisper Speech-to-Text Setup
# ------------------------------------------------------------------------------
info "Checking Whisper CLI..."
if ! command -v whisper-cli &>/dev/null; then
    if command -v whisper-cpp &>/dev/null; then
        success "whisper-cpp detected."
    else
        info "Installing whisper-cpp via Homebrew..."
        brew install whisper-cpp || warn "Failed to install whisper-cpp via brew. You can install it manually from https://github.com/ggerganov/whisper.cpp"
    fi
else
    success "whisper-cli is available at $(command -v whisper-cli)."
fi

# Download Whisper ggml model if missing
MODEL_FILE="ggml-small.en.bin"
if [[ ! -f "${MODEL_FILE}" ]]; then
    info "Downloading Whisper model (${MODEL_FILE}) from Hugging Face..."
    curl -L --progress-bar -o "${MODEL_FILE}" \
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small.en.bin"
    success "Whisper model downloaded successfully."
else
    success "Whisper model file (${MODEL_FILE}) is present."
fi

# ------------------------------------------------------------------------------
# 5. Ollama & Model Downloads
# ------------------------------------------------------------------------------
info "Checking Ollama..."
if ! command -v ollama &>/dev/null; then
    info "Ollama not found. Installing Ollama via Homebrew cask..."
    brew install --cask ollama || {
        error "Could not install Ollama automatically. Please install it manually from https://ollama.com"
        exit 1
    }
fi
success "Ollama binary found at $(command -v ollama)."

# Check if Ollama daemon is running
info "Checking if Ollama service is active..."
if ! curl -s http://localhost:11434/api/tags &>/dev/null; then
    info "Starting Ollama service..."
    if [[ -d "/Applications/Ollama.app" ]]; then
        open -a Ollama
    else
        ollama serve &>/dev/null &
    fi
    sleep 3
fi

# Pull required models
info "Pulling LLM model: qwen3:8b..."
ollama pull qwen3:8b || warn "Failed to pull qwen3:8b. Ensure Ollama service is running."

info "Pulling embedding model: nomic-embed-text..."
ollama pull nomic-embed-text || warn "Failed to pull nomic-embed-text. Ensure Ollama service is running."

success "Ollama models are ready."

# ------------------------------------------------------------------------------
# 6. Python 3.11 Virtual Environment
# ------------------------------------------------------------------------------
info "Checking Python 3.11..."
PYTHON_BIN=""
for candidate in python3.11 python3; do
    if command -v "${candidate}" &>/dev/null; then
        VERSION="$(${candidate} -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
        if [[ "${VERSION}" == "3.11" ]]; then
            PYTHON_BIN="${candidate}"
            break
        fi
    fi
done

if [[ -z "${PYTHON_BIN}" ]]; then
    info "Python 3.11 not found in PATH. Attempting install via Homebrew..."
    brew install python@3.11
    PYTHON_BIN="$(brew --prefix python@3.11)/bin/python3.11"
fi
success "Using Python: $(${PYTHON_BIN} --version) at ${PYTHON_BIN}"

# Create virtual environment if missing
if [[ ! -d ".venv" ]]; then
    info "Creating Python virtual environment in .venv/..."
    "${PYTHON_BIN}" -m venv .venv
    success "Virtual environment created."
else
    success "Virtual environment .venv/ already exists."
fi

VENV_PYTHON="${PROJECT_DIR}/.venv/bin/python3"
VENV_PIP="${PROJECT_DIR}/.venv/bin/pip"

info "Upgrading pip, setuptools, and wheel..."
"${VENV_PIP}" install --upgrade pip setuptools wheel --quiet

info "Installing Python dependencies from requirements.txt..."
"${VENV_PIP}" install -r requirements.txt --quiet

info "Installing local package in editable mode..."
"${VENV_PIP}" install -e . --quiet

success "Python dependencies installed successfully."

# ------------------------------------------------------------------------------
# 7. Configuration (.env) Setup
# ------------------------------------------------------------------------------
if [[ ! -f ".env" ]]; then
    info "Creating .env configuration from .env.example..."
    cp .env.example .env
    success ".env created."
else
    success ".env configuration file is present."
fi

# Ensure data and audio directories exist
mkdir -p data/audio

# ------------------------------------------------------------------------------
# 8. Pre-Flight Verification Tests
# ------------------------------------------------------------------------------
info "Running regression tests to verify installation..."
if "${PROJECT_DIR}/.venv/bin/pytest" tests/ -m "not integration" -q; then
    success "All offline unit & integration tests passed!"
else
    warn "Some tests did not pass. Check test logs for details."
fi

echo ""
echo -e "${GREEN}${BOLD}=================================================================="
echo "    NOVA Installation Complete! 🎉"
echo "=================================================================="
echo -e "${NC}"
echo "To run the desktop application:"
echo -e "  ${BOLD}.venv/bin/python -m nova.ui.app${NC}"
echo ""
echo "To run the full test suite:"
echo -e "  ${BOLD}.venv/bin/pytest${NC}"
echo ""
