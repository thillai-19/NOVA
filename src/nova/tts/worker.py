"""
Worker process script running inside .venv-tts.
Provides persistent model serving over JSON lines (stdin/stdout).
"""

import sys
import os
import json
import time
import traceback
from pathlib import Path
from typing import Optional, Any
import soundfile as sf
import numpy as np

# Redirect standard sys.stdout to sys.stderr so third-party library prints
# (e.g. HuggingFace warnings, flash-attn notices) never corrupt the JSON-lines IPC protocol.
_ipc_channel = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
sys.stdout = sys.stderr

def send_response(data: dict[str, Any]) -> None:
    _ipc_channel.write(json.dumps(data) + "\n")
    _ipc_channel.flush()

def log(msg: str) -> None:
    sys.stderr.write(f"[TTS-Worker] {msg}\n")
    sys.stderr.flush()

class TTSWorkerServer:
    def __init__(self):
        self.model = None
        self.cached_prompts: dict[str, Any] = {}
        self.default_prompt_key: Optional[str] = None
        self.model_name = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

    def init_model(self, model_name: Optional[str] = None) -> dict[str, Any]:
        if model_name:
            self.model_name = model_name
        log(f"Initializing model: {self.model_name}...")
        t0 = time.perf_counter()
        from qwen_tts import Qwen3TTSMLXModel
        self.model = Qwen3TTSMLXModel.from_pretrained(self.model_name)
        load_time = time.perf_counter() - t0
        log(f"Model initialized in {load_time:.2f}s")
        return {
            "status": "ok",
            "model_name": self.model_name,
            "sample_rate": self.model.sample_rate,
            "load_time": load_time,
            "supported_languages": list(self.model.supported_languages),
        }

    def create_voice_prompt(
        self,
        audio_path: str,
        transcript: Optional[str] = None,
        x_vector_only: bool = False,
        prompt_key: Optional[str] = None,
    ) -> dict[str, Any]:
        if not self.model:
            raise RuntimeError("Model is not initialized.")
        if not os.path.isfile(audio_path):
            raise FileNotFoundError(f"Reference audio not found: {audio_path}")

        # 0.6B model on MLX requires x_vector_only_mode=True
        if getattr(self.model, "model_size", "") == "0b6":
            x_vector_only = True

        log(f"Creating voice clone prompt for: {audio_path} (x_vector_only={x_vector_only})...")
        t0 = time.perf_counter()
        prompt_items = self.model.create_voice_clone_prompt(
            ref_audio=audio_path,
            ref_text=transcript if not x_vector_only else None,
            x_vector_only_mode=x_vector_only,
        )
        proc_time = time.perf_counter() - t0

        key = prompt_key or audio_path
        self.cached_prompts[key] = prompt_items
        log(f"Voice clone prompt cached under key: '{key}' ({proc_time:.2f}s)")
        return {
            "status": "ok",
            "prompt_key": key,
            "processing_time": proc_time,
        }

    def generate(
        self,
        text: str,
        output_path: str,
        language: str = "English",
        prompt_key: Optional[str] = None,
        ref_audio: Optional[str] = None,
        ref_text: Optional[str] = None,
        x_vector_only: bool = False,
        do_sample: bool = False,
        max_new_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        if not self.model:
            raise RuntimeError("Model is not initialized.")
        if not text or not text.strip():
            raise ValueError("Text cannot be empty.")

        # 0.6B model on MLX requires x_vector_only_mode=True
        if getattr(self.model, "model_size", "") == "0b6":
            x_vector_only = True

        # Calculate optimal token count based on text length (12Hz = 12 tokens/sec, ~2.5 words/sec -> ~5-6 tokens/word)
        word_count = len(text.strip().split())
        computed_tokens = max(64, min(256, int(word_count * 6) + 36))
        tokens_to_generate = max_new_tokens if (max_new_tokens is not None and max_new_tokens < 512) else computed_tokens

        t0 = time.perf_counter()
        prompt = None
        voice_cloned = False

        # 1. Use cached prompt key if provided
        key = prompt_key or self.default_prompt_key
        if key and key in self.cached_prompts:
            prompt = self.cached_prompts[key]
            voice_cloned = True
        elif ref_audio:
            # Create on-the-fly prompt and cache it
            self.create_voice_prompt(ref_audio, ref_text, x_vector_only, prompt_key=ref_audio)
            prompt = self.cached_prompts[ref_audio]
            voice_cloned = True

        log(f"Generating speech (voice_cloned={voice_cloned}, tokens={tokens_to_generate}, do_sample={do_sample}): '{text[:40]}...'")
        wavs, sr = self.model.generate_voice_clone(
            text=text.strip(),
            language=language,
            voice_clone_prompt=prompt,
            ref_audio=ref_audio if prompt is None else None,
            ref_text=ref_text if prompt is None else None,
            x_vector_only_mode=x_vector_only,
            max_new_tokens=tokens_to_generate,
            do_sample=do_sample,
            non_streaming_mode=True,
        )
        audio_data = wavs[0]
        duration = len(audio_data) / sr
        proc_time = time.perf_counter() - t0
        rtf = proc_time / duration if duration > 0 else 0.0

        # Save to output path
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_p), audio_data, sr)
        log(f"Generated {duration:.2f}s audio in {proc_time:.2f}s (RTF: {rtf:.2f}x) -> {output_path}")

        return {
            "status": "ok",
            "audio_path": str(out_p.resolve()),
            "sample_rate": sr,
            "duration": duration,
            "processing_time": proc_time,
            "real_time_factor": rtf,
            "voice_cloned": voice_cloned,
            "model_name": self.model_name,
        }

def main():
    log("Starting TTS worker daemon...")
    server = TTSWorkerServer()
    send_response({"status": "ready", "pid": os.getpid()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            action = req.get("action")
            req_id = req.get("id")

            if action == "ping":
                send_response({"status": "ok", "id": req_id, "data": "pong"})
            elif action == "init":
                res = server.init_model(req.get("model_name"))
                send_response({"status": "ok", "id": req_id, "data": res})
            elif action == "create_voice_prompt":
                res = server.create_voice_prompt(
                    audio_path=req["audio_path"],
                    transcript=req.get("transcript"),
                    x_vector_only=req.get("x_vector_only", False),
                    prompt_key=req.get("prompt_key"),
                )
                if req.get("set_default", False):
                    server.default_prompt_key = res["prompt_key"]
                send_response({"status": "ok", "id": req_id, "data": res})
            elif action == "set_default_voice":
                server.default_prompt_key = req.get("prompt_key")
                send_response({"status": "ok", "id": req_id, "data": {"default": server.default_prompt_key}})
            elif action == "generate":
                res = server.generate(
                    text=req["text"],
                    output_path=req["output_path"],
                    language=req.get("language", "English"),
                    prompt_key=req.get("prompt_key"),
                    ref_audio=req.get("ref_audio"),
                    ref_text=req.get("ref_text"),
                    x_vector_only=req.get("x_vector_only", False),
                    do_sample=req.get("do_sample", False),
                    max_new_tokens=req.get("max_new_tokens", 512),
                )
                send_response({"status": "ok", "id": req_id, "data": res})
            elif action == "shutdown":
                send_response({"status": "ok", "id": req_id, "data": "shutting down"})
                log("Shutdown command received.")
                break
            else:
                send_response({"status": "error", "id": req_id, "error": f"Unknown action: {action}"})
        except Exception as e:
            tb = traceback.format_exc()
            log(f"Error handling request: {e}\n{tb}")
            send_response({"status": "error", "id": req.get("id") if 'req' in locals() else None, "error": str(e), "traceback": tb})

    log("TTS worker server exited.")

if __name__ == "__main__":
    main()
