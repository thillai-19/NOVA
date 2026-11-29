"""
Benchmark script to measure TTS generation latency with different settings.
"""

import time
import os
from pathlib import Path

# Set environment
os.environ["MLX_GPU_MEMORY_FRACTION"] = "0.9"

t0 = time.perf_counter()
from qwen_tts import Qwen3TTSMLXModel
print(f"Import took: {time.perf_counter() - t0:.2f}s")

t0 = time.perf_counter()
model = Qwen3TTSMLXModel("Qwen/Qwen3-TTS-12Hz-1.7B-Base")
print(f"Model load took: {time.perf_counter() - t0:.2f}s")

ref_wav = "experiments/test_audio.wav"
ref_text = "Tell me everything that you remember about me."

t0 = time.perf_counter()
prompt = model.create_voice_clone_prompt(ref_audio=ref_wav, ref_text=ref_text)
print(f"Prompt build took: {time.perf_counter() - t0:.2f}s")

text = "Hello! How can I assist you today?"

print("\n--- Test 1: do_sample=False, max_new_tokens=128 (compiled greedy) ---")
t0 = time.perf_counter()
wavs, sr = model.generate_voice_clone(
    text=text,
    voice_clone_prompt=prompt,
    max_new_tokens=128,
    do_sample=False,
)
duration = len(wavs[0]) / sr
proc_time = time.perf_counter() - t0
print(f"Result: {duration:.2f}s audio in {proc_time:.2f}s (RTF: {proc_time/duration:.2f}x)")

print("\n--- Test 2: Second run (compiled cache warmed up) ---")
t0 = time.perf_counter()
wavs, sr = model.generate_voice_clone(
    text=text,
    voice_clone_prompt=prompt,
    max_new_tokens=128,
    do_sample=False,
)
duration = len(wavs[0]) / sr
proc_time = time.perf_counter() - t0
print(f"Result: {duration:.2f}s audio in {proc_time:.2f}s (RTF: {proc_time/duration:.2f}x)")
