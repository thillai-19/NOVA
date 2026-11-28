"""
Phase 6.1: Benchmark & Feasibility script for Qwen3-TTS MLX.
Measures:
1. Model loading time.
2. Prompt creation time (voice cloning).
3. First-generation (cold) latency.
4. Warm-generation latency.
5. Real-Time Factor (RTF).
6. Audio properties (sample rate, channels, duration, format).
7. Memory usage.
"""
import os
import sys
import time
import psutil
import soundfile as sf
import numpy as np

MODEL_NAME = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REF_AUDIO = "experiments/test_audio.wav"
REF_TEXT = "Tell me everything that you remember about me."

print("=" * 60)
print("NOVA Phase 6.1: Qwen3-TTS-12Hz-1.7B-Base MLX Benchmark")
print("=" * 60)

process = psutil.Process()
mem_start = process.memory_info().rss / (1024 * 1024)
print(f"Initial process memory: {mem_start:.2f} MB")

# Step 1: Model Loading
print("\n[1/5] Loading Qwen3TTSMLXModel...")
t0 = time.perf_counter()
from qwen_tts import Qwen3TTSMLXModel
model = Qwen3TTSMLXModel.from_pretrained(MODEL_NAME)
load_time = time.perf_counter() - t0
mem_loaded = process.memory_info().rss / (1024 * 1024)
print(f"Model loaded in: {load_time:.2f}s")
print(f"Process memory after load: {mem_loaded:.2f} MB (+{mem_loaded - mem_start:.2f} MB)")
print(f"Model type: {model.model_type}, size: {model.model_size}")
print(f"Sample rate: {model.sample_rate} Hz")
print(f"Supported languages: {model.supported_languages}")

# Step 2: Voice Clone Prompt Creation
print("\n[2/5] Creating Voice Clone Prompt from reference audio...")
t0 = time.perf_counter()
prompt_items = model.create_voice_clone_prompt(
    ref_audio=REF_AUDIO,
    ref_text=REF_TEXT,
    x_vector_only_mode=False,
)
prompt_time = time.perf_counter() - t0
print(f"Prompt created in: {prompt_time:.2f}s")
print(f"Prompt items: {len(prompt_items)}")
p0 = prompt_items[0]
print(f"Ref code shape: {None if p0.ref_code is None else p0.ref_code.shape}")
print(f"Ref spk embedding shape: {p0.ref_spk_embedding.shape}")
print(f"x_vector_only: {p0.x_vector_only_mode}, icl_mode: {p0.icl_mode}")

os.makedirs("experiments/tts_output", exist_ok=True)

# Step 3: First Generation (Cold)
test_text_cold = "Hello! I am NOVA, your personal AI voice assistant."
print(f"\n[3/5] Cold generation: {test_text_cold!r}")
t0 = time.perf_counter()
wavs_cold, sr = model.generate_voice_clone(
    text=test_text_cold,
    language="English",
    voice_clone_prompt=prompt_items,
    max_new_tokens=256,
    do_sample=True,
    non_streaming_mode=True,
)
cold_latency = time.perf_counter() - t0
audio_cold = wavs_cold[0]
duration_cold = len(audio_cold) / sr
rtf_cold = cold_latency / duration_cold if duration_cold > 0 else 0
cold_out = "experiments/tts_output/benchmark_cold.wav"
sf.write(cold_out, audio_cold, sr)

print(f"Cold latency: {cold_latency:.2f}s")
print(f"Generated duration: {duration_cold:.2f}s")
print(f"Real-Time Factor (RTF): {rtf_cold:.2f}x ({'Faster' if rtf_cold < 1.0 else 'Slower'} than real-time)")
print(f"Saved cold audio to: {cold_out}")

# Step 4: Warm Generation
test_text_warm = "I can remember your projects, track your reminders, and assist you with development tasks."
print(f"\n[4/5] Warm generation: {test_text_warm!r}")
t0 = time.perf_counter()
wavs_warm, sr = model.generate_voice_clone(
    text=test_text_warm,
    language="English",
    voice_clone_prompt=prompt_items,
    max_new_tokens=256,
    do_sample=True,
    non_streaming_mode=True,
)
warm_latency = time.perf_counter() - t0
audio_warm = wavs_warm[0]
duration_warm = len(audio_warm) / sr
rtf_warm = warm_latency / duration_warm if duration_warm > 0 else 0
warm_out = "experiments/tts_output/benchmark_warm.wav"
sf.write(warm_out, audio_warm, sr)

print(f"Warm latency: {warm_latency:.2f}s")
print(f"Generated duration: {duration_warm:.2f}s")
print(f"Real-Time Factor (RTF): {rtf_warm:.2f}x ({'Faster' if rtf_warm < 1.0 else 'Slower'} than real-time)")
print(f"Saved warm audio to: {warm_out}")

# Step 5: Summary & Resource Check
mem_final = process.memory_info().rss / (1024 * 1024)
print("\n[5/5] Benchmark Summary")
print("-" * 50)
print(f"Model Load Time:        {load_time:.2f}s")
print(f"Prompt Creation Time:   {prompt_time:.2f}s")
print(f"Cold Generation Latency:{cold_latency:.2f}s (Audio: {duration_cold:.2f}s, RTF: {rtf_cold:.2f}x)")
print(f"Warm Generation Latency:{warm_latency:.2f}s (Audio: {duration_warm:.2f}s, RTF: {rtf_warm:.2f}x)")
print(f"Final RSS Memory:       {mem_final:.2f} MB")
print("=" * 60)
print("BENCHMARK COMPLETED SUCCESSFULLY!")
