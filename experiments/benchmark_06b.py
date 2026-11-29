"""
Benchmark 0.6B Base model vs 1.7B Base model on MLX.
"""

import time
import os

t0 = time.perf_counter()
from qwen_tts import Qwen3TTSMLXModel
print(f"Import took: {time.perf_counter() - t0:.2f}s")

ref_wav = "experiments/test_audio.wav"

print("\n=== Testing Qwen/Qwen3-TTS-12Hz-0.6B-Base ===")
try:
    t0 = time.perf_counter()
    model06 = Qwen3TTSMLXModel("Qwen/Qwen3-TTS-12Hz-0.6B-Base")
    print(f"0.6B Model load took: {time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    prompt06 = model06.create_voice_clone_prompt(ref_audio=ref_wav, x_vector_only_mode=True)
    print(f"0.6B Prompt build took: {time.perf_counter() - t0:.2f}s")

    text = "Hello! I am here and ready to help you with anything you need."

    t0 = time.perf_counter()
    wavs, sr = model06.generate_voice_clone(
        text=text,
        voice_clone_prompt=prompt06,
        x_vector_only_mode=True,
        max_new_tokens=128,
        do_sample=False,
    )
    dur = len(wavs[0]) / sr
    t_gen = time.perf_counter() - t0
    print(f"0.6B First Run: {dur:.2f}s audio in {t_gen:.2f}s (RTF: {t_gen/dur:.2f}x)")

    t0 = time.perf_counter()
    wavs, sr = model06.generate_voice_clone(
        text=text,
        voice_clone_prompt=prompt06,
        x_vector_only_mode=True,
        max_new_tokens=128,
        do_sample=False,
    )
    dur = len(wavs[0]) / sr
    t_gen = time.perf_counter() - t0
    print(f"0.6B Warm Run: {dur:.2f}s audio in {t_gen:.2f}s (RTF: {t_gen/dur:.2f}x)")

except Exception as e:
    import traceback
    traceback.print_exc()
