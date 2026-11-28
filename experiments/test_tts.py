"""
CLI script to test NOVA Text-to-Speech generation and audio playback.
Usage:
  .venv/bin/python experiments/test_tts.py "Hello, I am NOVA."
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nova.tts import Qwen3TTSClient, VoiceReference
from nova.audio.player import AudioPlayer
from nova.core.config import settings

def main():
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "Hello! I am NOVA, your personal AI voice assistant. Text-to-speech is now fully operational."
    print("=" * 60)
    print("NOVA Text-to-Speech & Playback Test")
    print("=" * 60)
    print(f"Target text: {text!r}")

    # Set up reference voice
    ref_audio = Path("experiments/test_audio.wav")
    voice_ref = None
    if ref_audio.exists():
        print(f"Using reference audio: {ref_audio}")
        voice_ref = VoiceReference(
            audio_path=str(ref_audio.resolve()),
            transcript="Tell me everything that you remember about me.",
        )
    else:
        print("No voice reference audio found. Proceeding without cloning.")

    client = Qwen3TTSClient(
        model_name=settings.tts_model_name,
        default_voice=voice_ref,
    )

    try:
        print("\n[1/3] Initializing TTS client & model...")
        t0 = time.perf_counter()
        client.initialize()
        print(f"✓ Initialized in {time.perf_counter() - t0:.2f}s")

        print("\n[2/3] Generating speech audio...")
        t0 = time.perf_counter()
        result = client.generate(text=text)
        print(f"✓ Generated in {result.processing_time:.2f}s (Audio Duration: {result.duration:.2f}s, RTF: {result.real_time_factor:.2f}x)")
        print(f"✓ Output file: {result.audio_path}")

        print("\n[3/3] Playing generated audio via AudioPlayer...")
        player = AudioPlayer()
        success, err = player.play(result.audio_path)
        if success:
            print("✓ Playback completed successfully!")
        else:
            print(f"⚠️ Playback error: {err}")

    finally:
        print("\nShutting down TTS engine...")
        client.shutdown()
        print("Done.")

if __name__ == "__main__":
    main()
