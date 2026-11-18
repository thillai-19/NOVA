from nova.audio import AudioRecorder

def main():
    recorder = AudioRecorder()

    print("Starts Recording...")
    audio = recorder.record(
        duration=20,
        output_path="experiments/test_audio.wav",
    )

    print("Audio shape:", audio.shape)
    print("Data type:", audio.dtype)
    print("Maximum amplitude:", audio.max())
    print("Minimum amplitude:", audio.min())

if __name__ == "__main__":
    main()
