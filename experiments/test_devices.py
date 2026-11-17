from nova.audio import DeviceManager, AudioRecorder, AudioValidator

def main() -> None:
    dm = DeviceManager()

    print("All Audio Devices\n" + "=" * 40)
    all_devices = dm.list_devices()
    if not all_devices:
        print("No audio devices found.")
        return

    for dev in all_devices:
        role = []
        if dev["max_input_channels"] > 0:
            role.append(f"IN ({dev['max_input_channels']} ch)")
        if dev["max_output_channels"] > 0:
            role.append(f"OUT ({dev['max_output_channels']} ch)")
        role_str = " / ".join(role) if role else "NONE"
        print(
            f"[{dev['index']}] {dev['name']} | {role_str} | "
            f"Default SR: {dev['default_samplerate']} Hz"
        )

    print("\nInput-Only / Microphone Devices\n" + "=" * 40)
    input_devices = dm.list_input_devices()
    for dev in input_devices:
        supported, reason = dm.validate_input_device(device=dev["index"], sample_rate=16000, channels=1)
        status = "16kHz Mono Supported" if supported else f"Unsupported ({reason})"
        print(f"[{dev['index']}] {dev['name']} -> {status}")

    print("\nDefault Input Device\n" + "=" * 40)
    default_in = dm.get_default_input_device()
    if default_in is None:
        print("No default input device available.")
        return

    print(f"[{default_in['index']}] {default_in['name']}")

    # Test recording with the default input device
    out_path = "experiments/test_device_record.wav"
    print(f"\nRecording 5 seconds using device [{default_in['index']}]...")
    recorder = AudioRecorder(sample_rate=16000, channels=1, device=default_in["index"])
    recorder.record(duration=5.0, output_path=out_path)

    validator = AudioValidator()
    is_valid, errors = validator.validate(out_path)
    print(f"Saved to {out_path} | Valid: {is_valid}")
    if errors:
        print("Validation notes:", errors)


if __name__ == "__main__":
    main()