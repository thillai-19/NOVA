import sounddevice as sd

class DeviceManager:
    def query_all_devices(self) -> tuple[list[dict], str | None]:
        """Enumerate all audio devices, distinguishing empty results from backend errors."""
        device_data = []
        try:
            for index, device in enumerate(sd.query_devices()):
                device_data.append({
                    "index": index,
                    "name": device["name"],
                    "max_input_channels": device["max_input_channels"],
                    "max_output_channels": device["max_output_channels"],
                    "default_samplerate": device["default_samplerate"],
                })
        except (sd.PortAudioError, RuntimeError, OSError) as e:
            return [], f"Device enumeration failed: {e}"

        return device_data, None

    def list_devices(self) -> list[dict]:
        devices, _ = self.query_all_devices()
        return devices

    def list_input_devices(self) -> list[dict]:
        devices, _ = self.query_all_devices()
        return [
            device
            for device in devices
            if device["max_input_channels"] > 0
        ]

    def get_default_input_device(self) -> dict | None:
        try:
            default_idx = sd.default.device[0]
            if default_idx is None or default_idx < 0:
                return None

            device = sd.query_devices(default_idx)
            if device["max_input_channels"] <= 0:
                return None

            return {
                "index": default_idx,
                "name": device["name"],
                "max_input_channels": device["max_input_channels"],
                "max_output_channels": device["max_output_channels"],
                "default_samplerate": device["default_samplerate"],
            }
        except (sd.PortAudioError, ValueError, TypeError, RuntimeError, OSError):
            return None

    def validate_input_device(
        self,
        device: int | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
        dtype: str = "float32",
    ) -> tuple[bool, str | None]:
        if sample_rate <= 0:
            return False, f"Invalid sample rate: {sample_rate} (must be positive)"
        if channels <= 0:
            return False, f"Invalid channel count: {channels} (must be positive)"
        if not dtype or not isinstance(dtype, str):
            return False, f"Invalid dtype: {dtype!r}"

        if device is None:
            target_info = self.get_default_input_device()
            if target_info is None:
                return False, "No default input device available"
            target_idx = target_info["index"]
        else:
            if device < 0:
                return False, f"Invalid negative device index: {device}"
            try:
                raw_info = sd.query_devices(device)
                target_info = {
                    "index": device,
                    "name": raw_info["name"],
                    "max_input_channels": raw_info["max_input_channels"],
                }
                target_idx = device
            except (sd.PortAudioError, ValueError, RuntimeError, OSError) as e:
                return False, f"Invalid device index {device}: {e}"

        if target_info["max_input_channels"] < channels:
            return False, (
                f"Device {target_idx} ('{target_info['name']}') supports "
                f"{target_info['max_input_channels']} input channel(s), need {channels}"
            )

        try:
            sd.check_input_settings(
                device=target_idx,
                samplerate=sample_rate,
                channels=channels,
                dtype=dtype,
            )
        except (sd.PortAudioError, ValueError, RuntimeError, OSError) as e:
            return False, f"Unsupported input settings: {e}"

        return True, None