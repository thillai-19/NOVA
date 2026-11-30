from unittest.mock import patch, MagicMock
import numpy as np
import pytest
import sounddevice as sd
from nova.audio import DeviceManager, AudioRecorder


MOCK_DEVICES = [
    {
        "name": "MacBook Pro Microphone",
        "max_input_channels": 1,
        "max_output_channels": 0,
        "default_samplerate": 48000.0,
    },
    {
        "name": "MacBook Pro Speakers",
        "max_input_channels": 0,
        "max_output_channels": 2,
        "default_samplerate": 48000.0,
    },
    {
        "name": "USB Audio Interface",
        "max_input_channels": 2,
        "max_output_channels": 2,
        "default_samplerate": 44100.0,
    },
]


def _mock_query_devices(device=None):
    if device is None:
        return MOCK_DEVICES
    if isinstance(device, int) and 0 <= device < len(MOCK_DEVICES):
        return MOCK_DEVICES[device]
    raise ValueError(f"Invalid device index: {device}")


@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
def test_list_devices_and_filter_inputs(mock_query):
    dm = DeviceManager()

    all_devs = dm.list_devices()
    assert len(all_devs) == 3

    inputs = dm.list_input_devices()
    assert len(inputs) == 2
    assert [d["index"] for d in inputs] == [0, 2]
    assert all(d["max_input_channels"] > 0 for d in inputs)


@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
@patch("nova.audio.device_manager.sd.default")
def test_get_default_input_device(mock_default, mock_query):
    mock_default.device = [0, 1]
    dm = DeviceManager()

    default_in = dm.get_default_input_device()
    assert default_in is not None
    assert default_in["index"] == 0
    assert default_in["name"] == "MacBook Pro Microphone"


@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
@patch("nova.audio.device_manager.sd.default")
def test_no_default_input_device_available(mock_default, mock_query):
    mock_default.device = [-1, 1]
    dm = DeviceManager()

    assert dm.get_default_input_device() is None
    is_valid, error = dm.validate_input_device(device=None)
    assert is_valid is False
    assert error is not None
    assert "No default input device" in error
    
@patch("nova.audio.recorder.sd.wait")
@patch("nova.audio.recorder.sd.rec")
@patch("nova.audio.device_manager.sd.check_input_settings")
@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
def test_recorder_passes_configured_dtype_to_validation(mock_query, mock_check, mock_rec, mock_wait):
    recorder = AudioRecorder(device=0, sample_rate=16000, channels=1, dtype="int16")
    recorder.record(duration=0.5)

    mock_check.assert_called_once_with(
        device=0,
        samplerate=16000,
        channels=1,
        dtype="int16",
    )
    mock_rec.assert_called_once()


@patch("nova.audio.recorder.sf.write")
@patch("nova.audio.recorder.sd.InputStream")
@patch("nova.audio.device_manager.sd.check_input_settings")
@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
def test_recorder_start_and_stop_recording(mock_query, mock_check, mock_stream_cls, mock_sf_write, tmp_path):
    mock_stream = MagicMock()
    mock_stream_cls.return_value = mock_stream

    recorder = AudioRecorder(device=0, sample_rate=16000, channels=1)
    assert recorder.is_recording is False

    # Start recording
    recorder.start_recording()
    assert recorder.is_recording is True
    mock_stream.start.assert_called_once()

    # Simulate capturing an audio chunk
    callback = mock_stream_cls.call_args[1]["callback"]
    dummy_chunk = np.zeros((1600, 1), dtype=np.float32)
    callback(dummy_chunk, 1600, None, None)

    # Stop recording and save
    out_file = tmp_path / "test_rec.wav"
    data = recorder.stop_recording(output_path=str(out_file))

    assert recorder.is_recording is False
    mock_stream.stop.assert_called_once()
    mock_stream.close.assert_called_once()
    assert data.shape == (1600, 1)
    mock_sf_write.assert_called_once()


@patch("nova.audio.device_manager.sd.check_input_settings")
@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
def test_validate_input_device_cases(mock_query, mock_check):
    dm = DeviceManager()

    # Valid input device
    ok, err = dm.validate_input_device(device=0, sample_rate=16000, channels=1)
    assert ok is True
    assert err is None

    # Output-only device rejected
    ok, err = dm.validate_input_device(device=1, sample_rate=16000, channels=1)
    assert ok is False
    assert err is not None
    assert "0 input channel" in err

    # Out-of-range device index rejected
    ok, err = dm.validate_input_device(device=99)
    assert ok is False
    assert err is not None
    assert "Invalid device index" in err

    # Negative device index rejected
    ok, err = dm.validate_input_device(device=-1)
    assert ok is False
    assert err is not None
    assert "invalid negative device index:" in err.lower()

    # Unsupported sample rate rejected via PortAudioError
    mock_check.side_effect = sd.PortAudioError("Invalid sample rate")
    ok, err = dm.validate_input_device(device=0, sample_rate=96000, channels=1)
    assert ok is False
    assert err is not None
    assert "Unsupported input settings" in err


@patch("nova.audio.device_manager.sd.query_devices", side_effect=_mock_query_devices)
def test_recorder_rejects_invalid_device_cleanly(mock_query):
    recorder = AudioRecorder(device=1)  # Speakers (output-only)
    with pytest.raises(RuntimeError, match="pre-flight check"):
        recorder.record(duration=1.0)
        