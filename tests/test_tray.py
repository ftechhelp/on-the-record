"""Tests for the Windows tray app's settings and recording controller.

The tray's GUI libraries (keyring, pystray, Pillow) are only installed on
Windows; elsewhere they are replaced by empty stand-ins so the parts that do
not touch the GUI can still be tested.
"""

from __future__ import annotations

import importlib
import json
import sys
import threading
import types

import pytest

from on_the_record.recording import RecordingResult


def _ensure_importable(name: str, build) -> None:
    try:
        importlib.import_module(name)
    except ImportError:
        build()


def _stub_keyring() -> None:
    keyring = types.ModuleType("keyring")
    errors = types.ModuleType("keyring.errors")
    errors.KeyringError = type("KeyringError", (Exception,), {})
    errors.PasswordDeleteError = type("PasswordDeleteError", (Exception,), {})
    keyring.errors = errors
    keyring.get_password = lambda service, account: None
    keyring.set_password = lambda service, account, value: None
    keyring.delete_password = lambda service, account: None
    sys.modules["keyring"] = keyring
    sys.modules["keyring.errors"] = errors


def _stub_pystray() -> None:
    sys.modules["pystray"] = types.ModuleType("pystray")


def _stub_pil() -> None:
    pil = types.ModuleType("PIL")
    pil.Image = types.ModuleType("PIL.Image")
    pil.ImageDraw = types.ModuleType("PIL.ImageDraw")
    sys.modules["PIL"] = pil
    sys.modules["PIL.Image"] = pil.Image
    sys.modules["PIL.ImageDraw"] = pil.ImageDraw


_ensure_importable("keyring", _stub_keyring)
_ensure_importable("pystray", _stub_pystray)
_ensure_importable("PIL", _stub_pil)

from on_the_record import tray  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(tray, "_config_dir", lambda: tmp_path / "config")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


def test_settings_default_to_on_device_transcription():
    assert tray.load_settings().provider == "local"


def test_settings_from_before_the_provider_option_get_the_new_default(tmp_path):
    path = tmp_path / "config" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"format": "md", "diarize": False}), encoding="utf-8")

    settings = tray.load_settings()

    assert settings.provider == "local"
    assert settings.format == "md"


def test_unknown_saved_provider_falls_back_to_the_default(tmp_path):
    path = tmp_path / "config" / "settings.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"provider": "whisper"}), encoding="utf-8")

    assert tray.load_settings().provider == "local"


def test_payload_carries_the_provider_and_needs_no_key_on_device(tmp_path):
    settings = tray.AppSettings(output_directory=str(tmp_path))

    payload = tray._build_payload(settings, "", "", str(tmp_path / "t.txt"))
    config = tray.build_config(payload)

    assert payload["provider"] == "local"
    assert config.provider == "local" and config.api_key == ""


class _FakeSession:
    created: list = []

    def __init__(self, config, *, transcribe, event_callback):
        self.config = config
        self.transcribe = transcribe
        self.event_callback = event_callback
        _FakeSession.created.append(self)

    def run(self):
        self.event_callback("recording_started", {})
        return RecordingResult(elapsed_seconds=2.0, total_segments=3, output_path=self.config.output_path)

    def request_stop(self):
        return None


def _payload(tmp_path, **overrides):
    payload = tray._build_payload(tray.AppSettings(output_directory=str(tmp_path)), "", "", str(tmp_path / "t.txt"))
    payload.update(overrides)
    return payload


def test_controller_loads_the_model_on_the_recording_thread(tmp_path, monkeypatch):
    events = []
    sentinel = object()

    def fake_create_transcriber(provider, *, diarize, progress=None):
        progress("parakeet", 0, 200_000_000)
        progress("parakeet", 200_000_000, 200_000_000)
        return sentinel

    _FakeSession.created = []
    monkeypatch.setattr(tray, "create_transcriber", fake_create_transcriber)
    monkeypatch.setattr(tray, "RecordingSession", _FakeSession)
    controller = tray.RecordingController(lambda name, payload: events.append((name, payload)))

    controller.start(_payload(tmp_path), {"enabled": False, "api_key": "", "model": "m", "output_path": None})
    controller._thread.join(timeout=1)

    names = [name for name, _ in events]
    assert names == [
        "model_download_started",
        "model_download_progress",
        "model_download_progress",
        "model_ready",
        "recording_started",
        "recording_finished",
    ]
    assert events[0][1] == {"total_mb": 200}
    assert events[3][1] == {"downloaded": True}
    assert _FakeSession.created[0].transcribe is sentinel


def test_controller_stop_while_the_model_loads_cancels(tmp_path, monkeypatch):
    events = []
    loading = threading.Event()
    release = threading.Event()

    def slow_create_transcriber(provider, *, diarize, progress=None):
        loading.set()
        assert release.wait(timeout=1)
        return object()

    _FakeSession.created = []
    monkeypatch.setattr(tray, "create_transcriber", slow_create_transcriber)
    monkeypatch.setattr(tray, "RecordingSession", _FakeSession)
    controller = tray.RecordingController(lambda name, payload: events.append(name))

    controller.start(_payload(tmp_path), {"enabled": False, "api_key": "", "model": "m", "output_path": None})
    assert loading.wait(timeout=1)
    assert controller.is_recording
    controller.stop()
    release.set()
    controller._thread.join(timeout=1)

    assert events[-1] == "recording_cancelled"
    assert _FakeSession.created == []


def test_controller_rejects_openai_without_a_key_before_starting(tmp_path):
    controller = tray.RecordingController(lambda name, payload: None)

    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        controller.start(_payload(tmp_path, provider="openai"), {})
    assert controller._thread is None
