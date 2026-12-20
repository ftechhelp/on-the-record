"""Tests for the macOS/Linux PyInstaller bundle script."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load():
    path = Path(__file__).resolve().parents[1] / "scripts" / "build_cli_bundle.py"
    spec = importlib.util.spec_from_file_location("build_cli_bundle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _has_pair(command, flag, value):
    return any(command[i] == flag and command[i + 1] == value for i in range(len(command) - 1))


def test_bundle_is_a_folder_with_the_on_device_transcriber():
    command = _load().pyinstaller_command("Linux")

    assert "--onedir" in command and "--onefile" not in command
    assert _has_pair(command, "--collect-all", "sherpa_onnx")
    for module in ("on_the_record.local_transcribe", "on_the_record.app_engine", "on_the_record.audio"):
        assert _has_pair(command, "--hidden-import", module)
    assert "--add-data" not in command  # never bundles .env
    assert not _has_pair(command, "--collect-all", "ScreenCaptureKit")


def test_macos_bundle_includes_the_screencapturekit_frameworks():
    build = _load()
    command = build.pyinstaller_command("Darwin")

    for framework in build.MACOS_FRAMEWORKS:
        assert _has_pair(command, "--collect-all", framework)
    assert _has_pair(command, "--hidden-import", "on_the_record.macos_audio")


def test_refuses_to_run_on_windows(monkeypatch):
    build = _load()
    monkeypatch.setattr(build.platform, "system", lambda: "Windows")
    monkeypatch.setattr(build.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("ran")))

    assert build.main() == 1
