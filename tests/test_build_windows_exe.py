"""Tests for the Windows PyInstaller build helper."""

from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_build_script(name: str = "build_windows_exe"):
    script_path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_build_bundles_project_dotenv_when_present(tmp_path, monkeypatch):
    build_script = _load_build_script()
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=test\n", encoding="utf-8")
    captured = {}

    monkeypatch.setattr(build_script.platform, "system", lambda: "Windows")
    monkeypatch.setattr(build_script, "ENV_FILE", env_file)

    def fake_run(command, *, cwd, check):
        captured["command"] = command
        captured["cwd"] = cwd
        captured["check"] = check

    monkeypatch.setattr(build_script.subprocess, "run", fake_run)

    assert build_script.main() == 0

    assert captured["check"] is True
    assert "--add-data" in captured["command"]
    assert f"{env_file};." in captured["command"]
    assert "speechbrain" not in captured["command"]
    assert "torch" not in captured["command"]


def _captured_command(build_script, monkeypatch, tmp_path):
    captured = {}
    monkeypatch.setattr(build_script.platform, "system", lambda: "Windows")
    monkeypatch.setattr(build_script, "ENV_FILE", tmp_path / "missing.env")
    if hasattr(build_script, "_ensure_icon"):
        monkeypatch.setattr(build_script, "_ensure_icon", lambda: None)
    monkeypatch.setattr(
        build_script.subprocess, "run", lambda command, *, cwd, check: captured.setdefault("command", command)
    )
    assert build_script.main() == 0
    return captured["command"]


def _has_pair(command, flag, value):
    return any(command[i] == flag and command[i + 1] == value for i in range(len(command) - 1))


def test_both_windows_builds_bundle_the_on_device_transcriber(tmp_path, monkeypatch):
    for name in ("build_windows_exe", "build_windows_tray"):
        command = _captured_command(_load_build_script(name), monkeypatch, tmp_path)

        assert _has_pair(command, "--collect-all", "sherpa_onnx"), name
        assert _has_pair(command, "--hidden-import", "on_the_record.local_transcribe"), name
        assert "--add-data" not in command, name  # no .env present
