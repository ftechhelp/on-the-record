"""Tests for the JSON-lines app engine."""

from __future__ import annotations

import io
import json
import threading
from dataclasses import dataclass
from pathlib import Path

import pytest

from on_the_record.app_engine import JsonLineEngine, build_config, build_study_options
from on_the_record.recording import RecordingResult


@pytest.fixture(autouse=True)
def _isolated_from_dotenv(tmp_path, monkeypatch):
    """Keep build_config from reading the developer's .env or real keys."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)


@dataclass
class _FakeDevice:
    name: str
    id: str
    is_loopback: bool


def _events(output: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in output.getvalue().splitlines()]


def test_engine_handles_ping():
    output = io.StringIO()
    engine = JsonLineEngine(input_stream=io.StringIO(), output_stream=output)

    assert engine.handle_line('{"id": "1", "command": "ping"}') is True

    assert _events(output) == [{"event": "pong", "request_id": "1"}]


def test_engine_lists_devices():
    output = io.StringIO()
    fake_audio = type(
        "FakeAudioModule",
        (),
        {
            "list_devices": staticmethod(
                lambda: [_FakeDevice("System Audio", "screencapturekit", True)]
            )
        },
    )
    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        audio_module_loader=lambda: fake_audio,
    )

    engine.handle_line('{"id": "devices", "command": "list_devices"}')

    assert _events(output) == [
        {
            "event": "devices",
            "request_id": "devices",
            "devices": [
                {
                    "name": "System Audio",
                    "id": "screencapturekit",
                    "is_loopback": True,
                }
            ],
        }
    ]


def test_engine_starts_recording_session():
    output = io.StringIO()
    created = {}

    class FakeSession:
        def __init__(self, config, *, transcribe, event_callback):
            created["config"] = config
            self.event_callback = event_callback

        def run(self):
            self.event_callback("recording_started", {"output_path": "out.txt"})
            return RecordingResult(
                elapsed_seconds=1.0,
                total_segments=2,
                output_path="out.txt",
            )

        def request_stop(self):
            return None

    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=FakeSession,
    )

    engine.handle_line(
        json.dumps(
            {
                "id": "start",
                "command": "start_recording",
                "payload": {"provider": "openai", "api_key": "test-key", "output_path": "out.txt"},
            }
        )
    )
    assert engine._session_thread is not None
    engine._session_thread.join(timeout=1)

    events = _events(output)
    assert created["config"].api_key == "test-key"
    assert events[0] == {"event": "start_accepted", "request_id": "start"}
    assert events[1] == {"event": "recording_started", "output_path": "out.txt"}
    assert events[2] == {
        "event": "recording_finished",
        "request_id": "start",
        "result": {
            "elapsed_seconds": 1.0,
            "total_segments": 2,
            "output_path": "out.txt",
            "usage": None,
        },
    }


def test_engine_generates_study_document_when_enabled():
    output = io.StringIO()
    calls = []

    class FakeSession:
        def __init__(self, config, *, transcribe, event_callback):
            self.event_callback = event_callback

        def run(self):
            return RecordingResult(
                elapsed_seconds=1.0,
                total_segments=2,
                output_path="out.txt",
            )

        def request_stop(self):
            return None

    def fake_study_writer(transcript_path, output_path, *, api_key, model):
        calls.append((transcript_path, output_path, api_key, model))
        return Path("study.md")

    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=FakeSession,
        study_document_writer=fake_study_writer,
    )

    engine.handle_line(
        json.dumps(
            {
                "id": "start",
                "command": "start_recording",
                "payload": {
                    "provider": "openai",
                    "api_key": "test-key",
                    "output_path": "out.txt",
                    "study_doc_enabled": True,
                    "gemini_api_key": "gemini-key",
                    "gemini_model": "gemini-test",
                },
            }
        )
    )
    assert engine._session_thread is not None
    engine._session_thread.join(timeout=1)

    events = _events(output)
    assert calls == [("out.txt", None, "gemini-key", "gemini-test")]
    assert events[1] == {
        "event": "study_doc_started",
        "request_id": "start",
        "transcript_path": "out.txt",
        "model": "gemini-test",
    }
    assert events[2] == {
        "event": "study_doc_written",
        "request_id": "start",
        "output_path": "study.md",
    }


def test_engine_skips_enabled_study_document_without_gemini_key():
    output = io.StringIO()

    class FakeSession:
        def __init__(self, config, *, transcribe, event_callback):
            return None

        def run(self):
            return RecordingResult(
                elapsed_seconds=1.0,
                total_segments=1,
                output_path="out.txt",
            )

        def request_stop(self):
            return None

    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=FakeSession,
    )

    engine.handle_line(
        json.dumps(
            {
                "id": "start",
                "command": "start_recording",
                "payload": {
                    "provider": "openai",
                    "api_key": "test-key",
                    "output_path": "out.txt",
                    "study_doc_enabled": True,
                    "gemini_api_key": " ",
                },
            }
        )
    )
    assert engine._session_thread is not None
    engine._session_thread.join(timeout=1)

    events = _events(output)
    assert events[1] == {
        "event": "study_doc_skipped",
        "request_id": "start",
        "reason": "missing_gemini_api_key",
    }


def test_build_config_uses_app_payload_values():
    config = build_config(
        {
            "provider": "openai",
            "api_key": "test-key",
            "output_path": "meeting",
            "format": "md",
            "chunk_seconds": 30,
            "include_system_audio": False,
            "include_microphone": True,
            "diarize": True,
        }
    )

    assert config.output_path == "meeting.md"
    assert config.output_format == "md"
    assert config.chunk_seconds == 30
    assert config.include_system_audio is False
    assert config.include_microphone is True
    assert config.model == "gpt-4o-transcribe-diarize"


def test_build_study_options_uses_app_payload_values():
    options = build_study_options(
        {
            "study_doc_enabled": True,
            "gemini_api_key": "gemini-key",
            "gemini_model": "gemini-test",
            "study_output_path": "study.md",
        }
    )

    assert options == {
        "enabled": True,
        "api_key": "gemini-key",
        "model": "gemini-test",
        "output_path": "study.md",
    }


def test_build_config_defaults_to_local_without_an_api_key():
    config = build_config({"output_path": "meeting.txt"})

    assert config.provider == "local"
    assert config.api_key == ""
    assert config.model == "parakeet-tdt-0.6b-v2"
    assert config.diarize is True


def test_build_config_requires_a_key_only_for_openai():
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        build_config({"provider": "openai"})


def test_build_config_rejects_unknown_provider():
    with pytest.raises(ValueError, match="Unknown transcription provider"):
        build_config({"provider": "whisper"})


class _CompletedSession:
    created: list = []

    def __init__(self, config, *, transcribe, event_callback):
        self.config = config
        self.transcribe = transcribe
        _CompletedSession.created.append(self)

    def run(self):
        return RecordingResult(elapsed_seconds=1.0, total_segments=1, output_path=self.config.output_path)

    def request_stop(self):
        return None


def test_engine_loads_the_local_model_before_recording_and_reports_downloads():
    output = io.StringIO()
    calls = []
    local_transcriber = object()

    def fake_factory(provider, *, diarize, progress=None):
        calls.append((provider, diarize))
        for done in (0, 10, 30, 60, 99, 100):  # one model file, 100 bytes
            progress("parakeet", done, 100)
        return local_transcriber

    _CompletedSession.created = []
    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=_CompletedSession,
        transcriber_factory=fake_factory,
    )

    engine.handle_line(json.dumps({"id": "s", "command": "start_recording", "payload": {"output_path": "out.txt"}}))
    engine._session_thread.join(timeout=1)

    events = _events(output)
    names = [e["event"] for e in events]
    assert calls == [("local", True)]
    assert _CompletedSession.created[0].transcribe is local_transcriber
    assert names[:2] == ["start_accepted", "model_loading"]
    assert [e["percent"] for e in events if e["event"] == "model_download_progress"] == [0, 10, 30, 60, 99, 100]
    ready = next(e for e in events if e["event"] == "model_ready")
    assert ready["model"] == "parakeet-tdt-0.6b-v2" and ready["downloaded"] is True
    assert names.index("model_ready") < names.index("recording_finished")


def test_engine_throttles_download_progress_to_five_percent_steps():
    output = io.StringIO()

    def fake_factory(provider, *, diarize, progress=None):
        for done in range(0, 1001):
            progress("parakeet", done, 1000)
        return object()

    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=_CompletedSession,
        transcriber_factory=fake_factory,
    )
    engine.handle_line(json.dumps({"command": "start_recording", "payload": {"output_path": "out.txt"}}))
    engine._session_thread.join(timeout=1)

    percents = [e["percent"] for e in _events(output) if e["event"] == "model_download_progress"]
    assert percents == list(range(0, 101, 5))


def test_engine_openai_provider_skips_model_loading_events():
    output = io.StringIO()
    calls = []

    def fake_factory(provider, *, diarize, progress=None):
        calls.append(provider)
        return object()

    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=_CompletedSession,
        transcriber_factory=fake_factory,
    )
    engine.handle_line(
        json.dumps({"command": "start_recording", "payload": {"provider": "openai", "api_key": "k", "output_path": "o.txt"}})
    )
    engine._session_thread.join(timeout=1)

    names = [e["event"] for e in _events(output)]
    assert calls == ["openai"]
    assert "model_loading" not in names and "recording_finished" in names


def test_engine_stop_while_the_model_loads_cancels_without_recording():
    output = io.StringIO()
    loading = threading.Event()
    release = threading.Event()

    def slow_factory(provider, *, diarize, progress=None):
        loading.set()
        assert release.wait(timeout=1)
        return object()

    _CompletedSession.created = []
    engine = JsonLineEngine(
        input_stream=io.StringIO(),
        output_stream=output,
        session_factory=_CompletedSession,
        transcriber_factory=slow_factory,
    )
    engine.handle_line(json.dumps({"id": "s", "command": "start_recording", "payload": {"output_path": "out.txt"}}))
    assert loading.wait(timeout=1)

    engine.handle_line(json.dumps({"id": "stop", "command": "stop_recording"}))
    release.set()
    engine._session_thread.join(timeout=1)

    names = [e["event"] for e in _events(output)]
    assert "stop_requested" in names
    assert names[-1] == "recording_cancelled"
    assert _CompletedSession.created == []
