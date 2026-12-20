"""Tests for CLI startup behavior."""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from on_the_record import cli
from on_the_record.obsidian import ObsidianConfig
from on_the_record.transcribe import TranscriptSegment, UsageInfo


def test_start_does_not_load_audio_before_api_key(monkeypatch):
    args = SimpleNamespace(
        output="",
        format="txt",
        chunk_size=15,
        device=None,
        model="gpt-4o-transcribe",
        diarize=True,
        provider="openai",
    )
    audio_loaded = False

    def fake_load_api_key():
        raise SystemExit(1)

    def fake_load_audio_module():
        nonlocal audio_loaded
        audio_loaded = True
        raise AssertionError("audio module should not load before API key validation")

    monkeypatch.setattr(cli, "load_api_key", fake_load_api_key)
    monkeypatch.setattr(cli, "_load_audio_module", fake_load_audio_module)

    with pytest.raises(SystemExit):
        cli._cmd_start(args)

    assert audio_loaded is False


class _FakeChunk:
    def __init__(self, chunk_index: int):
        self.chunk_index = chunk_index
        self.start_time_offset = float(chunk_index * 15)

    def to_wav(self) -> bytes:
        return f"chunk-{self.chunk_index}".encode("ascii")


class _RecordingWriter:
    def __init__(self):
        self.written: list[list[str]] = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return None

    def write_segments(self, segments):
        self.written.append([segment.text for segment in segments])


def _make_args(*, study_doc: bool = False):
    return SimpleNamespace(
        output="transcript.txt",
        format="txt",
        chunk_size=15,
        device=None,
        no_microphone=False,
        microphone_only=False,
        model="gpt-4o-transcribe",
        diarize=False,
        provider="openai",
        study_doc=study_doc,
        study_output=None,
        gemini_model="gemini-2.5-flash",
        obsidian=None,
        obsidian_vault=None,
        obsidian_folder=None,
        obsidian_cli_command=None,
    )


def test_start_passes_audio_source_flags(monkeypatch):
    args = _make_args()
    args.no_microphone = True
    captured_kwargs = {}
    writer = _RecordingWriter()

    class FakeRecorder:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

        def stop(self):
            return None

        def record(self):
            return
            yield

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: None)

    cli._cmd_start(args)

    assert captured_kwargs["include_system_audio"] is True
    assert captured_kwargs["include_microphone"] is False


def test_resolve_audio_sources_rejects_no_sources():
    args = SimpleNamespace(no_microphone=True, microphone_only=True)

    with pytest.raises(SystemExit):
        cli._resolve_audio_sources(args)


def test_resolve_audio_sources_supports_single_source_modes():
    assert cli._resolve_audio_sources(
        SimpleNamespace(no_microphone=True, microphone_only=False)
    ) == (True, False)
    assert cli._resolve_audio_sources(
        SimpleNamespace(no_microphone=False, microphone_only=True)
    ) == (False, True)


def test_start_keeps_capturing_while_transcribing(monkeypatch):
    args = _make_args()
    first_transcription_started = threading.Event()
    second_chunk_captured = threading.Event()
    release_first_transcription = threading.Event()
    writer = _RecordingWriter()

    class FakeRecorder:
        def __init__(self, **kwargs):
            self.stopped = False

        def stop(self):
            self.stopped = True

        def record(self):
            yield _FakeChunk(0)
            assert first_transcription_started.wait(timeout=1)
            second_chunk_captured.set()
            yield _FakeChunk(1)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        chunk_name = wav_bytes.decode("ascii")
        if chunk_name == "chunk-0":
            first_transcription_started.set()
            assert second_chunk_captured.wait(timeout=1)
            release_first_transcription.set()
        else:
            assert release_first_transcription.is_set()

        return [
            TranscriptSegment(
                speaker="Speaker",
                text=chunk_name,
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)

    cli._cmd_start(args)

    assert second_chunk_captured.is_set()
    assert writer.written == [["chunk-0"], ["chunk-1"]]


def test_start_exits_when_capture_thread_fails(monkeypatch):
    args = _make_args()
    writer = _RecordingWriter()

    class FakeRecorder:
        def __init__(self, **kwargs):
            self.stopped = False

        def stop(self):
            self.stopped = True

        def record(self):
            yield _FakeChunk(0)
            raise RuntimeError("capture failed")

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)

    with pytest.raises(SystemExit):
        cli._cmd_start(args)

    assert writer.written == [["chunk-0"]]


def test_start_drains_buffered_chunks_after_stop(monkeypatch):
    args = _make_args()
    first_transcription_started = threading.Event()
    second_chunk_captured = threading.Event()
    writer = _RecordingWriter()
    handlers = {}

    class FakeRecorder:
        def __init__(self, **kwargs):
            self.stop_event = threading.Event()

        def stop(self):
            self.stop_event.set()

        def record(self):
            yield _FakeChunk(0)
            assert first_transcription_started.wait(timeout=1)
            second_chunk_captured.set()
            yield _FakeChunk(1)
            assert self.stop_event.wait(timeout=1)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        chunk_name = wav_bytes.decode("ascii")
        if chunk_name == "chunk-0":
            first_transcription_started.set()
            assert second_chunk_captured.wait(timeout=1)
            handlers[cli.signal.SIGINT](cli.signal.SIGINT, None)

        return [
            TranscriptSegment(
                speaker="Speaker",
                text=chunk_name,
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(
        cli.signal,
        "signal",
        lambda signum, handler: handlers.__setitem__(signum, handler),
    )

    cli._cmd_start(args)

    assert writer.written == [["chunk-0"], ["chunk-1"]]


def test_start_polls_while_waiting_for_first_chunk(monkeypatch):
    args = _make_args()
    writer = _RecordingWriter()
    release_first_chunk = threading.Event()
    recorder_created = threading.Event()

    class FakeRecorder:
        def __init__(self, **kwargs):
            recorder_created.set()

        def stop(self):
            return None

        def record(self):
            assert release_first_chunk.wait(timeout=1)
            yield _FakeChunk(0)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)

    thread = threading.Thread(target=cli._cmd_start, args=(args,))
    thread.start()

    assert recorder_created.wait(timeout=1)
    time.sleep(cli._CAPTURE_POLL_INTERVAL * 2)
    assert thread.is_alive() is True
    release_first_chunk.set()
    thread.join(timeout=2)

    assert thread.is_alive() is False
    assert writer.written == [["chunk-0"]]


def test_start_generates_study_document_after_recording(monkeypatch):
    args = _make_args(study_doc=True)
    writer = _RecordingWriter()
    generated = {}

    class FakeRecorder:
        def __init__(self, **kwargs):
            return None

        def stop(self):
            return None

        def record(self):
            yield _FakeChunk(0)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: "gemini-key")
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)

    def fake_write_study_document(transcript_path, output_path, *, api_key, model):
        generated["transcript_path"] = transcript_path
        generated["output_path"] = output_path
        generated["api_key"] = api_key
        generated["model"] = model
        return "2026-05-01-chunk-0.md"

    monkeypatch.setattr(cli, "write_named_study_document", fake_write_study_document)
    monkeypatch.setattr(cli, "load_obsidian_config", lambda: None)

    cli._cmd_start(args)

    assert generated == {
        "transcript_path": "transcript.txt",
        "output_path": None,
        "api_key": "gemini-key",
        "model": "gemini-2.5-flash",
    }


def test_start_skips_study_document_without_gemini_key(monkeypatch):
    args = _make_args(study_doc=True)
    writer = _RecordingWriter()

    class FakeRecorder:
        def __init__(self, **kwargs):
            return None

        def stop(self):
            return None

        def record(self):
            yield _FakeChunk(0)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: None)
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)

    def fail_write_study_document(*args, **kwargs):
        raise AssertionError("study document should be skipped without Gemini key")

    monkeypatch.setattr(cli, "write_named_study_document", fail_write_study_document)

    cli._cmd_start(args)

    assert writer.written == [["chunk-0"]]


def test_start_honors_no_study_doc(monkeypatch):
    args = _make_args()
    args.study_doc = False
    writer = _RecordingWriter()

    class FakeRecorder:
        def __init__(self, **kwargs):
            return None

        def stop(self):
            return None

        def record(self):
            yield _FakeChunk(0)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: "gemini-key")
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)

    def fail_write_study_document(*args, **kwargs):
        raise AssertionError("study document should be disabled")

    monkeypatch.setattr(cli, "write_named_study_document", fail_write_study_document)

    cli._cmd_start(args)

    assert writer.written == [["chunk-0"]]


def test_start_exports_study_document_to_obsidian(monkeypatch, tmp_path):
    args = _make_args(study_doc=True)
    writer = _RecordingWriter()
    written_study = tmp_path / "2026-05-01-topic.md"
    exported = {}

    class FakeRecorder:
        def __init__(self, **kwargs):
            return None

        def stop(self):
            return None

        def record(self):
            yield _FakeChunk(0)

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model)

    fake_audio_module = SimpleNamespace(
        AudioRecorder=FakeRecorder,
        _IS_MACOS=False,
        _sck_available=False,
    )

    monkeypatch.setattr(cli, "load_api_key", lambda: "test-key")
    monkeypatch.setattr(cli, "_load_audio_module", lambda: fake_audio_module)
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli, "transcribe_chunk", fake_transcribe)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: "gemini-key")
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        cli,
        "write_named_study_document",
        lambda transcript_path, output_path, *, api_key, model: written_study,
    )
    monkeypatch.setattr(
        cli,
        "load_obsidian_config",
        lambda: ObsidianConfig(vault_path=tmp_path / "Vault", study_folder="OTR"),
    )

    def fake_export(study_path, config):
        exported["study_path"] = study_path
        exported["config"] = config
        return tmp_path / "Vault" / "OTR" / "2026-05-01-topic.md"

    monkeypatch.setattr(cli, "export_study_document_to_obsidian", fake_export)

    cli._cmd_start(args)

    assert exported["study_path"] == written_study
    assert exported["config"].study_folder == "OTR"


def _make_study_args(transcript: str, **overrides):
    args = SimpleNamespace(
        transcript=transcript,
        study_output=None,
        gemini_model="gemini-2.5-flash",
        obsidian=None,
        obsidian_vault=None,
        obsidian_folder=None,
        obsidian_cli_command=None,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


def test_study_command_generates_and_exports(monkeypatch, tmp_path):
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("hello", encoding="utf-8")
    written_study = tmp_path / "2026-05-01-topic.md"
    generated = {}
    exported = {}

    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: "gemini-key")

    def fake_write_study_document(transcript_path, output_path, *, api_key, model):
        generated["transcript_path"] = transcript_path
        generated["output_path"] = output_path
        generated["api_key"] = api_key
        generated["model"] = model
        return written_study

    monkeypatch.setattr(cli, "write_named_study_document", fake_write_study_document)
    monkeypatch.setattr(
        cli,
        "load_obsidian_config",
        lambda: ObsidianConfig(vault_path=tmp_path / "Vault", study_folder="OTR"),
    )

    def fake_export(study_path, config):
        exported["study_path"] = study_path
        return tmp_path / "Vault" / "OTR" / "2026-05-01-topic.md"

    monkeypatch.setattr(cli, "export_study_document_to_obsidian", fake_export)

    cli._cmd_study(_make_study_args(str(transcript)))

    assert generated == {
        "transcript_path": str(transcript),
        "output_path": None,
        "api_key": "gemini-key",
        "model": "gemini-2.5-flash",
    }
    assert exported["study_path"] == written_study


def test_study_command_exits_when_transcript_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: "gemini-key")

    with pytest.raises(SystemExit):
        cli._cmd_study(_make_study_args(str(tmp_path / "missing.txt")))


def test_study_command_exits_without_gemini_key(monkeypatch, tmp_path):
    transcript = tmp_path / "transcript.txt"
    transcript.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: None)

    def fail_write(*args, **kwargs):
        raise AssertionError("study document should not be generated without a key")

    monkeypatch.setattr(cli, "write_named_study_document", fail_write)

    with pytest.raises(SystemExit):
        cli._cmd_study(_make_study_args(str(transcript)))


def test_config_obsidian_show_without_config(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(cli, "load_obsidian_config", lambda: None)
    monkeypatch.setattr(cli, "config_file_path", lambda: tmp_path / "config.json")

    cli._cmd_config_obsidian(
        SimpleNamespace(
            clear=False,
            show=True,
            vault=None,
            folder=None,
            cli_command=None,
            clear_cli_command=False,
        )
    )

    assert "No Obsidian config set" in capsys.readouterr().out


def test_config_obsidian_saves_config(monkeypatch, capsys, tmp_path):
    saved = {}
    monkeypatch.setattr(cli, "load_obsidian_config", lambda: None)
    monkeypatch.setattr(cli, "config_file_path", lambda: tmp_path / "config.json")

    def fake_save(config):
        saved["config"] = config
        return tmp_path / "config.json"

    monkeypatch.setattr(cli, "save_obsidian_config", fake_save)

    cli._cmd_config_obsidian(
        SimpleNamespace(
            clear=False,
            show=False,
            vault=str(tmp_path / "Vault"),
            folder="OTR",
            cli_command="obsidian open {file}",
            clear_cli_command=False,
        )
    )

    assert saved["config"] == ObsidianConfig(
        vault_path=tmp_path / "Vault",
        study_folder="OTR",
        cli_command="obsidian open {file}",
    )
    assert "Saved Obsidian config" in capsys.readouterr().out


def test_config_obsidian_clear(monkeypatch, capsys):
    monkeypatch.setattr(cli, "clear_obsidian_config", lambda: True)
    monkeypatch.setattr(cli, "config_file_path", lambda: "config.json")

    cli._cmd_config_obsidian(
        SimpleNamespace(
            clear=True,
            show=False,
            vault=None,
            folder=None,
            cli_command=None,
            clear_cli_command=False,
        )
    )

    assert "Cleared Obsidian config" in capsys.readouterr().out




# ---------------------------------------------------------------------------
# --provider local
# ---------------------------------------------------------------------------


class _FakeLocalTranscriber:
    model_name = "parakeet-tdt-0.6b-v2"

    def __init__(self):
        self.calls = []

    def __call__(self, wav_bytes, *, api_key, model, chunk_offset):
        self.calls.append((wav_bytes, api_key, model, chunk_offset))
        return [TranscriptSegment("Speaker 1", "local text", chunk_offset, chunk_offset + 1)], UsageInfo(
            model=self.model_name
        )


def test_start_local_provider_skips_api_key_and_uses_local_transcriber(monkeypatch):
    args = _make_args()
    args.provider = "local"
    args.diarize = True
    writer = _RecordingWriter()
    transcriber = _FakeLocalTranscriber()
    loaded_with = {}

    class FakeRecorder:
        def __init__(self, **kwargs):
            pass

        def stop(self):
            return None

        def record(self):
            yield _FakeChunk(0)

    def fake_load_local_transcriber(*, diarize):
        loaded_with["diarize"] = diarize
        return transcriber

    def fail_load_api_key():
        raise AssertionError("local provider must not require OPENAI_API_KEY")

    monkeypatch.setattr(cli, "load_api_key", fail_load_api_key)
    monkeypatch.setattr(cli, "_load_local_transcriber", fake_load_local_transcriber)
    monkeypatch.setattr(
        cli,
        "_load_audio_module",
        lambda: SimpleNamespace(AudioRecorder=FakeRecorder, _IS_MACOS=False, _sck_available=False),
    )
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: writer)
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: None)

    cli._cmd_start(args)

    assert loaded_with == {"diarize": True}
    assert transcriber.calls == [(b"chunk-0", "", "parakeet-tdt-0.6b-v2", 0.0)]
    assert writer.written == [["local text"]]


def test_start_local_provider_fails_before_audio_when_models_unavailable(monkeypatch):
    from on_the_record import local_transcribe

    args = _make_args()
    args.provider = "local"

    def fail_load(self):
        raise RuntimeError("no sherpa-onnx")

    def fail_audio():
        raise AssertionError("audio must not load when the local model fails")

    monkeypatch.setattr(local_transcribe.LocalTranscriber, "load", fail_load)
    monkeypatch.setattr(cli, "_load_audio_module", fail_audio)

    with pytest.raises(SystemExit):
        cli._cmd_start(args)


def test_parser_accepts_provider_local():
    args = cli._build_parser().parse_args(["start", "--provider", "local", "--no-diarize"])

    assert args.provider == "local"
    assert args.diarize is False


def test_parser_defaults_to_the_local_provider():
    args = cli._build_parser().parse_args(["start"])

    assert args.provider == "local"
    assert cli._build_parser().parse_args(["start", "--provider", "openai"]).provider == "openai"


def test_start_without_a_provider_uses_the_local_model_and_no_api_key(monkeypatch):
    args = _make_args()
    del args.provider  # e.g. a caller that predates the option
    loaded = {}

    class FakeRecorder:
        def __init__(self, **kwargs):
            pass

        def stop(self):
            return None

        def record(self):
            return
            yield

    def fake_load_local_transcriber(*, diarize):
        loaded["diarize"] = diarize
        return _FakeLocalTranscriber()

    def fail_load_api_key():
        raise AssertionError("the default provider must not require OPENAI_API_KEY")

    monkeypatch.setattr(cli, "load_api_key", fail_load_api_key)
    monkeypatch.setattr(cli, "_load_local_transcriber", fake_load_local_transcriber)
    monkeypatch.setattr(
        cli,
        "_load_audio_module",
        lambda: SimpleNamespace(AudioRecorder=FakeRecorder, _IS_MACOS=False, _sck_available=False),
    )
    monkeypatch.setattr(cli, "get_writer", lambda fmt, path: _RecordingWriter())
    monkeypatch.setattr(cli.signal, "signal", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "load_gemini_api_key", lambda: None)

    cli._cmd_start(args)

    assert loaded == {"diarize": False}


# ---------------------------------------------------------------------------
# test-transcription / engine
# ---------------------------------------------------------------------------


def _write_sample_wav(path, seconds=1.0):
    import wave

    import numpy as np

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.sin(np.arange(int(16000 * seconds)) / 10) * 8000).astype("<i2").tobytes())


class _FakeSampleTranscriber:
    model_name = "parakeet-tdt-0.6b-v2"

    def __init__(self, model_dir, text="hello world"):
        from on_the_record.local_transcribe import PARAKEET_V2

        self.asr_spec = PARAKEET_V2
        self.model_dir = model_dir
        self.text = text
        self.fed = []

    def feed(self, samples, sample_rate, *, chunk_offset):
        self.fed.append((samples.size, sample_rate))
        return [TranscriptSegment("Speaker 1", self.text, 0.0, 1.0)] if self.text else []

    def flush(self):
        return []


def test_test_transcription_transcribes_the_model_sample(monkeypatch, tmp_path, capsys):
    from on_the_record.local_transcribe import PARAKEET_V2

    _write_sample_wav(tmp_path / PARAKEET_V2.name / "test_wavs" / "0.wav")
    fake = _FakeSampleTranscriber(tmp_path)
    monkeypatch.setattr(cli, "_load_local_transcriber", lambda *, diarize: fake)

    cli.main(["test-transcription"])

    out = capsys.readouterr().out
    assert "Speaker 1: hello world" in out
    assert out.strip().splitlines()[-1].startswith("OK: parakeet-tdt-0.6b-v2 transcribed 1.0 s")
    assert fake.fed == [(16000, 16000)]


def test_test_transcription_fails_when_the_sample_comes_back_empty(monkeypatch, tmp_path):
    from on_the_record.local_transcribe import PARAKEET_V2

    _write_sample_wav(tmp_path / PARAKEET_V2.name / "test_wavs" / "0.wav")
    monkeypatch.setattr(cli, "_load_local_transcriber", lambda *, diarize: _FakeSampleTranscriber(tmp_path, text=""))

    with pytest.raises(SystemExit) as exc:
        cli.main(["test-transcription", "--no-diarize"])
    assert exc.value.code == 1


def test_engine_command_runs_the_json_lines_engine(monkeypatch):
    from on_the_record import app_engine

    ran = []
    monkeypatch.setattr(app_engine, "main", lambda: ran.append(True))

    cli.main(["engine"])

    assert ran == [True]
