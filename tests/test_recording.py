"""Tests for the reusable recording session controller."""

from __future__ import annotations

from types import SimpleNamespace

from on_the_record.config import Config
from on_the_record.recording import RecordingSession
from on_the_record.transcribe import TranscriptSegment, UsageInfo


class _FakeChunk:
    def __init__(self, chunk_index: int):
        self.chunk_index = chunk_index
        self.start_time_offset = float(chunk_index * 15)

    def to_wav(self) -> bytes:
        return f"chunk-{self.chunk_index}".encode("ascii")


class _FakeRecorder:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.stopped = False

    def stop(self):
        self.stopped = True

    def record(self):
        yield _FakeChunk(0)
        yield _FakeChunk(1)


class _RecordingWriter:
    def __init__(self):
        self.written: list[list[str]] = []
        self.finalized = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.finalized = True
        return None

    def write_segments(self, segments):
        self.written.append([segment.text for segment in segments])


def test_recording_session_writes_segments_and_emits_events():
    writer = _RecordingWriter()
    events = []

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        return [
            TranscriptSegment(
                speaker="Speaker",
                text=wav_bytes.decode("ascii"),
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model, input_tokens=100, output_tokens=50)

    session = RecordingSession(
        Config(api_key="test-key", output_path="transcript.txt"),
        audio_module=SimpleNamespace(AudioRecorder=_FakeRecorder),
        writer_factory=lambda fmt, path: writer,
        transcribe=fake_transcribe,
        event_callback=lambda event_type, payload: events.append((event_type, payload)),
    )

    result = session.run()

    assert result.total_segments == 2
    assert result.output_path == "transcript.txt"
    assert result.usage is not None
    assert result.usage.input_tokens == 200  # 2 chunks × 100
    assert result.usage.output_tokens == 100  # 2 chunks × 50
    assert writer.written == [["chunk-0"], ["chunk-1"]]
    assert writer.finalized is True
    assert [event_type for event_type, _ in events] == [
        "recording_started",
        "transcription_started",
        "segments_written",
        "transcription_started",
        "segments_written",
        "recording_stopped",
    ]


def test_recording_session_continues_after_transcription_error():
    writer = _RecordingWriter()
    events = []

    def fake_transcribe(wav_bytes, *, api_key, model, chunk_offset):
        if wav_bytes == b"chunk-0":
            raise RuntimeError("temporary failure")
        return [
            TranscriptSegment(
                speaker="Speaker",
                text="recovered",
                start=chunk_offset,
                end=chunk_offset + 1,
            )
        ], UsageInfo(model=model, input_tokens=80, output_tokens=20)

    session = RecordingSession(
        Config(api_key="test-key", output_path="transcript.txt"),
        audio_module=SimpleNamespace(AudioRecorder=_FakeRecorder),
        writer_factory=lambda fmt, path: writer,
        transcribe=fake_transcribe,
        event_callback=lambda event_type, payload: events.append((event_type, payload)),
    )

    result = session.run()

    assert result.total_segments == 1
    assert writer.written == [["recovered"]]
    assert any(event_type == "transcription_failed" for event_type, _ in events)


class _BufferingTranscriber:
    """Holds back the text of every chunk until flush(), like the local backend."""

    def __init__(self, *, fail_flush: bool = False):
        self.held: list[str] = []
        self.fail_flush = fail_flush

    def __call__(self, wav_bytes, *, api_key, model, chunk_offset):
        self.held.append(wav_bytes.decode("ascii"))
        return [], UsageInfo(model=model)

    def flush(self):
        if self.fail_flush:
            raise RuntimeError("decoder crashed")
        segments = [TranscriptSegment("Speaker 1", " ".join(self.held), 0.0, 30.0)]
        self.held = []
        return segments


def test_recording_session_writes_what_the_transcriber_flushes_at_the_end():
    writer = _RecordingWriter()
    events = []

    session = RecordingSession(
        Config(api_key="", output_path="transcript.txt"),
        audio_module=SimpleNamespace(AudioRecorder=_FakeRecorder),
        writer_factory=lambda fmt, path: writer,
        transcribe=_BufferingTranscriber(),
        event_callback=lambda event_type, payload: events.append((event_type, payload)),
    )

    result = session.run()

    assert writer.written == [["chunk-0 chunk-1"]]
    assert result.total_segments == 1
    flushed = [payload for event_type, payload in events if event_type == "segments_written"]
    assert flushed and flushed[-1]["chunk_index"] == 1
    assert [event_type for event_type, _ in events][-2:] == ["segments_written", "recording_stopped"]


def test_recording_session_reports_a_failed_flush_and_still_finishes():
    writer = _RecordingWriter()
    events = []

    session = RecordingSession(
        Config(api_key="", output_path="transcript.txt"),
        audio_module=SimpleNamespace(AudioRecorder=_FakeRecorder),
        writer_factory=lambda fmt, path: writer,
        transcribe=_BufferingTranscriber(fail_flush=True),
        event_callback=lambda event_type, payload: events.append((event_type, payload)),
    )

    result = session.run()

    assert result.total_segments == 0
    assert writer.finalized is True
    assert ("transcription_failed", {"chunk_index": 1, "error": "decoder crashed"}) in events


def test_create_transcriber_openai_returns_the_api_function():
    from on_the_record.recording import create_transcriber
    from on_the_record.transcribe import transcribe_chunk

    assert create_transcriber("openai") is transcribe_chunk


def test_create_transcriber_local_loads_the_model_first(monkeypatch):
    from on_the_record import local_transcribe
    from on_the_record.recording import create_transcriber

    loaded = []
    monkeypatch.setattr(local_transcribe.LocalTranscriber, "load", lambda self: loaded.append(self))
    progress = lambda name, done, total: None  # noqa: E731

    transcriber = create_transcriber("local", diarize=False, progress=progress)

    assert loaded == [transcriber]
    assert transcriber.diarize is False
    assert transcriber.progress is progress


def test_create_transcriber_rejects_unknown_providers():
    import pytest

    from on_the_record.recording import create_transcriber

    with pytest.raises(ValueError, match="Unknown transcription provider"):
        create_transcriber("whisper")
