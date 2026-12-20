"""Tests for on_the_record.local_transcribe (no models or sherpa-onnx needed)."""

from __future__ import annotations

import io
import tarfile
import wave

import numpy as np
import pytest

from on_the_record import local_transcribe as lt


# ---------------------------------------------------------------------------
# tokens_to_words
# ---------------------------------------------------------------------------


def test_tokens_to_words_merges_subwords_and_punctuation():
    tokens = [" A", "sk", " not", ",", " co", "un", "try"]
    stamps = [0.0, 0.24, 0.40, 0.60, 0.80, 0.96, 1.04]
    durations = [0.24, 0.16, 0.20, 0.08, 0.16, 0.08, 0.16]

    words = lt.tokens_to_words(tokens, stamps, durations)

    assert [w.text for w in words] == [" Ask", " not,", " country"]
    assert words[0].start == 0.0 and words[0].end == pytest.approx(0.40)
    assert words[2].start == pytest.approx(0.80) and words[2].end == pytest.approx(1.20)


def test_tokens_to_words_without_durations_uses_next_timestamp():
    words = lt.tokens_to_words([" Hi", " there"], [0.5, 1.0])

    assert words[0].end == pytest.approx(1.0)
    assert words[1].end == pytest.approx(1.08)


def test_tokens_to_words_ignores_mismatched_durations_and_empty_tokens():
    words = lt.tokens_to_words([" a", "", " b"], [0.0, 0.1, 0.2], [0.1])

    assert [w.text for w in words] == [" a", " b"]


# ---------------------------------------------------------------------------
# Span helpers
# ---------------------------------------------------------------------------


def test_merge_spans_sorts_and_merges_overlaps():
    assert lt.merge_spans([(5.0, 6.0), (0.0, 2.0), (1.5, 3.0)]) == [(0.0, 3.0), (5.0, 6.0)]


def test_split_span_makes_equal_windows_near_target():
    windows = lt.split_span(0.0, 7.0, target=2.0)

    assert len(windows) == 4
    assert windows[0][0] == 0.0 and windows[-1][1] == pytest.approx(7.0)
    assert all(e - s == pytest.approx(1.75) for s, e in windows)


def test_split_span_keeps_short_region_whole():
    [(start, end)] = lt.split_span(1.0, 1.6, target=2.0)
    assert start == 1.0 and end == pytest.approx(1.6)


def test_smooth_labels_fixes_single_flip_inside_region():
    labels = ["A", "B", "A", "B"]
    regions = [0, 0, 0, 1]

    assert lt.smooth_labels(labels, regions) == ["A", "A", "A", "B"]


def test_smooth_labels_keeps_flip_at_region_boundary():
    assert lt.smooth_labels(["A", "B", "A"], [0, 1, 1]) == ["A", "B", "A"]


def test_smooth_labels_fills_gaps_preferring_same_region():
    labels = ["A", None, "B", None]
    regions = [0, 1, 1, 2]

    assert lt.smooth_labels(labels, regions) == ["A", "B", "B", "B"]


def test_smooth_labels_all_unknown():
    assert lt.smooth_labels([None, None], [0, 0]) == ["Unknown", "Unknown"]


def test_speaker_at_inside_nearest_and_empty():
    turns = [lt.SpeakerTurn("S1", 0.0, 2.0), lt.SpeakerTurn("S2", 3.0, 5.0)]

    assert lt.speaker_at(turns, 1.0) == "S1"
    assert lt.speaker_at(turns, 2.9) == "S2"
    assert lt.speaker_at(turns, 9.0) == "S2"
    assert lt.speaker_at([], 1.0) == "Unknown"


# ---------------------------------------------------------------------------
# Segment building
# ---------------------------------------------------------------------------


def _labelled(*items):
    return [lt.LabelledWord(text, start, end, speaker) for text, start, end, speaker in items]


def test_group_segments_splits_on_speaker_change():
    words = _labelled(
        (" Hello", 30.0, 30.4, "Speaker 1"),
        (" there.", 30.4, 30.8, "Speaker 1"),
        (" Hi!", 33.1, 33.4, "Speaker 2"),
    )

    segments = lt.group_segments(words, split_on_pause=False)

    assert [(s.speaker, s.text, s.start, s.end) for s in segments] == [
        ("Speaker 1", "Hello there.", 30.0, 30.8),
        ("Speaker 2", "Hi!", 33.1, 33.4),
    ]


def test_group_segments_splits_on_pause_only_when_asked():
    words = _labelled(
        (" One", 0.0, 0.3, "Speaker"), (" two.", 0.3, 0.6, "Speaker"), (" Three", 2.0, 2.3, "Speaker")
    )

    assert [s.text for s in lt.group_segments(words, split_on_pause=True)] == ["One two.", "Three"]
    assert [s.text for s in lt.group_segments(words, split_on_pause=False)] == ["One two. Three"]


# ---------------------------------------------------------------------------
# Choosing where to cut
# ---------------------------------------------------------------------------

SR = lt.SAMPLE_RATE


def _speech(seconds: float, amplitude: float = 0.1) -> np.ndarray:
    """Stand-in for speech: noise at a steady level."""
    return np.random.default_rng(3).uniform(-amplitude, amplitude, int(seconds * SR)).astype(np.float32)


def _with_silence(signal: np.ndarray, start: float, end: float, level: float = 0.0) -> np.ndarray:
    out = signal.copy()
    out[int(start * SR): int(end * SR)] *= level
    return out


def test_choose_cut_picks_the_longest_pause_in_the_search_window():
    audio = _with_silence(_with_silence(_speech(15), 12.0, 12.4), 13.5, 13.7)

    cut = lt.choose_cut(audio) / SR

    assert 12.0 < cut < 12.4


def test_choose_cut_breaks_ties_toward_the_later_pause():
    audio = _with_silence(_with_silence(_speech(15), 11.0, 11.3), 13.0, 13.3)

    assert 13.0 < lt.choose_cut(audio) / SR < 13.3


def test_choose_cut_counts_quiet_but_not_silent_stretches_as_pauses():
    audio = _with_silence(_speech(15), 12.0, 12.5, level=0.01)  # 40 dB down

    assert 12.0 < lt.choose_cut(audio) / SR < 12.5


def test_choose_cut_ignores_pauses_before_the_search_window():
    audio = _with_silence(_with_silence(_speech(15), 4.0, 6.0), 12.9, 13.0, level=0.3)

    cut = lt.choose_cut(audio) / SR

    assert 12.8 < cut < 13.1  # the quietest moment in the last 5 s, not the long early pause


def test_choose_cut_without_any_dip_still_cuts_inside_the_window():
    audio = _speech(15)

    cut = lt.choose_cut(audio) / SR

    assert 10.0 <= cut <= 15.0


def test_choose_cut_keeps_tiny_buffers_whole():
    assert lt.choose_cut(np.zeros(100, dtype=np.float32)) == 100


# ---------------------------------------------------------------------------
# Pause-aligned streaming (fake recognizer: one "word" per burst of sound)
# ---------------------------------------------------------------------------


def _fake_recognize(samples):
    """One word per burst; its text encodes the burst's level, so a burst cut
    in two would show up twice."""
    active = np.abs(samples) > 0.05
    edges = np.flatnonzero(np.diff(np.concatenate([[0], active.astype(np.int8), [0]])))
    return [
        lt.Word(f" w{round((float(samples[s]) - 0.1) * 100)}", s / SR, e / SR)
        for s, e in zip(edges[::2], edges[1::2])
    ]


def _bursts(total_seconds: float, *, start_at: float = 0.0):
    """Constant-level bursts of 0.3-0.6 s separated by 0.2 s of silence."""
    rng = np.random.default_rng(1)
    parts, bursts, t, k = [], [], start_at, 0
    while t - start_at < total_seconds:
        parts.append(np.zeros(int(0.2 * SR), dtype=np.float32))
        t += 0.2
        n = int(rng.uniform(0.3, 0.6) * SR)
        parts.append(np.full(n, 0.1 + 0.01 * k, dtype=np.float32))
        bursts.append((f" w{k}", t, t + n / SR))
        t += n / SR
        k += 1
    return np.concatenate(parts), bursts


def _streaming_transcriber(monkeypatch, **kwargs):
    tr = lt.LocalTranscriber(diarize=False, **kwargs)
    monkeypatch.setattr(tr, "load", lambda: None)
    monkeypatch.setattr(tr, "recognize", _fake_recognize)
    return tr


def test_streaming_never_splits_a_word_across_chunks(monkeypatch):
    audio, bursts = _bursts(40)
    straddling = [b for b in bursts if int(b[1] // 15) != int(b[2] // 15)]
    assert straddling, "the test signal must have words crossing a 15 s boundary"
    tr = _streaming_transcriber(monkeypatch)

    words = []
    for offset in range(0, audio.size, 15 * SR):
        words += tr.feed_words(audio[offset: offset + 15 * SR], SR, chunk_offset=offset / SR)
    words += tr.flush_words()

    assert [w.text for w in words] == [text for text, _, _ in bursts]
    for word, (_, start, end) in zip(words, bursts):
        assert word.start == pytest.approx(start, abs=2e-3)
        assert word.end == pytest.approx(end, abs=2e-3)


def test_streaming_carries_at_most_the_search_window(monkeypatch):
    audio, _ = _bursts(15)
    tr = _streaming_transcriber(monkeypatch)

    tr.feed_words(audio[: 15 * SR], SR, chunk_offset=0.0)

    assert 0 < tr._pending.size <= lt.CUT_SEARCH_SECONDS * SR


def test_streaming_flushes_carried_audio_when_silent_chunks_were_skipped(monkeypatch):
    audio, _ = _bursts(15)
    later, later_bursts = _bursts(15, start_at=45.0)
    tr = _streaming_transcriber(monkeypatch)
    tr.feed_words(audio[: 15 * SR], SR, chunk_offset=0.0)

    words = tr.feed_words(later[: 15 * SR], SR, chunk_offset=45.0)

    carried = [w for w in words if w.start < 15.0]
    assert carried, "the audio carried from the first chunk is decoded first"
    assert words.index(carried[-1]) == len(carried) - 1
    assert all(w.start >= 45.0 for w in words[len(carried):])
    assert words[len(carried)].start == pytest.approx(later_bursts[0][1], abs=2e-3)


def test_flush_of_silence_skips_decoding(monkeypatch):
    tr = _streaming_transcriber(monkeypatch)
    calls = []
    monkeypatch.setattr(tr, "recognize", lambda samples: calls.append(samples) or [])
    tr._pending = np.zeros(SR, dtype=np.float32)

    assert tr.flush() == []
    assert calls == []
    assert tr._pending.size == 0


def test_reset_drops_carried_audio_and_speakers(monkeypatch):
    audio, _ = _bursts(15)
    tr = _streaming_transcriber(monkeypatch)
    tr.feed_words(audio, SR, chunk_offset=0.0)
    tr._speakers.append(lt._KnownSpeaker("Speaker 1", np.ones(3, dtype=np.float32), 2.0))

    tr.reset()

    assert tr._pending.size == 0 and tr._speakers == []


def _silence(seconds: float) -> np.ndarray:
    return np.zeros(int(seconds * SR), dtype=np.float32)


def test_speech_spans_merges_short_gaps_and_drops_blips():
    audio = np.concatenate(
        [_silence(0.5), _speech(1.0), _silence(0.1), _speech(1.0), _silence(1.0), _speech(0.4), _silence(0.5)]
    )

    [(start, end)] = lt.speech_spans(audio)

    assert start == pytest.approx(0.5, abs=0.05)
    assert end == pytest.approx(2.6, abs=0.05)


def test_uncovered_spans_flags_speech_without_words():
    words = [lt.Word(" a", 0.0, 0.9), lt.Word(" b", 3.0, 3.1)]

    assert lt.uncovered_spans(words, [(0.0, 1.0), (2.0, 4.0)]) == [(2.0, 4.0)]


def test_recheck_recovers_a_sentence_the_first_pass_dropped(monkeypatch):
    audio = np.concatenate(
        [_silence(0.5), _speech(2), _silence(1), _speech(2), _silence(1), _speech(2), _silence(0.5)]
    )
    tr = lt.LocalTranscriber(diarize=False)

    def fake_recognize(samples):
        if samples.size > 5 * SR:  # the whole stretch: the middle sentence goes missing
            return [lt.Word(" first", 0.5, 2.5), lt.Word(" third", 6.5, 8.5)]
        return [lt.Word(" second", 0.2, 2.2)]  # decoded alone; times relative to the piece

    monkeypatch.setattr(tr, "recognize", fake_recognize)

    words = tr._recognize_checked(audio)

    assert [w.text for w in words] == [" first", " second", " third"]
    # 50 ms energy smoothing widens detected speech by ~20 ms on each side.
    assert words[1].start == pytest.approx(3.5, abs=0.05)
    assert words[1].end == pytest.approx(5.5, abs=0.05)


def test_recheck_does_not_redecode_a_unit_that_came_back_empty(monkeypatch):
    tr = lt.LocalTranscriber(diarize=False)
    calls = []
    monkeypatch.setattr(tr, "recognize", lambda samples: calls.append(samples.size) or [])

    assert tr._recognize_checked(_speech(3)) == []
    assert len(calls) == 1


def test_decode_labels_words_by_speaker_turn(monkeypatch):
    tr = lt.LocalTranscriber(diarize=True)
    monkeypatch.setattr(tr, "recognize", lambda samples: [lt.Word(" Hi", 0.1, 0.4), lt.Word(" yes", 2.1, 2.4)])
    monkeypatch.setattr(
        tr,
        "speaker_turns",
        lambda samples: [lt.SpeakerTurn("Speaker 1", 0.0, 1.0), lt.SpeakerTurn("Speaker 2", 2.0, 3.0)],
    )

    words = tr._decode(np.ones(3 * SR, dtype=np.float32), start=60.0)

    assert [(w.text, w.speaker) for w in words] == [(" Hi", "Speaker 1"), (" yes", "Speaker 2")]
    assert words[1].start == pytest.approx(62.1)


# ---------------------------------------------------------------------------
# Audio decoding
# ---------------------------------------------------------------------------


def _wav_bytes(samples: np.ndarray, channels: int = 1, rate: int = 16_000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(samples.astype("<i2").tobytes())
    return buf.getvalue()


def test_wav_to_float32_mono():
    samples, rate = lt.wav_to_float32(_wav_bytes(np.array([0, 16384, -32768], dtype=np.int16)))

    assert rate == 16_000
    np.testing.assert_allclose(samples, [0.0, 0.5, -1.0])


def test_wav_to_float32_downmixes_stereo():
    interleaved = np.array([16384, 0, -16384, -16384], dtype=np.int16)

    samples, _ = lt.wav_to_float32(_wav_bytes(interleaved, channels=2))

    np.testing.assert_allclose(samples, [0.25, -0.5])


def test_noise_floor_breaks_up_digital_silence_without_audible_change():
    silence = np.zeros(16_000, dtype=np.float32)

    out = lt.with_noise_floor(silence, np.random.default_rng(0))

    assert out.dtype == np.float32
    assert np.count_nonzero(out) == out.size
    assert float(np.sqrt(np.mean(out**2))) < 0.001  # far below the 0.003 silence threshold


def test_resample_changes_length():
    out = lt._resample(np.zeros(48_000, dtype=np.float32), 48_000, 16_000)

    assert out.size == 16_000 and out.dtype == np.float32


# ---------------------------------------------------------------------------
# Speaker identification across chunks
# ---------------------------------------------------------------------------


def _unit(*values):
    v = np.array(values, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_identify_registers_and_matches_speakers():
    tr = lt.LocalTranscriber(speaker_match_threshold=0.5)

    assert tr._identify(_unit(1, 0, 0), 2.0) == "Speaker 1"
    assert tr._identify(_unit(0, 1, 0), 2.0) == "Speaker 2"
    assert tr._identify(_unit(0.9, 0.1, 0), 2.0) == "Speaker 1"
    assert tr._identify(_unit(0.1, 0.9, 0.1), 0.6) == "Speaker 2"
    assert len(tr._speakers) == 2


def test_identify_short_window_never_creates_a_speaker():
    tr = lt.LocalTranscriber(speaker_match_threshold=0.5)

    assert tr._identify(_unit(1, 0, 0), 0.6) is None
    tr._identify(_unit(1, 0, 0), 2.0)
    assert tr._identify(_unit(0, 0, 1), 0.6) == "Speaker 1"
    assert len(tr._speakers) == 1


def test_identify_updates_voice_print_and_reset_forgets():
    tr = lt.LocalTranscriber(speaker_match_threshold=0.5)
    tr._identify(_unit(1, 0, 0), 2.0)
    tr._identify(_unit(1, 1, 0), 2.0)  # cos 0.71: same speaker

    assert tr._speakers[0].voice_print[1] > 0
    assert np.linalg.norm(tr._speakers[0].voice_print) == pytest.approx(1.0)

    tr.reset()
    assert tr._speakers == []


def test_unknown_embedding_model_rejected():
    with pytest.raises(ValueError):
        lt.LocalTranscriber(embedding_model="nope")


def test_asr_model_selection():
    assert lt.LocalTranscriber().model_name == "parakeet-tdt-0.6b-v2"
    assert lt.LocalTranscriber(asr_model="parakeet-v3").asr_spec is lt.PARAKEET_V3
    with pytest.raises(ValueError):
        lt.LocalTranscriber(asr_model="whisper")


def test_call_matches_transcribe_chunk_signature(monkeypatch):
    tr = lt.LocalTranscriber()
    seen = {}

    def fake_feed(samples, sample_rate, *, chunk_offset):
        seen.update(rate=sample_rate, offset=chunk_offset, n=samples.size)
        return [lt.TranscriptSegment("Speaker 1", "hi", chunk_offset, chunk_offset + 1)]

    monkeypatch.setattr(tr, "feed", fake_feed)

    segments, usage = tr(_wav_bytes(np.zeros(160, dtype=np.int16)), api_key="", model="x", chunk_offset=15.0)

    assert seen == {"rate": 16_000, "offset": 15.0, "n": 160}
    assert segments[0].start == 15.0
    assert usage.model == "parakeet-tdt-0.6b-v2" and usage.cost_usd == 0.0


# ---------------------------------------------------------------------------
# Model download
# ---------------------------------------------------------------------------


def test_default_model_dir_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("ON_THE_RECORD_MODEL_DIR", str(tmp_path))

    assert lt.default_model_dir() == tmp_path


def _make_archive(path, members: dict[str, bytes]):
    with tarfile.open(path, "w:bz2") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))


def test_ensure_model_downloads_and_extracts_archive(tmp_path):
    archive = tmp_path / "src" / "demo-model.tar.bz2"
    archive.parent.mkdir()
    _make_archive(archive, {"demo-model/model.onnx": b"onnx", "demo-model/tokens.txt": b"a 0"})
    spec = lt.ModelSpec("demo-model", archive.as_uri(), ("model.onnx", "tokens.txt"), 1)
    models = tmp_path / "models"

    target = lt.ensure_model(spec, models, progress=lambda *a: None)

    assert (target / "model.onnx").read_bytes() == b"onnx"
    assert not (models / "demo-model.tar.bz2").exists()
    assert lt.is_model_installed(spec, models)
    # Already installed: no second download.
    archive.unlink()
    assert lt.ensure_model(spec, models) == target


def test_ensure_model_single_file(tmp_path):
    source = tmp_path / "voice.onnx"
    source.write_bytes(b"emb")
    spec = lt.ModelSpec("voice", source.as_uri(), ("voice.onnx",), 1)

    target = lt.ensure_model(spec, tmp_path / "models", progress=lambda *a: None)

    assert (target / "voice.onnx").read_bytes() == b"emb"


def test_download_falls_back_to_certifi_when_system_certificates_fail(monkeypatch):
    import ssl
    import urllib.error

    calls = []

    def fake_urlopen(url, timeout, context=None):
        calls.append(context)
        if context is None:
            raise urllib.error.URLError(ssl.SSLCertVerificationError("unable to get local issuer certificate"))
        return "response"

    monkeypatch.setattr(lt.urllib.request, "urlopen", fake_urlopen)

    assert lt._open_url("https://example.invalid/model") == "response"
    assert calls[0] is None and isinstance(calls[1], ssl.SSLContext)


def test_download_does_not_retry_other_network_errors(monkeypatch):
    import urllib.error

    def fake_urlopen(url, timeout, context=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(lt.urllib.request, "urlopen", fake_urlopen)

    with pytest.raises(urllib.error.URLError):
        lt._open_url("https://example.invalid/model")


def test_ensure_model_refuses_path_traversal(tmp_path):
    archive = tmp_path / "evil.tar.bz2"
    _make_archive(archive, {"../escaped.txt": b"x"})
    spec = lt.ModelSpec("evil", archive.as_uri(), ("model.onnx",), 1)

    with pytest.raises(Exception):
        lt.ensure_model(spec, tmp_path / "models", progress=lambda *a: None)
    assert not (tmp_path / "escaped.txt").exists()


def test_ensure_model_reports_missing_files(tmp_path):
    archive = tmp_path / "partial.tar.bz2"
    _make_archive(archive, {"partial/other.txt": b"x"})
    spec = lt.ModelSpec("partial", archive.as_uri(), ("model.onnx",), 1)

    with pytest.raises(RuntimeError, match="missing model.onnx"):
        lt.ensure_model(spec, tmp_path / "models", progress=lambda *a: None)
