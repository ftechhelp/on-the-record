# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**on-the-record** is a cross-platform CLI tool that captures system audio (loopback), transcribes it with speaker labels — on-device by default (NVIDIA Parakeet via sherpa-onnx), or with the OpenAI API via `--provider openai` — and writes results in txt/md/json formats. It supports macOS 13+ natively via ScreenCaptureKit, older macOS via BlackHole, Linux via PulseAudio/PipeWire, and Windows via WASAPI.

## Commands

```bash
# Install dependencies (use uv)
uv sync
uv sync --group dev   # include dev dependencies (pytest, pytest-mock)

# Run the CLI
uv run on-the-record start
uv run on-the-record list-devices
uv run on-the-record test-audio

# Run tests
uv run pytest
uv run pytest tests/test_audio.py    # single file
uv run pytest tests/test_audio.py::test_name   # single test
uv run pytest -v                     # verbose

# Benchmark on-device transcription (downloads ~350 MB of LibriSpeech once)
uv run --group benchmark python scripts/benchmark_local_stt.py

# Package (run on the target OS — PyInstaller does not cross-compile)
uv sync --group build
uv run python scripts/build_windows_exe.py    # headless CLI -> dist/on-the-record.exe
uv run python scripts/build_windows_tray.py   # tray app    -> dist/On The Record.exe
powershell -File scripts\build_windows_installer.ps1 [-Version X.Y.Z]   # Inno Setup (auto-finds ISCC.exe)
uv run --group build python scripts/build_cli_bundle.py   # macOS/Linux CLI + engine folder -> dist/on-the-record/
scripts/build_macos_app.sh                     # macOS menu bar -> dist/On The Record.app (engine via uv from this checkout)
scripts/build_macos_app.sh --bundle-engine     # self-contained app with the engine inside (release build)

# Check on-device transcription end to end (also what CI runs on packaged builds)
uv run on-the-record test-transcription
```

**Releases**: `.github/workflows/release.yml` runs on `v*` tags (or by hand for artifacts only): tests on macOS, then builds and smoke-tests Windows, macOS (arm64 + x86_64) and Linux (x86_64, Ubuntu 22.04), then publishes the GitHub release. The tag must equal the version in both `pyproject.toml` and `src/on_the_record/__init__.py`. CI uses Python 3.12 because the locked NumPy 1.26 has no wheels for newer Pythons. Release builds must never bundle `.env`.

No lint or type-check commands are configured in pyproject.toml.

## Entry points (pyproject `[project.scripts]`)

| Command | Module | Purpose |
|---------|--------|---------|
| `on-the-record` | `cli:main` | User-facing CLI (`start`, `study`, `list-devices`, `test-audio`, `test-transcription`, `config obsidian`); its `engine` subcommand is the engine bundled in the release macOS app |
| `on-the-record-engine` | `app_engine:main` | JSON-lines bridge for the macOS Swift app (stdin commands → stdout events) |
| `on-the-record-tray` | `tray:main` | Windows system tray app |

## Architecture

```
cli.py              CLI entry point (start, list-devices, test-audio subcommands)
config.py           Config dataclass with defaults (sample_rate=16kHz, chunk_seconds=15, silence_threshold=0.003)
audio.py            AudioRecorder — yields AudioChunk objects; silence detection; WAV encoding
macos_audio.py      macOS 13+ ScreenCaptureKit backend (PyObjC); raw CMSampleBuffer extraction
transcribe.py       OpenAI API integration; parses diarized/verbose responses; exponential backoff retry
local_transcribe.py On-device Parakeet (default provider): pause-aligned chunking, speaker labels, model download
writer.py           Abstract TranscriptWriter; TxtWriter, MdWriter, JsonWriter implementations
recording.py        RecordingSession — CLI-independent recording/transcription loop; emits events; create_transcriber()
app_engine.py       JSON-lines engine (build_config/build_study_options) for the native shells
tray.py             Windows system tray app (pystray + tkinter); runs RecordingSession in-process
```

**Native shells**: macOS uses a Swift menu bar app (`macos/OnTheRecordMenuBar/`) that launches `app_engine.py` as a subprocess over JSON-lines. Windows uses `tray.py` (entry point `on-the-record-tray`), which reuses `build_config`/`build_study_options` and runs `RecordingSession` in-process — no subprocess/IPC. API keys: macOS Keychain vs Windows Credential Manager (`keyring`). Both build to `dist/On The Record.{app,exe}` via `scripts/build_macos_app.sh` / `scripts/build_windows_tray.py`; the Windows installer is `windows/installer/on-the-record.iss` (Inno Setup).

**Data flow**: system audio → 15s chunks at 16 kHz → silence check → WAV bytes → transcriber → diarized segments → appended to output file. The transcriber comes from `recording.create_transcriber(provider)`: `local` (default) is a stateful `LocalTranscriber` that cuts at pauses, carrying up to 5 s into the next chunk (`RecordingSession` calls its `flush()` at the end); `openai` is `transcribe.transcribe_chunk`.

**Platform abstraction**: `AudioRecorder` uses `macos_audio.py` on macOS 13+ and falls back to the `soundcard` library everywhere else. Both backends yield the same `AudioChunk` type.

**Writer pattern**: `get_writer(format)` returns the appropriate `TranscriptWriter` subclass. Writers use `__enter__`/`__exit__` for format-specific finalization (e.g., JsonWriter closes the JSON array on exit).

**Streaming**: `AudioRecorder.record()` is a generator — the main loop in `cli.py` iterates chunks for real-time transcription without buffering the full recording.

## Key Constants (config.py)

| Setting | Default | Notes |
|---------|---------|-------|
| `sample_rate` | 16,000 Hz | Required by OpenAI Whisper |
| `chunk_seconds` | 15 | Configurable via `--chunk-size` |
| `silence_threshold` | 0.003 RMS | Skips near-silent chunks to reduce API cost |
| `provider` | `local` | On-device Parakeet TDT 0.6B v2 (English); `openai` is opt-in |
| `model` | `gpt-4o-transcribe` | OpenAI only; switches to `gpt-4o-transcribe-diarize` when `--diarize` |

## Environment

- `OPENAI_API_KEY` is only needed for `--provider openai` (or the OpenAI option in the desktop apps)
- On-device models (~530 MB) download on the first recording to the user cache (`~/Library/Caches/on-the-record/models`, `%LOCALAPPDATA%\on-the-record\models`, `~/.cache/on-the-record/models`); `ON_THE_RECORD_MODEL_DIR` overrides it
- `GEMINI_API_KEY` enables post-recording Gemini study-document generation (optional)
- Keys can also come from a `.env` file (`config.load_dotenv`). On Windows builds, a root `.env` present at build time is **bundled into the exe** and takes precedence at runtime — rebuild after changing embedded values, and treat the binary as containing those secrets.
- macOS requires Screen Recording permission for ScreenCaptureKit

## Conventions

- **Lazy startup**: keep CLI/engine startup lazy enough that an API-key validation failure does not initialize Windows COM or audio state. `recording.load_audio_module()` imports the audio backend only when recording actually begins. Load the transcriber (and download models) before creating the `RecordingSession`, and in the desktop apps do it on the recording thread so a first-run download never blocks the UI or command loop.
- **Platform fallbacks**: do not remove platform backends because they are hard to test locally. Windows uses WASAPI loopback via `soundcard` (watch COM init and PyInstaller hidden imports); macOS 13+ uses ScreenCaptureKit, macOS 12 and older use the BlackHole path, Linux uses PulseAudio/PipeWire monitor sources — all behind the shared `AudioChunk` abstraction.
- **After code changes**, rebuild the affected packaged targets (Windows CLI exe, Windows tray exe, macOS app) and report whether each succeeded or why it could not run (e.g. wrong OS, `iscc` missing). Update `README.md` when a change affects user-facing behavior, setup, commands, config, or build steps.
- Do not commit changes or create branches unless explicitly asked.
