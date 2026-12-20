# on-the-record

Record system audio, your microphone, or both; transcribe it on your own computer (free, no API key) or with OpenAI; and write a timestamped transcript with speaker labels as `txt`, `md`, or `json`.

It is built as a cross-platform CLI for meetings, lectures, calls, videos, and any other audio playing through your computer. After transcription, it can optionally ask Gemini to turn the transcript into a Markdown study document and copy that note into an Obsidian vault.

## What it does

- Captures system audio, your microphone, or both.
- Streams audio in chunks so recording can continue while transcription runs.
- Uses native ScreenCaptureKit on macOS 13+.
- Uses WASAPI loopback on Windows and PulseAudio/PipeWire monitor sources on Linux.
- Transcribes on-device by default with NVIDIA Parakeet: free, private, no API key (English; see [Transcription](#transcription-on-device-by-default-openai-optional)).
- Labels speakers, consistently across the whole recording.
- Can use the OpenAI API instead (`--provider openai`), for example for other languages.
- Skips silent chunks.
- Writes `txt`, `md`, or `json` transcripts.
- Can generate Gemini Markdown study notes after recording.
- Can export generated study notes into Obsidian.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- About 530 MB of disk space for the on-device models, downloaded on the first recording
- Optional: an OpenAI API key, only for `--provider openai`
- Optional: a Gemini API key, only for study-document generation

Set any keys you use in your shell:

```bash
# macOS/Linux
export OPENAI_API_KEY='sk-...'
export GEMINI_API_KEY='...'
```

```powershell
# PowerShell
$env:OPENAI_API_KEY = "sk-..."
$env:GEMINI_API_KEY = "..."
```

You can also create a project-root `.env` file:

```dotenv
OPENAI_API_KEY=sk-...
GEMINI_API_KEY=...
```

Real environment variables take precedence over `.env` values when running from source.

## Install

### Download an app

Each [GitHub release](../../releases) has ready-made apps; no Python or uv needed:

- **Windows:** `OnTheRecord-Setup-<version>.exe` (tray app installer) or `on-the-record-<version>-windows-x64.exe` (command line)
- **macOS 13+:** `OnTheRecord-<version>-macos-arm64.zip` (Apple Silicon) or `-macos-x86_64.zip` (Intel), plus command-line `.tar.gz` builds
- **Linux x86_64:** `on-the-record-<version>-linux-x86_64.tar.gz` (command line; glibc 2.35+, PulseAudio or PipeWire)

The apps are not code-signed: on Windows choose **More info → Run anyway** if SmartScreen warns; on macOS use **System Settings → Privacy & Security → Open Anyway** on first launch. The release notes have the details.

### From source

```bash
git clone https://github.com/your-username/on-the-record.git
cd on-the-record
uv sync
```

Run through `uv`:

```bash
uv run on-the-record start
```

Or activate the virtual environment first:

```bash
source .venv/bin/activate
on-the-record start
```

## Quick Start

```bash
# See available capture devices
uv run on-the-record list-devices

# Check audio levels
uv run on-the-record test-audio

# Check on-device transcription (downloads the model on first use)
uv run on-the-record test-transcription

# Start recording and transcribing
uv run on-the-record start
```

Press `Ctrl+C` to stop. The final buffered chunk is transcribed before the program exits.

The first recording downloads the on-device models (about 530 MB) before it starts; later recordings start in a second or two.

By default, transcripts are written to `./transcript_<timestamp>.txt`. If `GEMINI_API_KEY` is set, a Markdown study document is generated after a transcript with at least one segment is written.

## Common Commands

```bash
# Markdown transcript
uv run on-the-record start --output ./meeting.md --format md

# JSON transcript
uv run on-the-record start --output ./meeting.json --format json

# Longer transcription chunks
uv run on-the-record start --chunk-size 30

# Use a specific device name or substring
uv run on-the-record start --device "BlackHole 2ch"

# Record system audio only
uv run on-the-record start --no-microphone

# Record microphone only
uv run on-the-record start --microphone-only

# Disable diarization
uv run on-the-record start --no-diarize

# Disable Gemini study-note generation for one run
uv run on-the-record start --no-study-doc

# Choose a study-note path
uv run on-the-record start --study-output ./study-notes.md

# Transcribe with the OpenAI API instead of on-device (needs OPENAI_API_KEY)
uv run on-the-record start --provider openai
```

## Transcription: on-device by default, OpenAI optional

By default, on-the-record transcribes English on your own CPU with [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). There is no API cost, no API key, and no audio leaves the machine. The CLI, the macOS menu bar app, and the Windows tray app all default to it.

```bash
uv run on-the-record start                   # on-device, with speaker labels
uv run on-the-record start --no-diarize      # on-device, text only, a little faster
uv run on-the-record start --provider openai # OpenAI API (needs OPENAI_API_KEY)
```

- The first run downloads about 530 MB of models (Parakeet int8, pyannote segmentation, TitaNet speaker embeddings) into `~/Library/Caches/on-the-record/models` on macOS, `%LOCALAPPDATA%\on-the-record\models` on Windows, or `~/.cache/on-the-record/models` on Linux. Set `ON_THE_RECORD_MODEL_DIR` to use another folder.
- Speaker labels (`Speaker 1`, `Speaker 2`, …) stay consistent for the whole recording: each chunk's voices are matched against the voices already heard.
- Words are never cut at chunk boundaries: each chunk is transcribed up to the last good pause, and the remainder (at most 5 s) is transcribed with the next chunk, or when you stop. Text therefore shows up a little later than with OpenAI.
- English only for now. For other languages use `--provider openai`. (The multilingual Parakeet v3 works with this pause-aligned chunking in the English benchmark, but it is not offered as an option yet and has not been tested on other languages.)
- Known limits: two similar-sounding voices can be merged into one speaker, and long recordings can pick up a few extra speaker labels for the same person.
- Speed and memory: on an M2 MacBook Air, each 15 s chunk takes about 1 s with speaker labels, using about 1.4 GB of memory.

How it compares: on the first 15 minutes of a podcast episode with a published transcript, on-device transcription made fewer errors than the OpenAI setup (`gpt-4o-transcribe-diarize`, 15 s chunks): about 10% vs 13% word error rate, not counting filler words the transcript leaves out. Speaker labels were about as accurate within each chunk, but OpenAI's restart in every chunk, so the same person can get different labels. OpenAI took about 5 s per chunk and cost about $1.16 per audio hour.

Benchmark it on your own machine (downloads ~350 MB of LibriSpeech test-clean on first use):

```bash
uv run --group benchmark python scripts/benchmark_local_stt.py --json results.json
```

## Platform Setup

| OS | What to know |
| --- | --- |
| macOS 13+ | Uses ScreenCaptureKit. Grant Screen Recording permission to your terminal app when prompted. |
| macOS 12 or older | Install BlackHole and set a Multi-Output Device that includes your speakers and BlackHole. |
| Windows | Uses WASAPI loopback. No virtual audio device is normally needed. |
| Linux | Uses PulseAudio/PipeWire monitor sources. No virtual audio device is normally needed. |

For macOS 13+, run `uv run on-the-record test-audio` after granting permission. If the result is silent, play audio and try again.

For macOS 12 or older:

1. Install BlackHole, for example `brew install blackhole-2ch`.
2. Open Audio MIDI Setup.
3. Set BlackHole and your speakers/headphones to the same sample rate.
4. Create a Multi-Output Device.
5. Add your speakers/headphones first, then BlackHole.
6. Enable Drift Correction for BlackHole.
7. Set the Multi-Output Device as your system output.
8. Test with `uv run on-the-record test-audio --device "BlackHole 2ch"`.

Multi-Output Devices can disable the normal macOS volume keys. Adjust volume in Audio MIDI Setup or switch back to your normal output when finished.

## macOS Menu Bar App

The menu bar app is a Swift/AppKit shell around the Python engine. Release builds (see [Releases](#releases)) bundle the engine inside the app, so they run without Python, uv or this checkout.

Build it on macOS:

```bash
scripts/build_macos_app.sh                   # runs the engine from this checkout with uv
scripts/build_macos_app.sh --bundle-engine   # self-contained, like the release build
```

Launch it:

```bash
open "dist/On The Record.app"
```

The app appears as `OTR` in the menu bar. Use **Show On The Record** to open the companion window, choose an output folder, pick `Both`, `System Only`, or `Microphone Only`, then start recording. **Transcription** defaults to **On-device**; to use OpenAI instead, choose it there and save your OpenAI API key (stored in Keychain). The first on-device recording downloads the model and shows the progress in the status line.

To generate study documents from the app, also save your Gemini API key in the companion window and enable **Generate Gemini study document**. The app uses `gemini-3-flash-preview` by default and writes the study document next to the transcript.

The app writes transcripts to `~/Documents/On The Record` by default. On macOS 13+, grant Screen Recording permission to `On The Record.app` when prompted. If microphone capture is enabled, grant Microphone permission too.

## Study Documents

If `GEMINI_API_KEY` is set, `start` generates a Markdown study document after recording. Without `--study-output`, Gemini also chooses a short title and the file is named like `2026-05-01-topic-name.md`.

```bash
# Disable study documents
uv run on-the-record start --no-study-doc

# Use a specific Gemini model
uv run on-the-record start --gemini-model gemini-3-flash-preview

# Write the study document to a specific path
uv run on-the-record start --study-output ./notes/study.md
```

The default Gemini model is `gemini-3-flash-preview`.

### Generate a study document manually

If the automatic step did not run (or was disabled), turn an existing transcript into a study document at any time. This also copies the note into Obsidian when a vault is configured, just like the post-recording step:

```bash
uv run on-the-record study ./transcript_20260501_120000.txt

# Choose the output path or model, or override Obsidian export per run
uv run on-the-record study ./transcript.txt --study-output ./notes/study.md
uv run on-the-record study ./transcript.txt --no-obsidian
```

In the Windows tray app, use **Generate Study Document…** and pick a transcript file to do the same.

## Obsidian Export

Configure a vault once:

```bash
uv run on-the-record config obsidian --vault ~/Documents/ObsidianVault --folder "OTR Study Notes"
```

Then export generated study documents:

```bash
uv run on-the-record start --obsidian
```

Useful config commands:

```bash
uv run on-the-record config obsidian --show
uv run on-the-record config obsidian --clear
uv run on-the-record config obsidian --cli-command "obsidian open {file}"
uv run on-the-record config obsidian --clear-cli-command
```

Per-run overrides:

```bash
uv run on-the-record start --obsidian-vault ~/Documents/ObsidianVault --obsidian-folder "Classes/OTR"
uv run on-the-record start --no-obsidian
```

Obsidian export copies the generated Markdown file into the configured vault folder. The optional CLI command runs after export. Use `{file}` for the exported note path and `{vault}` for the vault path.

## CLI Reference

```text
on-the-record start [OPTIONS]

Options:
  -o, --output PATH            Transcript path. Defaults to ./transcript_<timestamp>.<format>
  -f, --format {txt,md,json}   Transcript format. Default: txt
  -c, --chunk-size SECONDS     Audio chunk length. Default: 15
  -d, --device NAME            Audio device name substring
  --no-microphone              Capture system audio only
  --microphone-only            Capture microphone only
  --no-system-audio            Alias for --microphone-only
  --provider {local,openai}    Transcription backend: on-device or the OpenAI API. Default: local
  -m, --model MODEL            OpenAI model, with --provider openai. Default: gpt-4o-transcribe
  --diarize                    Label speakers. Default
  --no-diarize                 Do not label speakers
  --study-doc                  Generate a Gemini study document. Default when GEMINI_API_KEY is set
  --no-study-doc               Disable Gemini study documents
  --study-output PATH          Study document path. Defaults to a Gemini-titled Markdown file
  --gemini-model MODEL         Gemini model. Default: gemini-3-flash-preview
  --obsidian                   Export the study document to the configured Obsidian vault
  --no-obsidian                Disable Obsidian export for this run
  --obsidian-vault PATH        Override the saved vault path for this run
  --obsidian-folder PATH       Override the saved vault-relative folder for this run
  --obsidian-cli-command CMD   Override the post-export CLI hook for this run
```

```text
on-the-record study TRANSCRIPT [OPTIONS]

Generate a Gemini study document from an existing transcript, then export to
Obsidian when a vault is configured.

Options:
  --study-output PATH          Study document path. Defaults to a Gemini-titled Markdown file
  --gemini-model MODEL         Gemini model. Default: gemini-3-flash-preview
  --obsidian                   Export the study document to the configured Obsidian vault
  --no-obsidian                Disable Obsidian export for this run
  --obsidian-vault PATH        Override the saved vault path for this run
  --obsidian-folder PATH       Override the saved vault-relative folder for this run
  --obsidian-cli-command CMD   Override the post-export CLI hook for this run
```

```text
on-the-record list-devices
```

```text
on-the-record test-audio [OPTIONS]

Options:
  -d, --device NAME            Audio device name substring
  -s, --seconds SECONDS        Seconds to record. Default: 5
  --no-microphone              Test system audio only
  --microphone-only            Test microphone only
  --no-system-audio            Alias for --microphone-only
```

```text
on-the-record test-transcription [--no-diarize]

Download the on-device model if needed and transcribe its sample clip, to check
that on-device transcription works on this machine.
```

```text
on-the-record config obsidian [OPTIONS]

Options:
  --vault PATH                 Path to your Obsidian vault
  --folder PATH                Vault-relative study-note folder
  --cli-command CMD            Optional post-export command with {file} and {vault}
  --clear-cli-command          Remove the configured CLI hook
  --show                       Show the current Obsidian config
  --clear                      Clear the Obsidian config
```

## Output Formats

Plain text:

```text
[00:00:00] Speaker 1: Hello, welcome to the meeting.
[00:00:03] Speaker 2: Thanks for having me.
```

Markdown:

```markdown
# Transcript

**[00:00:00]** **Speaker 1**: Hello, welcome to the meeting.

**[00:00:03]** **Speaker 2**: Thanks for having me.
```

JSON:

```json
[
  {
    "speaker": "Speaker 1",
    "text": "Hello, welcome to the meeting.",
    "start": 0.0,
    "end": 2.85,
    "start_formatted": "00:00:00",
    "end_formatted": "00:00:02"
  }
]
```

## Windows Executable

Build on Windows. PyInstaller does not cross-compile a working Windows executable from macOS or Linux.

```bash
uv sync --group build
uv run python scripts/build_windows_exe.py
```

The output is `dist/on-the-record.exe`. It includes the on-device transcriber; the first recording downloads the models (about 530 MB) to `%LOCALAPPDATA%\on-the-record\models`.

If a root `.env` exists during the build, it is bundled into the executable and those bundled values take precedence when the executable runs. Rebuild after changing embedded values, and treat the executable as containing those secrets.

## Windows Tray App

The Windows counterpart to the macOS menu bar app is a Python system tray app (`on-the-record-tray`). It shows a tray icon with **Start Recording**, **Stop Recording**, **Settings…**, **List Devices**, **Open Last Transcript**, **Generate Study Document…**, and **Quit**. The recording engine runs in-process — no separate process or terminal window.

**Generate Study Document…** lets you pick an existing transcript and turn it into a Gemini study document on demand — a manual fallback for when the automatic post-recording step did not run. It also copies the note into Obsidian when a vault is configured in **Settings…**.

When you choose **Stop Recording**, capture stops within about a second; the menu item shows **Stopping…** and a notification confirms the command registered while the final chunk is transcribed. The app notifies you when a study document starts generating and after it is written, and surfaces a dialog if recording, study-document generation, or Obsidian export fails (so the message isn't lost behind later notifications).

Transcription defaults to **On-device**. The first recording downloads the model (about 530 MB): a notification says so, the tray tooltip shows the progress, and recording starts when it is done. To use OpenAI instead, choose it under **Transcription** in **Settings…** and enter your OpenAI key. API keys (OpenAI, and Gemini for study documents) are stored in **Windows Credential Manager** (via `keyring`), and non-secret options (transcription engine, output folder, format, audio source, chunk size, diarization, study docs, Gemini model) are saved to `%APPDATA%\On The Record\settings.json`.

Run it from a checkout:

```bash
uv run on-the-record-tray
```

Build a windowed executable and an installer (run on Windows):

```bash
uv sync --group build
uv run python scripts/build_windows_tray.py      # -> dist\On The Record.exe
powershell -File scripts\build_windows_installer.ps1   # -> dist\installer\OnTheRecord-Setup-<version>.exe
```

The installer ([Inno Setup](https://jrsoftware.org/isdl.php), `iscc.exe` must be on PATH) adds a Start Menu shortcut and an uninstaller. The exe is unsigned, so expect a SmartScreen prompt on first run.

## Releases

`.github/workflows/release.yml` builds the apps on GitHub Actions and publishes a GitHub release:

1. Bump the version in `pyproject.toml` and `src/on_the_record/__init__.py` and commit.
2. Tag and push: `git tag v1.0.0 && git push origin v1.0.0`. The workflow stops if the tag and the version differ.

It runs the tests, then builds and checks on each platform:

| Platform | Built with | Release files |
| --- | --- | --- |
| Windows x64 | `build_windows_exe.py`, `build_windows_tray.py`, Inno Setup | tray app installer, command-line `.exe` |
| macOS arm64 and x86_64 | `build_macos_app.sh --bundle-engine` | menu bar app `.zip`, command-line `.tar.gz` |
| Linux x86_64 (Ubuntu 22.04) | `build_cli_bundle.py` | command-line `.tar.gz` |

Each build runs `test-transcription` (and an engine `ping` where there is an engine) on the packaged app before anything is published, and the release gets a `SHA256SUMS.txt`. Run the workflow by hand from the Actions tab to build the apps as workflow artifacts without publishing a release. Release builds never bundle `.env`. The apps are not code-signed or notarized.

To build the macOS/Linux command-line app locally: `uv run --group build python scripts/build_cli_bundle.py` (output in `dist/on-the-record/`).

## Development

```bash
uv sync --group dev
uv run pytest
```

No lint or type-check command is configured.

### App engine

`on-the-record-engine` is the JSON-lines process bridge used by the native macOS app. It is not the normal user-facing CLI; it exists so the Swift app can launch the Python engine, send commands on stdin, and receive structured events on stdout.

```bash
# Minimal smoke test
printf '%s\n' '{"id":"p","command":"ping"}' '{"id":"s","command":"shutdown"}' | uv run on-the-record-engine
```

Supported commands currently include `ping`, `list_devices`, `start_recording`, `stop_recording`, and `shutdown`. The `start_recording` payload takes `provider` (`local`, the default, or `openai`). Recording commands emit events such as `start_accepted`, `model_loading`, `model_download_progress`, `model_ready`, `recording_started`, `transcription_started`, `segments_written`, `recording_finished`, `recording_cancelled` (stopped while the model was loading), and `recording_error`.

## Architecture

```text
platform audio capture
  -> N-second 16 kHz chunks
  -> silence detection
  -> in-memory WAV encoding
  -> transcription: on-device Parakeet, cut at pauses (default), or OpenAI
  -> transcript writer
  -> optional Gemini study document
  -> optional Obsidian export
```

Main modules:

- `cli.py`: command parsing and terminal-specific behavior
- `recording.py`: reusable recording/transcription session controller
- `app_engine.py`: JSON-lines bridge for the native macOS app
- `audio.py`: shared recorder and chunk behavior
- `macos_audio.py`: ScreenCaptureKit backend
- `transcribe.py`: OpenAI transcription integration
- `local_transcribe.py`: on-device Parakeet transcription and speaker labels (the default)
- `study.py`: Gemini study-document generation
- `obsidian.py`: Obsidian export config and copy logic
- `writer.py`: `txt`, `md`, and `json` transcript writers
- `macos/OnTheRecordMenuBar`: Swift/AppKit menu bar app

## License

MIT
