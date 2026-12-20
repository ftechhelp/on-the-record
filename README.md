# on-the-record

Record system audio, your microphone, or both; transcribe it with OpenAI; and write a timestamped transcript as `txt`, `md`, or `json`.

It is built as a cross-platform CLI for meetings, lectures, calls, videos, and any other audio playing through your computer. After transcription, it can optionally ask Gemini to turn the transcript into a Markdown study document and copy that note into an Obsidian vault.

## What it does

- Captures system audio, your microphone, or both.
- Streams audio in chunks so recording can continue while transcription runs.
- Uses native ScreenCaptureKit on macOS 13+.
- Uses WASAPI loopback on Windows and PulseAudio/PipeWire monitor sources on Linux.
- Supports speaker diarization through OpenAI transcription models.
- Can instead transcribe English for free on-device with NVIDIA Parakeet (prototype, CLI only; see [Free on-device transcription](#free-on-device-transcription-prototype)).
- Skips silent chunks to reduce API cost.
- Writes `txt`, `md`, or `json` transcripts.
- Can generate Gemini Markdown study notes after recording.
- Can export generated study notes into Obsidian.

## Requirements

- Python 3.10+
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key for transcription (not needed with `--provider local`)
- A Gemini API key only if you want study-document generation

Set keys in your shell:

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

Real environment variables take precedence over `.env` values when running from source. `list-devices` and `test-audio` do not require `OPENAI_API_KEY`.

## Install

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

# Check audio levels without spending API credits
uv run on-the-record test-audio

# Start recording and transcribing
uv run on-the-record start
```

Press `Ctrl+C` to stop. The final buffered chunk is transcribed before the program exits.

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

# Transcribe on-device for free (needs `uv sync --extra local`)
uv run --extra local on-the-record start --provider local
```

## Free on-device transcription (prototype)

`--provider local` transcribes English on your own CPU with [NVIDIA Parakeet TDT 0.6B v2](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2) through [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). There is no API cost, no OpenAI key, and no audio leaves the machine.

```bash
uv sync --extra local
uv run --extra local on-the-record start --provider local              # with speaker labels
uv run --extra local on-the-record start --provider local --no-diarize # text only, a little faster
```

- The first run downloads about 530 MB of models (Parakeet int8, pyannote segmentation, TitaNet speaker embeddings) into `~/Library/Caches/on-the-record/models` on macOS, `%LOCALAPPDATA%\on-the-record\models` on Windows, or `~/.cache/on-the-record/models` on Linux. Set `ON_THE_RECORD_MODEL_DIR` to use another folder.
- Speaker labels (`Speaker 1`, `Speaker 2`, …) stay consistent for the whole recording: each chunk's voices are matched against the voices already heard.
- Words are never cut at chunk boundaries: each chunk is transcribed up to the last good pause, and the remainder (at most 5 s) is transcribed with the next chunk, or when you stop. Text therefore shows up a little later than with OpenAI.
- English only for now. The multilingual Parakeet v3 (25 European languages) works with this pause-aligned chunking in the English benchmark, but it is not offered as an option yet and has not been tested on other languages.
- Prototype limits:
  - CLI only: the macOS menu bar app, Windows tray app and packaged executables still use OpenAI.
  - Two similar-sounding voices can be merged into one speaker.
  - Tested on clean read speech (LibriSpeech) and synthetic voices played through system audio, not yet on real meetings.

Benchmark it on your own machine (downloads ~350 MB of LibriSpeech test-clean on first use):

```bash
uv run --extra local --group benchmark python scripts/benchmark_local_stt.py --json results.json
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

The repo now includes a local native menu bar app. It is a Swift/AppKit shell that launches the Python engine from this checkout with `uv`, so it is installable for local use but not yet a fully self-contained distributable app.

Build it on macOS:

```bash
scripts/build_macos_app.sh
```

Launch it:

```bash
open "dist/On The Record.app"
```

The app appears as `OTR` in the menu bar. Use **Show On The Record** to open the companion window, save your OpenAI API key to Keychain, choose an output folder, pick `Both`, `System Only`, or `Microphone Only`, then start recording.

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
  --provider {openai,local}    Transcription backend. Default: openai
  -m, --model MODEL            OpenAI model. Default: gpt-4o-transcribe
  --diarize                    Enable speaker diarization. Default
  --no-diarize                 Disable speaker diarization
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

The output is `dist/on-the-record.exe`.

If a root `.env` exists during the build, it is bundled into the executable and those bundled values take precedence when the executable runs. Rebuild after changing embedded values, and treat the executable as containing those secrets.

## Windows Tray App

The Windows counterpart to the macOS menu bar app is a Python system tray app (`on-the-record-tray`). It shows a tray icon with **Start Recording**, **Stop Recording**, **Settings…**, **List Devices**, **Open Last Transcript**, **Generate Study Document…**, and **Quit**. The recording engine runs in-process — no separate process or terminal window.

**Generate Study Document…** lets you pick an existing transcript and turn it into a Gemini study document on demand — a manual fallback for when the automatic post-recording step did not run. It also copies the note into Obsidian when a vault is configured in **Settings…**.

When you choose **Stop Recording**, capture stops within about a second; the menu item shows **Stopping…** and a notification confirms the command registered while the final chunk is transcribed. The app notifies you when a study document starts generating and after it is written, and surfaces a dialog if recording, study-document generation, or Obsidian export fails (so the message isn't lost behind later notifications).

API keys are stored in **Windows Credential Manager** (via `keyring`), and non-secret options (output folder, format, audio source, chunk size, diarization, study docs, Gemini model) are saved to `%APPDATA%\On The Record\settings.json`. Open **Settings…** to enter your OpenAI key (and optionally a Gemini key for study documents).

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

Supported commands currently include `ping`, `list_devices`, `start_recording`, `stop_recording`, and `shutdown`. Recording commands emit events such as `start_accepted`, `recording_started`, `transcription_started`, `segments_written`, `recording_finished`, and `recording_error`.

## Architecture

```text
platform audio capture
  -> N-second 16 kHz chunks
  -> silence detection
  -> in-memory WAV encoding
  -> OpenAI transcription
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
- `local_transcribe.py`: on-device Parakeet transcription and speaker labels (prototype)
- `study.py`: Gemini study-document generation
- `obsidian.py`: Obsidian export config and copy logic
- `writer.py`: `txt`, `md`, and `json` transcript writers
- `macos/OnTheRecordMenuBar`: Swift/AppKit menu bar app

## License

MIT
