"""Build a self-contained on-the-record folder with PyInstaller (macOS or Linux).

Produces ``dist/on-the-record/`` with the ``on-the-record`` executable and its
libraries. It is the command-line app, and ``on-the-record engine`` is also
the engine the macOS menu bar app bundles (``build_macos_app.sh
--bundle-engine``). Windows builds use ``build_windows_exe.py`` and
``build_windows_tray.py`` instead.

A folder (``--onedir``) rather than a single file starts in about a second
instead of unpacking ~150 MB on every run, and can be signed inside an app.

Unlike the Windows scripts, this never bundles ``.env``: release binaries must
not carry API keys.

Usage:
    uv sync --group build
    uv run python scripts/build_cli_bundle.py
"""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
ENTRYPOINT = SRC_DIR / "on_the_record" / "__main__.py"
NAME = "on-the-record"
OUTPUT_DIR = PROJECT_ROOT / "dist" / NAME

# PyObjC frameworks used by the ScreenCaptureKit backend (macos_audio.py).
MACOS_FRAMEWORKS = ("objc", "Foundation", "CoreMedia", "Quartz", "ScreenCaptureKit")


def pyinstaller_command(system: str) -> list[str]:
    """Return the PyInstaller command line for *system* ("Darwin" or "Linux")."""
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        NAME,
        "--paths",
        str(SRC_DIR),
        # Imported lazily, so name them explicitly.
        "--hidden-import",
        "on_the_record.audio",
        "--hidden-import",
        "on_the_record.local_transcribe",
        "--hidden-import",
        "on_the_record.app_engine",
        # On-device transcription: sherpa-onnx ships onnxruntime and its C API
        # inside the package. Models are downloaded at runtime, not bundled.
        "--collect-all",
        "sherpa_onnx",
        "--collect-submodules",
        "soundcard",
        "--collect-data",
        "soundcard",
        "--collect-binaries",
        "soundcard",
    ]
    if system == "Darwin":
        command += ["--hidden-import", "on_the_record.macos_audio"]
        for package in MACOS_FRAMEWORKS:
            command += ["--collect-all", package]
    command.append(str(ENTRYPOINT))
    return command


def main() -> int:
    system = platform.system()
    if system not in ("Darwin", "Linux"):
        print(
            "This script builds the macOS/Linux bundle. On Windows use "
            "scripts/build_windows_exe.py and scripts/build_windows_tray.py.",
            file=sys.stderr,
        )
        return 1
    if (PROJECT_ROOT / ".env").is_file():
        print("Note: .env is not bundled (release builds must not contain API keys).")

    subprocess.run(pyinstaller_command(system), cwd=PROJECT_ROOT, check=True)
    print(f"Built {OUTPUT_DIR / NAME}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
