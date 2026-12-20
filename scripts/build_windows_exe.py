"""Build a Windows executable for on-the-record with PyInstaller."""

from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
ENTRYPOINT = SRC_DIR / "on_the_record" / "__main__.py"
EXE_PATH = PROJECT_ROOT / "dist" / "on-the-record.exe"
ENV_FILE = PROJECT_ROOT / ".env"


def main() -> int:
    if platform.system() != "Windows":
        print(
            "This build script must be run on Windows to produce a Windows executable.",
            file=sys.stderr,
        )
        return 1

    env_data_args: list[str] = []
    if ENV_FILE.is_file():
        print("Bundling project .env into the executable.")
        env_data_args = ["--add-data", f"{ENV_FILE};."]

    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--name",
        "on-the-record",
        "--paths",
        str(SRC_DIR),
        "--hidden-import",
        "on_the_record.audio",
        # On-device transcription: sherpa-onnx ships its native libraries
        # (onnxruntime, sherpa-onnx C API) inside the package. Models are
        # downloaded at runtime, not bundled.
        "--hidden-import",
        "on_the_record.local_transcribe",
        "--collect-all",
        "sherpa_onnx",
        *env_data_args,
        "--collect-submodules",
        "soundcard",
        "--collect-data",
        "soundcard",
        "--collect-binaries",
        "soundcard",
        str(ENTRYPOINT),
    ]

    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    print(f"Built executable at {EXE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())