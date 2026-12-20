## Downloads

| Platform | File | What it is |
| --- | --- | --- |
| Windows 10/11 (x64) | `OnTheRecord-Setup-{{VERSION}}.exe` | Tray app installer |
| Windows 10/11 (x64) | `on-the-record-{{VERSION}}-windows-x64.exe` | Command-line app |
| macOS 13+ (Apple Silicon) | `OnTheRecord-{{VERSION}}-macos-arm64.zip` | Menu bar app |
| macOS 13+ (Intel) | `OnTheRecord-{{VERSION}}-macos-x86_64.zip` | Menu bar app |
| macOS 13+ | `on-the-record-{{VERSION}}-macos-<arm64 or x86_64>.tar.gz` | Command-line app |
| Linux x86_64 | `on-the-record-{{VERSION}}-linux-x86_64.tar.gz` | Command-line app (glibc 2.35+, PulseAudio or PipeWire) |

Transcription runs on your own computer by default, with no API key. The first recording downloads the speech model (about 530 MB). OpenAI transcription is still available: choose it in Settings, or pass `--provider openai`.

## Installing

**Windows:** run the installer. The app is not code-signed, so SmartScreen may warn you: choose **More info**, then **Run anyway**.

**macOS:** unzip and move **On The Record** to Applications. The app is not notarized by Apple, so macOS blocks the first launch: open **System Settings → Privacy & Security** and click **Open Anyway**, or run `xattr -dr com.apple.quarantine "/Applications/On The Record.app"`. Allow Screen Recording (for system audio) and Microphone when asked.

**Linux:**

```bash
tar -xzf on-the-record-{{VERSION}}-linux-x86_64.tar.gz
./on-the-record/on-the-record test-transcription   # downloads the model and checks it works
./on-the-record/on-the-record start
```

Check your downloads against `SHA256SUMS.txt`.
