# push-to-talk

Local Windows push-to-talk speech-to-text utility. Hold **Right Shift**, speak, and release to paste transcribed text into the focused input.

## Features

- **Local & fast**: Runs NVIDIA Parakeet TDT 0.6B v3 INT8 (`nemo-parakeet-tdt-0.6b-v3` via `onnx-asr` / ONNX Runtime) on CPU with zero GPU VRAM (~80–200 ms per utterance).
- **Automatic multilingual detection**: Supports 25 European languages (including English, Russian, and German) with no manual language switching.
- **Layout-independent paste**: Uses Win32 `SendInput` (`VK_CONTROL` + `VK_V`) so Unicode text (Cyrillic, German umlauts, etc.) pastes reliably on any active Windows keyboard layout and restores the previous clipboard.
- **Safe typing**: Holding the hotkey together with another key (e.g. Right Shift + letter) cancels capture automatically; short taps below `min_seconds` are ignored.
- **Resilient tray service**: System tray controls, live-reloaded `settings.json`, single-instance guard, and automatic PortAudio recovery if a microphone isn't ready at login or is replugged.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

On first run, `ptt.py` creates `settings.json` with defaults (see `settings.example.json`) and automatically downloads the ONNX model via Hugging Face Hub if `model/` is not populated locally.

## Running

```powershell
.\.venv\Scripts\pythonw.exe ptt.py
```

To run at Windows login, create a shortcut in `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup` targeting `.venv\Scripts\pythonw.exe` with argument `"<repo>\ptt.py"`.

If launching from a short-lived shell or automation tool, avoid direct `Start-Process pythonw.exe` (Windows Job Objects may kill child processes when the shell exits) — launch a shortcut via Explorer instead:

```powershell
explorer.exe ".\Start Push to Talk.lnk"
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
