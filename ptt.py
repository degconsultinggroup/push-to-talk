"""Hold Right Shift, talk, release -> text is pasted into the focused text box.

Uses local ONNX speech-to-text (NVIDIA Parakeet TDT 0.6B v3 INT8 via onnx-asr)
with automatic language detection across 25 European languages (including English,
Russian, and German), tuned for low-latency CPU execution with zero GPU VRAM.
If the hotkey is used together with another key (normal capital letters),
the recording is discarded so regular typing is unaffected.

A mic icon in the system tray controls it. Settings live in settings.json next
to this file and reload automatically when saved.
"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import winsound
from dataclasses import dataclass
from datetime import datetime
from typing import Callable

import keyboard
import numpy as np
import onnx_asr
import onnxruntime as ort
import pyperclip
import pystray
import sounddevice as sd
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "model")
SETTINGS_PATH = os.path.join(HERE, "settings.json")
LOG_PATH = os.path.join(HERE, "ptt.log")
RATE = 16000
MUTEX_NAME = "Local\\PushToTalk_SingleInstance_Mutex"

DEFAULTS = {
    "enabled": True,
    "hotkey": "right shift",
    "microphone": None,  # None = Windows default input
    "beep": True,
    "trailing_space": True,
    "min_seconds": 0.35,  # shorter taps are ignored
    "max_seconds": 120.0,  # safety cap if key-up is ever missed
    "model": "nemo-parakeet-tdt-0.6b-v3",
    "quantization": "int8",
    "threads": 8,  # tuned for P-cores; 0 = ONNX Runtime default
    "replacements": {},  # "heard phrase": "what to paste instead", case-insensitive
}
HOTKEY_PRESETS = ["right shift", "right ctrl", "right alt", "f8", "f9", "scroll lock"]


def log(msg: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def setup_logging(log_path: str = LOG_PATH) -> None:
    """Redirect stdout/stderr to ptt.log when launched headless via pythonw."""
    if sys.stdout is None or sys.stderr is None:
        fh = open(log_path, "w", buffering=1, encoding="utf-8")
        sys.stdout = fh
        sys.stderr = fh


# ---------- settings ----------


def load_settings(path: str = SETTINGS_PATH, previous: dict | None = None) -> dict:
    s = dict(DEFAULTS)
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("settings.json root must be a JSON object")
        s.update(data)
    except FileNotFoundError:
        pass
    except (ValueError, OSError) as err:
        log(f"settings.json not loaded: {err}")
        return dict(previous) if previous is not None else s
    if not isinstance(s.get("replacements"), dict):
        s["replacements"] = {}
    return s


def save_settings(settings_dict: dict, path: str = SETTINGS_PATH) -> float:
    """Atomically write settings.json so the file watcher never reads partial JSON."""
    directory = os.path.dirname(os.path.abspath(path)) or "."
    fd, tmp_path = tempfile.mkstemp(prefix=".settings_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(settings_dict, f, indent=2)
            f.write("\n")
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
    return os.path.getmtime(path)


# ---------- text & STT helpers ----------


def apply_replacements(text: str, replacements: dict[str, str] | None) -> str:
    if not replacements:
        return text
    for heard, wanted in replacements.items():
        if not heard:
            continue
        text = re.sub(
            rf"(?<!\w){re.escape(heard)}(?!\w)",
            lambda _m, w=wanted: w,
            text,
            flags=re.IGNORECASE,
        )
    return text


def format_output(
    text: str,
    replacements: dict[str, str] | None = None,
    trailing_space: bool = True,
) -> str:
    cleaned = apply_replacements(text.strip(), replacements).strip()
    if not cleaned:
        return ""
    return cleaned + (" " if trailing_space else "")


def is_hotkey_event(event, hotkey: str) -> bool:
    key = (hotkey or "").lower()
    name = (getattr(event, "name", None) or "").lower()
    scan_code = getattr(event, "scan_code", None)
    return name == key or (key == "right shift" and scan_code == 54)


def build_session_options(threads: int = 8) -> ort.SessionOptions:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads and threads > 0:
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
    return so


def load_stt_model(
    model_name: str = DEFAULTS["model"],
    model_dir: str | None = MODEL_DIR,
    quantization: str | None = DEFAULTS["quantization"],
    threads: int = DEFAULTS["threads"],
    providers: list[str] | None = None,
):
    """Load and warm up the local ONNX ASR model."""
    t0 = time.perf_counter()
    so = build_session_options(threads)
    has_local_model = bool(
        model_dir
        and os.path.isdir(model_dir)
        and any(f.endswith(".onnx") for f in os.listdir(model_dir))
    )
    resolved_dir = model_dir if has_local_model else None
    model = onnx_asr.load_model(
        model_name,
        resolved_dir,
        quantization=quantization,
        sess_options=so,
        providers=providers or ["CPUExecutionProvider"],
    )
    model.recognize(np.zeros(RATE, dtype=np.float32), sample_rate=RATE)
    elapsed = time.perf_counter() - t0
    return model, elapsed


def send_ctrl_v() -> None:
    """Send Ctrl+V using layout-independent Win32 virtual keys (works on EN/RU/DE layouts)."""
    if os.name != "nt":
        keyboard.send("ctrl+v")
        return

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    VK_CONTROL = 0x11
    VK_V = 0x56
    ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", ctypes.c_uint16),
            ("wScan", ctypes.c_uint16),
            ("dwFlags", ctypes.c_uint32),
            ("time", ctypes.c_uint32),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("ki", KEYBDINPUT), ("_pad", ctypes.c_ubyte * 32)]

    class INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.c_uint32), ("u", _INPUT_UNION)]

    def _key(vk: int, flags: int = 0) -> INPUT:
        inp = INPUT()
        inp.type = INPUT_KEYBOARD
        inp.u.ki = KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
        return inp

    events = (INPUT * 4)(
        _key(VK_CONTROL, 0),
        _key(VK_V, 0),
        _key(VK_V, KEYEVENTF_KEYUP),
        _key(VK_CONTROL, KEYEVENTF_KEYUP),
    )
    sent = ctypes.windll.user32.SendInput(4, ctypes.byref(events), ctypes.sizeof(INPUT))
    if sent != 4:
        keyboard.send("ctrl+v")


def paste_text(
    text: str,
    copy_fn: Callable[[str], None] = pyperclip.copy,
    paste_get_fn: Callable[[], str] = pyperclip.paste,
    send_fn: Callable[[str], None] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> None:
    """Paste Unicode text into the focused control via clipboard, restoring prior text."""
    try:
        old = paste_get_fn()
    except Exception:
        old = None
    copy_fn(text)
    sleep_fn(0.03)
    if send_fn is not None:
        send_fn("ctrl+v")
    else:
        send_ctrl_v()
    sleep_fn(0.25)
    if old:
        try:
            copy_fn(old)
        except Exception:
            pass


# ---------- single-instance guard ----------


class SingleInstanceLock:
    """Windows named mutex preventing duplicate background PTT daemons."""

    ERROR_ALREADY_EXISTS = 183

    def __init__(self, name: str = MUTEX_NAME):
        self.name = name
        self._handle = None

    def acquire(self) -> bool:
        if os.name != "nt":
            return True
        kernel32 = ctypes.windll.kernel32
        kernel32.SetLastError(0)
        handle = kernel32.CreateMutexW(None, False, self.name)
        if not handle:
            return False
        err = kernel32.GetLastError()
        if err == self.ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        if self._handle:
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


# ---------- microphone & PortAudio recovery ----------


def _mme_hostapi_index() -> int:
    try:
        for idx, api in enumerate(sd.query_hostapis()):
            if "MME" in api.get("name", ""):
                return idx
    except Exception:
        pass
    return 0


def reinit_portaudio() -> None:
    """Refresh PortAudio's cached device list (handles boot delay & USB hot-plug)."""
    try:
        sd._terminate()
    except Exception:
        pass
    try:
        sd._initialize()
    except Exception as err:
        log(f"PortAudio reinit failed: {err}")


def input_devices() -> list[str]:
    """MME input devices (matching Windows' default API), minus the Sound Mapper alias."""
    try:
        hostapi = _mme_hostapi_index()
        return [
            d["name"]
            for d in sd.query_devices()
            if d["hostapi"] == hostapi
            and d["max_input_channels"] > 0
            and "Sound Mapper" not in d["name"]
        ]
    except Exception as err:
        log(f"Failed to enumerate input devices: {err}")
        return []


def device_index(name: str | None) -> int | None:
    if not name:
        return None
    try:
        hostapi = _mme_hostapi_index()
        for i, d in enumerate(sd.query_devices()):
            if d["hostapi"] == hostapi and d["max_input_channels"] > 0 and d["name"] == name:
                return i
    except Exception:
        pass
    return None


class AudioCapture:
    """Manages the PortAudio input stream with automatic boot/hot-plug recovery."""

    def __init__(self, target_rate: int = RATE, max_seconds: float = DEFAULTS["max_seconds"]):
        self.target_rate = target_rate
        self.max_seconds = max_seconds
        self.sample_rate = target_rate
        self.active_mic_name: str | None = None
        self.requested_mic: str | None = None
        self._stream: sd.InputStream | None = None
        self._stream_lock = threading.Lock()
        self._buf_lock = threading.Lock()
        self._recording = False
        self._chunks: list[np.ndarray] = []
        self._buffered_samples = 0

    @property
    def is_open(self) -> bool:
        with self._stream_lock:
            return self._stream is not None and bool(getattr(self._stream, "active", False))

    def _on_audio(self, indata, frames, _t, _status) -> None:
        with self._buf_lock:
            if not self._recording:
                return
            max_samples = int(self.max_seconds * self.sample_rate)
            if self._buffered_samples >= max_samples:
                return
            self._chunks.append(indata[:, 0].copy())
            self._buffered_samples += len(indata)

    def start_capture(self) -> None:
        with self._buf_lock:
            self._chunks = []
            self._buffered_samples = 0
            self._recording = True

    def stop_capture(self) -> tuple[np.ndarray | None, int]:
        with self._buf_lock:
            self._recording = False
            captured = self._chunks
            self._chunks = []
            self._buffered_samples = 0
            sr = self.sample_rate
        if not captured:
            return None, sr
        return np.concatenate(captured), sr

    def cancel_capture(self) -> None:
        with self._buf_lock:
            self._recording = False
            self._chunks = []
            self._buffered_samples = 0

    def close(self) -> None:
        with self._stream_lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._stream is not None:
            try:
                self._stream.stop()
            except Exception:
                pass
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.active_mic_name = None

    def _try_open_device(self, dev_idx: int | None) -> tuple[sd.InputStream, int, str]:
        """Open a stream on dev_idx, trying target_rate first then device native rate."""
        info = sd.query_devices(dev_idx, kind="input")
        dev_name = str(info["name"])
        candidate_rates = [self.target_rate]
        native_rate = int(round(info.get("default_samplerate", self.target_rate)))
        if native_rate > 0 and native_rate != self.target_rate:
            candidate_rates.append(native_rate)

        last_err: Exception | None = None
        for sr in candidate_rates:
            stream = None
            try:
                stream = sd.InputStream(
                    device=dev_idx,
                    samplerate=sr,
                    channels=1,
                    dtype="float32",
                    callback=self._on_audio,
                )
                stream.start()
                return stream, sr, dev_name
            except Exception as err:
                last_err = err
                if stream is not None:
                    try:
                        stream.close()
                    except Exception:
                        pass
        assert last_err is not None
        raise last_err

    def _attempt_open_candidates(self, preferred_mic: str | None) -> bool:
        candidates: list[tuple[str, int | None]] = []
        if preferred_mic:
            idx = device_index(preferred_mic)
            if idx is not None:
                candidates.append((f"configured '{preferred_mic}'", idx))
            else:
                log(f"Configured mic '{preferred_mic}' not currently listed; will try fallback.")
        candidates.append(("Windows default", None))

        # Also try any enumerated MME input device if default is reported as -1
        try:
            hostapi = _mme_hostapi_index()
            for i, d in enumerate(sd.query_devices()):
                if d["hostapi"] == hostapi and d["max_input_channels"] > 0 and "Sound Mapper" not in d["name"]:
                    if all(idx != i for _, idx in candidates):
                        candidates.append((f"available '{d['name']}'", i))
        except Exception:
            pass

        for label, idx in candidates:
            try:
                stream, sr, name = self._try_open_device(idx)
                self._stream = stream
                self.sample_rate = sr
                self.active_mic_name = name
                log(f"Audio stream opened on {label}: '{name}' ({sr} Hz).")
                return True
            except Exception as err:
                log(f"Could not open {label} mic: {err}")
        return False

    def open(
        self,
        preferred_mic: str | None = None,
        reinit_on_failure: bool = True,
        force_reinit: bool = False,
    ) -> bool:
        """Open audio input stream safely; never raises if no mic is available yet."""
        with self._stream_lock:
            self.requested_mic = preferred_mic
            self._close_unlocked()
            if force_reinit:
                reinit_portaudio()
            if self._attempt_open_candidates(preferred_mic):
                return True
            if reinit_on_failure and not force_reinit:
                log("Re-initializing PortAudio to refresh device list...")
                reinit_portaudio()
                if self._attempt_open_candidates(preferred_mic):
                    return True
            log("No working microphone available right now; will retry automatically.")
            return False


# ---------- core dictation controller ----------


@dataclass
class TranscriptionResult:
    raw_text: str
    output_text: str
    audio_seconds: float
    inference_ms: float
    pasted: bool


class DictationController:
    """Stateful push-to-talk controller decoupled from Win32 tray/keyboard hooks.

    Keeping hook handling non-blocking prevents Windows from silently removing
    the WH_KEYBOARD_LL hook, and serializing transcriptions prevents races.
    """

    def __init__(
        self,
        settings: dict,
        transcribe_fn: Callable[[np.ndarray, int], str],
        audio_capture: AudioCapture,
        paste_fn: Callable[[str], None] = paste_text,
        beep_fn: Callable[[], None] | None = None,
        state_cb: Callable[[str], None] | None = None,
        notify_cb: Callable[[str, str], None] | None = None,
        save_settings_cb: Callable[[dict], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.settings = settings
        self.transcribe_fn = transcribe_fn
        self.audio = audio_capture
        self.paste_fn = paste_fn
        self.beep_fn = beep_fn if beep_fn is not None else (lambda: winsound.Beep(800, 150))
        self.state_cb = state_cb or (lambda _s: None)
        self.notify_cb = notify_cb or (lambda _m, _t: None)
        self.save_settings_cb = save_settings_cb
        self.clock = clock

        self._lock = threading.Lock()
        self._recording = False
        self._cancelled = False
        self._capturing_hotkey = False
        self._started = 0.0
        self._stopped = threading.Event()
        self._work_q: queue.Queue[tuple[np.ndarray, int] | None] = queue.Queue()
        self._ui_q: queue.Queue[tuple[str, tuple] | None] = queue.Queue()
        self.last_result: TranscriptionResult | None = None

        self._worker = threading.Thread(target=self._transcribe_loop, name="ptt-worker", daemon=True)
        self._ui_worker = threading.Thread(target=self._ui_loop, name="ptt-ui", daemon=True)
        self._worker.start()
        self._ui_worker.start()

    def _emit_ui(self, action: str, *args) -> None:
        self._ui_q.put((action, args))

    def _ui_loop(self) -> None:
        while not self._stopped.is_set():
            item = self._ui_q.get()
            if item is None:
                self._ui_q.task_done()
                break
            action, args = item
            try:
                if action == "state":
                    self.state_cb(args[0])
                elif action == "beep":
                    self.beep_fn()
                elif action == "notify":
                    self.notify_cb(args[0], args[1])
                elif action == "save_hotkey":
                    if self.save_settings_cb:
                        self.save_settings_cb(self.settings)
                    self.state_cb("idle")
                    self.notify_cb(f"Hold {args[0]} to dictate.", "Push to Talk hotkey set")
                elif action == "recover_mic":
                    if self.audio.open(self.settings.get("microphone"), reinit_on_failure=True):
                        self.state_cb("idle")
                    else:
                        self.state_cb("no_mic")
            except Exception as err:
                log(f"UI action '{action}' error: {err}")
            finally:
                self._ui_q.task_done()

    def _transcribe_loop(self) -> None:
        while not self._stopped.is_set():
            item = self._work_q.get()
            if item is None:
                self._work_q.task_done()
                break
            audio, sr = item
            try:
                self.process_audio(audio, sr)
            except Exception as err:
                log(f"Transcription failed: {err}")
            finally:
                self._emit_ui("state", "idle" if self.audio.is_open else "no_mic")
                self._work_q.task_done()

    def process_audio(self, audio: np.ndarray, sample_rate: int = RATE) -> TranscriptionResult:
        """Run inference -> replacements -> paste on an audio array."""
        audio_f32 = np.asarray(audio, dtype=np.float32)
        if audio_f32.ndim > 1:
            audio_f32 = audio_f32[:, 0]
        audio_sec = len(audio_f32) / float(sample_rate) if sample_rate > 0 else 0.0

        t0 = time.perf_counter()
        raw = self.transcribe_fn(audio_f32, sample_rate)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        output = format_output(
            raw or "",
            replacements=self.settings.get("replacements"),
            trailing_space=bool(self.settings.get("trailing_space", True)),
        )
        pasted = False
        if output:
            self.paste_fn(output)
            pasted = True
            log(f"> [{audio_sec:.2f}s -> {infer_ms:.0f}ms] {output.rstrip()}")
        else:
            log(f"> [{audio_sec:.2f}s -> {infer_ms:.0f}ms] (no speech detected)")

        res = TranscriptionResult(
            raw_text=(raw or "").strip(),
            output_text=output,
            audio_seconds=audio_sec,
            inference_ms=infer_ms,
            pasted=pasted,
        )
        self.last_result = res
        return res

    def begin_hotkey_capture(self) -> None:
        with self._lock:
            self._capturing_hotkey = True
        self._emit_ui("notify", "Press the key you want to hold for dictation.", "Push to Talk")

    def on_key_event(self, event) -> None:
        """Ultra-fast, non-blocking keyboard hook handler."""
        with self._lock:
            if self._capturing_hotkey:
                if event.event_type == "down" and getattr(event, "name", None):
                    self._capturing_hotkey = False
                    key_name = event.name.lower()
                    self.settings["hotkey"] = key_name
                    self._emit_ui("save_hotkey", event.name.title())
                return

            if not self.settings.get("enabled", True):
                return

            hot = is_hotkey_event(event, self.settings.get("hotkey", DEFAULTS["hotkey"]))
            if hot and event.event_type == "down":
                if not self._recording:
                    if not self.audio.is_open:
                        self._emit_ui("recover_mic")
                        return
                    self.audio.max_seconds = float(self.settings.get("max_seconds", DEFAULTS["max_seconds"]))
                    self.audio.start_capture()
                    self._cancelled = False
                    self._started = self.clock()
                    self._recording = True
                    self._emit_ui("state", "recording")
            elif hot and event.event_type == "up":
                if not self._recording:
                    return
                self._recording = False
                dur = self.clock() - self._started
                min_sec = float(self.settings.get("min_seconds", DEFAULTS["min_seconds"]))
                if self._cancelled or dur < min_sec:
                    self.audio.cancel_capture()
                    self._emit_ui("state", "idle" if self.audio.is_open else "no_mic")
                    return
                audio, sr = self.audio.stop_capture()
                if audio is None or len(audio) == 0:
                    self._emit_ui("state", "idle" if self.audio.is_open else "no_mic")
                    return
                if self.settings.get("beep", True):
                    self._emit_ui("beep")
                self._emit_ui("state", "working")
                self._work_q.put((audio, sr))
            elif self._recording and event.event_type == "down":
                # Hotkey held with another key (e.g. Right Shift + letter) -> normal typing
                self._cancelled = True
                self.audio.cancel_capture()
                self._emit_ui("state", "idle" if self.audio.is_open else "no_mic")

    def wait_idle(self, timeout: float = 10.0) -> bool:
        """Wait until all queued transcriptions and UI callbacks complete."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._work_q.unfinished_tasks == 0 and self._ui_q.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self._work_q.unfinished_tasks == 0 and self._ui_q.unfinished_tasks == 0

    def shutdown(self) -> None:
        self._stopped.set()
        self._work_q.put(None)
        self._ui_q.put(None)


# ---------- tray UI & application runner ----------


def mic_image(color: tuple[int, int, int, int]) -> Image.Image:
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((22, 6, 42, 40), radius=10, fill=color)
    d.arc((14, 18, 50, 48), start=0, end=180, fill=color, width=4)
    d.line((32, 48, 32, 56), fill=color, width=4)
    d.line((22, 57, 42, 57), fill=color, width=4)
    return img


ICONS = {
    "idle": mic_image((235, 235, 235, 255)),
    "recording": mic_image((235, 64, 52, 255)),
    "working": mic_image((245, 166, 35, 255)),
    "off": mic_image((120, 120, 120, 255)),
    "loading": mic_image((120, 120, 120, 255)),
    "no_mic": mic_image((220, 120, 40, 255)),
    "error": mic_image((180, 40, 40, 255)),
}
TIPS = {
    "idle": "Push to Talk - hold {key}",
    "recording": "Push to Talk - listening...",
    "working": "Push to Talk - transcribing...",
    "off": "Push to Talk - off",
    "loading": "Push to Talk - loading model...",
    "no_mic": "Push to Talk - no microphone (retrying...)",
    "error": "Push to Talk - startup error (see ptt.log)",
}


class TrayApp:
    def __init__(self, settings_path: str = SETTINGS_PATH, model_dir: str = MODEL_DIR):
        self.settings_path = settings_path
        self.model_dir = model_dir
        self.settings = load_settings(settings_path)
        if not os.path.exists(settings_path):
            self.settings_mtime = save_settings(self.settings, settings_path)
        else:
            self.settings_mtime = os.path.getmtime(settings_path)
        self.audio = AudioCapture(
            target_rate=RATE,
            max_seconds=float(self.settings.get("max_seconds", DEFAULTS["max_seconds"])),
        )
        self.controller: DictationController | None = None
        self.icon: pystray.Icon | None = None
        self.instance_lock = SingleInstanceLock()
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()

    def set_state(self, state: str) -> None:
        if state == "idle" and not self.settings.get("enabled", True):
            state = "off"
        elif state == "idle" and not self.audio.is_open:
            state = "no_mic"
        with self._state_lock:
            if self.icon:
                self.icon.icon = ICONS.get(state, ICONS["idle"])
                key_label = str(self.settings.get("hotkey", DEFAULTS["hotkey"])).title()
                self.icon.title = TIPS.get(state, TIPS["idle"]).format(key=key_label)

    def _save_and_track(self, settings_dict: dict | None = None) -> None:
        target = settings_dict if settings_dict is not None else self.settings
        self.settings_mtime = save_settings(target, self.settings_path)

    def refresh(self) -> None:
        self.set_state("idle")
        if self.icon:
            try:
                self.icon.update_menu()
            except Exception:
                pass

    def _toggle(self, key: str):
        def action(_icon, _item):
            self.settings[key] = not self.settings[key]
            self._save_and_track()
            self.refresh()

        return action

    def _choose(self, key: str, value):
        def action(_icon, _item):
            self.settings[key] = value
            self._save_and_track()
            if key == "microphone":
                self.audio.open(value, reinit_on_failure=True)
            self.refresh()

        return action

    def _record_hotkey(self, _icon, _item) -> None:
        if self.controller:
            self.controller.begin_hotkey_capture()

    def _reconnect_mic(self, _icon, _item) -> None:
        self.audio.open(self.settings.get("microphone"), reinit_on_failure=True, force_reinit=True)
        self.refresh()

    def _restart(self, _icon, _item) -> None:
        log("Restarting Push to Talk...")
        self._stop_event.set()
        if self.controller:
            self.controller.shutdown()
        self.audio.close()
        self.instance_lock.release()
        subprocess.Popen([sys.executable, os.path.abspath(__file__)], cwd=HERE)
        self._quit(_icon, _item)

    def _quit(self, _icon, _item) -> None:
        self._stop_event.set()
        if self.controller:
            self.controller.shutdown()
        self.audio.close()
        self.instance_lock.release()
        if self.icon:
            try:
                self.icon.stop()
            except Exception:
                pass
        os._exit(0)

    def _hotkey_items(self):
        cur = self.settings.get("hotkey", DEFAULTS["hotkey"])
        keys = HOTKEY_PRESETS + ([cur] if cur not in HOTKEY_PRESETS else [])
        for k in keys:
            yield pystray.MenuItem(
                k.title(),
                self._choose("hotkey", k),
                radio=True,
                checked=lambda _i, k=k: self.settings.get("hotkey") == k,
            )
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Record new hotkey...", self._record_hotkey)

    def _mic_items(self):
        yield pystray.MenuItem(
            "Windows default",
            self._choose("microphone", None),
            radio=True,
            checked=lambda _i: self.settings.get("microphone") is None,
        )
        for name in input_devices():
            yield pystray.MenuItem(
                name,
                self._choose("microphone", name),
                radio=True,
                checked=lambda _i, n=name: self.settings.get("microphone") == n,
            )
        yield pystray.Menu.SEPARATOR
        yield pystray.MenuItem("Refresh / Reconnect microphone", self._reconnect_mic)

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem("Enabled", self._toggle("enabled"), checked=lambda _i: self.settings["enabled"]),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Hotkey", pystray.Menu(self._hotkey_items)),
            pystray.MenuItem("Microphone", pystray.Menu(self._mic_items)),
            pystray.MenuItem("Beep when done", self._toggle("beep"), checked=lambda _i: self.settings["beep"]),
            pystray.MenuItem(
                "Add space after text",
                self._toggle("trailing_space"),
                checked=lambda _i: self.settings["trailing_space"],
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "Edit settings / word fixes...",
                lambda *_: subprocess.Popen(["notepad.exe", self.settings_path]),
            ),
            pystray.MenuItem("Open log", lambda *_: os.startfile(LOG_PATH)),
            pystray.MenuItem("Restart", self._restart),
            pystray.MenuItem("Quit", self._quit),
        )

    def _monitor_loop(self) -> None:
        """Watch settings.json for hand edits AND recover audio stream on boot/hot-plug."""
        mic_retry_interval = 3.0
        last_mic_retry = 0.0
        while not self._stop_event.is_set():
            time.sleep(1.0)
            # 1. Reload settings.json if edited externally
            try:
                mtime = os.path.getmtime(self.settings_path)
            except OSError:
                mtime = self.settings_mtime

            if mtime != self.settings_mtime:
                self.settings_mtime = mtime
                prev_mic = self.settings.get("microphone")
                new_settings = load_settings(self.settings_path, self.settings)
                self.settings.clear()
                self.settings.update(new_settings)
                log("Settings reloaded.")
                if self.settings.get("microphone") != prev_mic:
                    self.audio.open(self.settings.get("microphone"), reinit_on_failure=True)
                self.refresh()

            # 2. Auto-recover microphone if disconnected, asleep, or not ready at boot
            now = time.monotonic()
            if not self.audio.is_open and (now - last_mic_retry) >= mic_retry_interval:
                last_mic_retry = now
                if self.audio.open(self.settings.get("microphone"), reinit_on_failure=True):
                    self.refresh()
                else:
                    self.set_state("no_mic")

    def _setup(self, tray: pystray.Icon) -> None:
        tray.visible = True
        self.set_state("loading")
        try:
            model_name = self.settings.get("model", DEFAULTS["model"])
            quant = self.settings.get("quantization", DEFAULTS["quantization"])
            threads = int(self.settings.get("threads", DEFAULTS["threads"]))
            log(f"Loading STT model '{model_name}' (quantization={quant}, threads={threads})...")
            model, load_s = load_stt_model(
                model_name=model_name,
                model_dir=self.model_dir,
                quantization=quant,
                threads=threads,
            )
            log(f"Model loaded and warmed up in {load_s:.2f}s.")

            mic_ok = self.audio.open(self.settings.get("microphone"), reinit_on_failure=True)

            self.controller = DictationController(
                settings=self.settings,
                transcribe_fn=lambda audio, sr: model.recognize(audio, sample_rate=sr),
                audio_capture=self.audio,
                paste_fn=paste_text,
                state_cb=self.set_state,
                notify_cb=lambda msg, title: tray.notify(msg, title),
                save_settings_cb=self._save_and_track,
            )
            keyboard.hook(self.controller.on_key_event)
            threading.Thread(target=self._monitor_loop, name="ptt-monitor", daemon=True).start()
            self.refresh()
            if mic_ok:
                log(
                    f"Ready. Hold {self.settings['hotkey'].title()} to dictate "
                    f"(mic: '{self.audio.active_mic_name}')."
                )
            else:
                log(
                    f"Keyboard hook active (hold {self.settings['hotkey'].title()}), "
                    "waiting for a microphone to become available..."
                )
        except Exception as err:
            import traceback

            log(f"Fatal startup error: {err}\n{traceback.format_exc()}")
            self.set_state("error")

    def run(self) -> None:
        if not self.instance_lock.acquire():
            return
        setup_logging()
        self.icon = pystray.Icon("push-to-talk", ICONS["loading"], TIPS["loading"], self._build_menu())
        self.icon.run(setup=self._setup)


def main() -> None:
    app = TrayApp()
    app.run()


if __name__ == "__main__":
    main()
