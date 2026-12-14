"""End-to-end test suite for the Push-to-Talk application.

Run with one command:
    .\\.venv\\Scripts\\python.exe -m pytest -v
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest
import sounddevice as sd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ptt


# ---------- speech synthesis & metrics helpers ----------


FIXTURES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")


def load_wav_file(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def synthesize_speech_wav(text: str, out_path: str, sample_rate: int = 16000) -> tuple[np.ndarray, int]:
    """Synthesize real English speech via Windows built-in SAPI TTS and load as float32."""
    escaped = text.replace('"', '`"')
    ps_script = "; ".join(
        [
            "Add-Type -AssemblyName System.Speech",
            "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo("
            f"{sample_rate}, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
            "[System.Speech.AudioFormat.AudioChannel]::Mono)",
            "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
            f'$synth.SetOutputToWaveFile("{out_path}", $fmt)',
            f'$synth.Speak("{escaped}")',
            "$synth.Dispose()",
        ]
    )
    subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_script],
        check=True,
        capture_output=True,
        text=True,
    )
    with wave.open(out_path, "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr


def word_error_rate(reference: str, hypothesis: str) -> float:
    norm = lambda s: re.sub(r"[^\w\s]", "", s.lower().replace("-", " ")).split()
    ref, hyp = norm(reference), norm(hypothesis)
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / max(1, len(ref))


def add_gaussian_noise(audio: np.ndarray, snr_db: float = 12.0, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    sig_power = float(np.mean(audio ** 2)) + 1e-12
    noise_power = sig_power / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_power), size=audio.shape).astype(np.float32)
    return np.clip(audio + noise, -1.0, 1.0)


class StubAudioCapture(ptt.AudioCapture):
    """AudioCapture subclass that reports open without opening a hardware device."""

    def __init__(self, sample_rate: int = ptt.RATE, max_seconds: float = 120.0):
        super().__init__(target_rate=sample_rate, max_seconds=max_seconds)
        self.sample_rate = sample_rate
        self._fake_open = True

    @property
    def is_open(self) -> bool:
        return self._fake_open

    def feed_audio(self, audio: np.ndarray, block_size: int = 1024) -> None:
        """Simulate PortAudio callback frames arriving while recording."""
        for start in range(0, len(audio), block_size):
            block = audio[start : start + block_size].reshape(-1, 1)
            self._on_audio(block, len(block), None, None)


# ---------- fixtures ----------


@pytest.fixture(scope="session")
def loaded_model():
    cfg = ptt.load_settings(ptt.SETTINGS_PATH)
    model, load_s = ptt.load_stt_model(
        model_name=cfg["model"],
        model_dir=ptt.MODEL_DIR,
        quantization=cfg["quantization"],
        threads=int(cfg["threads"]),
    )
    assert load_s < 15.0, f"Model took too long to load: {load_s:.2f}s"
    return model


@pytest.fixture(scope="session")
def speech_clips(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e_speech")
    phrases = {
        "pangram": "The quick brown fox jumps over the lazy dog near the river bank.",
        "tech": "Fix the voice dictation app, audit the local speech to text model, and verify the end to end test suite passes.",
        "short": "Open settings and restart.",
        "replacement": "Deploy the hyper alpha service to production today.",
    }
    clips = {}
    for key, text in phrases.items():
        audio, sr = synthesize_speech_wav(text, str(base / f"{key}.wav"), sample_rate=16000)
        clips[key] = (text, audio, sr)
    # Also synthesize a 48 kHz clip to verify sample-rate resampling end-to-end
    audio_48k, sr_48k = synthesize_speech_wav(
        phrases["short"], str(base / "short_48k.wav"), sample_rate=48000
    )
    clips["short_48k"] = (phrases["short"], audio_48k, sr_48k)

    # Native Russian and German speech fixtures (16 kHz mono WAV) for auto language detection
    ru_audio, ru_sr = load_wav_file(os.path.join(FIXTURES_DIR, "ru_sample.wav"))
    clips["russian"] = (
        "Привет, как дела? Сегодня отличная погода для работы над проектом.",
        ru_audio,
        ru_sr,
    )
    de_audio, de_sr = load_wav_file(os.path.join(FIXTURES_DIR, "de_sample.wav"))
    clips["german"] = (
        "Guten Tag, wie geht es dir? Heute ist das Wetter sehr schön in München.",
        de_audio,
        de_sr,
    )
    return clips


# ---------- 1. Model accuracy & latency E2E tests ----------


@pytest.mark.parametrize("clip_key", ["pangram", "tech", "short", "short_48k", "russian", "german"])
def test_e2e_stt_accuracy_and_latency(loaded_model, speech_clips, clip_key):
    expected, audio, sr = speech_clips[clip_key]
    pasted: list[str] = []
    settings = dict(ptt.DEFAULTS, trailing_space=False)
    capture = StubAudioCapture(sample_rate=sr)
    controller = ptt.DictationController(
        settings=settings,
        transcribe_fn=lambda a, s: loaded_model.recognize(a, sample_rate=s),
        audio_capture=capture,
        paste_fn=pasted.append,
        beep_fn=lambda: None,
    )
    try:
        result = controller.process_audio(audio, sample_rate=sr)
    finally:
        controller.shutdown()

    wer = word_error_rate(expected, result.output_text)
    rtf = (result.inference_ms / 1000.0) / result.audio_seconds

    assert result.pasted is True
    assert pasted == [result.output_text]
    assert wer <= 0.10, f"[{clip_key}] WER too high ({wer:.2%}): got {result.output_text!r}"
    assert result.inference_ms < 1000.0, f"[{clip_key}] Latency too high: {result.inference_ms:.1f}ms"
    assert rtf < 0.20, f"[{clip_key}] RTF too high: {rtf:.3f}x"


def test_e2e_multilingual_auto_switching_and_unicode_paste(loaded_model, speech_clips):
    """Switch seamlessly English -> Russian -> German in one session with zero config changes."""
    clipboard_state = {"text": "keep-me"}
    pasted: list[str] = []

    def dry_run_paste(text: str) -> None:
        ptt.paste_text(
            text,
            copy_fn=lambda v: clipboard_state.__setitem__("text", v),
            paste_get_fn=lambda: clipboard_state["text"],
            send_fn=lambda _k: pasted.append(clipboard_state["text"]),
            sleep_fn=lambda _s: None,
        )

    controller = ptt.DictationController(
        settings=dict(
            ptt.DEFAULTS,
            trailing_space=False,
            replacements={"München": "Munich"},
        ),
        transcribe_fn=lambda a, s: loaded_model.recognize(a, sample_rate=s),
        audio_capture=StubAudioCapture(),
        paste_fn=dry_run_paste,
        beep_fn=lambda: None,
    )
    try:
        for key in ("short", "russian", "german"):
            _, audio, sr = speech_clips[key]
            res = controller.process_audio(audio, sample_rate=sr)
            assert res.pasted is True
    finally:
        controller.shutdown()

    assert len(pasted) == 3
    # English output (Latin)
    assert "settings" in pasted[0].lower()
    # Russian output (Cyrillic auto-detected)
    assert any("\u0400" <= ch <= "\u04ff" for ch in pasted[1]), f"Expected Cyrillic, got {pasted[1]!r}"
    assert "привет" in pasted[1].lower()
    # German output (umlauts auto-detected + Unicode replacement applied)
    assert "guten tag" in pasted[2].lower()
    assert "schön" in pasted[2].lower()
    assert "Munich" in pasted[2]
    assert clipboard_state["text"] == "keep-me"


def test_e2e_noisy_speech_robustness(loaded_model, speech_clips):
    expected, clean_audio, sr = speech_clips["tech"]
    noisy_audio = add_gaussian_noise(clean_audio, snr_db=12.0)

    pasted: list[str] = []
    controller = ptt.DictationController(
        settings=dict(ptt.DEFAULTS, trailing_space=False),
        transcribe_fn=lambda a, s: loaded_model.recognize(a, sample_rate=s),
        audio_capture=StubAudioCapture(sample_rate=sr),
        paste_fn=pasted.append,
        beep_fn=lambda: None,
    )
    try:
        result = controller.process_audio(noisy_audio, sample_rate=sr)
    finally:
        controller.shutdown()

    wer = word_error_rate(expected, result.output_text)
    assert wer <= 0.10, f"Noisy 12dB WER too high ({wer:.2%}): got {result.output_text!r}"
    assert result.inference_ms < 1000.0


def test_e2e_silence_does_not_paste(loaded_model):
    pasted: list[str] = []
    controller = ptt.DictationController(
        settings=dict(ptt.DEFAULTS),
        transcribe_fn=lambda a, s: loaded_model.recognize(a, sample_rate=s),
        audio_capture=StubAudioCapture(),
        paste_fn=pasted.append,
        beep_fn=lambda: None,
    )
    try:
        result = controller.process_audio(np.zeros(ptt.RATE, dtype=np.float32), sample_rate=ptt.RATE)
    finally:
        controller.shutdown()

    assert result.output_text == ""
    assert result.pasted is False
    assert pasted == []


# ---------- 2. Full push-to-talk hotkey -> capture -> infer -> paste E2E ----------


def test_e2e_hotkey_pipeline_with_replacements_and_dry_run_paste(loaded_model, speech_clips):
    _, audio, sr = speech_clips["replacement"]
    capture = StubAudioCapture(sample_rate=sr)

    now = [100.0]
    states: list[str] = []
    beeps: list[bool] = []
    clipboard_state = {"text": "previous clipboard content"}
    sent_keys: list[str] = []

    def dry_run_paste(text: str) -> None:
        ptt.paste_text(
            text,
            copy_fn=lambda v: clipboard_state.__setitem__("text", v),
            paste_get_fn=lambda: clipboard_state["text"],
            send_fn=lambda k: sent_keys.append(f"{k}:{clipboard_state['text']}"),
            sleep_fn=lambda _s: None,
        )

    settings = dict(
        ptt.DEFAULTS,
        hotkey="right shift",
        trailing_space=True,
        beep=True,
        replacements={"hyper alpha": "HyperAlpha-v2"},
    )
    controller = ptt.DictationController(
        settings=settings,
        transcribe_fn=lambda a, s: loaded_model.recognize(a, sample_rate=s),
        audio_capture=capture,
        paste_fn=dry_run_paste,
        beep_fn=lambda: beeps.append(True),
        state_cb=states.append,
        clock=lambda: now[0],
    )
    try:
        # Hold Right Shift (including Windows scan_code=54 with generic 'shift' name)
        controller.on_key_event(SimpleNamespace(event_type="down", name="shift", scan_code=54))
        # Repeat down events while held must be ignored
        controller.on_key_event(SimpleNamespace(event_type="down", name="right shift", scan_code=54))
        # Audio arrives from PortAudio callback
        capture.feed_audio(audio)
        now[0] += len(audio) / sr
        # Release Right Shift
        controller.on_key_event(SimpleNamespace(event_type="up", name="right shift", scan_code=54))

        assert controller.wait_idle(timeout=10.0), "Controller worker did not finish in time"
    finally:
        controller.shutdown()

    assert len(beeps) == 1
    assert len(sent_keys) == 1
    assert sent_keys[0].startswith("ctrl+v:")
    pasted_payload = sent_keys[0].split("ctrl+v:", 1)[1]
    assert "HyperAlpha-v2" in pasted_payload
    assert pasted_payload.endswith(" ")
    # Clipboard must be restored to what user had before dictating
    assert clipboard_state["text"] == "previous clipboard content"
    assert states[0] == "recording"
    assert "working" in states
    assert states[-1] == "idle"


def test_e2e_typing_cancellation_and_short_tap(speech_clips):
    _, audio, sr = speech_clips["short"]
    capture = StubAudioCapture(sample_rate=sr)
    now = [10.0]
    infer_calls: list[int] = []
    pasted: list[str] = []

    controller = ptt.DictationController(
        settings=dict(ptt.DEFAULTS, min_seconds=0.35),
        transcribe_fn=lambda a, s: (infer_calls.append(len(a)), "should not happen")[1],
        audio_capture=capture,
        paste_fn=pasted.append,
        beep_fn=lambda: None,
        clock=lambda: now[0],
    )
    try:
        # Case A: Right Shift + 'a' (normal capital letter typing) -> cancelled
        controller.on_key_event(SimpleNamespace(event_type="down", name="right shift", scan_code=54))
        capture.feed_audio(audio)
        controller.on_key_event(SimpleNamespace(event_type="down", name="a", scan_code=30))
        now[0] += 1.0
        controller.on_key_event(SimpleNamespace(event_type="up", name="right shift", scan_code=54))

        # Case B: Quick tap shorter than min_seconds -> ignored
        controller.on_key_event(SimpleNamespace(event_type="down", name="right shift", scan_code=54))
        capture.feed_audio(audio[:1600])
        now[0] += 0.10
        controller.on_key_event(SimpleNamespace(event_type="up", name="right shift", scan_code=54))

        assert controller.wait_idle(timeout=3.0)
    finally:
        controller.shutdown()

    assert infer_calls == []
    assert pasted == []


def test_e2e_disabled_and_hotkey_capture():
    capture = StubAudioCapture()
    saved: list[dict] = []
    notifications: list[tuple[str, str]] = []
    settings = dict(ptt.DEFAULTS, enabled=False, hotkey="right shift")
    controller = ptt.DictationController(
        settings=settings,
        transcribe_fn=lambda _a, _s: "ignored",
        audio_capture=capture,
        paste_fn=lambda _t: None,
        beep_fn=lambda: None,
        notify_cb=lambda m, t: notifications.append((m, t)),
        save_settings_cb=lambda d: saved.append(dict(d)),
    )
    try:
        # While disabled, hotkey down does not start recording
        controller.on_key_event(SimpleNamespace(event_type="down", name="right shift", scan_code=54))
        assert capture._recording is False

        # Capturing a new hotkey updates settings and persists them
        controller.begin_hotkey_capture()
        controller.on_key_event(SimpleNamespace(event_type="down", name="f9", scan_code=67))
        assert controller.wait_idle(timeout=3.0)
    finally:
        controller.shutdown()

    assert settings["hotkey"] == "f9"
    assert len(saved) == 1
    assert saved[0]["hotkey"] == "f9"
    assert any("F9" in msg for msg, _ in notifications)


def test_audio_capture_max_seconds_cap():
    cap = StubAudioCapture(sample_rate=16000, max_seconds=1.0)
    cap.start_capture()
    cap.feed_audio(np.ones(16000 * 3, dtype=np.float32), block_size=1024)
    audio, sr = cap.stop_capture()
    assert sr == 16000
    assert audio is not None
    assert len(audio) <= 16000 + 1024


# ---------- 3. Regression tests for the startup crash & recovery ----------


def test_audio_open_recovers_gracefully_from_portaudio_device_minus_one(monkeypatch):
    """Regression test for the exact boot crash in ptt.log:
    sounddevice.PortAudioError: Error querying device -1.
    """
    reinit_calls = []

    def fail_query(*_args, **_kwargs):
        raise sd.PortAudioError("Error querying device -1")

    monkeypatch.setattr(sd, "query_devices", fail_query)
    monkeypatch.setattr(ptt, "reinit_portaudio", lambda: reinit_calls.append(True))

    cap = ptt.AudioCapture()
    opened = cap.open("USB Microphone", reinit_on_failure=True)

    assert opened is False
    assert cap.is_open is False
    assert len(reinit_calls) == 1


def test_live_audio_capture_open_and_close():
    """Verify real Windows audio input stream opens and closes cleanly on this desktop."""
    devices = ptt.input_devices()
    if not devices:
        pytest.skip("No MME input devices present on this host")
    cfg = ptt.load_settings(ptt.SETTINGS_PATH)
    cap = ptt.AudioCapture()
    try:
        assert cap.open(cfg.get("microphone"), reinit_on_failure=True) is True
        assert cap.is_open is True
        assert cap.active_mic_name is not None
    finally:
        cap.close()
        assert cap.is_open is False


# ---------- 4. Settings & single-instance guard tests ----------


def test_settings_atomic_save_and_corrupt_fallback(tmp_path):
    path = str(tmp_path / "settings.json")
    original = dict(ptt.DEFAULTS, hotkey="f8", replacements={"foo": "bar"})
    ptt.save_settings(original, path)
    loaded = ptt.load_settings(path)
    assert loaded["hotkey"] == "f8"
    assert loaded["replacements"] == {"foo": "bar"}

    # Simulate half-written corrupt JSON -> must keep previous valid settings
    with open(path, "w", encoding="utf-8") as f:
        f.write("{broken json")
    recovered = ptt.load_settings(path, previous=loaded)
    assert recovered["hotkey"] == "f8"
    assert recovered["replacements"] == {"foo": "bar"}


def test_single_instance_mutex():
    name = f"Local\\PushToTalk_TestMutex_{os.getpid()}"
    lock1 = ptt.SingleInstanceLock(name)
    lock2 = ptt.SingleInstanceLock(name)
    try:
        assert lock1.acquire() is True
        assert lock2.acquire() is False
    finally:
        lock1.release()
    try:
        assert lock2.acquire() is True
    finally:
        lock2.release()
