"""Короткие голосовые реакции для Live. В момент паузы читаем только память."""

import asyncio
import os
from pathlib import Path
import random
import re
import tempfile
import time
import wave

import numpy as np

import config
import request_control
import tts


_PHRASES = {
    "Russian": {"ugu": "Угу.", "aga": "Ага.", "hmm": "М-м.", "listening": "Слушаю."},
    "Japanese": {"un": "うん。", "unun": "うんうん。", "hai": "はい。"},
}
_clips = {}
_prepare_task = None
_request = None
_last_answer = 0.0


def _voice():
    name = config.QWEN_SPEAKER if config.TTS_ENGINE == "qwen" else config.SILERO_SPEAKER
    return config.TTS_ENGINE, name


def _directory(voice):
    key = re.sub(r"[^a-zA-Z0-9_-]", "_", "-".join(voice))
    return Path(config.BASE_DIR) / "build" / "listening-v1" / key


def _soft_clip(pcm):
    """Удалить краевую тишину. Длинный дубль целиком пропускаем."""
    if not pcm or len(pcm) % 4:
        return b""
    samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, 2).astype(np.float32)
    peak = np.abs(samples).max()
    active = np.flatnonzero(np.abs(samples[:, 0]) > max(80, .025 * peak))
    if not len(active):
        return b""
    samples = samples[max(0, active[0] - 960):active[-1] + 1920]
    if not .18 * 48000 <= len(samples) <= .96 * 48000:
        return b""
    # Тише разговорной речи. Короткие фейды убирают щелчки на границах.
    samples *= min(1.4, 1050 / np.sqrt(np.mean(samples ** 2)), 24000 / peak)
    fade = np.linspace(0, 1, 240, dtype=np.float32)[:, None]
    samples[:240] *= fade
    samples[-240:] *= fade[::-1]
    return samples.astype("<i2").tobytes()


def _load(path):
    try:
        with wave.open(str(path), "rb") as f:
            if (f.getnchannels(), f.getframerate(), f.getsampwidth()) != (2, 48000, 2):
                return b""
            frames = f.getnframes()
            if .18 * 48000 <= frames <= .96 * 48000:
                pcm = f.readframes(frames)
                if len(pcm) == frames * 4:
                    return pcm
    except (EOFError, OSError, wave.Error):
        pass
    return b""


def _save(path, pcm):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
    try:
        with wave.open(str(name), "wb") as f:
            f.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
            f.writeframes(pcm)
        os.replace(name, path)
    finally:
        name.unlink(missing_ok=True)


def prioritize_answer():
    """Уступить синтезатор обычному ответу при первом заполнении кеша."""
    global _last_answer
    _last_answer = time.monotonic()
    if _request is not None:
        _request.cancel()


def schedule_preparation():
    global _prepare_task
    if not config.LIVE_BACKCHANNELS or not config.VOICE_FULL_DUPLEX:
        return
    if _prepare_task is not None and not _prepare_task.done():
        prioritize_answer()
        _prepare_task.cancel()
    _prepare_task = asyncio.create_task(prepare())


async def prepare():
    global _request
    voice = _voice()
    try:
        missing = []
        for language, phrases in _PHRASES.items():
            if voice[0] == "silero" and language != "Russian":
                continue
            bank = _clips.setdefault((voice, language), {})
            for key, text in phrases.items():
                if text in bank:
                    continue
                path = _directory(voice) / (key + ".wav")
                pcm = await asyncio.to_thread(_load, path)
                if pcm:
                    bank[text] = pcm
                else:
                    missing.append((bank, text, path))
        for bank, text, path in missing:
            for _ in range(2):
                if voice != _voice():
                    return
                while time.monotonic() - _last_answer < 2:
                    await asyncio.sleep(.5)
                _request = request_control.Request()
                token = request_control.current.set(_request)
                try:
                    raw = await asyncio.to_thread(tts.synthesize_listening, text)
                    request_control.check()
                except request_control.RequestCancelled:
                    continue
                finally:
                    request_control.current.reset(token)
                    _request = None
                if voice != _voice():
                    return
                pcm = _soft_clip(raw)
                if pcm:
                    bank[text] = pcm
                    await asyncio.to_thread(_save, path, pcm)
                    break
        count = sum(len(_clips.get((voice, lang), {})) for lang in _PHRASES)
        print(f"[live] Короткие реакции готовы, голос={voice[1]}, всего={count}")
    except Exception as exc:
        print(f"[live] Не удалось подготовить короткие реакции: {exc!r}")


def choose(language, previous):
    bank = _clips.get((_voice(), language))
    if not bank:
        return None
    labels = [text for text in bank if text != previous] or list(bank)
    text = random.choice(labels)
    return text, bank[text]
