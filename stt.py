"""STT-слой: faster-whisper, принимает аудио напрямую из памяти (numpy)."""

import re
import os
import threading
import atexit

import numpy as np
from faster_whisper import WhisperModel

import config

_lock = threading.Lock()
_model = None
_gpu = False
_wake = None
_wake_enabled = os.getenv("WAKE_PREFILTER", "0") == "1"


def _load(gpu):
    global _model, _gpu
    if gpu and os.name == "nt" and os.path.isdir(config.WHISPER_CUDA_LIB):
        if config.WHISPER_CUDA_LIB not in os.environ["PATH"].split(os.pathsep):
            os.environ["PATH"] = config.WHISPER_CUDA_LIB + os.pathsep + os.environ["PATH"]
    device = "cuda" if gpu else "cpu"
    _model = WhisperModel(config.WHISPER_MODEL_SIZE, device=device,
                          compute_type="float16" if gpu else "int8",
                          cpu_threads=config.WHISPER_CPU_THREADS)
    _gpu = gpu
    print(f"[stt] {config.WHISPER_MODEL_SIZE} {device} beam={config.WHISPER_BEAM_SIZE}")


def warmup():
    transcribe_pcm16(bytes(32000), warmup=True)

# "Заученные" галлюцинации: Whisper видел эти фразы (титры фильмов/роликов)
# тысячи раз в обучении и на тишине/шуме выдаёт их уверенно — no_speech_prob/
# avg_logprob такое не ловят (модель не "сомневается", она реально помнит
# именно этот текст). Список пополняется по мере того, что реально всплывает.
_HALLUCINATION_RE = re.compile(
    r"редактор субтитров|корректор [а-я]\.|субтитры создавал|"
    r"продолжение следует|подписывайтесь на канал",
    re.IGNORECASE,
)
# Одно и то же слово подряд 3+ раза — тоже типичный узор галлюцинации на
# шуме, а не то, что говорят вслух; compression_ratio не всегда успевает
# сработать на короткой фразе.
_REPEATED_WORD_RE = re.compile(r"\b(\w+)\b(?:\s+\1\b){2,}", re.IGNORECASE)


def transcribe_pcm16(pcm_bytes: bytes, *, warmup=False, require_wake_word: bool | None = None) -> str:
    """
    Принимает сырой PCM: mono, 16 kHz, 16-bit signed — ровно то,
    что накапливает VoiceSink. Никаких временных файлов.
    """
    if not pcm_bytes:
        return ""
    if require_wake_word is None:
        require_wake_word = config.REQUIRE_WAKE_WORD
    global _wake, _wake_enabled
    with _lock:
        if _wake_enabled and require_wake_word and not warmup and config.WAKE_WORD_RE:
            try:
                if _wake is None:
                    from wake_detector import WakeDetector
                    _wake = WakeDetector("build/asr-full", "build/asr-ru")
                    atexit.register(_wake.close)
                if not _wake.candidate(pcm_bytes, config.WAKE_WORD_RE):
                    return ""
            except Exception as exc:
                _wake_enabled = False
                print(f"[stt] Детектор отключён, перехожу на Whisper: {exc!r}")
                if _wake:
                    _wake.close()
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        try:
            if _model is None:
                _load(config.WHISPER_DEVICE in ("auto", "cuda"))
            return _decode(audio)
        except (RuntimeError, OSError, ValueError) as exc:
            if config.WHISPER_DEVICE != "auto" or (_model is not None and not _gpu):
                raise
            print(f"[stt] CUDA недоступна, повторяю на CPU: {exc}")
        _load(False)
        return _decode(audio)


def _decode(audio):
    # Буфер может содержать паузу внутри (две фразы, разделённые молчанием
    # короче SILENCE_LIMIT_SEC, склеиваются в одну — см. voice_sink.py). Без
    # vad_filter Whisper пытается озвучить и эту паузу, что даёт мусор на стыке.
    # condition_on_previous_text=False — иначе одна галлюцинация на тишине
    # затравливает следующий сегмент внутри того же вызова, и модель начинает
    # уверенно "договаривать" её же текст дальше.
    # word_timestamps + hallucination_silence_threshold — встроенный в саму
    # faster-whisper механизм именно под этот класс галлюцинаций: если
    # внутри куска есть подозрительно долгая тишина без слов, а модель
    # всё равно что-то "услышала" по бокам от неё — считает это признаком
    # галлюцинации и обрезает, а не просто доверяет тексту.
    segments, _ = _model.transcribe(
        audio,
        language="ru",
        beam_size=config.WHISPER_BEAM_SIZE,
        hotwords=config.WHISPER_HOTWORDS or None,
        vad_filter=True,
        condition_on_previous_text=False,
        word_timestamps=True,
        hallucination_silence_threshold=2.0,
    )
    parts = []
    for seg in segments:
        # webrtcvad на входе иногда пропускает фоновый шум/музыку как "речь"
        # (VAD различает только наличие звука, а не то, что это слова) — на
        # таком куске Whisper не столько ошибается, сколько галлюцинирует:
        # уверенно договаривает связный, но никем не произнесённый текст.
        # Признак именно этого случая, а не плохой дикции: модель сама
        # считает, что это скорее не речь (no_speech_prob), и одновременно
        # не уверена в буквах итогового текста (avg_logprob); либо текст
        # зациклился на повторе (compression_ratio) — оба паттерна типичны
        # для галлюцинаций Whisper на тишине/шуме, а не для реальной фразы.
        if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
            continue
        if seg.compression_ratio > 2.4:
            continue
        if _HALLUCINATION_RE.search(seg.text) or _REPEATED_WORD_RE.search(seg.text):
            continue
        parts.append(seg.text)
    return " ".join(parts).strip()
