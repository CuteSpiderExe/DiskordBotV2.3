"""Приём голоса из Discord: VAD, накопление фраз, запуск обработки.

Написано под ветку py-cord fix/voice-rec-2:
- метод write() обязан быть помечен @Filters.container
  (иначе AttributeError: '__sink_listeners__');
- user приходит как discord.Object (у него есть .id);
- data — объект VoiceData, сырой PCM лежит в data.pcm (fallback: data.data).
"""

import asyncio
import audioop
import time
import threading
from collections import defaultdict, deque

import discord
import webrtcvad
from discord.sinks import Filters

import config


class VoiceSink(discord.sinks.Sink):
    def __init__(self, loop: asyncio.AbstractEventLoop, on_utterance, is_bot_speaking,
                 *, bot_id: int | None = None, full_duplex: bool = True, on_pause=None,
                 is_live=None, prefetch=None):
        """
        on_utterance(uid, pcm16k_mono) вызывается после окончания фразы.
            Если задан prefetch и аудио не менялось, третьим аргументом
            передаётся задача предварительного распознавания.
        is_bot_speaking() -> bool — сейчас проигрывается ответ. В полном
            дуплексе смена этого состояния не влияет на границы фразы.
        """
        super().__init__()
        self.loop = loop
        self.on_utterance = on_utterance
        self.is_bot_speaking = is_bot_speaking
        self.bot_id = bot_id
        self.full_duplex = full_duplex
        self.on_pause = on_pause
        self.is_live = is_live
        self.prefetch = prefetch
        self._previews: dict[int, asyncio.Task] = {}
        self._preview_attempted: set[int] = set()
        self._resumed: set[int] = set()
        self._reported_pause: set[int] = set()
        self._overlap: set[int] = set()

        # write вызывается потоком Discord, watchdog — из asyncio.
        self._lock = threading.RLock()
        self.vads = {}
        self._resample_states = {}
        self._remainders = defaultdict(bytes)
        self._preroll = defaultdict(lambda: deque(maxlen=max(1, 200 // config.FRAME_MS)))
        self._speech_bytes = defaultdict(int)
        self.buffers: dict[int, list[bytes]] = defaultdict(list)
        self._last_frame_ts: dict[int, float] = {}
        self._speech_count = 0
        self._silence_ms: dict[int, int] = {}
        self.speaking: dict[int, bool] = defaultdict(bool)
        self._watchdog_task = loop.create_task(self._silence_watchdog())

    # --- Приём пакетов ---

    def quiet_token(self):
        """Одна пауза имеет один номер, даже если новую фразу ещё не распознали."""
        with self._lock:
            if self.finished or self._last_frame_ts:
                return None
            return self._speech_count

    def start_recording(self, vc):
        """Выполняется в потоке. Выход из канала может опередить start_recording."""
        if self.finished:
            return
        vc.start_recording(self)
        # Отмена asyncio.to_thread не останавливает уже запущенный поток.
        # Если ari!leave успела закрыть этот sink, снять поздний приёмник.
        if self.finished and vc.is_recording():
            vc.stop_recording()

    @Filters.container
    def write(self, data, user):
        try:
            self._handle(data, user)
        except Exception as e:
            print(f"[sink] Ошибка в write(): {e!r}")

    def _handle(self, data, user):
        with self._lock:
            if not self.finished:
                self._handle_locked(data, user)

    def _handle_locked(self, data, user):
        if user is None or getattr(user, "bot", False):
            return
        uid = int(user.id) if hasattr(user, "id") else int(user)
        # В py-cord источник может быть discord.Object, без признака bot.
        if uid == self.bot_id:
            return

        now = time.monotonic()
        playing = self.is_bot_speaking()
        if not self.full_duplex and playing:
            self._pause_capture()
            return

        raw = getattr(data, "pcm", None) or getattr(data, "data", None)
        if raw is None:
            return

        # 48kHz stereo -> 16kHz mono (для VAD и Whisper)
        mono = audioop.tomono(raw, 2, 0.5, 0.5)
        mono16k, state = audioop.ratecv(
            mono, 2, 1, config.DISCORD_SAMPLE_RATE, config.VAD_SAMPLE_RATE,
            self._resample_states.get(uid),
        )
        self._resample_states[uid] = state
        self._expire(now)
        frames = self._remainders[uid] + mono16k
        frame_bytes = config.VAD_SAMPLE_RATE * config.FRAME_MS // 1000 * 2
        end = len(frames) // frame_bytes * frame_bytes
        self._remainders[uid] = frames[end:]
        for offset in range(0, end, frame_bytes):
            self._accept_frame(uid, frames[offset:offset + frame_bytes], now, playing)

    def _accept_frame(self, uid, frame, now, playing=False):
        # Даже тихое продолжение меняет PCM. Старый результат больше не подходит.
        if uid in self._previews:
            self.loop.call_soon_threadsafe(self._previews.pop(uid).cancel)
        vad = self.vads.get(uid)
        if vad is None:
            vad = self.vads[uid] = webrtcvad.Vad(3)
        is_speech = vad.is_speech(frame, config.VAD_SAMPLE_RATE)
        if is_speech:
            if self.speaking[uid] and self._pause_duration(uid, now) >= .25:
                self._resumed.add(uid)
            self._reported_pause.discard(uid)
            if playing:
                self._overlap.add(uid)
            if not self.speaking[uid]:
                self._speech_count += 1
                self.buffers[uid].extend(self._preroll[uid])
                self._preroll[uid].clear()
            self._silence_ms[uid] = 0
            self.speaking[uid] = True
            self._speech_bytes[uid] += len(frame)
        elif self.speaking[uid]:
            self._silence_ms[uid] += config.FRAME_MS
        if self.speaking[uid]:
            # Сохраняем паузы и тихие окончания внутри всей фразы.
            self._last_frame_ts[uid] = now
            self.buffers[uid].append(frame)
            if not is_speech and self._silence_ms[uid] >= self._silence_limit(uid) * 1000:
                self._finalize(uid)
        else:
            self._preroll[uid].append(frame)

    def _finalize(self, uid: int):
        """Закрыть фразу и отдать накопленный буфер на распознавание."""
        self.speaking[uid] = False
        pcm = b"".join(self.buffers.pop(uid, []))
        min_bytes = int(config.VAD_SAMPLE_RATE * config.MIN_UTTERANCE_SEC) * 2
        voiced_bytes = self._speech_bytes.pop(uid, 0)
        self._last_frame_ts.pop(uid, None)
        self._silence_ms.pop(uid, None)
        self._resumed.discard(uid)
        self._preview_attempted.discard(uid)
        preview = self._previews.pop(uid, None)
        self._reported_pause.discard(uid)
        overlapped = uid in self._overlap
        self._overlap.discard(uid)
        if voiced_bytes >= min_bytes:
            if overlapped:
                print(f"[duplex] Принята фраза во время ответа, user={uid}, "
                      f"audio={len(pcm) / (2 * config.VAD_SAMPLE_RATE):.2f}s")
            callback = (self.on_utterance(uid, pcm, preview) if preview is not None
                        else self.on_utterance(uid, pcm))
            asyncio.run_coroutine_threadsafe(callback, self.loop)

    def _pause_duration(self, uid, now):
        return self._silence_ms[uid] / 1000 + (now - self._last_frame_ts[uid])

    def _silence_limit(self, uid):
        # В Live не приходится ждать продолжения после имени «Ари».
        # Если собеседник уже делал паузу или говорит долго, даём договорить.
        normal = config.SILENCE_LIMIT_SEC
        if (not self.full_duplex or not self.is_live or not config.LIVE_SILENCE_SEC
                or uid in self._resumed or len(self._last_frame_ts) > 1
                or self._speech_bytes[uid] >= config.LIVE_BACKCHANNEL_MIN_SEC * config.VAD_SAMPLE_RATE * 2
                or not self.is_live(uid)):
            return normal
        return min(normal, config.LIVE_SILENCE_SEC)

    def _expire(self, now):
        # Пока поступают кадры, считаем паузу по длительности PCM. Если
        # Discord замолчал, добавляем только время с последнего кадра.
        # Задержки обработки предыдущих пакетов не растягивают паузу.
        for uid in list(self._last_frame_ts):
            if self._pause_duration(uid, now) >= self._silence_limit(uid):
                self._finalize(uid)

    def _start_preview(self, now):
        """Только из asyncio. Одна попытка на фразу после остановки пакетов."""
        if (not self.prefetch or not self.full_duplex or not config.WHISPER_PREFETCH_SEC
                or len(self._last_frame_ts) != 1):
            return
        uid = next(iter(self._last_frame_ts))
        voiced = self._speech_bytes[uid] / (config.VAD_SAMPLE_RATE * 2)
        if (uid in self._preview_attempted or now - self._last_frame_ts[uid] < .25
                or not config.MIN_UTTERANCE_SEC <= voiced < config.LIVE_BACKCHANNEL_MIN_SEC
                or len(self.buffers[uid]) * config.FRAME_MS > config.WHISPER_FAST_MAX_SEC * 1000
                or self._silence_limit(uid) - self._pause_duration(uid, now) > config.WHISPER_PREFETCH_SEC):
            return
        self._preview_attempted.add(uid)
        pcm = b"".join(self.buffers[uid])
        self._previews[uid] = self.loop.create_task(self.prefetch(uid, pcm))

    def _listening_pause(self, now):
        """Один сигнал на короткую паузу. Фраза остаётся в буфере до обычного конца."""
        if not self.full_duplex or self.on_pause is None or len(self._last_frame_ts) != 1:
            return None
        uid = next(iter(self._last_frame_ts))
        if uid in self._reported_pause:
            return None
        if self._speech_bytes[uid] < config.LIVE_BACKCHANNEL_MIN_SEC * config.VAD_SAMPLE_RATE * 2:
            return None
        gap = self._pause_duration(uid, now)
        if .16 <= gap < min(.42, config.SILENCE_LIMIT_SEC - .25):
            self._reported_pause.add(uid)
            return uid
        return None

    def _pause_capture(self):
        # Не склеиваем речь до и после ответа; уже принятую фразу отдаём STT.
        for uid in list(self._last_frame_ts):
            self._finalize(uid)
        self._preroll.clear()
        self._remainders.clear()
        self._resample_states.clear()
        self.vads.clear()

    async def _silence_watchdog(self):
        """Discord иногда просто перестаёт слать пакеты, как только пользователь
        замолчал (без завершающих "тихих" фреймов) — тогда write() больше не
        вызывается вообще, и проверка паузы внутри _handle() никогда не
        срабатывает, буфер зависает до следующей фразы. Этот таймер закрывает
        фразу по паузе независимо от того, приходят новые пакеты или нет."""
        while True:
            # Discord может прекратить отправку пакетов сразу после речи.
            # Пока ждём её окончания, точность таймера равна одному кадру.
            await asyncio.sleep(config.FRAME_MS / 1000 if self._last_frame_ts else .1)
            with self._lock:
                if self.finished:
                    return
                if not self.full_duplex and self.is_bot_speaking():
                    self._pause_capture()
                    continue
                now = time.monotonic()
                self._expire(now)
                self._start_preview(now)
                uid = self._listening_pause(now)
            # Код плеера не должен удерживать блокировку потока Discord.
            if uid is not None:
                try:
                    self.on_pause(uid)
                except Exception as exc:
                    print(f"[live] Ошибка короткой реакции: {exc!r}")

    def cleanup(self):
        with self._lock:
            if self.finished:
                return
            self.finished = True
            self._overlap.clear()
            self._reported_pause.clear()
            self._resumed.clear()
            for preview in self._previews.values():
                self.loop.call_soon_threadsafe(preview.cancel)
            self._previews.clear()
            self._preview_attempted.clear()
            self.buffers.clear()
            self._last_frame_ts.clear()
            self._silence_ms.clear()
            self.speaking.clear()
            self._speech_bytes.clear()
            self._preroll.clear()
            self._remainders.clear()
            self._resample_states.clear()
            self.vads.clear()
        self.loop.call_soon_threadsafe(self._watchdog_task.cancel)
