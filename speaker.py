"""Один источник Discord на реплику. Входящий голос остаётся активным."""

import asyncio
import random
import threading
import time
from typing import Callable, NamedTuple

import discord
import numpy as np

import config
import listening
import request_control
import tts


class _Backchannel(NamedTuple):
    text: str
    pcm: bytes
    expires: float


class _Interjection(NamedTuple):
    text: str
    request: request_control.Request
    still_quiet: Callable[[], bool]


class _RawPCM(discord.AudioSource):
    """Один поток PCM 48 kHz stereo. Плеер читает кадры параллельно с TTS."""

    FRAME_BYTES = 3840  # 20мс * 48000Гц * 2 канала * 2 байта
    # Обычно длина синтеза не кратна ровно 20мс — раньше последний неполный
    # кусок (до 20мс реальной речи) просто отбрасывался целиком, обрезая
    # конец фразы. Дополняем тишиной до полного фрейма вместо отбрасывания.
    #
    # В начале — известная особенность голосовых клиентов Discord: первые
    # ~100-200мс звука после тишины в канале слушатели иногда не слышат,
    # decoder/jitter-buffer ещё не успевает "проснуться" (это же периодически
    # заметно и когда говорят реальные люди после паузы). Отдаём немного
    # тишины перед настоящей речью, чтобы под удар попадала не она.
    LEAD_SILENCE_MS = 120
    # Симметричная причина в конце: джиттер-буфер на приёме обычно
    # придерживает последние несколько пакетов про запас (сглаживает сеть) —
    # если поток обрывается резко, эти удержанные пакеты рискуют вообще не
    # воспроизвестись. Хвост тишины даёт буферу время их отпустить.
    TRAIL_SILENCE_MS = 100
    _FADE = np.linspace(1, 0, FRAME_BYTES // 4, dtype=np.float32).repeat(2)

    def __init__(self, pcm: bytes | None = None, request=None):
        self._lock = threading.Lock()
        self._buf = bytearray(192 * self.LEAD_SILENCE_MS)
        self._request = request
        self._cancelled = False
        self._fade = b""
        self._frames_read = 0
        self.finished = False
        self.audio_bytes = 0
        self.underruns = 0
        if pcm is not None:
            self.feed(pcm)
            self.finish()

    def feed(self, pcm: bytes) -> bool:
        """Вернуть True только при поступлении первого звука."""
        with self._lock:
            if not pcm or self._cancelled or self.finished:
                return False
            self._buf.extend(pcm)
            self.audio_bytes += len(pcm)
            return self.audio_bytes == len(pcm)

    def finish(self):
        with self._lock:
            self._buf.extend(bytes(192 * self.TRAIL_SILENCE_MS))
            self.finished = True

    def cancel(self, *, fade=False):
        # В fix/voice-rec-2 VoiceClient.stop() останавливает ещё и запись.
        # EOF завершает только AudioPlayer, включая его штатный callback.
        with self._lock:
            # При перебивании плавно погасить один 20-мс кадр уже идущей
            # речи. До фактического старта не отдавать даже часть ответа.
            if (fade and not self._cancelled and len(self._buf) >= self.FRAME_BYTES
                    and self._frames_read > self.LEAD_SILENCE_MS // 20):
                pcm = np.frombuffer(self._buf, dtype="<i2", count=self.FRAME_BYTES // 2)
                self._fade = (pcm * self._FADE).astype("<i2").tobytes()
            self._cancelled = True
        if self._request is not None and not self.finished:
            self._request.cancel()

    def read(self) -> bytes:
        with self._lock:
            if self._cancelled:
                frame, self._fade = self._fade, b""
                return frame
            if self.finished and not self._buf:
                return b""
            if len(self._buf) < self.FRAME_BYTES and not self.finished:
                # Временная задержка GPU. Не блокируем поток Discord и не
                # выдаём EOF, иначе плеер потеряет всю оставшуюся реплику.
                self.underruns += 1
                return bytes(self.FRAME_BYTES)
            chunk = bytes(self._buf[:self.FRAME_BYTES])
            del self._buf[:self.FRAME_BYTES]
            self._frames_read += 1
            return chunk.ljust(self.FRAME_BYTES, b"\x00")

    def is_opus(self) -> bool:
        return False


class Speaker:
    """Принимает предложения текстом, говорит их по очереди.

    interrupt() — барж-ин: мгновенно замолкает и чистит очередь.
    """

    def __init__(self, vc, loop: asyncio.AbstractEventLoop):
        self.vc = vc
        self.loop = loop
        self.queue: asyncio.Queue = asyncio.Queue()
        self._playback: tuple[_RawPCM, asyncio.Event] | None = None
        self._cue: _Backchannel | None = None
        self._last_cue = None
        self._next_cue_at = 0.0
        self._closed = False
        self._epoch = 0
        self._tts_requests: dict[request_control.Request, asyncio.Task] = {}
        # Пока играет текущая фраза, здесь уже синтезируется следующая (если
        # её текст уже готов) — без этого между фразами возникала пауза
        # ~1-2с (время синтеза), даже когда LLM обгоняла TTS и текст был
        # готов заранее. См. _worker().
        self._prefetch_task: asyncio.Task | None = None
        self._worker_task = loop.create_task(self._worker())

    @property
    def speaking(self) -> bool:
        return self._playback is not None

    @property
    def busy(self) -> bool:
        return self.speaking or bool(self._tts_requests) or not self.queue.empty()

    async def say(self, sentence: str):
        if not self._closed:
            self.cancel_backchannel()
            await self.queue.put(sentence)

    def interject(self, text, still_quiet):
        """У спонтанной шутки нет очереди за обычными ответами."""
        if self._closed or self.busy or self.vc.is_playing() or not still_quiet():
            return None
        request = request_control.Request()
        self.queue.put_nowait(_Interjection(text, request, still_quiet))
        return request

    def withdraw(self, request):
        """Снять только эту шутку, не затрагивая адресный ответ."""
        request.cancel()
        if self._playback and self._playback[0]._request is request:
            self._playback[0].cancel(fade=True)

    def acknowledge(self, language: str):
        """Занять только свободный плеер. В паузе используем готовый звук из ОЗУ."""
        now = time.monotonic()
        if (self._closed or self.busy or now < self._next_cue_at
                or not self.vc.is_connected() or self.vc.is_playing()):
            return
        clip = listening.choose(language, self._last_cue)
        if clip is None:
            return
        text, pcm = clip
        self._last_cue = text
        self._next_cue_at = now + config.LIVE_BACKCHANNEL_INTERVAL_SEC * random.uniform(1, 1.4)
        self._cue = _Backchannel(text, pcm, now + .15)
        self.queue.put_nowait(self._cue)

    def cancel_backchannel(self):
        if self._cue is not None:
            self._cue = None
            if self._playback is not None:
                self._playback[0].cancel()

    def say_threadsafe(self, sentence: str):
        if self._closed:
            return
        request = request_control.current.get()
        epoch = self._epoch

        async def enqueue():
            if epoch == self._epoch and (request is None or not request.cancelled.is_set()):
                await self.say(sentence)

        asyncio.run_coroutine_threadsafe(enqueue(), self.loop)

    async def interrupt(self):
        """Отменить синтез и остановить только исходящий звук."""
        self._epoch += 1
        self.cancel_backchannel()
        for request in tuple(self._tts_requests):
            request.cancel()
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
                self.queue.task_done()
            except asyncio.QueueEmpty:
                break
        if self._playback is not None:
            source, done = self._playback
            source.cancel(fade=not self._closed)
            # Обычно EOF считывается на следующем 20-мс кадре. При пропаже
            # callback не задерживаем новый ответ до конца старой записи.
            try:
                await asyncio.wait_for(done.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                print("[speaker] Нет подтверждения остановки проигрывателя.")
                done.set()

    async def close(self):
        # В Python 3.10 wait_for может вернуть готовый результат при
        # одновременной отмене. В этом случае worker сам выйдет из цикла.
        self._closed = True
        await self.interrupt()
        tasks = [self._worker_task, *self._tts_requests.values()]
        if self._prefetch_task is not None:
            tasks.append(self._prefetch_task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _synthesize(self, sentence: str, epoch=None, request=None) -> _RawPCM | None:
        if epoch is not None and epoch != self._epoch:
            self.queue.task_done()
            return None
        listening.prioritize_answer()
        request = request or request_control.Request()
        source = _RawPCM(request=request)
        ready = asyncio.Event()
        self._tts_requests[request] = self.loop.create_task(
            self._produce(sentence, request, source, ready))
        try:
            await ready.wait()
        except asyncio.CancelledError:
            source.cancel()
            raise
        if request.cancelled.is_set():
            raise request_control.RequestCancelled()
        return source if source.audio_bytes else None

    async def _produce(self, sentence, request, source, ready):
        """Держим запрос доступным для прерывания вплоть до последнего кадра."""
        token = request_control.current.set(request)
        started = time.monotonic()
        print(f"[tts start] {sentence}")

        def on_audio(pcm):
            if source.feed(pcm):
                print(f"[tts first] {time.monotonic() - started:.3f}s; buffer={len(pcm) / 192000:.2f}s")
                self.loop.call_soon_threadsafe(ready.set)

        try:
            early = (config.TTS_ENGINE == "qwen" and config.QWEN_RUNTIME == "faster"
                     and config.QWEN_STREAM_PLAYBACK and len(sentence) > 16)
            options = {"on_audio": on_audio} if early else {}
            tail = await asyncio.to_thread(tts.synthesize_pcm, sentence, **options)
            request_control.check()
            source.feed(tail)
            source.finish()
            elapsed = time.monotonic() - started
            print(f"[tts ready] {elapsed:.1f}s; audio={source.audio_bytes / 192000:.1f}s; {sentence}")
        except request_control.RequestCancelled:
            source.cancel()
            if ready.is_set():
                print("[tts cancelled] Остановлен синтез во время воспроизведения.")
        except Exception as exc:
            source.cancel()
            print(f"[speaker] Ошибка синтеза: {exc!r}")
        finally:
            request_control.current.reset(token)
            self._tts_requests.pop(request, None)
            ready.set()
            self.queue.task_done()

    async def _worker(self):
        while not self._closed:
            epoch = self._epoch
            cue = None
            aside = None
            try:
                if self._prefetch_task is not None:
                    # Уже начали синтезировать эту фразу заранее, пока играла
                    # предыдущая (см. конец цикла) — просто дожидаемся
                    # результата, без новой паузы на синтез между фразами.
                    task = self._prefetch_task
                    sentence = self._prefetch_sentence
                    epoch = self._prefetch_epoch
                    self._prefetch_task = None
                    source = await task
                else:
                    sentence = await self.queue.get()
                    epoch = self._epoch
                    if isinstance(sentence, _Backchannel):
                        self.queue.task_done()
                        cue = sentence
                        if self._cue is not cue:
                            continue
                        if time.monotonic() > cue.expires or not self.queue.empty():
                            self._cue = None
                            continue
                        sentence, source = cue.text, _RawPCM(cue.pcm)
                        print(f"[live reaction] {sentence}")
                    elif isinstance(sentence, _Interjection):
                        aside = sentence
                        if aside.request.cancelled.is_set() or not aside.still_quiet() or not self.queue.empty():
                            self.queue.task_done()
                            continue
                        sentence = aside.text
                        source = await self._synthesize(sentence, request=aside.request)
                    else:
                        source = await self._synthesize(sentence)
            except request_control.RequestCancelled:
                print("[tts cancelled] Устаревший синтез остановлен.")
                continue
            except Exception as e:
                # Раньше эта часть была вне try/except: любая ошибка синтеза
                # (например, из RUAccent или F5-TTS) тихо убивала весь
                # _worker() насмерть — бот продолжал отвечать текстом,
                # а голос замолкал навсегда до перезапуска процесса, без
                # единой строки в логе. Теперь пропускаем только эту фразу.
                print(f"[speaker] Ошибка синтеза: {e!r}")
                continue

            try:
                if epoch != self._epoch:
                    print(f"[voice discarded] {sentence}")
                    continue
                if source is None:
                    print(f"[voice empty] {sentence}")
                    continue
                if aside and (aside.request.cancelled.is_set() or not aside.still_quiet()
                              or not self.queue.empty()):
                    source.cancel()
                    print("[banter] Пауза закончилась, пропускаю реплику.")
                    continue
                if not self.vc.is_connected():
                    source.cancel()
                    continue
                done = asyncio.Event()

                def _after(err, _done=done):
                    if err:
                        print(f"[speaker] Ошибка воспроизведения: {err}")
                    self.loop.call_soon_threadsafe(_done.set)

                # Регистрируем источник до передачи в поток: прерывание
                # возможно, даже если vc.play() ещё не успел вернуться.
                self._playback = (source, done)
                print(f"[play start] {sentence}")
                try:
                    await asyncio.wait_for(
                        asyncio.to_thread(self.vc.play, source, after=_after), timeout=.3 if cue else 5.0
                    )
                except asyncio.TimeoutError:
                    print("[speaker] Истекло время запуска воспроизведения, пропускаю фразу.")
                    continue

                # Текущая фраза уже играет — если следующая уже в очереди
                # (LLM успела сгенерировать её заранее), начинаем синтезировать
                # её прямо сейчас, параллельно с воспроизведением, а не после.
                try:
                    next_sentence = self.queue.get_nowait() if epoch == self._epoch else None
                except asyncio.QueueEmpty:
                    next_sentence = None
                if isinstance(next_sentence, (_Interjection, _Backchannel)):
                    # Плеер успел заняться другим ответом. Не ставим реакцию за ним.
                    if self._cue is next_sentence:
                        self._cue = None
                    self.queue.task_done()
                elif next_sentence is not None:
                    self._prefetch_sentence = next_sentence
                    self._prefetch_epoch = epoch
                    self._prefetch_task = asyncio.create_task(self._synthesize(next_sentence, epoch))

                # У открытого источника пока известна только длина буфера.
                duration = source.audio_bytes / 192000 if source.finished else config.QWEN_MAX_TOKENS / 12.5
                try:
                    await asyncio.wait_for(done.wait(), timeout=duration + (1.0 if cue else 10.0))
                    stopped = (epoch != self._epoch or not source.finished
                               or (cue is not None and self._cue is not cue))
                    if source.underruns:
                        print(f"[tts underrun] Ожидание звука во время воспроизведения {source.underruns * 20} мс")
                    result = "interrupted" if stopped else "finished"
                    print(f"[play {result}] {sentence}")
                except asyncio.TimeoutError:
                    print("[speaker] Нет сигнала завершения воспроизведения — останавливаю фразу.")
            except Exception as e:
                print(f"[speaker] Ошибка синтеза/воспроизведения: {e!r}")
            finally:
                if cue is not None and self._cue is cue:
                    self._cue = None
                if self._playback is not None:
                    # Срабатывает и при таймауте: поток vc.play может
                    # вернуться позже, когда уже обрабатывается новый запрос.
                    self._playback[0].cancel()
                    self._playback = None
