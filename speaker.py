"""Очередь воспроизведения: предложения синтезируются и проигрываются по
порядку; поддерживается барж-ин (пользователь перебил — всё останавливается).
"""

import asyncio
import io
import random
import threading
import time
from typing import NamedTuple

import discord

import config
import listening
import request_control
import tts


class _Backchannel(NamedTuple):
    text: str
    pcm: bytes
    expires: float


class _RawPCM(discord.AudioSource):
    """AudioSource поверх готового PCM 48kHz stereo 16-bit из памяти."""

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

    def __init__(self, pcm: bytes):
        lead_silence = b"\x00" * int(48000 * 2 * 2 * self.LEAD_SILENCE_MS / 1000)
        trail_silence = b"\x00" * int(48000 * 2 * 2 * self.TRAIL_SILENCE_MS / 1000)
        self._buf = io.BytesIO(lead_silence + pcm + trail_silence)
        self._cancelled = threading.Event()

    def cancel(self):
        # В fix/voice-rec-2 VoiceClient.stop() останавливает ещё и запись.
        # EOF завершает только AudioPlayer, включая его штатный callback.
        self._cancelled.set()

    def read(self) -> bytes:
        if self._cancelled.is_set():
            return b""
        chunk = self._buf.read(self.FRAME_BYTES)
        if not chunk:
            return b""  # реальный конец потока
        if len(chunk) < self.FRAME_BYTES:
            chunk += b"\x00" * (self.FRAME_BYTES - len(chunk))  # добиваем тишиной, не теряя хвост
        return chunk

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
        self._synthesizing = 0
        self._tts_requests = set()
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
        return self.speaking or self._synthesizing > 0 or not self.queue.empty()

    async def say(self, sentence: str):
        if not self._closed:
            self.cancel_backchannel()
            await self.queue.put(sentence)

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
            source.cancel()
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
        tasks = [self._worker_task]
        if self._prefetch_task is not None:
            tasks.append(self._prefetch_task)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _synthesize(self, sentence: str, epoch=None) -> bytes:
        if epoch is not None and epoch != self._epoch:
            self.queue.task_done()
            return b""
        self._synthesizing += 1
        listening.prioritize_answer()
        request = request_control.Request()
        self._tts_requests.add(request)
        token = request_control.current.set(request)
        started = time.monotonic()
        print(f"[tts start] {sentence}")
        try:
            pcm = await asyncio.to_thread(tts.synthesize_pcm, sentence)
            print(f"[tts ready] {time.monotonic() - started:.1f}s; audio={len(pcm) / 192000:.1f}s; {sentence}")
            return pcm
        finally:
            request_control.current.reset(token)
            self._tts_requests.discard(request)
            self._synthesizing -= 1
            self.queue.task_done()

    async def _worker(self):
        while not self._closed:
            epoch = self._epoch
            cue = None
            try:
                if self._prefetch_task is not None:
                    # Уже начали синтезировать эту фразу заранее, пока играла
                    # предыдущая (см. конец цикла) — просто дожидаемся
                    # результата, без новой паузы на синтез между фразами.
                    task = self._prefetch_task
                    sentence = self._prefetch_sentence
                    epoch = self._prefetch_epoch
                    self._prefetch_task = None
                    pcm = await task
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
                        sentence, pcm = cue.text, cue.pcm
                        print(f"[live reaction] {sentence}")
                    else:
                        pcm = await self._synthesize(sentence)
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
                if not pcm:
                    print(f"[voice empty] {sentence}")
                    continue
                if not self.vc.is_connected():
                    continue
                done = asyncio.Event()

                def _after(err, _done=done):
                    if err:
                        print(f"[speaker] Ошибка воспроизведения: {err}")
                    self.loop.call_soon_threadsafe(_done.set)

                # Регистрируем источник до передачи в поток: прерывание
                # возможно, даже если vc.play() ещё не успел вернуться.
                source = _RawPCM(pcm)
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
                if next_sentence is not None:
                    self._prefetch_sentence = next_sentence
                    self._prefetch_epoch = epoch
                    self._prefetch_task = asyncio.create_task(self._synthesize(next_sentence, epoch))

                duration = len(pcm) / (48000 * 2 * 2)
                try:
                    await asyncio.wait_for(done.wait(), timeout=duration + (1.0 if cue else 10.0))
                    stopped = epoch != self._epoch or (cue is not None and self._cue is not cue)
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
