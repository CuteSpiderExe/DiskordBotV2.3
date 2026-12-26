"""AriBot — голосовой и текстовый бот для Discord.

Архитектура:
  config.py     — настройки
  memory.py     — персистентная память о собеседниках
  llm.py        — Ollama (стриминг, персонаж, сжатие истории)
  stt.py        — faster-whisper (распознавание из памяти)
  tts.py        — Qwen CustomVoice / Silero (PCM без ffmpeg)
  speaker.py    — очередь воспроизведения
  voice_sink.py — приём голоса, VAD, детекция фраз

Поток голосового ответа:
  голос -> VAD -> фраза -> Whisper -> полный ответ Ollama ->
  единый синтез TTS -> Discord. При полном дуплексе приём продолжается
  во время воспроизведения. Прерываем ответ после проверки обращения.
"""

import asyncio
import logging
import os
import re
import time

import discord
from discord.ext import commands

import config
import discord_tools
import listening
import llm
import request_control
import stt
import tts
from banter import Banter
from speaker import Speaker
from voice_sink import VoiceSink

if os.environ.get("BOTV2_DEBUG_LOG"):
    logging.basicConfig(
        level=logging.DEBUG, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True
bot = commands.Bot(command_prefix="ari!", intents=intents)

# guild_id -> Speaker
speakers: dict[int, Speaker] = {}
# guild_id -> задача приёма в текущем подключении, создаётся только по ari!join
voice_sessions: dict[int, asyncio.Task] = {}
# ID собеседника в Live. В Normal и Banter прямой ответ требует имени.
# До первой команды действует REQUIRE_WAKE_WORD из .env.
voice_modes: dict[int, int | None] = {}
voice_sinks: dict[int, VoiceSink] = {}
banter_sessions: dict[int, Banter] = {}
# guild_id -> лок, чтобы две фразы подряд не обрабатывались параллельно (гонка в memory/LLM-стриме)
utterance_locks: dict[int, asyncio.Lock] = {}
# guild_id -> когда последний раз кто-то (пользователь или бот) говорил
last_activity: dict[int, float] = {}
last_human_activity: dict[int, float] = {}
last_idle_song: dict[int, float] = {}
conversation_languages: dict[int, str] = {}
# guild_id -> фоновая задача, которая болтает, если в канале долго тишина
idle_tasks: dict[int, asyncio.Task] = {}
# guild_id-и, для которых прямо сейчас идёт подключение (защита от гонки
# при одновременных командах ari!join)
_joining_guilds: set[int] = set()


def _touch_activity(guild_id: int):
    last_activity[guild_id] = time.monotonic()


def _voice_status_text(member: discord.Member | None) -> str:
    """Статус мика/звука собеседника — только для фона в контексте LLM,
    сама она про это первой не заговаривает (см. _system_prompt)."""
    if member is None or member.voice is None:
        return ""
    vs = member.voice
    parts = []
    if vs.self_mute:
        parts.append("сам выключил микрофон (self-mute)")
    if vs.mute:
        parts.append("заглушен сервером (server mute)")
    if vs.self_deaf:
        parts.append("сам выключил звук (self-deaf)")
    if vs.deaf:
        parts.append("оглушён сервером (server deaf)")
    if vs.self_video:
        parts.append("включена камера")
    if vs.self_stream:
        parts.append("стримит экран")
    return "; ".join(parts) if parts else "микрофон и звук включены, камеры/стрима нет"


# ---------- Текстовый чат ----------


_warmed_up = False


async def _heartbeat_writer():
    """Пишет текущее время в файл каждые HEARTBEAT_INTERVAL_SEC — watchdog.py
    снаружи процесса следит за этим файлом и перезапускает бота, если запись
    остановилась (значит event loop замер целиком, см. config.HEARTBEAT_FILE)."""
    while True:
        try:
            with open(config.HEARTBEAT_FILE, "w", encoding="utf-8") as f:
                f.write(str(time.time()))
        except Exception:
            pass
        await asyncio.sleep(config.HEARTBEAT_INTERVAL_SEC)


@bot.event
async def on_ready():
    global _warmed_up
    print(f"Бот запущен как {bot.user}")
    if not _warmed_up:
        _warmed_up = True
        asyncio.create_task(_heartbeat_writer())

        async def _warmup():
            for label, warmup in (("tts", tts.warmup), ("llm", llm.warmup), ("stt", stt.warmup)):
                try:
                    await asyncio.to_thread(warmup)
                    print(f"[{label}] Модель прогрета, готова к запросам.")
                    if label == "tts":
                        listening.schedule_preparation()
                except Exception as e:
                    print(f"[{label}] Не удалось прогреть модель: {e}")

        asyncio.create_task(_warmup())

        print("[voice] Вход в голосовой канал только по команде ari!join.")


def _reply_to_ari(message: discord.Message) -> str:
    """Цитата из этого же канала, без загрузки переписки через Discord API."""
    if getattr(message, "type", None) is not discord.MessageType.reply or message.content.startswith("ari!"):
        return ""
    ref = message.reference
    if not ref or ref.type is discord.MessageReferenceType.forward or ref.channel_id != message.channel.id:
        return ""
    target = ref.resolved or ref.cached_message
    if (isinstance(target, discord.Message) and target.id == ref.message_id
            and target.channel.id == message.channel.id and target.author.id == bot.user.id):
        return target.content.strip()
    return ""


@bot.event
async def on_message(message: discord.Message):
    if message.author.bot:
        return
    reply_to = _reply_to_ari(message)
    if (reply_to or bot.user in message.mentions) and not re.match(r"^ari!live(?:\s|$)", message.content):
        content = re.sub(rf"<@!?{bot.user.id}>", "", message.content).strip()
        if content:
            status = _voice_status_text(message.author if isinstance(message.author, discord.Member) else None)
            discord_tools.bind(
                discord_tools.ToolContext(
                    loop=bot.loop,
                    guild=message.guild,
                    message=message,
                    channel=message.channel,
                    speaker_id=message.author.id,
                )
            )
            async with message.channel.typing():
                answer = await asyncio.to_thread(
                    llm.ask, str(message.author.id), content, False, status, message.author.display_name,
                    reply_to=reply_to,
                )
            await message.channel.send(answer)
    await bot.process_commands(message)


# ---------- Голосовой пайплайн ----------


# guild_id -> {uid: (pcm, требовалось ли имя, распознавание, режим беседы)}.
# Пока бот занят, сохраняем последнюю фразу каждого участника.
pending_utterances: dict[int, dict[int, tuple[bytes, bool, asyncio.Task | None, Banter | None]]] = {}
_CURRENT_MODE = object()


def _stop_banter(guild_id):
    session = banter_sessions.pop(guild_id, None)
    if session:
        session.clear()


def _start_banter(guild_id, speaker):
    def quiet_token(*, capturing=False):
        sink = voice_sinks.get(guild_id)
        # Первую метку берём ещё под локом распознавания этой фразы.
        # Позже любая занятость канала (следующая фраза, песня) важнее шутки.
        lock = utterance_locks.get(guild_id)
        if (banter_sessions.get(guild_id) is not session or speakers.get(guild_id) is not speaker
                or not sink or not speaker.vc.is_connected() or speaker.vc.channel != session.channel
                or pending_utterances.get(guild_id) or (not capturing and lock and lock.locked())):
            return None
        serial = sink.quiet_token()
        return (sink, serial) if serial is not None else None

    previous = banter_sessions.get(guild_id)
    if previous:
        previous.clear()
    session = Banter(speaker, llm.generate_banter, quiet_token,
                     next_at=previous.next_at if previous else 0.)
    banter_sessions[guild_id] = session
    voice_modes[guild_id] = None
    speaker.cancel_backchannel()
    _touch_activity(guild_id)
    last_human_activity[guild_id] = time.monotonic()


def _live_owner(guild_id: int) -> int | None:
    owner = voice_modes.get(guild_id)
    if owner is not None:
        # Состояния голосового канала доступны и без кэша участников.
        # Если событие выхода пропущено, старый live не должен занимать канал.
        speaker = speakers.get(guild_id)
        channel = speaker.vc.channel if speaker else None
        if channel is None or owner not in channel.voice_states:
            voice_modes[guild_id] = None
            if speaker:
                speaker.cancel_backchannel()
            return None
    return owner


def _requires_name(guild_id: int, uid: int) -> bool:
    if guild_id not in voice_modes:
        return config.REQUIRE_WAKE_WORD
    return _live_owner(guild_id) != uid


def _is_singing_request(text: str) -> bool:
    # Explicit requests only; don't treat mentions of singing as a command.
    if re.search(r"\b(?:не|нельзя|перестань|хватит)\s+(?:\w+\s+){0,2}(?:пой|спой|напой|петь|спеть|напеть)\b", text, re.I):
        return False
    return bool(re.search(
        r"\b(?:спой|напой)\b|\b(?:можешь|можете|давай|прошу|хочу)\b"
        r"[^.!?]{0,60}\b(?:спеть|напеть|петь|песенку|песню)\b", text, re.I))


async def _transcribe(pcm16k, needs_name, *, listen=False):
    started = time.monotonic()
    # В групповом режиме нужна и фоновая речь. Проверка имени для команд
    # выполняется ниже по уже распознанному тексту.
    text = await asyncio.to_thread(stt.transcribe_pcm16, pcm16k, require_wake_word=needs_name and not listen)
    return text, time.monotonic() - started, needs_name


async def _process_utterance(guild_id: int, uid: int, pcm16k: bytes, needs_name: bool = False,
                             preview=None, session=None):
    speaker = speakers.get(guild_id)
    if speaker is None:
        return
    t0 = time.monotonic()
    # Учитываем и очередь, и смену режима за время распознавания.
    # Нельзя принять чужую фразу, сказанную до включения live.
    needs_name = needs_name or _requires_name(guild_id, uid)
    recognition = await preview if preview is not None else None
    if recognition is None:
        recognition = await _transcribe(pcm16k, needs_name, listen=session is not None)
    text, duration, needed_name_at_start = recognition
    needs_name = needs_name or needed_name_at_start
    t1 = time.monotonic()
    if not text or len(text) < 2 or speakers.get(guild_id) is not speaker:
        return
    if (needs_name or _requires_name(guild_id, uid)) and (
        config.WAKE_WORD_RE is None or not config.WAKE_WORD_RE.search(text)
    ):
        if session is not None and banter_sessions.get(guild_id) is session:
            member = speaker.vc.channel and speaker.vc.channel.guild.get_member(uid)
            if (speaker.vc.channel == session.channel and uid in session.channel.voice_states
                    and uid != bot.user.id and not getattr(member, "bot", False)):
                session.hear(uid, text, conversation_languages.get(guild_id, "Russian"))
        elif session is None and guild_id not in banter_sessions:
            print(f"[voice] Игнорирую (без обращения по имени): {text}")
        return

    print(f"[{time.strftime('%H:%M:%S')}] [user {uid}] {text}  "
          f"(STT: {duration:.3f}с, ожидание после паузы {t1 - t0:.3f}с)")
    if session is not None:
        session.clear()
    guild = bot.get_guild(guild_id)
    llm.update_reply_language(str(uid), text)
    language = llm.get_reply_language(str(uid))
    conversation_languages[guild_id] = language
    # Принятый новый вопрос заменяет устаревшую озвучку, включая синтез.
    await speaker.interrupt()
    if speakers.get(guild_id) is not speaker:
        return
    if _is_singing_request(text):
        if config.TTS_ENGINE != "qwen":
            await speaker.say("Напевная подача доступна с голосом Qwen.")
            return
        activity = last_human_activity.get(guild_id)
        line = await asyncio.to_thread(llm.generate_idle_chatter, singing=True, language=language)
        request_control.check()
        if (speakers.get(guild_id) is speaker and speaker.vc.is_connected()
                and last_human_activity.get(guild_id) == activity
                and not pending_utterances.get(guild_id)):
            print(f"[song voice] {line}")
            await speaker.say(line)
            last_idle_song[guild_id] = time.monotonic()
        else:
            print("[song discarded] Во время подготовки появилась новая активность.")
        return
    member = guild.get_member(uid) if guild else None
    if member is None and guild is not None and llm.needs_voice_tools(text):
        # Без Members Intent (сознательно не запрошен) кэш участников почти
        # никогда не знает того, кто только что заговорил в войсе —
        # fetch_member — прямой REST-запрос, от intents не зависит.
        try:
            member = await guild.fetch_member(uid)
        except discord.NotFound:
            member = None
    status = _voice_status_text(member)
    name = member.display_name if member else ""

    discord_tools.bind(
        discord_tools.ToolContext(
            loop=bot.loop, guild=guild, voice_channel=speaker.vc.channel, speaker_id=uid
        )
    )

    def _stream_worker():
        """Собирает ответ целиком; TTS получает один текст после конца стрима."""
        full = []
        for sentence in llm.stream_sentences(str(uid), text, status, name):
            request_control.check()
            full.append(sentence)
        request_control.check()
        answer = llm.prepare_voice_answer(str(uid), ' '.join(full).strip())
        if answer:
            print(f"[timing] Полный ответ LLM: {time.monotonic() - t1:.1f}с")
            print(f"[{time.strftime('%H:%M:%S')}] [bot] {answer}")
            speaker.say_threadsafe(answer)

    await asyncio.to_thread(_stream_worker)
    llm.schedule_compression(str(uid))


async def handle_utterance(guild_id: int, uid: int, pcm16k: bytes, needs_name: bool = False,
                          preview=None, session=_CURRENT_MODE):
    speaker = speakers.get(guild_id)
    if speaker is None:
        return
    _touch_activity(guild_id)
    last_human_activity[guild_id] = time.monotonic()
    needs_name = needs_name or _requires_name(guild_id, uid)
    current = banter_sessions.get(guild_id)
    if session is _CURRENT_MODE:
        session = current
    if current:
        current.cancel()

    # Сериализация: пока не обработана предыдущая фраза (STT+LLM-стрим),
    # следующую не начинаем — иначе конкурентные stream_sentences() гонятся
    # за memory.append() и перемешивают историю (user/user, assistant/assistant).
    # Если в это время говорили другие (в том числе несколько человек сразу) —
    # никто не теряется, каждый получит ответ на свою последнюю фразу, как
    # только освободится очередь (см. pending_utterances ниже).
    lock = utterance_locks.setdefault(guild_id, asyncio.Lock())
    if lock.locked():
        pending_utterances.setdefault(guild_id, {})[uid] = (pcm16k, needs_name, preview, session)
        return

    async with lock:
        await _process_utterance_safe(guild_id, uid, pcm16k, needs_name, preview, session)
        _touch_activity(guild_id)
        while True:
            pending = pending_utterances.pop(guild_id, None)
            if not pending:
                break
            for nxt_uid, args in pending.items():
                await _process_utterance_safe(guild_id, nxt_uid, *args)
                _touch_activity(guild_id)


async def _process_utterance_safe(guild_id: int, uid: int, pcm16k: bytes, needs_name: bool,
                                  preview=None, session=None):
    """Обёртка с таймаутом: если STT или Ollama зависнут (сеть, нехватка
    VRAM и т.п.) без исключения, лок на гильдию иначе не освободится никогда
    и бот молча перестанет отвечать до перезапуска."""
    speaker = speakers.get(guild_id)
    request = request_control.Request()
    token = request_control.current.set(request)
    try:
        await asyncio.wait_for(
            _process_utterance(guild_id, uid, pcm16k, needs_name, preview, session),
            timeout=config.OLLAMA_TIMEOUT_SEC + 15
        )
    except asyncio.TimeoutError:
        request.cancel()
        if speaker and speakers.get(guild_id) is speaker:
            await speaker.interrupt()
        print(f"[voice] Обработка фразы зависла (>{config.OLLAMA_TIMEOUT_SEC + 15:.0f}с), пропускаю.")
    except Exception as e:
        request.cancel()
        print(f"[voice] Ошибка обработки фразы: {e!r}")
    except asyncio.CancelledError:
        request.cancel()
        raise
    finally:
        request_control.current.reset(token)


async def idle_watcher(guild: discord.Guild):
    """Пока в канале тишина дольше IDLE_CHATTER_SEC — бот сам заговаривает
    на случайную тему, как будто ей скучно. Останавливается через ari!leave."""
    guild_id = guild.id
    while voice_sessions.get(guild_id):
        await asyncio.sleep(5)
        vc = guild.voice_client
        speaker = speakers.get(guild_id)
        if not vc or not vc.is_connected() or speaker is None:
            continue
        if speaker.busy:
            continue
        listeners = [uid for uid in vc.channel.voice_states if uid != bot.user.id]
        if not listeners:
            continue
        now = time.monotonic()
        human_at = last_human_activity.get(guild_id, now)
        singing = now - max(human_at, last_idle_song.get(guild_id, human_at)) >= config.IDLE_SONG_SEC
        idle_for = now - last_activity.get(guild_id, now)
        if not singing and idle_for < config.IDLE_CHATTER_SEC:
            continue

        # Та же серилизация, что и у обычных фраз: нельзя гонять два запроса
        # к Ollama параллельно — на CPU это не ускоряет, а топит оба в разы.
        lock = utterance_locks.setdefault(guild_id, asyncio.Lock())
        if lock.locked():
            continue
        try:
            activity = last_activity.get(guild_id)
            async with lock:
                line = await asyncio.to_thread(llm.generate_idle_chatter, singing=singing,
                    language=conversation_languages.get(guild_id, "Russian"))
                if (last_activity.get(guild_id) != activity or speaker.busy
                        or pending_utterances.get(guild_id)
                        or not voice_sessions.get(guild_id)):
                    print("[idle discarded] Во время генерации появилась активность.")
                else:
                    print(f"[idle chatter] {line}")
                    await speaker.say(line)
                    if singing:
                        last_idle_song[guild_id] = time.monotonic()
        except Exception as e:
            print(f"[voice] Не удалось сгенерировать спонтанную фразу: {e}")
        # Фраза, пришедшая под локом генерации idle, сама уже вернулась
        # из handle_utterance. После освобождения лока обязательно запускаем её.
        pending = pending_utterances.pop(guild_id, {})
        for uid, args in pending.items():
            await handle_utterance(guild_id, uid, *args)
        _touch_activity(guild_id)


def _make_sink(guild: discord.Guild) -> VoiceSink:
    guild_id = guild.id
    speaker = speakers[guild_id]

    async def prefetch(uid: int, pcm: bytes):
        if speakers.get(guild_id) is not speaker:
            return None
        try:
            return await _transcribe(pcm, _requires_name(guild_id, uid), listen=guild_id in banter_sessions)
        except Exception as exc:
            print(f"[stt] Предварительное распознавание не удалось: {exc!r}")
            return None

    async def on_utt(uid: int, pcm: bytes, preview=None):
        if speakers.get(guild_id) is speaker:
            await handle_utterance(guild_id, uid, pcm, preview=preview)

    def on_pause(uid: int):
        if (not config.LIVE_BACKCHANNELS or speakers.get(guild_id) is not speaker
                or _live_owner(guild_id) != uid):
            return
        lock = utterance_locks.get(guild_id)
        if (lock and lock.locked()) or pending_utterances.get(guild_id):
            return
        speaker.acknowledge(llm.get_reply_language(str(uid)))

    # Из потока Discord только читаем ID. Полная проверка режима и обращения
    # остаётся в asyncio при обработке распознанной фразы.
    return VoiceSink(bot.loop, on_utt, lambda: speaker.speaking,
                     bot_id=bot.user.id, full_duplex=config.VOICE_FULL_DUPLEX, on_pause=on_pause,
                     is_live=lambda uid: voice_modes.get(guild_id) == uid, prefetch=prefetch)


async def _receive_voice(guild: discord.Guild, speaker: Speaker, ready: asyncio.Event):
    """Следить за приёмом только в этом подключении.

    В fix/voice-rec-2 callback записи пропускается при пустых args.
    Проверяем is_recording(), в том числе во время воспроизведения.
    """
    vc = speaker.vc
    sink = None
    try:
        while speakers.get(guild.id) is speaker:
            if vc.is_connected() and not vc.is_recording():
                if sink is not None:
                    sink.cleanup()
                sink = _make_sink(guild)
                voice_sinks[guild.id] = sink
                try:
                    # Один вызов за раз. Даже при долгом старте не создаём
                    # второй поток записи, пока первый ещё запускается.
                    await asyncio.to_thread(sink.start_recording, vc)
                except Exception as e:
                    sink.cleanup()
                    print(f"[voice] Не удалось включить приём: {e!r}")
                else:
                    if vc.is_recording():
                        state = "восстановлен" if ready.is_set() else "запущен"
                        mode = "full" if sink.full_duplex else "half"
                        print(f"[voice] Приём {state}, duplex={mode}")
                        ready.set()
            await asyncio.sleep(1)
    finally:
        if sink is not None:
            if voice_sinks.get(guild.id) is sink:
                voice_sinks.pop(guild.id)
            sink.cleanup()


async def _end_voice_session(guild_id: int):
    _stop_banter(guild_id)
    voice_modes.pop(guild_id, None)
    pending_utterances.pop(guild_id, None)
    speaker = speakers.pop(guild_id, None)
    tasks = (voice_sessions.pop(guild_id, None), idle_tasks.pop(guild_id, None))
    for task in tasks:
        if task:
            task.cancel()
    if speaker:
        await speaker.close()
    await asyncio.gather(*(task for task in tasks if task), return_exceptions=True)


async def _join_channel(
    guild: discord.Guild, channel: discord.VoiceChannel, kicked: bool = False, announce: bool = True
):
    """Вход в голосовой канал по явной команде ari!join."""
    if guild.id in _joining_guilds:
        return
    _joining_guilds.add(guild.id)
    try:
        await _end_voice_session(guild.id)

        # После реального дисконнекта (кик, разрыв сети) py-cord иногда не
        # успевает сам обнулить guild.voice_client — тогда channel.connect()
        # тут же падает с "Already connected to a voice channel", хотя мы на
        # самом деле уже не подключены. Подчищаем зависший объект перед
        # входом, а не полагаемся на то, что библиотека сама разберётся.
        if guild.voice_client is not None:
            try:
                await asyncio.wait_for(guild.voice_client.disconnect(force=True), timeout=10)
            except Exception as e:
                print(f"[voice] Не удалось закрыть зависшее подключение перед входом: {e!r}")

        # channel.connect() иногда зависает без единого исключения (тот же
        # класс багов, что и play/stop/disconnect в этой ветке py-cord) —
        # наблюдалось: минуты без единого события, heartbeat при этом жив.
        # Ограничиваем таймаутом, чтобы хотя бы получить ошибку в лог и
        # освободить _joining_guilds, вместо тихого зависания навсегда.
        vc = await asyncio.wait_for(channel.connect(), timeout=20)
        speaker = speakers[guild.id] = Speaker(vc, bot.loop)
        _touch_activity(guild.id)
        joined_at = last_human_activity[guild.id] = time.monotonic()
        last_idle_song.pop(guild.id, None)
        ready = asyncio.Event()
        voice_sessions[guild.id] = bot.loop.create_task(_receive_voice(guild, speaker, ready))
        idle_tasks[guild.id] = bot.loop.create_task(idle_watcher(guild))
        try:
            await asyncio.wait_for(ready.wait(), timeout=5)
        except asyncio.TimeoutError:
            print("[voice] Приём ещё не готов, пропускаю приветствие.")
            return

        if announce and speakers.get(guild.id) is speaker:
            # Слушаем уже во время подготовки приветствия. Если поступил
            # вопрос, обрабатываем его сразу после освобождения лока.
            lock = utterance_locks.setdefault(guild.id, asyncio.Lock())
            if lock.locked() or last_human_activity.get(guild.id) != joined_at:
                return
            try:
                async with lock:
                    if kicked:
                        line = await asyncio.to_thread(llm.generate_kick_complaint)
                    else:
                        line = await asyncio.to_thread(llm.generate_greeting)
                if speakers.get(guild.id) is speaker and not pending_utterances.get(guild.id):
                    print(f"[bot {'kicked-rejoin' if kicked else 'greeting'}] {line}")
                    await speaker.say(line)
            except Exception as e:
                print(f"[voice] Не удалось сгенерировать реплику при входе: {e}")
            if speakers.get(guild.id) is speaker:
                for uid, args in pending_utterances.pop(guild.id, {}).items():
                    await handle_utterance(guild.id, uid, *args)
    finally:
        _joining_guilds.discard(guild.id)


@bot.event
async def on_voice_state_update(
    member: discord.Member, before: discord.VoiceState, after: discord.VoiceState
):
    if before.channel == after.channel:
        return
    guild_id = member.guild.id
    session = banter_sessions.get(guild_id)
    if session and session.channel in (before.channel, after.channel):
        # При изменении состава не переносим старый разговор к новым слушателям.
        empty = not any(uid not in (member.id, bot.user.id) for uid in session.channel.voice_states)
        if (member.id == bot.user.id or (empty and after.channel != session.channel)
                or session.speaker.vc.channel != session.channel):
            _stop_banter(guild_id)
        else:
            # Результаты STT в очереди относятся только к прежнему составу.
            _start_banter(guild_id, session.speaker)
    if before.channel is None:
        return
    if member.id == bot.user.id and after.channel is None:
        await _end_voice_session(guild_id)
        print("[voice] Отключена от канала. Для входа используй ari!join.")
        return
    owner = voice_modes.get(guild_id)
    if owner is not None and member.id in (owner, bot.user.id):
        voice_modes[guild_id] = None
        speaker = speakers.get(guild_id)
        if speaker:
            speaker.cancel_backchannel()
        print(f"[voice] Live завершён при смене канала, guild={guild_id}")


# ---------- Команды ----------


@bot.command(name="join")
async def join_cmd(ctx: commands.Context):
    if not ctx.author.voice:
        await ctx.send("Зайди сначала в голосовой канал.")
        return
    if ctx.voice_client:
        await ctx.send("Я уже в голосовом канале.")
        return
    await _join_channel(ctx.guild, ctx.author.voice.channel)


@bot.command(name="leave")
async def leave_cmd(ctx: commands.Context):
    vc = ctx.voice_client
    if not vc:
        await ctx.send("Я не в голосовом канале.")
        return
    await _end_voice_session(ctx.guild.id)
    if vc.is_recording():
        try:
            await asyncio.wait_for(asyncio.to_thread(vc.stop_recording), timeout=5)
        except Exception as e:
            print(f"[voice] Не удалось остановить запись перед выходом: {e!r}")
    await vc.disconnect()
    await ctx.send("Отключился.")


async def _live_target(ctx, channel, participant: str) -> int:
    """Только участники текущего канала. По имени требуется однозначное совпадение."""
    mention = re.fullmatch(r"<@!?(\d+)>", participant)
    target_id = int(mention[1]) if mention else None
    query = participant.casefold()
    matches = []
    for uid in tuple(channel.voice_states):
        if uid == bot.user.id or (target_id is not None and uid != target_id):
            continue
        member = ctx.author if uid == ctx.author.id else ctx.guild.get_member(uid)
        if member is None:
            try:
                member = await ctx.guild.fetch_member(uid)
            except discord.NotFound:
                continue
            except discord.HTTPException as exc:
                raise ValueError("Не удалось проверить участников. Попробуй ещё раз с @упоминанием.") from exc
        if member.bot:
            continue
        names = (member.display_name, member.name, getattr(member, "global_name", None))
        if target_id is not None or any(name and name.casefold() == query for name in names):
            matches.append(uid)
    if not matches:
        raise ValueError("Не нашла такого участника в моём голосовом канале. Укажи точное имя или @упоминание.")
    if len(matches) > 1:
        raise ValueError("В канале несколько участников с таким именем. Выбери нужного через @упоминание.")
    return matches[0]


async def _voice_mode_command(ctx: commands.Context, action: str, participant: str = ""):
    if ctx.guild is None:
        await ctx.send("Эта команда работает в чате сервера.")
        return
    guild_id = ctx.guild.id
    speaker = speakers.get(guild_id)
    if speaker is None or not speaker.vc.is_connected() or speaker.vc.channel is None:
        await ctx.send("Сначала позови меня в голосовой канал командой `ari!join`.")
        return
    uid = ctx.author.id
    channel = speaker.vc.channel
    if uid not in channel.voice_states:
        await ctx.send("Зайди в тот же голосовой канал, где я сейчас.")
        return

    owner = _live_owner(guild_id)
    session = banter_sessions.get(guild_id)
    target = uid
    if action == "live" and participant and owner in (None, uid):
        try:
            target = await _live_target(ctx, channel, participant)
        except ValueError as exc:
            await ctx.send(str(exc))
            return
        # Пока Discord отдавал данные участника, канал или владелец могли измениться.
        if (speakers.get(guild_id) is not speaker or not speaker.vc.is_connected()
                or speaker.vc.channel != channel or uid not in channel.voice_states
                or target not in channel.voice_states or _live_owner(guild_id) != owner
                or banter_sessions.get(guild_id) is not session):
            await ctx.send("Состав канала или режим изменился. Проверь `ari!mode` и повтори команду.")
            return
    if action == "mode":
        if session:
            message = ("**Banter**. Слушаю общий разговор и иногда шучу в паузах. "
                       "Для прямого ответа позови меня по имени. Выключить — `ari!normal`.")
        elif owner is not None:
            message = f"**Live**. Без имени отвечаю только <@{owner}>. Остальные могут позвать меня по имени."
        elif _requires_name(guild_id, uid):
            message = "**Normal**. Все обращаются ко мне по имени."
        else:
            message = "Сейчас все могут говорить без имени. Чтобы включить обращение по имени, введи `ari!normal`."
    elif owner is not None and owner != uid:
        message = (f"Сейчас в **Live** общаюсь с <@{owner}>. Ты можешь позвать меня по имени. "
                   "Завершить Live может выбранный собеседник.")
    elif action == "banter":
        if session is None:
            _start_banter(guild_id, speaker)
        message = ("**Banter** включён для всего голосового канала. Слушаю всех и иногда шучу в паузах. "
                   "Для шуток держу в оперативной памяти до 6 реплик за 45 секунд. "
                   "Для прямого ответа скажите «Ари». Выключить может любой участник канала "
                   "командой `ari!normal`.")
    elif action == "live":
        _stop_banter(guild_id)
        if owner is not None and owner != target:
            speaker.cancel_backchannel()
        voice_modes[guild_id] = target
        message = (f"**Live** включён для <@{target}>. Остальным нужно позвать меня по имени. "
                   "Для выхода выбранный собеседник может ввести `ari!normal`.")
    else:
        _stop_banter(guild_id)
        voice_modes[guild_id] = None
        speaker.cancel_backchannel()
        message = "**Normal** включён. Теперь все обращаются ко мне по имени."
    await ctx.send(message, allowed_mentions=discord.AllowedMentions.none())


@bot.command(name="live")
async def live_cmd(ctx: commands.Context, *, participant: str = ""):
    """Включить Live для себя или участника канала по имени или @упоминанию."""
    await _voice_mode_command(ctx, "live", participant.strip())


@bot.command(name="banter", aliases=["listen", "шутки"])
async def banter_cmd(ctx: commands.Context):
    """Включить уместные шутки Ари в общем разговоре. Выход через ari!normal."""
    await _voice_mode_command(ctx, "banter")


@bot.command(name="normal")
async def normal_cmd(ctx: commands.Context):
    """Вернуть обращение по имени для всех участников."""
    await _voice_mode_command(ctx, "normal")


@bot.command(name="mode")
async def mode_cmd(ctx: commands.Context):
    """Показать режим голосового общения Ари."""
    await _voice_mode_command(ctx, "mode")


@bot.command(name="sing", aliases=["пой"])
async def sing_cmd(ctx: commands.Context):
    """Сочинить и напеть короткую песенку в текущем голосовом канале."""
    if ctx.guild is None:
        await ctx.send("Команда работает в чате сервера.")
        return
    guild_id = ctx.guild.id
    speaker = speakers.get(guild_id)
    if speaker is None or not speaker.vc.is_connected():
        await ctx.send("Сначала позови меня в голосовой канал: ari!join.")
        return
    if config.TTS_ENGINE != "qwen":
        await ctx.send("Напевная подача доступна с голосом Qwen.")
        return
    lock = utterance_locks.setdefault(guild_id, asyncio.Lock())
    if lock.locked() or speaker.busy:
        await ctx.send("Сейчас отвечаю. Попроси спеть, когда закончу.")
        return
    if guild_id in banter_sessions:
        banter_sessions[guild_id].clear()
    _touch_activity(guild_id)
    last_human_activity[guild_id] = time.monotonic()
    activity = last_activity[guild_id]
    language = llm.get_reply_language(str(ctx.author.id))
    conversation_languages[guild_id] = language
    try:
        async with lock:
            await ctx.send("Сочиняю песенку…")
            line = await asyncio.to_thread(llm.generate_idle_chatter, singing=True, language=language)
            if (speakers.get(guild_id) is not speaker or not speaker.vc.is_connected()
                    or last_activity.get(guild_id) != activity
                    or pending_utterances.get(guild_id)):
                await ctx.send("Песенку отложила: начался разговор или изменилось подключение.")
                return
            print(f"[song command] {line}")
            await speaker.say(line)
            last_idle_song[guild_id] = time.monotonic()
            _touch_activity(guild_id)
    except Exception as exc:
        print(f"[song command] Ошибка: {exc!r}")
        await ctx.send("Не удалось подготовить песенку. Подробности в логе.")
    finally:
        pending = pending_utterances.pop(guild_id, {})
        for uid, args in pending.items():
            await handle_utterance(guild_id, uid, *args)


@bot.command(name="language", aliases=["lang", "язык"])
async def language_cmd(ctx: commands.Context, language: str = None):
    """Язык голосовых ответов для тебя: ari!language ru или ja."""
    key = str(ctx.author.id)
    names = {"Russian": "русский", "Japanese": "японский"}
    valid = {"ru": "Russian", "русский": "Russian", "russian": "Russian",
             "ja": "Japanese", "jp": "Japanese", "японский": "Japanese", "japanese": "Japanese"}
    if language is None:
        await ctx.send(f"Язык моих голосовых ответов тебе: **{names[llm.get_reply_language(key)]}**. "
                       "Переключение: `ari!language ru` или `ari!language ja`. "
                       "Входящую речь распознаю по-русски.")
        return
    selected = valid.get(language.casefold())
    if selected is None:
        await ctx.send("Доступны: `ari!language ru` (русский), `ari!language ja` (японский).")
        return
    llm.set_reply_language(key, selected)
    if ctx.guild is not None:
        if ctx.guild.id in banter_sessions and selected != conversation_languages.get(ctx.guild.id, "Russian"):
            banter_sessions[ctx.guild.id].cancel()
        conversation_languages[ctx.guild.id] = selected
        speaker = speakers.get(ctx.guild.id)
        if speaker and voice_modes.get(ctx.guild.id) == ctx.author.id:
            speaker.cancel_backchannel()
    await ctx.send(f"Буду отвечать тебе голосом на языке: **{names[selected]}**. "
                   "Настройка действует до перезапуска; входящая речь — русская.")


def _voice_changed():
    for speaker in speakers.values():
        speaker.cancel_backchannel()
    listening.schedule_preparation()


@bot.command(name="voice", aliases=["голос"])
async def voice_cmd(ctx: commands.Context, speaker_name: str = None):
    """Показать или сменить голос активного движка."""
    if config.TTS_ENGINE == "qwen":
        valid = {v.lower(): v for v in ("Ono_Anna", "Vivian", "Serena", "Sohee")}
        if speaker_name is None:
            await ctx.send(f"Текущий голос: **{config.QWEN_SPEAKER}** (Qwen). Доступны: {', '.join(valid.values())}")
        elif speaker_name.lower() in valid:
            config.QWEN_SPEAKER = valid[speaker_name.lower()]
            _voice_changed()
            await ctx.send(f"Голос сменён на **{config.QWEN_SPEAKER}** для всех собеседников до перезапуска.")
        else:
            await ctx.send(f"Доступны: {', '.join(valid.values())}")
        return
    valid = ("xenia", "baya", "kseniya")
    if speaker_name is None:
        await ctx.send(f"Текущий голос: **{config.SILERO_SPEAKER}**. Доступны: {', '.join(valid)}")
    elif speaker_name in valid:
        config.SILERO_SPEAKER = speaker_name
        _voice_changed()
        await ctx.send(f"Голос сменён на **{speaker_name}**.")
    else:
        await ctx.send(f"Доступны: {', '.join(valid)}")


@bot.command(name="model")
async def model_cmd(ctx: commands.Context, model_name: str = None):
    """Показать или сменить LLM-модель: ari!model gemma4:e2b"""
    if model_name is None:
        await ctx.send(f"Текущая модель: **{config.OLLAMA_MODEL}**")
        return
    config.OLLAMA_MODEL = model_name
    await ctx.send(f"Модель сменена на **{model_name}** (должна быть скачана в Ollama).")


if __name__ == "__main__":
    if not config.DISCORD_TOKEN:
        raise SystemExit("Не задан DISCORD_TOKEN в .env")
    bot.run(config.DISCORD_TOKEN)
