"""Локальная проверка py-cord. Вместо Discord используем транспорт в памяти."""

import asyncio
import re
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import discord
from discord.voice import VoiceClient
import numpy as np

import bot as ari
import stt


def offline_client(loop, guild):
    """Настоящие AudioPlayer и AudioReader, без сети и голосовой сессии Discord."""
    client = Mock(loop=loop, get_user=Mock(return_value=None))
    client._connection.loop = loop
    transport = Mock(ssrc=1, dave_session=None, ws=Mock(speak=AsyncMock()),
                     mode="aead_xchacha20_poly1305_rtpsize", secret_key=bytes(32))
    transport.is_connected.return_value = True
    channel = SimpleNamespace(guild=guild, voice_states={2: None})
    with patch.object(VoiceClient, "create_connection_state", return_value=transport):
        vc = VoiceClient(client, channel)
    vc._add_ssrc(2, 20)
    return vc


def send_pcm(vc, pcm, *, realtime=False, ssrc=20):
    """Кодируем PCM в Opus и передаём кадры прямо в роутер принимающей стороны."""
    encoder = discord.opus.Encoder()
    router = vc._reader.packet_router
    start = time.monotonic()
    for n, i in enumerate(range(0, len(pcm), 3840)):
        frame = pcm[i:i + 3840].ljust(3840, b'\0')
        router.feed_rtp(SimpleNamespace(ssrc=ssrc, sequence=n, timestamp=n * 960,
                                        decrypted_data=encoder.encode(frame, 960)))
        if realtime:
            time.sleep(max(0, start + (n + 1) * .02 - time.monotonic()))


async def wait_until(predicate, timeout=2):
    async def poll():
        while not predicate():
            await asyncio.sleep(.01)
    await asyncio.wait_for(poll(), timeout)


class DuplexTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.loop = asyncio.get_running_loop()
        self.command_bot = ari.bot
        self.guild = SimpleNamespace(id=1, voice_client=None, get_member=lambda uid: None)
        self.vc = offline_client(self.loop, self.guild)
        self.channel = SimpleNamespace(connect=AsyncMock(return_value=self.vc))
        client = SimpleNamespace(loop=self.loop, user=SimpleNamespace(id=99),
                                 get_guild=lambda gid: self.guild)
        self.llm = Mock()
        self.llm.needs_voice_tools.return_value = False
        self.llm.get_reply_language.return_value = 'Russian'
        self.llm.stream_sentences.return_value = ['Новый ответ.']
        self.llm.prepare_voice_answer.side_effect = lambda key, text: text
        self.stt = Mock()
        self.stt.transcribe_pcm16.return_value = 'Ари, как дела?'
        # Меняющаяся частота даёт достаточно речевых кадров для WebRTC VAD.
        t = np.arange(12 * 960) / 48000
        self.phrase = (10000 * np.sin(2 * np.pi * (230 * t + 900 * t**2))).astype('<i2').repeat(2).tobytes()
        self.tts = Mock(return_value=self.phrase * 16)
        for p in (patch.multiple(ari, bot=client, stt=self.stt, llm=self.llm),
                  patch.object(ari.tts, 'synthesize_pcm', self.tts),
                  patch.object(ari.discord_tools, 'bind'),
                  patch.multiple(ari.config, VOICE_FULL_DUPLEX=True, REQUIRE_WAKE_WORD=True,
                                 WAKE_WORD_RE=re.compile(r'\bари\b', re.I),
                                 MIN_UTTERANCE_SEC=.04, SILENCE_LIMIT_SEC=.08)):
            p.start()
            self.addCleanup(p.stop)

    async def asyncTearDown(self):
        await ari._end_voice_session(self.guild.id)
        if self.vc.is_recording():
            await asyncio.to_thread(self.vc.stop_recording)

    def context(self, uid):
        author = SimpleNamespace(id=uid, bot=False, name=f'user{uid}', display_name=f'User {uid}')
        return SimpleNamespace(guild=self.guild, author=author, send=AsyncMock())

    async def enable_banter(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        self.vc.channel.voice_states[3] = None
        settings = patch.multiple(ari.config, BANTER_PAUSE_SEC=.025, BANTER_COOLDOWN_SEC=35)
        settings.start()
        self.addCleanup(settings.stop)
        self.llm.generate_banter.return_value = 'Утро наступило прямо в редакторе персонажа!'
        await ari.banter_cmd.callback(self.context(2))
        return ari.banter_sessions[1]

    async def test_banter_mode_uses_channel_members_and_preserves_live_owner(self):
        for name in ('banter', 'listen', 'шутки'):
            self.assertIs(self.command_bot.get_command(name), ari.banter_cmd)
        await ari._join_channel(self.guild, self.channel, announce=False)
        self.vc.channel.voice_states[3] = None
        await ari.banter_cmd.callback(self.context(4))
        self.assertNotIn(1, ari.banter_sessions)
        await ari.live_cmd.callback(self.context(2))
        await ari.banter_cmd.callback(self.context(3))
        self.assertNotIn(1, ari.banter_sessions)
        await ari.banter_cmd.callback(self.context(2))
        self.assertIsNone(ari._live_owner(1))
        ctx = self.context(3)
        await ari.mode_cmd.callback(ctx)
        self.assertIn('Banter', ctx.send.call_args.args[0])
        await ari.normal_cmd.callback(ctx)
        self.assertNotIn(1, ari.banter_sessions)
        await ari.banter_cmd.callback(ctx)
        self.guild.get_member = lambda uid: self.context(uid).author
        await ari.live_cmd.callback(ctx, participant='user2')
        self.assertNotIn(1, ari.banter_sessions)
        self.assertEqual(ari._live_owner(1), 2)

    async def test_banter_hears_distinct_people_and_preserves_explicit_wake_word(self):
        await self.enable_banter()
        lines = ['Всего на минутку.', 'А уже утро, я всё ещё выбираю причёску.']
        self.stt.transcribe_pcm16.side_effect = [*lines, 'Вторая шутка подряд.', 'Ари, как дела?']
        with patch.object(ari.config, 'REQUIRE_WAKE_WORD', False), patch('builtins.print') as log:
            await ari.handle_utterance(1, 2, b'a')
            await ari.handle_utterance(1, 3, b'b')
            await wait_until(self.vc.is_playing)
            self.llm.generate_banter.assert_called_once_with(
                [(1, lines[0]), (2, lines[1])], language='Russian')
            self.assertFalse(self.stt.transcribe_pcm16.call_args.kwargs['require_wake_word'])
            self.llm.stream_sentences.assert_not_called()
            self.llm.update_reply_language.assert_not_called()
            self.llm.schedule_compression.assert_not_called()
            self.assertNotIn(lines[1], str(log.call_args_list))
            await ari.handle_utterance(1, 2, b'c')
            await asyncio.sleep(.08)
            self.llm.generate_banter.assert_called_once()
            await ari.handle_utterance(1, 3, b'd')
            await wait_until(lambda: self.tts.call_count == 2)
            self.llm.stream_sentences.assert_called_once()
            self.assertEqual(self.llm.stream_sentences.call_args.args[0], '3')
            self.tts.assert_called_with('Новый ответ.')

    async def test_no_banter_after_channel_move_or_mode_change(self):
        session = await self.enable_banter()
        await ari.handle_utterance(1, 2, b'a')  # explicit address
        await wait_until(self.vc.is_playing)
        await ari.speakers[1].interrupt()
        await wait_until(lambda: not ari.speakers[1].busy)
        self.stt.transcribe_pcm16.return_value = 'Я поставил себе будильник и уснул до ужина.'
        await ari.handle_utterance(1, 2, b'b')
        await ari.on_voice_state_update(SimpleNamespace(id=99, guild=self.guild),
            SimpleNamespace(channel=self.vc.channel), SimpleNamespace(channel=SimpleNamespace(id=44)))
        self.assertNotIn(1, ari.banter_sessions)
        self.assertFalse(session._turns)
        await asyncio.sleep(.08)
        self.llm.generate_banter.assert_not_called()
        self.tts.assert_called_once()

    async def test_banter_discards_pending_stt_when_a_new_listener_arrives(self):
        session = await self.enable_banter()
        session.hear(2, 'Первая фраза.', 'Russian')
        preview = self.loop.create_future()
        pending = self.loop.create_task(ari.handle_utterance(1, 3, b'b', preview=preview))
        await wait_until(lambda: ari.utterance_locks[1].locked())
        self.vc.channel.voice_states[4] = None
        await ari.on_voice_state_update(SimpleNamespace(id=4, guild=self.guild),
            SimpleNamespace(channel=None), SimpleNamespace(channel=self.vc.channel))
        preview.set_result(('Вот и всё, а я только начал играть.', .1, True))
        await pending
        await asyncio.sleep(.08)
        self.assertFalse(session._turns)
        self.assertFalse(ari.banter_sessions[1]._turns)
        self.llm.generate_banter.assert_not_called()
        self.tts.assert_not_called()

    async def test_banter_retains_six_recent_turns_and_respects_channel_language(self):
        session = await self.enable_banter()
        self.llm.generate_banter.return_value = ''
        with patch.dict(ari.conversation_languages, {1: 'Japanese'}), patch.object(session, 'HISTORY_SEC', .4):
            lines = ['Раз', 'Два', 'Три', 'Да', 'Ну', 'Вот', 'Как', 'Приехали!']
            self.stt.transcribe_pcm16.side_effect = lines
            for i in range(len(lines)):
                await ari.handle_utterance(1, 2 + i % 2, b'a')
            await wait_until(lambda: self.llm.generate_banter.called)
            self.llm.generate_banter.assert_called_once_with(
                [(1 + i % 2, line) for i, line in enumerate(lines[-6:])], language='Japanese')
            self.tts.assert_not_called()
            await wait_until(lambda: not session._turns)

    async def test_explicit_song_takes_priority_over_a_pending_joke(self):
        await self.enable_banter()
        self.stt.transcribe_pcm16.return_value = 'Целый вечер играл и наконец закончил обучение.'
        self.llm.generate_idle_chatter.return_value = 'Тра-ля-ля!'
        with patch.object(ari.config, 'TTS_ENGINE', 'qwen'):
            await ari.handle_utterance(1, 2, b'a')
            await ari.sing_cmd.callback(self.context(2))
            await wait_until(self.vc.is_playing)
            self.tts.assert_called_once_with('Тра-ля-ля!')
            self.llm.generate_banter.assert_not_called()

    async def test_banter_drops_late_model_reply_as_soon_as_speech_resumes(self):
        await self.enable_banter()
        self.stt.transcribe_pcm16.return_value = 'Целый вечер играл и наконец закончил обучение.'
        started, release = threading.Event(), threading.Event()
        def slow(*args, **kwargs):
            started.set()
            release.wait(2)
            return 'Очень поздняя шутка!'
        self.llm.generate_banter.side_effect = slow
        try:
            await ari.handle_utterance(1, 2, b'a')
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            with patch.object(ari.config, 'SILENCE_LIMIT_SEC', 1):
                await asyncio.to_thread(send_pcm, self.vc, self.phrase)
                await wait_until(lambda: ari.voice_sinks[1].quiet_token() is None)
                release.set()
                await asyncio.sleep(.1)
                self.tts.assert_not_called()
        finally:
            release.set()

    async def test_banter_can_be_cancelled_during_synthesis_without_stopping_capture(self):
        await self.enable_banter()
        started, cancelled = threading.Event(), threading.Event()
        def slow(*args, **kwargs):
            started.set()
            if ari.request_control.current.get().cancelled.wait(2):
                cancelled.set()
            return self.phrase
        self.tts.side_effect = slow
        self.stt.transcribe_pcm16.return_value = 'Целый вечер играл и наконец закончил обучение.'
        await ari.handle_utterance(1, 2, b'a')
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        await ari.normal_cmd.callback(self.context(3))
        self.assertTrue(await asyncio.to_thread(cancelled.wait, 1))
        await wait_until(lambda: not ari.speakers[1].busy)
        self.assertFalse(self.vc.is_playing())
        self.assertTrue(self.vc.is_recording())

    def chat_reply(self):
        ari.bot.process_commands = AsyncMock()
        channel = SimpleNamespace(id=10, typing=MagicMock(), send=AsyncMock())
        ref = discord.MessageReference(message_id=42, channel_id=channel.id)
        ref.resolved = Mock(spec=discord.Message, id=42, channel=channel, author=ari.bot.user,
                            content='Я выбрала поезд.')
        return SimpleNamespace(guild=self.guild, author=self.context(2).author, channel=channel,
                               mentions=[], content='А почему?', type=discord.MessageType.reply, reference=ref)

    async def test_reply_to_ari_without_ping_uses_current_authors_history(self):
        self.llm.ask.return_value = 'Так быстрее.'
        for cached in (False, True):
            with self.subTest(cached=cached):
                msg = self.chat_reply()
                if cached:
                    msg.reference._state = Mock(_get_message=Mock(return_value=msg.reference.resolved))
                    msg.reference.resolved = None
                await ari.on_message(msg)
                self.llm.ask.assert_called_once_with('2', 'А почему?', False, '', 'User 2',
                                                     reply_to='Я выбрала поезд.')
                msg.channel.send.assert_awaited_once_with('Так быстрее.')
                self.llm.ask.reset_mock()

    async def test_only_direct_replies_to_ari_are_treated_as_chat(self):
        for case in ('ordinary', 'forward', 'other_user', 'other_channel', 'missing', 'deleted', 'command'):
            with self.subTest(case=case):
                msg = self.chat_reply()
                ref = msg.reference
                if case == 'ordinary':
                    msg.type, msg.reference = discord.MessageType.default, None
                elif case == 'forward':
                    ref.type = discord.MessageReferenceType.forward
                elif case == 'other_user':
                    ref.resolved.author = self.context(3).author
                elif case == 'other_channel':
                    ref.channel_id = 11
                    ref.resolved.channel = SimpleNamespace(id=11)
                elif case == 'missing':
                    ref.resolved = None
                elif case == 'deleted':
                    ref.resolved = discord.DeletedReferencedMessage(ref)
                elif case == 'command':
                    msg.content = 'ari!mode'
                await ari.on_message(msg)
                self.llm.ask.assert_not_called()
                msg.channel.send.assert_not_awaited()
                ari.bot.process_commands.assert_awaited_once_with(msg)

    async def test_text_mentions_strip_both_discord_spellings(self):
        msg = self.chat_reply()
        msg.type, msg.reference = discord.MessageType.default, None
        msg.mentions = [ari.bot.user]
        msg.content = '<@!99> А что с <@3>? <@99>'
        await ari.on_message(msg)
        self.llm.ask.assert_called_once_with('2', 'А что с <@3>?', False, '', 'User 2', reply_to='')

    async def test_live_target_by_name_and_mention_through_chat(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        self.vc.channel.voice_states[3] = None
        member = SimpleNamespace(id=3, bot=False, name='max', display_name='Макс Петров')
        self.guild.fetch_member = AsyncMock(return_value=member)
        msg = SimpleNamespace(guild=self.guild, author=self.context(2).author,
                              mentions=[], _state=self.command_bot._connection)
        with (patch.object(ari, 'bot', self.command_bot),
              patch.object(msg._state, 'user', SimpleNamespace(id=99)),
              patch.object(self.command_bot, 'dispatch'),
              patch.object(ari.commands.Context, 'send', new_callable=AsyncMock) as send):
            for target in ('макс ПЕТРОВ', 'Max', '<@3>', '<@!3>'):
                msg.content = 'ari!live ' + target
                await ari.on_message(msg)
                self.assertIn('<@3>', send.call_args.args[0])
                self.assertTrue(ari._requires_name(1, 2))
                self.assertFalse(ari._requires_name(1, 3))
                await ari.normal_cmd.callback(self.context(2))
                self.assertEqual(ari._live_owner(1), 3)
                await ari.normal_cmd.callback(self.context(3))
            msg.content = 'ari!live <@99>'
            msg.mentions = [msg._state.user]
            await ari.on_message(msg)
            self.llm.ask.assert_not_called()
            self.assertIsNone(ari._live_owner(1))

    async def test_live_target_ambiguity_bots_and_transfer(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        self.vc.channel.voice_states.update({3: None, 4: None, 5: None})
        self.guild.get_member = lambda uid: SimpleNamespace(
            id=uid, bot=uid == 5, display_name='Саша', name=f'member{uid}')
        ctx = self.context(2)
        await ari.live_cmd.callback(ctx)
        for target in ('Саша', 'Саш', '<@5>', '<@6>'):
            await ari.live_cmd.callback(ctx, participant=target)
            self.assertEqual(ari._live_owner(1), 2)
        await ari.live_cmd.callback(ctx, participant='<@4>')
        self.assertEqual(ari._live_owner(1), 4)
        await ari.on_voice_state_update(SimpleNamespace(id=4, guild=self.guild),
                                        SimpleNamespace(channel=self.vc.channel), SimpleNamespace(channel=None))
        self.assertIsNone(ari._live_owner(1))

    async def test_live_target_leaves_while_fetching_member(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        self.vc.channel.voice_states[3] = None
        async def fetch(uid):
            self.vc.channel.voice_states.pop(uid)
            return self.context(uid).author
        self.guild.fetch_member = fetch
        await ari.live_cmd.callback(self.context(2), participant='<@3>')
        self.assertNotIn(1, ari.voice_modes)

    async def test_live_acknowledgement_keeps_recording_until_single_final_answer(self):
        with (patch.multiple(ari.config, LIVE_BACKCHANNELS=True, SILENCE_LIMIT_SEC=.8,
                             LIVE_BACKCHANNEL_MIN_SEC=.1, LIVE_BACKCHANNEL_INTERVAL_SEC=10),
              patch.object(ari.listening, 'choose', return_value=('Угу.', self.phrase * 2)) as choose):
            await ari._join_channel(self.guild, self.channel, announce=False)
            await ari.live_cmd.callback(self.context(2))
            reader = self.vc._reader
            await asyncio.to_thread(send_pcm, self.vc, self.phrase)
            await wait_until(self.vc.is_playing)
            choose.assert_called_once_with('Russian', None)
            self.stt.transcribe_pcm16.assert_not_called()
            self.llm.stream_sentences.assert_not_called()
            self.tts.assert_not_called()
            self.assertTrue(self.vc.is_recording())
            self.stt.transcribe_pcm16.return_value = 'Первая часть и продолжение.'
            await asyncio.to_thread(send_pcm, self.vc, self.phrase)
            await wait_until(lambda: self.tts.called)
            self.assertIs(self.vc._reader, reader)
            self.assertEqual(self.stt.transcribe_pcm16.call_count, 1)
            self.assertGreater(len(self.stt.transcribe_pcm16.call_args.args[0]), .4 * 32000)
            self.llm.stream_sentences.assert_called_once()
            self.tts.assert_called_once_with('Новый ответ.')
            choose.assert_called_once()

    async def test_live_preview_does_not_interrupt_or_answer_before_endpoint(self):
        with patch.multiple(ari.config, SILENCE_LIMIT_SEC=1, LIVE_SILENCE_SEC=.6,
                            WHISPER_PREFETCH_SEC=.35, WHISPER_FAST_MAX_SEC=8, LIVE_BACKCHANNEL_MIN_SEC=4):
            await ari._join_channel(self.guild, self.channel, announce=False)
            await ari.live_cmd.callback(self.context(2))
            self.stt.transcribe_pcm16.return_value = 'Как дела?'
            speaker = ari.speakers[1]
            await speaker.say('Предыдущая реплика.')
            await wait_until(self.vc.is_playing)
            previous = self.vc.source
            await asyncio.to_thread(send_pcm, self.vc, self.phrase)
            await wait_until(lambda: self.stt.transcribe_pcm16.called)
            self.assertIs(self.vc.source, previous)
            self.llm.stream_sentences.assert_not_called()
            await wait_until(lambda: self.tts.call_count == 2)
            self.stt.transcribe_pcm16.assert_called_once()
            self.assertFalse(self.stt.transcribe_pcm16.call_args.kwargs['require_wake_word'])
            self.llm.stream_sentences.assert_called_once()

    async def test_normal_preview_keeps_name_requirement_if_live_enabled_mid_pause(self):
        with patch.multiple(ari.config, SILENCE_LIMIT_SEC=.85, LIVE_SILENCE_SEC=.55,
                            WHISPER_PREFETCH_SEC=.35, WHISPER_FAST_MAX_SEC=8, LIVE_BACKCHANNEL_MIN_SEC=4):
            await ari._join_channel(self.guild, self.channel, announce=False)
            self.stt.transcribe_pcm16.return_value = 'Разговор без имени'
            await asyncio.to_thread(send_pcm, self.vc, self.phrase)
            await wait_until(lambda: self.stt.transcribe_pcm16.called)
            self.assertTrue(self.stt.transcribe_pcm16.call_args.kwargs['require_wake_word'])
            await ari.live_cmd.callback(self.context(2))
            await wait_until(lambda: 1 in ari.utterance_locks and not ari.utterance_locks[1].locked()
                             and not self.vc._reader.sink.speaking[2])
            self.stt.transcribe_pcm16.assert_called_once()
            self.llm.stream_sentences.assert_not_called()

    async def test_reactions_follow_live_owner_language_and_normal_cancels_playback(self):
        with (patch.object(ari.config, 'LIVE_BACKCHANNELS', True),
              patch.object(ari.listening, 'choose', return_value=('うん。', self.phrase * 4)) as choose):
            await ari._join_channel(self.guild, self.channel, announce=False)
            pause = self.vc._reader.sink.on_pause
            pause(2)
            await ari.live_cmd.callback(self.context(2))
            pause(3)
            with patch.object(ari.config, 'LIVE_BACKCHANNELS', False):
                pause(2)
            async with ari.utterance_locks.setdefault(1, asyncio.Lock()):
                pause(2)
            choose.assert_not_called()
            self.llm.get_reply_language.return_value = 'Japanese'
            pause(2)
            await wait_until(self.vc.is_playing)
            choose.assert_called_once_with('Japanese', None)
            await ari.normal_cmd.callback(self.context(2))
            await wait_until(lambda: not self.vc.is_playing(), .5)
            self.assertTrue(self.vc.is_recording())
            self.tts.assert_not_called()

    async def test_local_cue_cache_is_separate_by_voice_and_language(self):
        with (tempfile.TemporaryDirectory() as tmp,
              patch.multiple(ari.config, BASE_DIR=tmp, TTS_ENGINE='qwen', QWEN_SPEAKER='Ono_Anna'),
              patch.multiple(ari.listening, _clips={}, _last_answer=0),
              patch.object(ari.tts, 'synthesize_listening', return_value=self.phrase) as synth):
            await ari.listening.prepare()
            self.assertTrue(synth.called)
            ari.listening._clips.clear()
            synth.reset_mock()
            await ari.listening.prepare()
            synth.assert_not_called()
            a = ari.listening.choose('Russian', None)
            b = ari.listening.choose('Russian', a[0])
            self.assertNotEqual(a[0], b[0])
            self.assertIn(ari.listening.choose('Japanese', None)[0], ('うん。', 'うんうん。', 'はい。'))
            ari.config.QWEN_SPEAKER = 'Vivian'
            self.assertIsNone(ari.listening.choose('Russian', None))

    def test_silent_and_overlong_cues_are_rejected_whole(self):
        self.assertFalse(ari.listening._soft_clip(bytes(48000)))
        self.assertFalse(ari.listening._soft_clip(self.phrase * 5))
        clip = ari.listening._soft_clip(bytes(48000) + self.phrase + bytes(48000))
        self.assertGreaterEqual(len(clip), len(self.phrase))
        self.assertLess(len(clip), len(self.phrase) + 15000)

    async def test_live_commands_through_discord_chat_parser(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        msg = SimpleNamespace(guild=self.guild, author=SimpleNamespace(id=2, bot=False),
                              mentions=[], _state=self.command_bot._connection)
        with (patch.object(ari, 'bot', self.command_bot),
              patch.object(msg._state, 'user', SimpleNamespace(id=99)),
              patch.object(self.command_bot, 'dispatch'),
              patch.object(ari.commands.Context, 'send', new_callable=AsyncMock) as send):
            for command, expected in [('ari!live', 'Live'), ('ari!mode', '<@2>'),
                                      ('ari!normal', 'Normal'), ('ari!mode', 'Normal')]:
                msg.content = command
                await ari.on_message(msg)
                send.assert_awaited_once()
                self.assertIn(expected, send.call_args.args[0])
                send.reset_mock()
        self.llm.ask.assert_not_called()

    async def test_only_live_owner_can_interrupt_without_name(self):
        self.vc.channel.voice_states[3] = None
        self.vc._add_ssrc(3, 30)
        await ari._join_channel(self.guild, self.channel, announce=False)
        await ari.live_cmd.callback(self.context(2))
        self.stt.transcribe_pcm16.return_value = 'Сколько будет два плюс два?'
        await ari.speakers[1].say('Предыдущий ответ.')
        await wait_until(self.vc.is_playing)
        source, reader = self.vc.source, self.vc._reader

        await asyncio.to_thread(send_pcm, self.vc, self.phrase, ssrc=30)
        await wait_until(lambda: self.stt.transcribe_pcm16.called and not ari.utterance_locks[1].locked())
        self.assertTrue(self.stt.transcribe_pcm16.call_args.kwargs['require_wake_word'])
        self.llm.stream_sentences.assert_not_called()
        self.assertIs(self.vc.source, source)

        await asyncio.to_thread(send_pcm, self.vc, self.phrase, ssrc=20)
        await wait_until(lambda: self.vc.is_playing() and self.vc.source is not source)
        self.assertFalse(self.stt.transcribe_pcm16.call_args.kwargs['require_wake_word'])
        self.llm.stream_sentences.assert_called_once_with('2', 'Сколько будет два плюс два?', '', '')
        self.assertIs(self.vc._reader, reader)

        self.stt.transcribe_pcm16.return_value = 'Ари, как дела?'
        await ari.handle_utterance(1, 3, b'with name')
        self.llm.stream_sentences.assert_called_with('3', 'Ари, как дела?', '', '')
        await ari.normal_cmd.callback(self.context(2))
        self.stt.transcribe_pcm16.return_value = 'Как дела?'
        await ari.handle_utterance(1, 2, b'no name')
        self.assertEqual(self.llm.stream_sentences.call_count, 2)

    async def test_live_controls_are_local_to_the_current_voice_channel(self):
        owner, other = self.context(2), self.context(3)
        dm = self.context(2)
        dm.guild = None
        await ari.live_cmd.callback(dm)
        await ari.live_cmd.callback(owner)
        self.channel.connect.assert_not_awaited()
        self.assertNotIn(1, ari.voice_modes)
        await ari._join_channel(self.guild, self.channel, announce=False)
        await ari.live_cmd.callback(other)
        self.assertNotIn(1, ari.voice_modes)
        await ari.live_cmd.callback(owner)
        self.vc.channel.voice_states[3] = None
        await ari.live_cmd.callback(other)
        await ari.normal_cmd.callback(other)
        await ari.mode_cmd.callback(other)
        self.assertIn('<@2>', other.send.call_args.args[0])
        self.assertFalse(other.send.call_args.kwargs['allowed_mentions'].users)
        self.assertEqual(ari.voice_modes[1], 2)
        self.assertTrue(ari._requires_name(42, 2))

    async def test_explicit_modes_override_open_default_until_disconnect(self):
        self.vc.channel.voice_states[3] = None
        await ari._join_channel(self.guild, self.channel, announce=False)
        with patch.object(ari.config, 'REQUIRE_WAKE_WORD', False):
            self.assertFalse(ari._requires_name(1, 3))
            await ari.live_cmd.callback(self.context(2))
            self.assertTrue(ari._requires_name(1, 3))
            self.assertFalse(ari._requires_name(1, 2))
            await ari.normal_cmd.callback(self.context(2))
            self.assertTrue(ari._requires_name(1, 2))
            self.assertTrue(ari._requires_name(1, 3))
            await ari.live_cmd.callback(self.context(2))
            await ari._end_voice_session(1)
            self.assertNotIn(1, ari.voice_modes)
            self.assertFalse(ari._requires_name(1, 2))

    async def test_live_resets_on_move_or_leave_but_not_mute_or_unrelated_exit(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        here = SimpleNamespace(channel=self.vc.channel)
        gone = SimpleNamespace(channel=None)
        moved = SimpleNamespace(channel=SimpleNamespace(id=12))
        owner = SimpleNamespace(guild=self.guild, id=2)
        await ari.live_cmd.callback(self.context(2))
        await ari.on_voice_state_update(owner, here, here)
        await ari.on_voice_state_update(SimpleNamespace(guild=self.guild, id=3), here, gone)
        self.assertEqual(ari.voice_modes[1], 2)
        for uid, after in ((2, gone), (2, moved), (99, moved)):
            await ari.live_cmd.callback(self.context(2))
            await ari.on_voice_state_update(SimpleNamespace(guild=self.guild, id=uid), here, after)
            self.assertIsNone(ari.voice_modes[1])
        await ari.live_cmd.callback(self.context(2))
        self.vc.channel.voice_states.pop(2)
        self.assertTrue(ari._requires_name(1, 2))

    async def test_mode_change_does_not_admit_older_or_inflight_speech(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        self.stt.transcribe_pcm16.return_value = 'Привет'
        lock = ari.utterance_locks.setdefault(1, asyncio.Lock())
        async with lock:
            await ari.handle_utterance(1, 2, b'before live')
        await ari.live_cmd.callback(self.context(2))
        await ari.handle_utterance(1, 2, *ari.pending_utterances.pop(1)[2])
        self.llm.stream_sentences.assert_not_called()

        def transcribe(pcm, **kwargs):
            asyncio.run_coroutine_threadsafe(ari.normal_cmd.callback(self.context(2)), self.loop).result(1)
            return 'Привет'
        self.stt.transcribe_pcm16.side_effect = transcribe
        await ari.handle_utterance(1, 2, b'during live')
        self.llm.stream_sentences.assert_not_called()

    def test_prefilter_can_be_bypassed_for_one_person_without_disabling_it(self):
        detector = Mock()
        detector.candidate.return_value = False
        with patch.multiple(stt, _wake_enabled=True, _wake=detector, _model=object(),
                            _decode=Mock(return_value='Привет')):
            self.assertEqual(stt.transcribe_pcm16(b'aa', require_wake_word=False), 'Привет')
            self.assertEqual(stt.transcribe_pcm16(b'bb', require_wake_word=True), '')
        detector.candidate.assert_called_once_with(b'bb', ari.config.WAKE_WORD_RE)

    async def test_conversation_and_interruption_keep_same_reader(self):
        self.stt.transcribe_pcm16.side_effect = ['Разговор в канале', 'Ари, как дела?']
        await ari._join_channel(self.guild, self.channel, announce=False)
        reader = self.vc._reader
        speaker = ari.speakers[1]
        await speaker.say('Длинная реплика.')
        sent = self.vc._connection.send_packet
        await wait_until(lambda: sent.call_count > 8)
        first_source = self.vc.source
        before = sent.call_count
        await asyncio.to_thread(send_pcm, self.vc, self.phrase, realtime=True)
        self.assertGreater(sent.call_count, before)
        await wait_until(lambda: self.stt.transcribe_pcm16.called and not ari.utterance_locks[1].locked())
        self.assertTrue(self.vc.is_playing())
        self.assertIs(self.vc.source, first_source)
        self.llm.stream_sentences.assert_not_called()

        await asyncio.to_thread(send_pcm, self.vc, self.phrase)
        await wait_until(lambda: self.vc.is_playing() and self.vc.source is not first_source)
        self.assertEqual(first_source.read(), b'')
        self.assertEqual(self.stt.transcribe_pcm16.call_count, 2)
        self.llm.stream_sentences.assert_called_once()
        self.tts.assert_called_with('Новый ответ.')
        self.assertTrue(self.vc.is_recording())
        self.assertIs(self.vc._reader, reader)
        self.vc._connection.add_socket_listener.assert_called_once()
        self.vc._connection.remove_socket_listener.assert_not_called()

    async def test_recover_stopped_reader_during_playback_and_stop_on_leave(self):
        await ari._join_channel(self.guild, self.channel, announce=False)
        await ari.speakers[1].say('Длинная реплика.')
        await wait_until(self.vc.is_playing)
        source = self.vc.source
        old = self.vc._reader
        await asyncio.to_thread(self.vc.stop_recording)
        await wait_until(self.vc.is_recording)
        self.assertIsNot(self.vc._reader, old)
        self.assertIs(self.vc.source, source)
        self.assertTrue(self.vc.is_playing())
        self.assertTrue(old.sink._watchdog_task.done())
        task = ari.voice_sessions[1]
        ctx = SimpleNamespace(guild=self.guild, voice_client=self.vc, send=AsyncMock())
        with patch.object(self.vc, 'disconnect', AsyncMock()):
            await ari.leave_cmd.callback(ctx)
        self.assertTrue(task.done())
        self.assertNotIn(1, ari.voice_sessions)
        self.assertFalse(self.vc.is_recording())
        self.assertFalse(self.vc.is_playing())
        self.channel.connect.assert_awaited_once()

    async def test_question_during_greeting_replaces_greeting(self):
        def greeting():
            future = asyncio.run_coroutine_threadsafe(ari.handle_utterance(1, 2, b'first'), self.loop)
            future.result(timeout=1)
            return 'Приветствие.'
        self.llm.generate_greeting.side_effect = greeting
        await ari._join_channel(self.guild, self.channel)
        await wait_until(self.vc.is_playing)
        self.stt.transcribe_pcm16.assert_called_once_with(b'first', require_wake_word=True)
        self.tts.assert_called_once_with('Новый ответ.')
        self.assertNotIn(1, ari.pending_utterances)

    async def test_late_recording_start_cannot_outlive_leave(self):
        started, release = threading.Event(), threading.Event()
        start_recording = self.vc.start_recording
        def delayed_start(sink):
            started.set()
            release.wait(2)
            start_recording(sink)
        speaker = ari.speakers[1] = ari.Speaker(self.vc, self.loop)
        with patch.object(self.vc, 'start_recording', delayed_start):
            ari.voice_sessions[1] = self.loop.create_task(
                ari._receive_voice(self.guild, speaker, asyncio.Event()))
            self.assertTrue(await asyncio.to_thread(started.wait, 1))
            await ari._end_voice_session(1)
            release.set()
            await wait_until(lambda: self.vc._connection.remove_socket_listener.called)
        self.assertFalse(self.vc.is_recording())
        self.assertNotIn(1, ari.voice_sessions)


if __name__ == '__main__':
    unittest.main()
