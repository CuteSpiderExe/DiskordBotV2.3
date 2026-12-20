"""Локальная проверка py-cord. Вместо Discord используем транспорт в памяти."""

import asyncio
import re
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import discord
from discord.voice import VoiceClient
import numpy as np

import bot as ari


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


def send_pcm(vc, pcm, *, realtime=False):
    """Кодируем PCM в Opus и передаём кадры прямо в роутер принимающей стороны."""
    encoder = discord.opus.Encoder()
    router = vc._reader.packet_router
    start = time.monotonic()
    for n, i in enumerate(range(0, len(pcm), 3840)):
        frame = pcm[i:i + 3840].ljust(3840, b'\0')
        router.feed_rtp(SimpleNamespace(ssrc=20, sequence=n, timestamp=n * 960,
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
        self.stt.transcribe_pcm16.assert_called_once_with(b'first')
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
