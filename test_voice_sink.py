import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import voice_sink


class FakeVad:
    def __init__(self, mode):
        self.frames = []

    def is_speech(self, frame, rate):
        self.frames.append(frame)
        return frame[:2] == b'\x01\x00'


class VoiceSinkTests(unittest.IsolatedAsyncioTestCase):
    def test_voice_singing_request_detection(self):
        import re
        tree = ast.parse(Path('bot.py').read_text(encoding='utf-8'))
        function = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                        and n.name == '_is_singing_request')
        scope = {'re': re}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'bot.py', 'exec'), scope)
        detect = scope['_is_singing_request']
        for text in ('Ари, спой песенку', 'Ари, напой что-нибудь', 'Ари, можешь спеть?'):
            self.assertTrue(detect(text), text)
        for text in ('Ари, не пой', 'Ари, не надо петь', 'Ари, не спой случайно',
                     'Мне нравится петь', 'Что такое пение?'):
            self.assertFalse(detect(text), text)

    async def asyncSetUp(self):
        self.results = []
        self.playing = False
        self.patches = [patch.object(voice_sink.webrtcvad, 'Vad', FakeVad),
                        patch.object(voice_sink.config, 'MIN_UTTERANCE_SEC', .04),
                        patch.object(voice_sink.config, 'SILENCE_LIMIT_SEC', 1.0)]
        for p in self.patches:
            p.start()

        async def received(uid, pcm):
            self.results.append((uid, pcm))

        self.sink = voice_sink.VoiceSink(asyncio.get_running_loop(), received,
                                        lambda: self.playing, bot_id=99)
        self.speech = b'\x01\x00' * 320
        self.quiet = b'\x02\x00' * 320
        self.packet = SimpleNamespace(pcm=b'\x01\x00' * 1920)

    async def asyncTearDown(self):
        self.sink.cleanup()
        await asyncio.sleep(0)
        for p in reversed(self.patches):
            p.stop()

    async def drain(self):
        await asyncio.sleep(0)
        await asyncio.sleep(0)

    async def test_preserves_lead_internal_pause_and_tail(self):
        frames = [self.quiet, self.speech, self.quiet, self.speech, self.quiet]
        for i, frame in enumerate(frames):
            self.sink._accept_frame(1, frame, i * .02)
        self.sink._expire(2)
        await self.drain()
        self.assertEqual(self.results, [(1, b''.join(frames))])

    async def test_shorter_wait_only_for_the_selected_live_participant(self):
        self.sink.is_live = lambda uid: uid == 1
        with patch.multiple(voice_sink.config, LIVE_SILENCE_SEC=.55, LIVE_BACKCHANNEL_MIN_SEC=4):
            for uid in (1, 2):
                self.sink._accept_frame(uid, self.speech, 10)
                self.sink._accept_frame(uid, self.speech, 10.02)
                self.sink._expire(10.56)
                self.assertTrue(self.sink.speaking[uid])
                self.sink._expire(10.58)
                self.assertEqual(self.sink.speaking[uid], uid == 2)
                self.sink._expire(11.05)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2), (2, self.speech * 2)])

    async def test_buffered_silence_in_live_uses_same_threshold_as_missing_packets(self):
        self.sink.is_live = lambda uid: True
        with patch.multiple(voice_sink.config, LIVE_SILENCE_SEC=.55, LIVE_BACKCHANNEL_MIN_SEC=4):
            for frame in [self.speech] * 2 + [self.quiet] * 27:
                self.sink._accept_frame(1, frame, 1)
            self.assertTrue(self.sink.speaking[1])
            self.sink._accept_frame(1, self.quiet, 1)
            self.assertFalse(self.sink.speaking[1])
            self.sink._expire(3)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2 + self.quiet * 28)])

    async def test_live_keeps_full_pause_after_hesitation_for_long_speech_and_when_disabled(self):
        self.sink.is_live = lambda uid: True
        with patch.multiple(voice_sink.config, LIVE_SILENCE_SEC=.55, LIVE_BACKCHANNEL_MIN_SEC=4):
            self.sink._accept_frame(1, self.speech, 1)
            self.sink._accept_frame(1, self.speech, 1.3)
            self.sink._expire(2)
            self.assertTrue(self.sink.speaking[1])
            self.sink._expire(2.4)
            for i in range(205):
                self.sink._accept_frame(1, self.speech, 3 + i * .02)
            self.sink._expire(7.8)
            self.assertTrue(self.sink.speaking[1])
            self.sink._expire(8.2)
            self.sink._accept_frame(1, self.speech, 9)
            self.sink._accept_frame(1, self.speech, 9.02)
            self.assertEqual(self.sink._silence_limit(1), .55)
            with patch.object(voice_sink.config, 'LIVE_SILENCE_SEC', 0):
                self.sink._expire(9.8)
                self.assertTrue(self.sink.speaking[1])
                self.sink._expire(10.1)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2), (1, self.speech * 205), (1, self.speech * 2)])

    async def test_listening_pause_preserves_entire_phrase_and_fires_once(self):
        self.sink.on_pause = lambda uid: None
        with patch.object(voice_sink.config, 'LIVE_BACKCHANNEL_MIN_SEC', 4):
            for i in range(199):
                self.sink._accept_frame(1, self.speech, i * .02)
            self.assertIsNone(self.sink._listening_pause(4.2))
            self.sink._accept_frame(1, self.speech, 4.3)
            for i in range(10):
                self.sink._accept_frame(1, self.quiet, 4.32 + i * .02)
            self.assertEqual(self.sink._listening_pause(4.5), 1)
            self.assertIsNone(self.sink._listening_pause(4.6))
            self.sink._accept_frame(1, self.speech, 4.7, playing=True)
            self.assertIsNone(self.sink._listening_pause(4.75))
            self.assertIsNone(self.sink._listening_pause(5.3))
            self.assertFalse(self.results)
            self.sink._expire(6)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 200 + self.quiet * 10 + self.speech)])

    async def test_no_listening_pause_for_half_duplex_or_multiple_people(self):
        self.sink.on_pause = lambda uid: None
        with patch.object(voice_sink.config, 'LIVE_BACKCHANNEL_MIN_SEC', .02):
            self.sink.full_duplex = False
            self.sink._accept_frame(1, self.speech, 0)
            self.assertIsNone(self.sink._listening_pause(.2))
            self.sink.full_duplex = True
            self.sink._accept_frame(2, self.speech, .15)
            self.assertIsNone(self.sink._listening_pause(.2))

    async def test_users_have_independent_detectors_and_buffers(self):
        for uid in (1, 2, 1, 2):
            self.sink._accept_frame(uid, self.speech, .1)
        self.assertIsNot(self.sink.vads[1], self.sink.vads[2])
        self.assertEqual(len(self.sink.vads[1].frames), 2)
        self.sink._expire(2)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2), (2, self.speech * 2)])

    async def test_padding_does_not_make_short_noise_a_valid_phrase(self):
        for _ in range(20):
            self.sink._accept_frame(1, self.quiet, 0)
        self.sink._accept_frame(1, self.speech, .1)
        self.sink._accept_frame(1, self.quiet, .2)
        self.sink._expire(2)
        await self.drain()
        self.assertEqual(self.results, [])

    async def test_timer_finalizes_once_without_more_packets(self):
        for _ in range(2):
            self.sink._accept_frame(1, self.speech, 0)
        await asyncio.sleep(.15)
        self.sink._expire(100)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2)])

    async def test_preview_is_discarded_if_even_one_more_frame_arrives(self):
        from unittest.mock import AsyncMock
        for tail in (self.speech, self.quiet):
            self.sink.prefetch = AsyncMock(return_value='partial')
            now = voice_sink.time.monotonic()
            for _ in range(2):
                self.sink._accept_frame(1, self.speech, now)
            with patch.multiple(voice_sink.config, WHISPER_PREFETCH_SEC=.35,
                                WHISPER_FAST_MAX_SEC=8, LIVE_BACKCHANNEL_MIN_SEC=4):
                self.sink._start_preview(now + .45)
                self.assertFalse(self.sink._previews)
                self.sink._start_preview(now + .67)
                await self.drain()
                self.sink._accept_frame(1, tail, now + .74)
                self.sink._start_preview(now + 1.42)
                self.sink._expire(now + 2)
            await self.drain()
            self.sink.prefetch.assert_awaited_once_with(1, self.speech * 2)
            self.assertEqual(self.results.pop(), (1, self.speech * 2 + tail))
            self.assertFalse(self.sink._previews)

    async def test_sink_cleanup_cancels_outstanding_preview(self):
        waiting = asyncio.Event()

        async def prepare(uid, pcm):
            await waiting.wait()
        self.sink.prefetch = prepare
        now = voice_sink.time.monotonic()
        for _ in range(2):
            self.sink._accept_frame(1, self.speech, now)
        with patch.multiple(voice_sink.config, WHISPER_PREFETCH_SEC=.35,
                            WHISPER_FAST_MAX_SEC=8, LIVE_BACKCHANNEL_MIN_SEC=4):
            self.sink._start_preview(now + .7)
        task = self.sink._previews[1]
        await asyncio.sleep(0)
        self.sink.cleanup()
        await self.drain()
        self.assertTrue(task.cancelled())
        self.assertFalse(self.results)

    async def test_half_duplex_flushes_accepted_phrase_and_discards_playback(self):
        self.sink.full_duplex = False
        for _ in range(2):
            self.sink._accept_frame(1, self.speech, 0)
        self.playing = True
        self.sink.write(self.packet, 1)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2)])
        self.assertFalse(self.sink.vads)

    async def test_playback_boundaries_preserve_frames_and_vad_state(self):
        self.sink.write(self.packet, 1)
        vad = self.sink.vads[1]
        self.playing = True
        for _ in range(2):
            self.sink.write(self.packet, 1)
            self.sink.write(self.packet, SimpleNamespace(id=2))
        # watchdog must not flush either speaker just because Ari is talking.
        await asyncio.sleep(.15)
        self.assertFalse(self.results)
        self.playing = False
        self.sink.write(self.packet, 1)
        self.assertIs(self.sink.vads[1], vad)
        self.sink._expire(float('inf'))
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 4), (2, self.speech * 2)])

    async def test_watchdog_delivers_during_playback_without_more_packets(self):
        self.playing = True
        with patch.object(voice_sink.config, 'SILENCE_LIMIT_SEC', .03):
            for _ in range(2):
                self.sink.write(self.packet, 1)
            await asyncio.sleep(.23)
        self.assertEqual(self.results, [(1, self.speech * 2)])

    async def test_delayed_packets_do_not_split_name_from_question(self):
        self.playing = True
        quiet = SimpleNamespace(pcm=b'\x02\x00' * 1920)
        # 700 ms of silence delivered over 1.12 s by a slow audio thread.
        packets = [self.packet] * 2 + [quiet] * 35 + [self.packet] * 2
        clock = SimpleNamespace(monotonic=lambda: now)
        with patch.object(voice_sink, 'time', clock):
            for i, packet in enumerate(packets):
                now = i * .032
                self.sink.write(packet, 1)
            self.sink._expire(now + 1.01)
        await self.drain()
        expected = self.speech * 2 + self.quiet * 35 + self.speech * 2
        self.assertEqual(self.results, [(1, expected)])

    async def test_buffered_silence_and_missing_packets_both_end_phrases(self):
        self.playing = True
        quiet = b'\x02\x00' * 1920
        # Buffered audio arriving in a single batch still has a real pause.
        pcm = self.packet.pcm * 2 + quiet * 50 + self.packet.pcm * 2 + quiet * 30
        with patch.object(voice_sink, 'time', SimpleNamespace(monotonic=lambda: 10)):
            self.sink.write(SimpleNamespace(pcm=pcm), 1)
        self.sink._expire(10.39)
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2 + self.quiet * 50)])
        self.sink._expire(10.41)
        await self.drain()
        self.assertEqual(self.results[1:], [(1, self.speech * 2 + self.quiet * 30)])

    async def test_bot_and_unknown_sources_do_not_reach_vad(self):
        self.playing = True
        for user in (99, SimpleNamespace(id=99), SimpleNamespace(id=42, bot=True), None):
            self.sink.write(self.packet, user)
        self.assertFalse(self.sink.vads)
        self.assertFalse(self.sink.buffers)

    async def test_packet_fragments_are_processed_as_complete_frames(self):
        # Four 10 ms stereo packets become two 20 ms mono VAD frames.
        for _ in range(4):
            self.sink._handle(SimpleNamespace(pcm=b'\x01\x00' * 960), 1)
        self.assertEqual(len(self.sink.vads[1].frames), 2)
        self.sink._expire(float('inf'))
        await self.drain()
        self.assertEqual(self.results, [(1, self.speech * 2)])

    async def test_factory_binds_mode_and_bot_id_to_current_session(self):
        # Load only the factory: importing bot.py would load models/connectors.
        tree = ast.parse(Path('bot.py').read_text(encoding='utf-8'))
        factory = next(n for n in tree.body if isinstance(n, ast.FunctionDef)
                       and n.name == '_make_sink')
        sp = SimpleNamespace(busy=True, speaking=False)
        from unittest.mock import AsyncMock
        handler = AsyncMock()
        scope = dict(discord=SimpleNamespace(Guild=object),
                     speakers={1: sp}, config=SimpleNamespace(VOICE_FULL_DUPLEX=True),
                     bot=SimpleNamespace(loop=asyncio.get_running_loop(), user=SimpleNamespace(id=99)),
                     VoiceSink=voice_sink.VoiceSink, handle_utterance=handler)
        exec(compile(ast.Module(body=[factory], type_ignores=[]), 'bot.py', 'exec'), scope)
        sink = scope['_make_sink'](SimpleNamespace(id=1))
        self.addCleanup(sink.cleanup)
        self.assertFalse(sink.is_bot_speaking())
        sp.speaking = True
        self.assertTrue(sink.is_bot_speaking())
        self.assertTrue(sink.full_duplex)
        self.assertEqual(sink.bot_id, 99)
        scope['speakers'].clear()
        await sink.on_utterance(1, b'stale')
        handler.assert_not_awaited()

    async def test_sing_command_queues_one_song_and_respects_busy(self):
        from unittest.mock import AsyncMock
        tree = ast.parse(Path('bot.py').read_text(encoding='utf-8'))
        command = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                       and n.name == 'sing_cmd')
        command.decorator_list = []
        speaker = SimpleNamespace(busy=False, vc=SimpleNamespace(is_connected=lambda: True),
                                  say=AsyncMock())
        ctx = SimpleNamespace(guild=SimpleNamespace(id=1), author=SimpleNamespace(id=2), send=AsyncMock())
        activity = {}
        scope = dict(commands=SimpleNamespace(Context=object), speakers={1: speaker},
                     config=SimpleNamespace(TTS_ENGINE='qwen'), asyncio=asyncio,
                     time=SimpleNamespace(monotonic=lambda: 10), utterance_locks={},
                     last_activity=activity, last_human_activity={}, last_idle_song={}, conversation_languages={},
                     pending_utterances={}, banter_sessions={}, handle_utterance=AsyncMock(),
                     _touch_activity=lambda gid: activity.update({gid: 10}),
                     llm=SimpleNamespace(get_reply_language=lambda key: 'Japanese',
                         generate_idle_chatter=lambda singing, language: '[singing] ' + language))
        exec(compile(ast.Module(body=[command], type_ignores=[]), 'bot.py', 'exec'), scope)
        await scope['sing_cmd'](ctx)
        speaker.say.assert_awaited_once_with('[singing] Japanese')
        speaker.say.reset_mock()
        speaker.busy = True
        await scope['sing_cmd'](ctx)
        speaker.say.assert_not_awaited()

    async def test_complete_answer_is_queued_once_after_stream_ends(self):
        from unittest.mock import Mock
        import request_control
        tree = ast.parse(Path('bot.py').read_text(encoding='utf-8'))
        process = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                       and n.name == '_process_utterance')
        worker = next(n for n in process.body if isinstance(n, ast.FunctionDef)
                      and n.name == '_stream_worker')
        speaker = SimpleNamespace(say_threadsafe=Mock())
        def stream(*args):
            yield 'Первое предложение.'
            speaker.say_threadsafe.assert_not_called()
            yield 'Второе предложение.'
            speaker.say_threadsafe.assert_not_called()
        scope = dict(speaker=speaker, llm=SimpleNamespace(stream_sentences=stream,
                     prepare_voice_answer=lambda key, text: text),
                     uid=1, text='вопрос', status='', name='', t1=0,
                     time=SimpleNamespace(monotonic=lambda: 1, strftime=lambda fmt: 'now'),
                     request_control=request_control)
        exec(compile(ast.Module(body=[worker], type_ignores=[]), 'bot.py', 'exec'), scope)
        scope['_stream_worker']()
        speaker.say_threadsafe.assert_called_once_with(
            'Первое предложение. Второе предложение.')
        speaker.say_threadsafe.reset_mock()
        def broken_stream(*args):
            yield 'Незаконченный ответ.'
            raise RuntimeError('stream failed')
        scope['llm'].stream_sentences = broken_stream
        with self.assertRaises(RuntimeError):
            scope['_stream_worker']()
        speaker.say_threadsafe.assert_not_called()

    async def test_speech_during_idle_generation_is_handled_and_idle_discarded(self):
        from unittest.mock import AsyncMock
        tree = ast.parse(Path('bot.py').read_text(encoding='utf-8'))
        watcher = next(n for n in tree.body if isinstance(n, ast.AsyncFunctionDef)
                       and n.name == 'idle_watcher')
        sessions, activity, pending = {1: True}, {1: 0}, {}
        speaker = SimpleNamespace(busy=False, say=AsyncMock())
        handler = AsyncMock()
        def generate(singing=False, language='Russian'):
            self.assertEqual(language, 'Japanese')
            activity[1] = 100
            pending[1] = {2: (b'speech', True)}
            sessions[1] = False
            return 'obsolete idle'
        scope = dict(discord=SimpleNamespace(Guild=object),
                     asyncio=SimpleNamespace(sleep=AsyncMock(), Lock=asyncio.Lock,
                                             to_thread=asyncio.to_thread),
                     time=SimpleNamespace(monotonic=lambda: 100),
                     config=SimpleNamespace(IDLE_CHATTER_SEC=1, IDLE_SONG_SEC=300),
                     last_human_activity={1: 0}, last_idle_song={}, conversation_languages={1: 'Japanese'},
                     voice_sessions=sessions, last_activity=activity,
                     pending_utterances=pending, utterance_locks={}, speakers={1: speaker},
                     bot=SimpleNamespace(user=SimpleNamespace(id=99)),
                     llm=SimpleNamespace(generate_idle_chatter=generate),
                     handle_utterance=handler, _touch_activity=lambda gid: None)
        exec(compile(ast.Module(body=[watcher], type_ignores=[]), 'bot.py', 'exec'), scope)
        guild = SimpleNamespace(id=1, voice_client=SimpleNamespace(
            is_connected=lambda: True, channel=SimpleNamespace(voice_states={2: None})))
        await scope['idle_watcher'](guild)
        speaker.say.assert_not_awaited()
        handler.assert_awaited_once_with(1, 2, b'speech', True)


if __name__ == '__main__':
    unittest.main()
