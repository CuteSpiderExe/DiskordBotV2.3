"""CPU-only checks for the worker protocol. All model calls are mocked."""

import base64
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from audio_pcm import Stereo48kStream, stereo48k
from qwen_worker import respond, warmup_model
from voice_style import delivery_instruction


class AudioStreamTests(unittest.TestCase):
    def test_irregular_splits_match_one_conversion_byte_for_byte(self):
        mono = np.random.default_rng(7).uniform(-0.5, 0.5, 53147).astype(np.float32)
        for rate in (24000, 44100, 48000):
            with self.subTest(rate=rate):
                stream = Stereo48kStream()
                chunks = np.split(mono, [7, 2517, 13451, 23040, 45111, 53146])
                blocks = [stream.push(chunk, rate) for chunk in chunks]
                self.assertTrue(any(blocks))
                self.assertTrue(all(len(block) % 3840 == 0 for block in blocks))
                self.assertEqual(b"".join(blocks) + stream.finish(), stereo48k(mono, rate))

    def test_short_tail_and_empty_stream(self):
        stream = Stereo48kStream()
        self.assertEqual(stream.finish(), b"")
        mono = np.full(150, 0.5, dtype=np.float32)
        self.assertEqual(stream.push(mono, 24000), b"")
        self.assertEqual(stream.finish(), stereo48k(mono, 24000))
        self.assertEqual(stream.finish(), b"")


class WorkerStreamTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(runtime="faster", max_tokens=768)
        self.request = dict(text="Привет. Я расскажу тебе кое-что по секрету.",
                            style="whisper", speaker="Ono_Anna", stream=True)
        self.model = Mock()
        self.chunk = np.full(23040, 0.25, dtype=np.float32)
        self.out = []

    def run_request(self, can_stream=True):
        respond(self.model, self.request, self.args, can_stream, self.out.append)

    def test_one_call_early_audio_and_final_message_at_exact_chunk_boundary(self):
        def generate():
            yield self.chunk, 24000, {"total_steps_so_far": 12, "is_final": False}
            self.assertTrue(self.out[0]["partial"])
            yield self.chunk, 24000, {"total_steps_so_far": 24, "is_final": False}

        self.args.max_tokens = 24
        self.model.generate_custom_voice_streaming.return_value = generate()
        self.run_request()
        self.model.generate_custom_voice_streaming.assert_called_once_with(
            text=self.request["text"], speaker="Ono_Anna", language="Russian",
            instruct=delivery_instruction("whisper", "Russian"), temperature=0.8,
            top_p=0.9, max_new_tokens=24, chunk_size=12, non_streaming_mode=True)
        self.model.generate_custom_voice.assert_not_called()
        self.assertEqual([row.get("partial") for row in self.out], [True, True, None])
        self.assertTrue(self.out[-1]["limit"])
        pcm = b"".join(base64.b64decode(row["pcm"]) for row in self.out)
        self.assertEqual(pcm, stereo48k(np.tile(self.chunk, 2), 24000))

    def test_early_eos_and_no_audio_still_terminate(self):
        self.model.generate_custom_voice_streaming.return_value = []
        self.run_request()
        self.assertEqual(self.out, [{"pcm": ""}])
        self.out.clear()
        self.model.generate_custom_voice_streaming.return_value = [
            (self.chunk[:1920], 24000, {"total_steps_so_far": 1, "is_final": True})]
        self.run_request()
        self.assertNotIn("limit", self.out[-1])
        self.assertNotIn("partial", self.out[-1])
        self.assertEqual(len(self.out), 2)

    def test_cancellation_or_error_after_audio_has_only_one_terminal_message(self):
        def generate(error):
            yield self.chunk, 24000, {"total_steps_so_far": 12}
            raise error

        for error, final in [(InterruptedError(), {"cancelled": True}),
                             (ValueError("bad audio"), {"error": "bad audio"})]:
            with self.subTest(error=error):
                self.out.clear()
                self.model.generate_custom_voice_streaming.return_value = generate(error)
                self.run_request()
                self.assertTrue(self.out[0]["partial"])
                self.assertEqual(self.out[1:], [final])

    def test_no_stream_if_unsupported_or_not_requested(self):
        self.model.generate_custom_voice.return_value = ([self.chunk], 24000)
        self.run_request(can_stream=False)
        self.request.pop("stream")
        self.run_request()
        self.model.generate_custom_voice_streaming.assert_not_called()
        self.assertEqual(len(self.out), 2)
        self.assertTrue(all(set(row) == {"pcm"} for row in self.out))

    def test_short_retry_and_listening_never_release_discarded_audio(self):
        self.request["text"] = "Да!"
        runaway = np.zeros(64 * 1920, dtype=np.float32)
        self.model.generate_custom_voice.side_effect = [
            ([runaway], 24000), ([self.chunk], 24000), ([runaway], 24000)]
        self.run_request()
        self.request["style"] = "listening"
        self.run_request()
        self.model.generate_custom_voice_streaming.assert_not_called()
        calls = self.model.generate_custom_voice.call_args_list
        self.assertEqual([call.kwargs["max_new_tokens"] for call in calls], [64, 768, 24])
        self.assertEqual(len(self.out), 2)
        self.assertEqual(base64.b64decode(self.out[0]["pcm"]), stereo48k(self.chunk, 24000))
        self.assertEqual(self.out[1], {"pcm": "", "limit": True})

    def test_warmup_consumes_the_stream_without_a_second_synthesis(self):
        generated = []

        def generate():
            yield self.chunk, 24000, {"total_steps_so_far": 12}
            generated.append(True)

        self.model.generate_custom_voice_streaming.return_value = generate()
        warmup_model(self.model, "Ono_Anna", "natural", stereo48k, stream=True)
        self.assertEqual(generated, [True])
        self.model.generate_custom_voice_streaming.assert_called_once()
        self.model.generate_custom_voice.assert_not_called()


if __name__ == "__main__":
    unittest.main()
