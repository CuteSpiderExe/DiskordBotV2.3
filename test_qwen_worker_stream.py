"""CPU-only checks for the worker protocol. All model calls are mocked."""

import base64
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from audio_pcm import Stereo48kStream, stereo48k
from qwen_stream import decode_chunks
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


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.windows = []

        def decode(batch):
            codes = batch["audio_codes"][0]
            self.windows.append(codes)
            return [np.repeat(codes[:, 0], 1920).astype(np.float32)], 24000

        self.tokenizer = SimpleNamespace(get_decode_upsample_rate=lambda: 1920,
                                         get_output_sample_rate=lambda: 24000, decode=decode)
        self.codes = np.repeat(np.arange(127)[:, None], 16, axis=1)
        # The bot's test environment doesn't need PyTorch or a GPU.
        torch = SimpleNamespace(cat=lambda items, dim: np.concatenate(items, axis=dim))
        modules = patch.dict(sys.modules, torch=torch)
        modules.start()
        self.addCleanup(modules.stop)

    def test_bounded_history_first_block_and_short_final_block(self):
        chunks = ((self.codes[i:i + 12], {"offset": i}) for i in range(0, len(self.codes), 12))
        stream = decode_chunks(self.tokenizer, chunks)
        first = next(stream)
        self.assertEqual(len(first[0]), 12 * 1920)
        self.assertEqual(len(self.windows), 1)
        blocks = [first, *stream]
        for window, (_, rate, timing) in zip(self.windows, blocks):
            offset = timing["offset"]
            np.testing.assert_array_equal(window, self.codes[max(0, offset - 96):offset + 12])
            self.assertEqual(rate, 24000)
        np.testing.assert_array_equal(np.concatenate([pcm for pcm, _, _ in blocks]),
                                      np.repeat(self.codes[:, 0], 1920))
        list(decode_chunks(self.tokenizer, [(self.codes[:1], {})]))
        self.assertEqual(len(self.windows[-1]), 1)

    def test_bad_decode_never_changes_playback_duration_silently(self):
        self.tokenizer.decode = lambda batch: ([np.zeros(1919)], 24000)
        with self.assertRaisesRegex(ValueError, "sample count"):
            list(decode_chunks(self.tokenizer, [(self.codes[:1], {})]))
        with self.assertRaisesRegex(ValueError, "shape"):
            list(decode_chunks(self.tokenizer, [(self.codes[:, :15], {})]))

    def test_pinned_adapter_validates_preserves_parameters_and_never_retries_after_audio(self):
        core = SimpleNamespace(tts_model_type="custom_voice", tts_model_size="1b7",
                               speech_tokenizer=self.tokenizer)

        class Faster:
            _prepare_generation_custom = Mock(return_value=(core, *range(6)))

        model = Faster()
        model.model = Mock(model=core)
        model.predictor_graph, model.talker_graph = object(), object()
        model.generate_custom_voice_streaming = Mock(return_value=[])
        package = SimpleNamespace(__version__="0.5.4", FasterQwen3TTS=Faster)

        def generate(**kwargs):
            yield self.codes[:12], {"total_steps_so_far": 12}
            raise InterruptedError()

        streaming = SimpleNamespace(fast_generate_streaming=Mock(side_effect=generate))
        request = dict(text="今日はとてもいい天気ですね。一緒に散歩に行きませんか？",
                       language="Japanese", speaker="Ono_Anna", style="whisper", stream=True)
        args = SimpleNamespace(runtime="faster", max_tokens=768)
        out = []
        with patch.dict(sys.modules, {"faster_qwen3_tts": package, "faster_qwen3_tts.streaming": streaming}):
            respond(model, request, args, True, out.append)
            self.assertTrue(out[0]["partial"])
            self.assertEqual(out[1:], [{"cancelled": True}])
            model.model._validate_languages.assert_called_once_with(["Japanese"])
            model.model._validate_speakers.assert_called_once_with(["Ono_Anna"])
            model._prepare_generation_custom.assert_called_once_with(
                text=request["text"], language="Japanese", speaker="Ono_Anna",
                instruct=delivery_instruction("whisper", "Japanese"), non_streaming_mode=True)
            streaming.fast_generate_streaming.assert_called_once_with(
                talker=0, config=1, talker_input_embeds=2, attention_mask=3,
                trailing_text_hiddens=4, tts_pad_embed=5, predictor_graph=model.predictor_graph,
                talker_graph=model.talker_graph, chunk_size=12, temperature=.8, top_p=.9, max_new_tokens=768)
            model.generate_custom_voice_streaming.assert_not_called()
            package.__version__ = "0.5.5"
            respond(model, request, args, True, out.append)
            model.generate_custom_voice_streaming.assert_called_once()
            streaming.fast_generate_streaming.assert_called_once()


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
