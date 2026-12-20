"""Recognition settings and filters without loading model weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import stt


class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.model = Mock()
        self.model.transcribe.return_value = ([], None)
        for p in (patch.multiple(stt, _model=self.model, _wake_enabled=False),
                  patch.multiple(stt.config, WHISPER_FAST_MAX_SEC=8, WHISPER_BEAM_SIZE=5)):
            p.start()
            self.addCleanup(p.stop)

    def test_fast_path_changes_only_timing_options_and_keeps_whole_audio(self):
        for samples, fast in [(32000, True), (128000, True), (128001, False)]:
            with self.subTest(samples=samples):
                stt.transcribe_pcm16(bytes(samples * 2))
                call = self.model.transcribe.call_args
                self.assertEqual(len(call.args[0]), samples)
                opts = call.kwargs
                self.assertEqual(opts['language'], 'ru')
                self.assertTrue(opts['vad_filter'])
                self.assertEqual(opts['beam_size'], 5)
                self.assertEqual(opts['hotwords'], stt.config.WHISPER_HOTWORDS or None)
                self.assertEqual(opts['without_timestamps'], fast)
                self.assertEqual(opts['word_timestamps'], not fast)
                self.assertEqual(opts['hallucination_silence_threshold'], None if fast else 2.)
                self.assertNotIn('max_new_tokens', opts)
        with patch.object(stt.config, 'WHISPER_FAST_MAX_SEC', 0):
            stt.transcribe_pcm16(bytes(32000))
        self.assertTrue(self.model.transcribe.call_args.kwargs['word_timestamps'])

    def test_short_answer_still_filters_noise_and_hallucinations(self):
        def segment(text, probability=.01, confidence=-.1):
            return SimpleNamespace(text=text, no_speech_prob=probability, avg_logprob=confidence,
                                   compression_ratio=1.2)
        self.model.transcribe.return_value = ([
            segment('Редактор субтитров'), segment('угу угу угу'),
            segment('Случайный шум', .9, -1.5), segment('Ари, как дела?')], None)
        self.assertEqual(stt.transcribe_pcm16(bytes(64000)), 'Ари, как дела?')

    def test_warmup_runs_lazy_decoder_and_vad_without_returning_text(self):
        ran = []
        def segments():
            ran.append(True)
            yield object()
        self.model.transcribe.side_effect = [(segments(), None), ([], None)]
        self.assertIsNone(stt.warmup())
        self.assertEqual(ran, [True])
        trial, regular = self.model.transcribe.call_args_list
        self.assertFalse(trial.kwargs['vad_filter'])
        self.assertTrue(regular.kwargs['vad_filter'])
        self.assertNotIn('max_new_tokens', regular.kwargs)


if __name__ == '__main__':
    unittest.main()
