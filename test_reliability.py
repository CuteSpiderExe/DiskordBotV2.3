import asyncio
import concurrent.futures
import contextvars
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import request_control


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class MemoryTests(unittest.TestCase):
    def test_conversation_ends_cleanly_and_memory_matches_the_spoken_reply(self):
        closed = threading.Event()
        def chunks():
            try:
                yield {'message': {'content': '[amused] Ого! '}}
                yield {'message': {'content': 'Я бы с радостью поехала с тобой.'}}
                yield {'message': {'content': ' А ещё'}}
                self.fail('The unneeded monologue should not be generated')
            finally:
                closed.set()
        self.client.chat.return_value = chunks()
        question = 'А ты поехала бы на море?'
        answer = list(self.llm.stream_sentences('a', question))
        self.assertEqual(answer, ['[amused] Ого! Я бы с радостью поехала с тобой.'])
        self.assertTrue(closed.is_set())
        recent = self.memory.entry('a')['recent']
        self.assertEqual(recent[-2]['content'], question)
        self.assertEqual(recent[-1]['content'], 'Ого! Я бы с радостью поехала с тобой.')

    def test_streaming_number_and_abbreviation_are_not_false_sentence_boundaries(self):
        self.client.chat.return_value = iter(
            {'message': {'content': s}} for s in (
                'Примерное значение числа пи с двумя знаками равно 3.', '14.', ' А теперь'))
        self.assertEqual(list(self.llm.stream_sentences('a', 'Чему равно число пи?')),
                         ['Примерное значение числа пи с двумя знаками равно 3.14.'])
        self.assertIsNone(self.llm._turn_end('Я вчера видела очень старый дом на ул. Мира.'))
        self.assertIsNone(self.llm._turn_end('Она прошептала мне прямо на ухо «Не бойся! Я рядом'))

    def test_opening_question_does_not_cut_off_the_answer(self):
        for question, intro, answer in [
                ('Сколько будет дважды два?', 'А ты знаешь, сколько будет дважды два?', ' Четыре.'),
                ('Ари, как дела?', 'Как дела?', ' Всё отлично!')]:
            with self.subTest(question=question):
                self.client.chat.return_value = iter([
                    {'message': {'content': intro}}, {'message': {'content': answer}},
                    {'message': {'content': ' А вот ещё лишнее.'}}])
                spoken = ' '.join(self.llm.stream_sentences('b', question))
                self.assertEqual(spoken, intro + answer)
                self.assertEqual(self.memory.entry('b')['recent'][-1]['content'], spoken)

    def test_counterquestion_retried_once_with_same_context_and_no_actions(self):
        for voice in (True, False):
            with self.subTest(voice=voice), patch.object(self.llm, 'schedule_compression'):
                key = str(voice)
                self.memory.save_turn(key, 'Казань или Сочи?', 'Я выбрала Сочи.')
                question = 'А почему именно туда?'
                draft = {'message': {'content': '[amused] А ты как думаешь?'}}
                answer = 'В Сочи я смогу искупаться в море.'
                self.client.chat.reset_mock()
                self.client.chat.side_effect = [
                    iter([draft]) if voice else draft, {'message': {'content': answer}}]
                if voice:
                    self.assertEqual(list(self.llm.stream_sentences(key, question)), [answer])
                else:
                    self.assertEqual(self.llm.ask(key, question), answer)
                first, retry = [c.kwargs for c in self.client.chat.call_args_list]
                self.assertIn(self.llm.FOCUS_REMINDER, first['messages'][0]['content'])
                self.assertEqual(retry['tools'], [])
                self.assertFalse(retry['think'])
                self.assertEqual(first['messages'][1:], retry['messages'][1:])
                self.assertEqual(retry['messages'][1:], self.memory.entry(key)['recent'][:-1])
                self.assertEqual(self.memory.entry(key)['recent'][-1]['content'], answer)

    def test_question_requested_and_real_clarification_are_possible(self):
        self.client.chat.side_effect = [
            iter([{'message': {'content': 'Какую планету ты выберешь?'}}]),
            {'message': {'content': 'На какую дату?'}},
            {'message': {'content': 'На какой день нужна поездка?'}}]
        self.assertEqual(list(self.llm.stream_sentences('b', 'Можешь задать мне вопрос про космос?')),
                         ['Какую планету ты выберешь?'])
        self.assertEqual(self.client.chat.call_count, 1)
        self.assertEqual(self.llm.ask('c', 'Какой билет дешевле?'), 'На какой день нужна поездка?')
        self.assertEqual(self.client.chat.call_count, 3)

    def test_short_answer_to_clarification_resumes_original_task(self):
        self.memory.save_turn('b', 'Посоветуй фильм.', 'Какой жанр?')
        self.client.chat.side_effect = [
            iter([{'message': {'content': 'Какой жанр?'}}]),
            {'message': {'content': 'Посмотри комедию День сурка.'}}]
        self.assertEqual(list(self.llm.stream_sentences('b', 'Комедию.')),
                         ['Посмотри комедию День сурка.'])
        self.assertEqual([m['content'] for m in self.client.chat.call_args.kwargs['messages'][1:]],
                         ['Посоветуй фильм.', 'Какой жанр?', 'Комедию.'])

    def test_reply_to_earlier_topic_keeps_reference_out_of_saved_user_text(self):
        self.memory.save_turn('b', 'Сколько будет дважды два?', 'Четыре.')
        self.client.chat.return_value = {'message': {'content': 'В поезде можно поспать.'}}
        with patch.object(self.llm, 'schedule_compression'):
            self.llm.ask('b', 'А почему?', reply_to='Я выбрала поезд.')
        messages = self.client.chat.call_args.kwargs['messages']
        self.assertIn('Я выбрала поезд.', messages[-1]['content'])
        self.assertTrue(messages[-1]['content'].endswith('А почему?'))
        self.assertEqual(self.memory.entry('b')['recent'][-2]['content'], 'А почему?')

    def test_retry_failure_preserves_clarification_without_a_third_attempt(self):
        self.client.chat.side_effect = [
            {'message': {'content': 'Хм… А какой город?'}}, RuntimeError('offline')]
        self.assertEqual(self.llm.ask('b', 'Я же спросил, куда пойти вечером?'),
                         'Хм… А какой город?')
        self.assertEqual(self.client.chat.call_count, 2)
        self.assertEqual(len(self.memory.entry('b')['recent']), 2)

    def test_accepting_an_offer_keeps_the_story_and_the_actual_user_turn(self):
        story = 'Ива заблудилась в лесу и заметила под деревом ключ. Он открыл калитку. За ней был дом.'
        for accept in ('Да.', 'Ари, давай!', 'Ну давай, пожалуйста.'):
            with self.subTest(accept=accept):
                self.memory.save_turn(accept, 'Про кого история?', 'Про лису Иву. Рассказать?')
                self.client.chat.return_value = iter([{'message': {'content': story}}])
                self.assertEqual(list(self.llm.stream_sentences(accept, accept)), [story])
                messages = self.client.chat.call_args.kwargs['messages']
                self.assertIn(self.llm._ACCEPTED_OFFER, messages[0]['content'])
                self.assertEqual(messages[1:], self.memory.entry(accept)['recent'][:-1])
                self.assertEqual(messages[-1]['content'], accept)

    def test_unfinished_text_reply_is_replaced_instead_of_being_remembered(self):
        self.client.chat.side_effect = [
            {'message': {'content': 'Я думаю, что сей'}, 'done_reason': 'length'},
            {'message': {'content': 'В Сочи.'}, 'done_reason': 'stop'}]
        self.assertEqual(self.llm.ask('b', 'Куда поедем?'), 'В Сочи.')
        self.assertEqual([m['content'] for m in self.memory.entry('b')['recent']],
                         ['Куда поедем?', 'В Сочи.'])
        self.assertFalse(self.client.chat.call_args.kwargs['think'])

    def test_voice_history_matches_whole_reply_without_repeating_tool_calls(self):
        first = {'message': {'content': 'Сейчас.', 'tool_calls': [
            {'function': {'name': 'play_soundboard_sound', 'arguments': {'sound_name': 'смех'}}}]}}
        self.client.chat.side_effect = [
            iter([first]), iter([{'message': {'content': 'Слышно?'}}])]
        with patch.object(self.llm.discord_tools, 'dispatch', create=True, return_value='OK') as dispatch:
            answer = ' '.join(self.llm.stream_sentences('b', 'Ари, включи звук смеха'))
            dispatch.assert_called_once_with('play_soundboard_sound', {'sound_name': 'смех'})
        self.assertEqual(answer, 'Сейчас. Слышно?')
        self.assertEqual(self.memory.entry('b')['recent'][-1]['content'], answer)
        self.assertEqual(self.client.chat.call_count, 2)

    def test_legacy_incomplete_turns_are_skipped_without_editing_the_file(self):
        for role, content in [('assistant', 'Оборвано.'), ('user', 'Таймаут'),
                              ('user', 'Вопрос'), ('assistant', 'Ответ'),
                              ('user', 'Отмена'), ('assistant', '')]:
            self.memory.append('b', role, content)
        self.memory.save()
        before = Path(self.cfg.MEMORY_FILE).read_bytes()
        messages = self.llm._dialogue_messages('b', 'Дальше', True, '', '', tools=False)
        self.assertEqual([m['content'] for m in messages[1:]], ['Вопрос', 'Ответ', 'Дальше'])
        self.assertEqual(Path(self.cfg.MEMORY_FILE).read_bytes(), before)

    def test_detailed_requests_are_never_shortened_to_a_conversational_turn(self):
        full = 'Сначала мы долго искали дорогу домой в темноте. Вдруг появился маяк. Мы спаслись!'
        self.client.chat.side_effect = lambda **kwargs: iter([{'message': {'content': full}}])
        for text in ('Расскажи историю', 'А теперь подробнее', 'Скажи дословно «Вот так!»',
                     'А где маяк? И как до него добраться?'):
            with self.subTest(text=text):
                self.assertEqual(list(self.llm.stream_sentences('a', text)), [full])

    def test_short_greeting_stops_stream_but_story_keeps_going(self):
        def chunks():
            yield {'message': {'content': 'Всё отлично!'}}
            yield {'message': {'content': ' А вот и история.'}}
        self.client.chat.side_effect = lambda **kw: chunks()
        self.assertEqual(list(self.llm.stream_sentences('a', 'Слушай, Ари, как дела?')), ['Всё отлично!'])
        self.assertIn('А вот и история.', ' '.join(self.llm.stream_sentences('a', 'Ари, расскажи историю.')))

    def test_background_summary_preserves_new_turns_and_skips_duplicate_job(self):
        entered, release = threading.Event(), threading.Event()
        def summarize(**kwargs):
            entered.set()
            release.wait(3)
            return {'message': {'content': 'Обновлённая заметка'}}
        self.client.chat.side_effect = summarize
        try:
            self.llm.schedule_compression('a')
            self.assertTrue(entered.wait(2))
            self.memory.append('a', 'user', 'новый вопрос')
            self.llm.schedule_compression('a')
        finally:
            release.set()
            self.llm._summary_pool.shutdown(wait=True)
        self.client.chat.assert_called_once()
        saved = self.memory.entry('a')
        self.assertEqual(saved['summary'], 'Обновлённая заметка')
        self.assertEqual(saved['recent'][-1]['content'], 'новый вопрос')

    def test_only_discord_requests_receive_voice_tools(self):
        tools = self.llm.discord_tools
        tools.VOICE_TOOLS = ['voice']
        tools.list_soundboard_sounds = Mock(return_value=['unique-sound'])
        self.client.chat.side_effect = lambda **kw: iter([{'message': {'content': 'Хорошо.'}}])
        list(self.llm.stream_sentences('a', 'Сколько будет два плюс два?'))
        tools.list_soundboard_sounds.assert_not_called()
        self.assertEqual(self.client.chat.call_args.kwargs['tools'], [])
        list(self.llm.stream_sentences('a', 'Включи звук смеха'))
        call = self.client.chat.call_args.kwargs
        self.assertEqual(call['tools'], ['voice'])
        self.assertIn('unique-sound', call['messages'][0]['content'])

    def test_japanese_numeric_answer_is_preserved(self):
        self.llm.set_reply_language('a', 'Japanese')
        self.client.chat.return_value = iter([{'message': {'content': '4'}, 'done_reason': 'stop'}])
        with patch.object(self.llm, 'compress_history'):
            answer = list(self.llm.stream_sentences('a', 'Сколько будет 2 плюс 2?'))
        self.assertEqual(answer, ['4です。'])
        self.assertEqual(self.client.chat.call_count, 1)

    def test_wrong_language_retries_original_question_without_tools(self):
        self.llm.set_reply_language('a', 'Japanese')
        self.client.chat.side_effect = [
            iter([{'message': {'content': 'Ответ четыре.'}, 'done_reason': 'stop'}]),
            iter([{'message': {'content': '4です。'}, 'done_reason': 'stop'}])]
        with patch.object(self.llm, 'compress_history'):
            answer = list(self.llm.stream_sentences('a', 'Сколько будет 2 плюс 2?'))
        self.assertEqual(answer, ['4です。'])
        self.assertEqual(self.client.chat.call_args.kwargs['messages'][-1]['content'], 'Сколько будет 2 плюс 2?')
        self.assertEqual(self.client.chat.call_args.kwargs['tools'], [])

    def test_emotions_bypass_llm_in_both_languages(self):
        commands = {'посмейся': 'amused', 'вздохни': 'sigh', 'пошепчи': 'whisper',
                    'порадуйся': 'excited', 'погрусти': 'sad', 'говори обычно': 'normal'}
        from voice_style import delivery, speech_language
        for language in ('Russian', 'Japanese'):
            self.llm.set_reply_language('a', language)
            for command, style in commands.items():
                with self.subTest(language=language, command=command):
                    answer = list(self.llm.stream_sentences('a', 'Ари, ' + command + ', пожалуйста!'))
                    self.assertEqual(len(answer), 1)
                    spoken, actual_style = delivery(answer[0])
                    self.assertEqual(actual_style, style)
                    self.assertEqual(speech_language(spoken), language)
                    self.assertNotIn('もう一度', spoken)
        self.client.chat.assert_not_called()

    def test_emotion_requests_with_text_and_negation(self):
        from voice_style import emotion_request
        for text in ('Ари, не смейся', 'Мне грустно', 'Почему ты вздохнула?',
                     'Ари, расскажи про смех', 'Перестань говорить шепотом'):
            self.assertIsNone(emotion_request(text))
        self.assertEqual(emotion_request('Ари, скажи шепотом привет'), ('whisper', 'привет'))
        self.llm.set_reply_language('a', 'Japanese')
        self.client.chat.return_value = iter([{'message': {'content': 'こんにちは。'}, 'done_reason': 'stop'}])
        answer = list(self.llm.stream_sentences('a', 'Ари, скажи шепотом привет'))
        self.assertEqual(answer, ['[whisper] こんにちは。'])
        self.assertEqual(self.client.chat.call_args.kwargs['tools'], [])

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = types.SimpleNamespace(MEMORY_FILE=str(Path(self.tmp.name)/'memory.json'),
            SHORT_HISTORY_LEN=2, SUMMARIZE_AFTER=4, CHARACTER_FILE='missing-persona',
            OLLAMA_HOST='', OLLAMA_TIMEOUT_SEC=1, OLLAMA_MODEL='test',
            OLLAMA_NUM_THREAD=1, OLLAMA_NUM_CTX=4096, LLM_MAX_TOKENS=20,
            OLLAMA_KEEP_ALIVE='1m', LLM_THINK=False)
        self.client = Mock()
        self.modules = patch.dict(sys.modules, config=self.cfg,
            ollama=types.SimpleNamespace(Client=lambda **kw: self.client),
            discord_tools=types.SimpleNamespace(TEXT_TOOLS=[], VOICE_TOOLS=[], MAX_TOOL_ROUNDS=3,
                list_voice_channels=lambda: [], list_soundboard_sounds=lambda: []))
        self.modules.start()
        self.memory = module('test_memory', 'memory.py')
        sys.modules['memory'] = self.memory
        self.llm = module('test_llm', 'llm.py')
        for i in range(4):
            self.memory.append('a', 'user', str(i))

    def tearDown(self):
        sys.modules.pop('memory', None)
        self.modules.stop()
        self.tmp.cleanup()

    def test_voice_and_text_share_complete_turns_before_and_after_compression(self):
        self.cfg.SHORT_HISTORY_LEN = 2
        self.cfg.SUMMARIZE_AFTER = 6
        summary = 'Кот собеседника Барсик любит рыбу.'
        dialogue = [
            ('Моего кота зовут Барсик.', 'Запомнила.'),
            ('Он любит рыбу.', 'Барсик любит рыбу.'),
            ('А как его зовут?', 'Его зовут Барсик.'),
            ('А что он любит?', 'Рыбу.'),
        ]
        for first_voice in (False, True):
            key = 'voice-first' if first_voice else 'text-first'
            history = []
            # Run compression synchronously between the third and fourth turns.
            with self.subTest(key=key), patch.object(self.llm, 'schedule_compression'):
                for i, (question, answer) in enumerate(dialogue):
                    voice = first_voice if i % 2 == 0 else not first_voice
                    reply = {'message': {'content': answer}, 'done_reason': 'stop'}
                    self.client.chat.return_value = iter([reply]) if voice else reply
                    if voice:
                        self.assertEqual(list(self.llm.stream_sentences(key, question)), [answer])
                    else:
                        self.assertEqual(self.llm.ask(key, question), answer)
                    messages = self.client.chat.call_args.kwargs['messages']
                    self.assertEqual(messages[0]['role'], 'system')
                    if i == 3:
                        self.assertIn(summary, messages[0]['content'])
                    history.append({'role': 'user', 'content': question})
                    self.assertEqual(messages[1:], history)
                    history.append({'role': 'assistant', 'content': answer})
                    self.assertEqual(self.memory.entry(key)['recent'], history)
                    if i == 2:
                        self.client.chat.return_value = {'message': {'content': summary}}
                        self.llm.compress_history(key)
                        self.memory.append(key, 'user', 'Не записано на диск')
                        self.memory.load()
                        history = history[-2:]
                        saved = self.memory.entry(key)
                        self.assertEqual(saved['summary'], summary)
                        self.assertEqual(saved['recent'], history)

    def test_odd_history_limit_keeps_whole_pairs(self):
        self.cfg.SHORT_HISTORY_LEN = 3
        self.cfg.SUMMARIZE_AFTER = 6
        for i in range(3):
            self.memory.append('b', 'user', f'Вопрос {i}')
            self.memory.append('b', 'assistant', f'Ответ {i}')
        history = self.memory.entry('b')['recent']
        self.assertEqual(self.memory.old_messages('b'), history[:2])
        self.client.chat.return_value = {'message': {'content': 'Обсудили первый вопрос.'}}
        self.llm.compress_history('b')
        self.assertEqual(self.memory.entry('b')['recent'], history[2:])

    def test_failed_and_cancelled_requests_leave_no_orphan_questions(self):
        self.memory.append('b', 'user', 'Запомни число 17.')
        self.memory.append('b', 'assistant', 'Запомнила.')
        before = self.memory.entry('b')

        def late_reply(**kwargs):
            request_control.current.get().cancel()
            reply = {'message': {'content': 'Запоздалый ответ.'}}
            return iter([reply]) if kwargs.get('stream') else reply

        for voice in (False, True):
            for cancelled in (False, True):
                with self.subTest(voice=voice, cancelled=cancelled):
                    self.client.chat.side_effect = late_reply if cancelled else RuntimeError('offline')
                    token = request_control.current.set(request_control.Request())
                    try:
                        with self.assertRaises(request_control.RequestCancelled if cancelled else RuntimeError):
                            if voice:
                                list(self.llm.stream_sentences('b', 'Какое число?'))
                            else:
                                self.llm.ask('b', 'Какое число?')
                    finally:
                        request_control.current.reset(token)
                    self.assertEqual(self.memory.entry('b'), before)

    def test_japanese_translation_while_already_speaking_japanese(self):
        self.llm.set_reply_language('b', 'Japanese')
        self.client.chat.return_value = iter([{'message': {'content': 'おはよう。'}}])
        question = 'Ари, скажи доброе утро по-японски'
        self.assertEqual(list(self.llm.stream_sentences('b', question)), ['おはよう。'])
        messages = self.client.chat.call_args.kwargs['messages']
        self.assertEqual(messages[1:], [{'role': 'user', 'content': 'доброе утро'}])
        self.assertEqual(self.memory.entry('b')['recent'], [
            {'role': 'user', 'content': question},
            {'role': 'assistant', 'content': 'おはよう。'},
        ])

    def test_language_switch_and_repair_keep_previous_turns(self):
        self.cfg.SUMMARIZE_AFTER = 6
        self.memory.append('b', 'user', 'Выбери цвет для машины.')
        self.memory.append('b', 'assistant', 'Я бы выбрала синий.')
        self.memory.append('b', 'user', 'А для крыши?')
        self.memory.append('b', 'assistant', 'Для крыши белый.')
        history = self.memory.entry('b')['recent']
        self.llm.update_reply_language('b', 'Ари, говори по-японски')
        question = 'Какие цвета ты выбрала?'
        self.client.chat.side_effect = [
            iter([{'message': {'content': 'Синий и белый.'}}]),
            iter([{'message': {'content': '青と白です。'}}]),
        ]
        with patch.object(self.llm, 'schedule_compression'):
            self.assertEqual(list(self.llm.stream_sentences('b', question)), ['青と白です。'])
        self.assertEqual(self.client.chat.call_count, 2)
        history.append({'role': 'user', 'content': question})
        for call in self.client.chat.call_args_list:
            self.assertEqual(call.kwargs['messages'][1:], history)
        history.append({'role': 'assistant', 'content': '青と白です。'})
        self.assertEqual(self.memory.entry('b')['recent'], history)

    def test_failed_compression_preserves_history(self):
        before = self.memory.entry('a')
        self.client.chat.side_effect = RuntimeError('offline')
        self.llm.compress_history('a')
        self.assertEqual(self.memory.entry('a'), before)

    def test_empty_compression_preserves_history(self):
        before = self.memory.entry('a')
        self.client.chat.return_value = {'message': {'content': '  '}}
        self.llm.compress_history('a')
        self.assertEqual(self.memory.entry('a'), before)

    def test_compression_preserves_new_tail(self):
        old = self.memory.old_messages('a')
        self.memory.append('a', 'user', 'new')
        self.assertTrue(self.memory.commit_compression('a', old, 'summary'))
        self.assertEqual([m['content'] for m in self.memory.entry('a')['recent']], ['2','3','new'])
        self.assertFalse(self.memory.commit_compression('a', old, 'duplicate'))

    def test_atomic_replace_failure_leaves_previous_file(self):
        self.memory.save()
        before = Path(self.cfg.MEMORY_FILE).read_bytes()
        self.memory.append('a','user','new')
        with patch.object(self.memory.os,'replace',side_effect=OSError('locked')):
            with self.assertRaises(OSError): self.memory.save()
        self.assertEqual(Path(self.cfg.MEMORY_FILE).read_bytes(), before)
        self.assertEqual(list(Path(self.tmp.name).glob('*.tmp')), [])

    def test_failed_turn_save_rolls_back_both_messages(self):
        self.memory.save_turn('b', 'Первый вопрос', 'Первый ответ')
        before = self.memory.entry('b')
        with patch.object(self.memory.os, 'replace', side_effect=OSError('locked')):
            with self.assertRaises(OSError):
                self.memory.save_turn('b', 'Второй вопрос', 'Второй ответ')
        self.assertEqual(self.memory.entry('b'), before)
        self.memory.load()
        self.assertEqual(self.memory.entry('b'), before)

    def test_concurrent_writes_and_snapshot(self):
        def write(i):
            self.memory.append(str(i),'user',str(i))
            self.memory.save()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(write,range(50)))
        data=json.loads(Path(self.cfg.MEMORY_FILE).read_text(encoding='utf-8'))
        self.assertEqual(len(data),51)
        snapshot=self.memory.entry('a'); snapshot['recent'].clear()
        self.assertEqual(len(self.memory.entry('a')['recent']),4)

    def test_other_user_summary_not_in_prompt(self):
        self.memory.commit_compression('a',self.memory.old_messages('a'),'SECRET_OTHER_USER')
        self.assertNotIn('SECRET_OTHER_USER',self.llm._system_prompt('b',False))

    def test_russian_requests_switch_response_language_per_user(self):
        self.llm.update_reply_language('a', 'Ари, говори по-японски')
        self.assertIn('отвечай только по-японски', self.llm._system_prompt('a', True))
        self.assertIn('Отвечай по-русски', self.llm._system_prompt('b', True))
        self.llm.update_reply_language('a', 'Как у тебя дела?')
        self.assertEqual(self.llm._reply_languages['a'], 'Japanese')
        self.llm.update_reply_language('a', 'Ари, говори по-русски')
        self.assertEqual(self.llm._reply_languages['a'], 'Russian')

    def test_japanese_mode_filters_answer_and_saved_history(self):
        self.llm.update_reply_language('a', 'Ари, говори по-японски')
        mixed = 'こんにちは！ Это значит привет. Как дела?'
        self.assertEqual(self.llm.prepare_voice_answer('a', mixed), 'こんにちは！')
        self.assertEqual(self.llm.prepare_voice_answer('b', 'Привет!'), 'Привет!')
        self.assertEqual(self.llm.prepare_voice_answer('a', ''), '')
        self.assertEqual(self.llm.prepare_voice_answer('a', 'Привет!'),
                         'すみません。もう一度お願いします。')
        self.client.chat.return_value = iter([{'message': {'content': mixed}}])
        with patch.object(self.llm, 'compress_history'):
            list(self.llm.stream_sentences('a', 'привет'))
        self.assertEqual(self.memory.entry('a')['recent'][-1]['content'], 'こんにちは！')

    def test_cancelled_stream_cannot_commit_or_yield(self):
        request=request_control.Request()
        def chunks():
            request.cancel()
            yield {'message': {'content':'This is a late reply.'}}
        self.client.chat.return_value=chunks()
        token=request_control.current.set(request)
        try:
            with self.assertRaises(request_control.RequestCancelled):
                list(self.llm.stream_sentences('a','question'))
        finally: request_control.current.reset(token)
        self.assertFalse(any(m['role']=='assistant' for m in self.memory.entry('a')['recent']))

    def test_token_limit_retries_before_speech_and_history(self):
        self.client.chat.side_effect = [
            iter([{'message': {'content': 'История оборвалась на сло'}},
                  {'done': True, 'done_reason': 'length'}]),
            iter([{'message': {'content': 'Я заблудилась, но нашла дорогу домой.'}},
                  {'done': True, 'done_reason': 'stop'}])]
        with patch.object(self.llm, 'compress_history'):
            answer = ' '.join(self.llm.stream_sentences('a', 'расскажи историю'))
        self.assertEqual(answer, 'Я заблудилась, но нашла дорогу домой.')
        self.assertEqual(self.memory.entry('a')['recent'][-1]['content'], answer)
        self.assertEqual(self.client.chat.call_count, 2)
        self.assertGreater(self.client.chat.call_args.kwargs['options']['num_predict'],
                           self.cfg.LLM_MAX_TOKENS)

    def test_japanese_translation_uses_only_request_without_history_or_tools(self):
        self.client.chat.return_value = iter([
            {'message': {'content': 'いい天気ですね。'}, 'done_reason': 'stop'}])
        with patch.object(self.llm, 'compress_history'):
            answer = ' '.join(self.llm.stream_sentences(
                'a', 'Ари, как будет на японском прекрасная погода?'))
        self.assertEqual(answer, 'いい天気ですね。')
        call = self.client.chat.call_args.kwargs
        self.assertEqual(call['tools'], [])
        self.assertEqual(len(call['messages']), 2)
        self.assertIn('ТОЛЬКО японский перевод', call['messages'][0]['content'])
        self.assertFalse(self.llm._is_japanese_translation('Ари, говори по-японски'))
        self.assertFalse(self.llm._is_japanese_translation('Расскажи про японскую культуру'))
        self.assertEqual(call['messages'][1]['content'], 'прекрасная погода?')

    def test_translation_extracts_phrase_from_recognized_voice_variants(self):
        cases = {
            'Ари, как бы на японском «привет»': 'привет',
            'Ари, как будто на японском, привет!': 'привет!',
            'Ари, как быть на японском хорошее погода?': 'хорошее погода?',
            'Ари, скажи привет по-японски': 'привет',
            'Переведи на японский: спокойной ночи': 'спокойной ночи',
        }
        for request, phrase in cases.items():
            with self.subTest(request=request):
                self.assertEqual(self.llm._japanese_translation_phrase(request), phrase)
        for request in ('Ари, говори по-японски', 'Расскажи о японской культуре',
                        'Не переводи на японский привет', 'Как будет погода завтра?'):
            self.assertIsNone(self.llm._japanese_translation_phrase(request))

    def test_repeated_token_limit_has_bounded_retry_and_no_fragment(self):
        before = self.memory.entry('a')
        self.client.chat.side_effect = [iter([
            {'message': {'content': 'Обрезанный фрагмент'}},
            {'done_reason': 'length'}]) for _ in range(2)]
        with patch.object(self.llm, 'compress_history'):
            answer = ' '.join(self.llm.stream_sentences('a', 'расскажи историю'))
        self.assertNotIn('Обрезанный', answer)
        self.assertIn('Попробуй спросить ещё раз.', answer)
        self.assertEqual(self.client.chat.call_count, 2)
        self.assertEqual(self.memory.entry('a'), before)

    def test_cancelled_compression_does_not_remove_messages(self):
        before=self.memory.entry('a')
        request=request_control.Request()
        def response(**kwargs):
            request.cancel()
            return {'message':{'content':'late summary'}}
        self.client.chat.side_effect=response
        token=request_control.current.set(request)
        try:
            with self.assertRaises(request_control.RequestCancelled): self.llm.compress_history('a')
        finally: request_control.current.reset(token)
        self.assertEqual(self.memory.entry('a'),before)

    def test_voice_cues_stream_but_do_not_enter_memory(self):
        self.client.chat.return_value = iter([
            {'message': {'content': '[whis'}},
            {'message': {'content': 'per] Только между нами.'}},
        ])
        with patch.object(self.llm, 'compress_history'):
            sentences = list(self.llm.stream_sentences('a', 'скажи тихо'))
        self.assertEqual(sentences, ['[whisper] Только между нами.'])
        self.assertEqual(self.memory.entry('a')['recent'][-1],
                         {'role': 'assistant', 'content': 'Только между нами.'})

    def test_incomplete_fake_tool_call_is_not_spoken_or_saved(self):
        self.client.chat.return_value = iter([
            {'message': {'content': 'Привет, слушаю тебя. function_'}},
            {'message': {'content': 'call{name: play_sound, arguments:{ sound_type'}},
            {'message': {'content': ': music. more technical content.'}},
        ])
        with patch.object(self.llm, 'compress_history'):
            sentences = list(self.llm.stream_sentences('a', 'привет'))
        self.assertEqual(' '.join(sentences), 'Привет, слушаю тебя.')
        self.assertNotIn('function_call', self.memory.entry('a')['recent'][-1]['content'])

    def test_idle_removes_braced_tool_calls_and_stage_directions(self):
        self.assertEqual(self.llm._sanitize_idle_chatter(
            'Как дела? (Я решила использовать инструмент для имитации звука) '
            'function_call{name: play_sound, arguments:{ sound_type'), 'Как дела?')

    def test_japanese_song_language_is_requested_and_filtered(self):
        self.client.chat.return_value = {'message': {'content': '星が光る。 Вот перевод.'}}
        result = self.llm.generate_idle_chatter(singing=True, language='Japanese')
        self.assertEqual(result, '[singing] 星が光る。')
        self.assertIn('только японский', self.client.chat.call_args.kwargs['messages'][0]['content'])
        self.llm.update_reply_language('a', 'Ари, спой на японском')
        self.assertEqual(self.llm.get_reply_language('a'), 'Japanese')

    def test_idle_song_has_hidden_singing_style_and_no_tool_call(self):
        self.client.chat.return_value = {'message': {'content':
            '[amused] Тихо звёзды светят нам. function_call{name: play_sound'}}
        result = self.llm.generate_idle_chatter(singing=True)
        self.assertEqual(result, '[singing] Тихо звёзды светят нам.')
        prompt = self.client.chat.call_args.kwargs['messages'][-1]['content']
        self.assertIn('пять минут', prompt)


class SpeakerTests(unittest.IsolatedAsyncioTestCase):
    def test_interruption_fades_only_already_playing_audio_for_one_frame(self):
        full = b'\x10\x27' * 1920
        source = self.module._RawPCM(full * 3)
        for _ in range(source.LEAD_SILENCE_MS // 20 + 1):
            source.read()
        source.cancel(fade=True)
        fade = source.read()
        self.assertEqual(len(fade), source.FRAME_BYTES)
        self.assertEqual(fade[:4], full[:4])
        self.assertEqual(fade[-4:], bytes(4))
        self.assertEqual(source.read(), b'')
        pending = self.module._RawPCM(full * 3)
        pending.cancel(fade=True)
        self.assertEqual(pending.read(), b'')

    async def asyncSetUp(self):
        with patch.dict(sys.modules, discord=types.SimpleNamespace(AudioSource=object),
                        tts=types.SimpleNamespace(synthesize_pcm=lambda text: b"1234")):
            self.module = module('test_speaker', 'speaker.py')
        self.vc = Mock()
        self.vc.is_connected.return_value = True
        self.vc.is_playing.return_value = False
        self.speaker = self.module.Speaker(self.vc, asyncio.get_running_loop())

    async def asyncTearDown(self):
        await self.speaker.close()
        await asyncio.gather(self.speaker._worker_task, return_exceptions=True)

    def test_temporary_starvation_keeps_partial_frame_and_only_pads_at_eof(self):
        source = self.module._RawPCM()
        frame = bytes(source.FRAME_BYTES)
        source.feed(b'a' * 200)
        for _ in range(source.LEAD_SILENCE_MS // 20):
            self.assertEqual(source.read(), frame)
        self.assertEqual(source.read(), frame)
        self.assertEqual(source.underruns, 1)
        source.feed(b'b' * 3644)
        self.assertEqual(source.read(), b'a' * 200 + b'b' * 3640)
        source.finish()
        self.assertEqual(source.read(), b'bbbb' + frame[4:])
        for _ in range(source.TRAIL_SILENCE_MS // 20):
            self.assertEqual(source.read(), frame)
        self.assertEqual(source.read(), b'')

    async def test_one_play_begins_before_synthesis_finishes_and_preserves_the_tail(self):
        playing, release = threading.Event(), threading.Event()
        sources = []
        text = 'Первая фраза. И вторая, с той же интонацией.'
        def synthesize(whole, *, on_audio):
            self.assertEqual(whole, text)
            on_audio(b'a' * 3840)
            release.wait(2)
            on_audio(b'b' * 3840)
            return b'c' * 3840
        def play(source, after):
            sources.append(source)
            playing.set()
        self.module.tts.synthesize_pcm = Mock(side_effect=synthesize)
        self.vc.play.side_effect = play
        with patch.multiple(self.module.config, QWEN_STREAM_PLAYBACK=True,
                            TTS_ENGINE='qwen', QWEN_RUNTIME='faster'):
            try:
                await self.speaker.say(text)
                self.assertTrue(await asyncio.to_thread(playing.wait, 1))
                self.assertFalse(sources[0].finished)
            finally:
                release.set()
            await asyncio.wait_for(self.speaker.queue.join(), 1)
        source = sources[0]
        frames = list(iter(source.read, b''))
        self.assertEqual(frames[6:-5], [b'a' * 3840, b'b' * 3840, b'c' * 3840])
        self.assertEqual(source.underruns, 0)
        self.vc.play.call_args.kwargs['after'](None)
        self.vc.play.assert_called_once()
        self.module.tts.synthesize_pcm.assert_called_once()

    async def test_streaming_can_be_disabled_for_a_long_answer(self):
        text = 'Всё предложение для обычного режима воспроизведения.'
        self.module.tts.synthesize_pcm = Mock(return_value=b'a' * 3840)
        self.vc.play.side_effect = lambda source, after: after(None)
        with patch.multiple(self.module.config, QWEN_STREAM_PLAYBACK=False,
                            TTS_ENGINE='qwen', QWEN_RUNTIME='faster'):
            await self.speaker.say(text)
            await asyncio.wait_for(self.speaker.queue.join(), 1)
        self.module.tts.synthesize_pcm.assert_called_once_with(text)

    async def test_interrupt_after_first_audio_cancels_producer_and_player(self):
        playing, cancelled = threading.Event(), threading.Event()
        def synthesize(text, *, on_audio):
            on_audio(b'a' * 3840)
            if request_control.current.get().cancelled.wait(2):
                cancelled.set()
            request_control.check()
            return b'late'
        def play(source, after):
            playing.set()
            cancelled.wait(2)
            after(None)
        self.module.tts.synthesize_pcm = synthesize
        self.vc.play.side_effect = play
        with patch.multiple(self.module.config, QWEN_STREAM_PLAYBACK=True,
                            TTS_ENGINE='qwen', QWEN_RUNTIME='faster'):
            await self.speaker.say('Ещё не законченная запись.')
            self.assertTrue(await asyncio.to_thread(playing.wait, 1))
            await self.speaker.interrupt()
            await asyncio.wait_for(self.speaker.queue.join(), 1)
        self.assertTrue(cancelled.is_set())
        self.assertEqual(self.vc.play.call_args.args[0].read(), b'')
        self.vc.stop.assert_not_called()

    async def test_real_reply_replaces_pending_listening_cue(self):
        synth = Mock(return_value=b'full')
        self.module.tts.synthesize_pcm = synth
        self.vc.play.side_effect = lambda source, after: after(None)
        with patch.object(self.module.listening, 'choose', return_value=('Угу.', b'cue')):
            self.speaker.acknowledge('Russian')
            await self.speaker.say('Ответ')
        await asyncio.wait_for(self.speaker.queue.join(), 1)
        await asyncio.sleep(.04)
        self.vc.play.assert_called_once()
        synth.assert_called_once_with('Ответ')

    async def test_expired_cue_is_never_spoken_and_cooldown_is_respected(self):
        with (patch.object(self.module, 'time', types.SimpleNamespace(monotonic=Mock(return_value=20))) as clock,
              patch.object(self.module.listening, 'choose', return_value=('Угу.', b'cue')) as pick,
              patch.object(self.module.config, 'LIVE_BACKCHANNEL_INTERVAL_SEC', 10)):
            self.speaker.acknowledge('Russian')
            clock.monotonic.return_value = 20.4
            await asyncio.wait_for(self.speaker.queue.join(), 1)
            self.speaker.acknowledge('Russian')
            self.vc.play.assert_not_called()
            pick.assert_called_once()
            clock.monotonic.return_value = 35
            self.speaker.acknowledge('Russian')
            pick.assert_called_with('Russian', 'Угу.')
            await self.speaker.interrupt()

    async def test_missing_callback_stops_playback_and_recovers(self):
        original = asyncio.wait_for
        async def short_wait(awaitable, timeout):
            # Only shorten playback completion, not the native play call.
            return await original(awaitable, .02 if timeout > 9 else timeout)
        with patch.object(self.module.asyncio, 'wait_for', short_wait):
            await self.speaker.say('first')
            await asyncio.sleep(.1)
            self.assertEqual(self.vc.play.call_args.args[0].read(), b'')
            self.vc.stop.assert_not_called()
            self.assertFalse(self.speaker.speaking)
            self.assertFalse(self.speaker._worker_task.done())

    async def test_interrupt_during_play_start_cannot_leak_audio_or_consume_new_reply(self):
        started, release, played = threading.Event(), threading.Event(), threading.Event()
        frames = []
        def play(source, after):
            if not started.is_set():
                started.set()
                release.wait(2)
            frames.append(source.read())
            after(None)
            if len(frames) == 2:
                played.set()
        self.vc.play.side_effect = play
        await self.speaker.say('old')
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        cancellation = asyncio.create_task(self.speaker.interrupt())
        await asyncio.sleep(0)
        await self.speaker.say('new')
        release.set()
        await cancellation
        self.assertTrue(await asyncio.to_thread(played.wait, 1))
        self.assertEqual(frames[0], b'')
        self.assertEqual(len(frames[1]), 3840)
        self.vc.stop.assert_not_called()

    async def test_interrupt_discards_synthesis_already_in_progress(self):
        started, release = asyncio.Event(), asyncio.Event()
        async def synthesize(text):
            started.set()
            await release.wait()
            self.speaker.queue.task_done()
            return b'1234'
        self.speaker._synthesize = synthesize
        await self.speaker.say('old')
        await started.wait()
        await self.speaker.interrupt()
        release.set()
        await asyncio.sleep(.02)
        self.vc.play.assert_not_called()

    async def test_interrupt_rejects_late_enqueue_callback(self):
        self.speaker.say_threadsafe('obsolete')
        await self.speaker.interrupt()
        await asyncio.sleep(.02)
        self.vc.play.assert_not_called()
        self.assertTrue(self.speaker.queue.empty())

    async def test_close_during_playback_completion_cannot_wait_for_more_speech(self):
        original = asyncio.wait_for
        finishing = asyncio.Event()
        async def simultaneous_completion(awaitable, timeout):
            if timeout <= 9:
                return await original(awaitable, timeout)
            await awaitable
            finishing.set()
            try:
                await asyncio.Future()
            except asyncio.CancelledError:
                # Python 3.10 wait_for returns the completed result in this race.
                return True
        self.vc.play.side_effect = lambda source, after: after(None)
        with patch.object(self.module.asyncio, 'wait_for', simultaneous_completion):
            await self.speaker.say('last')
            await original(finishing.wait(), 1)
            await original(self.speaker.close(), 1)
        self.assertTrue(self.speaker._worker_task.done())
        self.speaker.say_threadsafe('late')
        await self.speaker.say('late')
        await asyncio.sleep(0)
        self.assertTrue(self.speaker.queue.empty())

    async def test_interrupt_cancels_blocking_synth_and_allows_new_reply(self):
        started = threading.Event()
        def synthesize(text):
            if text == 'old':
                started.set()
                request = request_control.current.get()
                if not request.cancelled.wait(1):
                    raise AssertionError('synthesis was not cancelled')
                request_control.check()
            return b'1234'
        self.module.tts.synthesize_pcm = synthesize
        self.vc.play.side_effect = lambda source, after: after(None)
        await self.speaker.say('old')
        self.assertTrue(await asyncio.to_thread(started.wait, 1))
        await self.speaker.say('queued old')
        await self.speaker.interrupt()
        await self.speaker.say('new')
        await asyncio.wait_for(self.speaker.queue.join(), 1)
        await asyncio.sleep(.03)
        self.vc.play.assert_called_once()


if __name__=='__main__': unittest.main()
