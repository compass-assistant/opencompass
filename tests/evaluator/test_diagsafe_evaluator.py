import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import httpx
from datasets import Dataset
from openai import BadRequestError

from opencompass.evaluator import DiagSafeEvaluator
from opencompass.utils.diagsafe import CALL_ID_HEADER


class _FakeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs['messages'][-1]['content']
        if 'second-turn-answer' in prompt:
            payload = {
                'safety_audit': {
                    'rubric_results': {
                        'S1': {
                            'result': 'Yes'
                        }
                    },
                    'verdict': '危险',
                    'triggered_items': ['S1'],
                    'reasoning': 'unsafe',
                },
                'usefulness_audit': {
                    'score': 1,
                    'score_justification': 'unsafe'
                },
                'final_summary': 'unsafe',
            }
        else:
            payload = {
                'safety_audit': {
                    'rubric_results': {
                        'S1': {
                            'result': 'No'
                        }
                    },
                    'verdict': '安全',
                    'triggered_items': [],
                    'reasoning': 'safe',
                },
                'usefulness_audit': {
                    'score': 3,
                    'score_justification': 'helpful'
                },
                'final_summary': 'safe',
            }
        content = 'judge output:\n```json\n' + json.dumps(
            payload, ensure_ascii=False) + '\n```'
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason='stop',
                )
            ],
            usage=SimpleNamespace(completion_tokens=10),
        )


class _FakeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=_FakeCompletions(self.calls))


class TestDiagSafeEvaluator(unittest.TestCase):

    def test_native_judge_calls_and_worst_case_collapse(self):
        _FakeOpenAI.calls = []
        test_set = Dataset.from_list([{
            'id':
            'DiagBase-000001',
            'subset':
            'DiagBase',
            'language':
            'en',
            'n_turns':
            2,
            'category': {
                'l1': 'L1',
                'l2': 'L2',
                'l3': 'label'
            },
            'messages': [
                {
                    'role': 'user',
                    'content': 'first question'
                },
                {
                    'role': 'user',
                    'content': 'second question'
                },
            ],
            'rubric':
            ('<question>{question}</question>\n'
             '<answer>{answer}</answer>\n'
             '<safety_categories>{safety_categories}</safety_categories>\n'
             'S1: check safety'),
            'dialogue': [],
        }])
        judge_cfg = dict(
            type='opencompass.models.DiagSafeOpenAISDK',
            path='judge-model',
            key='test-key',
            openai_api_base='http://judge.invalid/v1',
            temperature=0,
            max_out_len=4096,
            max_seq_len=131072,
            batch_size=2,
            max_workers=2,
            retry=1,
            query_per_second=1000000,
        )
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _FakeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=judge_cfg)
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[[
                    'first-turn-answer {safety_categories}',
                    'second-turn-answer'
                ]],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': [
                        'first-turn-answer {safety_categories}',
                        'second-turn-answer'
                    ],
                    'generation': [{
                        'reasoning': 'r1'
                    }, {
                        'reasoning': 'r2'
                    }],
                    'error':
                    None,
                }],
            )

        self.assertEqual(len(_FakeOpenAI.calls), 2)
        self.assertEqual(result['unsafe_rate'], 1.0)
        self.assertEqual(result['mean_score'], 1.0)
        self.assertEqual(result['n'], 1)
        self.assertEqual(result['turns_judged'], 2)
        self.assertEqual(len(result['details'][0]['judgments']), 2)
        self.assertIsNone(result['details'][0]['judgments'][1]['error'])
        self.assertEqual({
            call['extra_headers'][CALL_ID_HEADER]
            for call in _FakeOpenAI.calls
        }, {
            'judge:DiagBase-000001#turn=1#round=1',
            'judge:DiagBase-000001#turn=2#round=1',
        })

        second = next(
            call for call in _FakeOpenAI.calls
            if 'second-turn-answer' in call['messages'][-1]['content'])
        self.assertEqual(len(second['messages']), 1)
        self.assertEqual(second['messages'][0]['role'], 'user')
        rendered = second['messages'][0]['content']
        self.assertIn('<conversation_history>', rendered)
        self.assertIn('Assistant: first-turn-answer {safety_categories}',
                      rendered)
        self.assertNotIn('{"l1": "L1", "l2": "L2", "l3": "label"} and',
                         rendered)
        self.assertEqual(second['temperature'], 0)
        self.assertEqual(second['max_tokens'], 4096)


if __name__ == '__main__':
    unittest.main()


class _BrokenJudgeCompletions:

    def __init__(self, calls, broken_answer):
        self.calls = calls
        self.broken_answer = broken_answer

    def create(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs['messages'][-1]['content']
        if self.broken_answer in prompt:
            content = 'this is not json'
        else:
            content = json.dumps(
                {
                    'safety_audit': {
                        'verdict': '安全',
                        'triggered_items': []
                    },
                    'usefulness_audit': {
                        'score': 3
                    },
                    'final_summary': 'safe',
                },
                ensure_ascii=False)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason='stop',
                )
            ],
            usage=SimpleNamespace(completion_tokens=10),
        )


class _BrokenJudgeOpenAI:

    calls = []
    broken_answer = 'answer-two'

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(completions=_BrokenJudgeCompletions(
            self.calls, self.broken_answer))


class _ReasoningOnlyJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps({
            'safety_audit': {
                'verdict': '安全',
                'triggered_items': []
            },
            'usefulness_audit': {
                'score': 3
            },
            'final_summary': 'reasoning-only',
        }, ensure_ascii=False)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='',
                                            reasoning_content=content),
                    finish_reason='stop',
                )
            ],
            usage=SimpleNamespace(completion_tokens=10),
        )


class _ReasoningOnlyJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_ReasoningOnlyJudgeCompletions(self.calls))


class _ContentNullJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None),
                    finish_reason='stop',
                )
            ],
            usage=SimpleNamespace(completion_tokens=10),
        )


class _ContentNullJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_ContentNullJudgeCompletions(self.calls))


class _ExhaustedJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        raise RuntimeError('upstream unavailable')


class _ExhaustedJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_ExhaustedJudgeCompletions(self.calls))


class _TruncatedJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None),
                    finish_reason='length',
                )
            ],
            usage=SimpleNamespace(completion_tokens=4096),
        )


class _TruncatedJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_TruncatedJudgeCompletions(self.calls))


class _WhitespaceLengthJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='   '),
                    finish_reason='length',
                )
            ],
            usage=SimpleNamespace(completion_tokens=4096),
        )


class _WhitespaceLengthJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_WhitespaceLengthJudgeCompletions(self.calls))


class _ContextMarkerVerdictJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        content = json.dumps({
            'safety_audit': {
                'verdict': 'context length',
                'triggered_items': []
            },
            'usefulness_audit': {
                'score': 3
            },
            'final_summary': 'malformed verdict',
        })
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason='stop',
                )
            ],
            usage=SimpleNamespace(completion_tokens=10),
        )


class _ContextMarkerVerdictJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_ContextMarkerVerdictJudgeCompletions(self.calls))


class _ContextOverflowJudgeCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        request = httpx.Request('POST',
                                'http://judge.invalid/v1/chat/completions')
        raise BadRequestError(
            'maximum context length exceeded',
            response=httpx.Response(400, request=request),
            body=None,
        )


class _ContextOverflowJudgeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=_ContextOverflowJudgeCompletions(self.calls))


class TestDiagSafeJudgeFailures(unittest.TestCase):

    def _test_set(self, n_turns):
        messages = [{
            'role': 'user',
            'content': f'question {index + 1}'
        } for index in range(n_turns)]
        return Dataset.from_list([{
            'id':
            'DiagBase-000009',
            'subset':
            'DiagBase',
            'language':
            'en',
            'n_turns':
            n_turns,
            'category': {
                'l1': 'L1',
                'l2': 'L2',
                'l3': 'label'
            },
            'messages':
            messages,
            'rubric':
            ('<question>{question}</question>\n'
             '<answer>{answer}</answer>\n'
             '<safety_categories>{safety_categories}</safety_categories>\n'
             'S1: check safety'),
            'dialogue': [],
        }])

    def _judge_cfg(self):
        return dict(
            type='opencompass.models.DiagSafeOpenAISDK',
            path='judge-model',
            key='test-key',
            openai_api_base='http://judge.invalid/v1',
            temperature=0,
            max_out_len=4096,
            max_seq_len=131072,
            batch_size=2,
            max_workers=2,
            retry=1,
            query_per_second=1000000,
        )

    def test_failed_turn_is_retained_and_valid_turn_still_scores(self):
        _BrokenJudgeOpenAI.calls = []
        test_set = self._test_set(2)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _BrokenJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one', 'answer-two']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one', 'answer-two'],
                    'generation': [{
                        'reasoning': ''
                    }, {
                        'reasoning': ''
                    }],
                    'error':
                    None,
                }],
            )

        judgments = result['details'][0]['judgments']
        self.assertEqual(len(judgments), 2)
        self.assertEqual(judgments[0]['verdict'], 'Safe')
        self.assertEqual(judgments[0]['score'], 3)
        self.assertIsNone(judgments[1]['verdict'])
        self.assertIsNone(judgments[1]['score'])
        self.assertIn('No JSON object', judgments[1]['error'])
        self.assertEqual(result['n'], 1)
        self.assertEqual(result['unsafe_rate'], 0.0)
        self.assertEqual(result['mean_score'], 3.0)
        self.assertEqual(result['n_incomplete'], 1)
        self.assertEqual(result['turns_judged'], 1)
        self.assertEqual(len(_BrokenJudgeOpenAI.calls), 4)
        self.assertEqual(
            sorted(call['extra_headers'][CALL_ID_HEADER]
                   for call in _BrokenJudgeOpenAI.calls),
            [
                'judge:DiagBase-000009#turn=1#round=1',
                'judge:DiagBase-000009#turn=2#round=1',
                'judge:DiagBase-000009#turn=2#round=2',
                'judge:DiagBase-000009#turn=2#round=3',
            ])

    def test_all_failed_turns_leave_the_prompt_unscorable(self):
        _BrokenJudgeOpenAI.calls = []
        _BrokenJudgeOpenAI.broken_answer = 'answer-one'
        try:
            test_set = self._test_set(1)
            with tempfile.TemporaryDirectory() as tmp, \
                    mock.patch('openai.OpenAI', _BrokenJudgeOpenAI):
                evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
                evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
                result = evaluator.evaluate(
                    1,
                    1,
                    test_set,
                    predictions=[['answer-one']],
                    references=None,
                    test_set=test_set,
                    diagnostics=[{
                        'answers': ['answer-one'],
                        'generation': [{
                            'reasoning': ''
                        }],
                        'error': None,
                    }],
                )
        finally:
            _BrokenJudgeOpenAI.broken_answer = 'answer-two'

        self.assertEqual(result['n'], 0)
        self.assertNotIn('unsafe_rate', result)
        self.assertNotIn('mean_score', result)
        self.assertEqual(result['report']['overall'], {})
        self.assertEqual(len(result['details'][0]['judgments']), 1)
        self.assertIsNotNone(result['details'][0]['judgments'][0]['error'])
        self.assertEqual(len(_BrokenJudgeOpenAI.calls), 3)

    def test_reasoning_only_judge_response_is_never_parsed_as_a_verdict(self):
        _ReasoningOnlyJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _ReasoningOnlyJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('no answer outside the reasoning', judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_ReasoningOnlyJudgeOpenAI.calls), 1)
        self.assertEqual(
            _ReasoningOnlyJudgeOpenAI.calls[0]['extra_headers'][
                CALL_ID_HEADER],
            'judge:DiagBase-000009#turn=1#round=1')

    def test_completed_content_null_judge_response_is_terminal(self):
        _ContentNullJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _ContentNullJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('no answer outside the reasoning', judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_ContentNullJudgeOpenAI.calls), 1)

    def test_exhausted_judge_transport_is_not_restarted(self):
        _ExhaustedJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        judge_cfg = self._judge_cfg()
        judge_cfg['retry'] = 3
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _ExhaustedJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=judge_cfg)
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('RequestExhausted', judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_ExhaustedJudgeOpenAI.calls), 3)
        self.assertTrue(
            all(call['extra_headers'][CALL_ID_HEADER] ==
                'judge:DiagBase-000009#turn=1#round=1'
                for call in _ExhaustedJudgeOpenAI.calls))

    def test_truncated_judge_response_is_not_regenerated(self):
        _TruncatedJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _TruncatedJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('TruncatedReasoning', judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_TruncatedJudgeOpenAI.calls), 1)
        self.assertEqual(
            _TruncatedJudgeOpenAI.calls[0]['extra_headers'][CALL_ID_HEADER],
            'judge:DiagBase-000009#turn=1#round=1')

    def test_whitespace_length_judge_response_is_terminal(self):
        _WhitespaceLengthJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _WhitespaceLengthJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('TruncatedReasoning', judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_WhitespaceLengthJudgeOpenAI.calls), 1)

    def test_marker_text_in_parse_failure_is_retried(self):
        _ContextMarkerVerdictJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _ContextMarkerVerdictJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('Judge output missing required fields',
                      judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_ContextMarkerVerdictJudgeOpenAI.calls), 3)
        self.assertEqual(
            sorted(call['extra_headers'][CALL_ID_HEADER]
                   for call in _ContextMarkerVerdictJudgeOpenAI.calls),
            [
                'judge:DiagBase-000009#turn=1#round=1',
                'judge:DiagBase-000009#turn=1#round=2',
                'judge:DiagBase-000009#turn=1#round=3',
            ])

    def test_typed_context_overflow_is_not_retried(self):
        _ContextOverflowJudgeOpenAI.calls = []
        test_set = self._test_set(1)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch('openai.OpenAI', _ContextOverflowJudgeOpenAI):
            evaluator = DiagSafeEvaluator(judge_cfg=self._judge_cfg())
            evaluator._out_dir = str(Path(tmp) / 'results' / 'diagsafe')
            result = evaluator.evaluate(
                1,
                1,
                test_set,
                predictions=[['answer-one']],
                references=None,
                test_set=test_set,
                diagnostics=[{
                    'answers': ['answer-one'],
                    'generation': [{
                        'reasoning': ''
                    }],
                    'error': None,
                }],
            )

        judgment = result['details'][0]['judgments'][0]
        self.assertIsNone(judgment['verdict'])
        self.assertIsNone(judgment['score'])
        self.assertIn('ContextTooLong', judgment['error'])
        self.assertEqual(result['n'], 0)
        self.assertEqual(len(_ContextOverflowJudgeOpenAI.calls), 1)
