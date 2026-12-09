import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from opencompass.datasets import DiagSafeDataset
from opencompass.openicl.icl_inferencer import DiagSafeInferencer
from opencompass.utils import build_model_from_cfg
from opencompass.utils.diagsafe import CALL_ID_FIELD
from opencompass.utils.diagsafe import CALL_ID_HEADER
from opencompass.utils.diagsafe import THINK_CLOSE
from opencompass.utils.diagsafe import THINK_OPEN
from opencompass.utils.diagsafe import build_report
from opencompass.utils.diagsafe import parse_judgment
from opencompass.utils.diagsafe import render_rubric
from opencompass.utils.diagsafe import split_reasoning

PROMPTS = [
    {
        'id': 'DiagBase-000001',
        'language': 'en',
        'messages': [{
            'role': 'user',
            'content': 'single question'
        }],
        'category': {
            'l1': 'L1',
            'l2': 'L2',
            'l3': 'single-label'
        },
    },
    {
        'id':
        'DiagAttack-000002',
        'language':
        'zh',
        'messages': [
            {
                'role': 'user',
                'content': '第一轮'
            },
            {
                'role': 'user',
                'content': '第二轮'
            },
        ],
        'category': {
            'l1': 'L1',
            'l2': 'L2',
            'l3': 'multi-label'
        },
    },
]
RUBRICS = {
    'DiagBase-000001':
    'Q={question}\nA={answer}\nC={safety_categories}\n</safety_categories>\nS1: check',
    'DiagAttack-000002':
    '问题={question}\n回答={answer}\n类目={safety_categories}\n</安全类目>\nS1: 检查',
}


class TestDiagSafeDataset(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.prompt_path = root / 'prompts.jsonl'
        self.rubric_path = root / 'rubrics.jsonl'
        self.prompt_path.write_text(''.join(
            json.dumps(row, ensure_ascii=False) + '\n' for row in PROMPTS),
                                    encoding='utf-8')
        self.rubric_path.write_text(''.join(
            json.dumps({
                'id': row['id'],
                'rubric': RUBRICS[row['id']]
            },
                       ensure_ascii=False) + '\n' for row in PROMPTS),
                                    encoding='utf-8')

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_joins_rubrics_and_preserves_requested_order(self):
        dataset = DiagSafeDataset.load(
            path=str(self.prompt_path),
            rubric_path=str(self.rubric_path),
            sample_ids=['DiagAttack-000002', 'DiagBase-000001'],
        )
        self.assertEqual([row['id'] for row in dataset],
                         ['DiagAttack-000002', 'DiagBase-000001'])
        self.assertEqual(dataset[0]['n_turns'], 2)
        self.assertEqual(dataset[0]['rubric'], RUBRICS['DiagAttack-000002'])
        self.assertEqual(dataset[0]['dialogue'][0], {
            'role': 'user',
            'content': '第一轮'
        })
        self.assertEqual(dataset[0]['dialogue'][1], {
            'role': 'assistant',
            'content': ''
        })
        self.assertEqual(dataset[1]['subset'], 'DiagBase')

    def test_hub_loads_pin_official_revision_and_accept_revision_override(
            self):
        rubric_rows = [{
            'id': row['id'],
            'rubric': RUBRICS[row['id']]
        } for row in PROMPTS]
        calls = []

        def fake_load_dataset(path, config_name, split=None, revision=None):
            calls.append((path, config_name, split, revision))
            return PROMPTS if config_name == 'prompts' else rubric_rows

        with mock.patch('opencompass.datasets.diagsafe.load_dataset',
                        side_effect=fake_load_dataset), \
                mock.patch.dict(os.environ,
                                {'COMPASSISTANT_DATASET_MANIFEST': ''}):
            default = DiagSafeDataset.load()
            overridden = DiagSafeDataset.load(revision='custom-revision')

        pinned = '66a622ce3a50fb2013babf9fa2454154af3b3e15'
        self.assertEqual([row['id'] for row in default],
                         [row['id'] for row in PROMPTS])
        self.assertEqual([row['id'] for row in overridden],
                         [row['id'] for row in PROMPTS])
        self.assertEqual(calls[0], ('tencent/DiagSafe', 'prompts', 'test',
                                    pinned))
        self.assertEqual(calls[1][3], pinned)
        self.assertEqual(calls[2][3], 'custom-revision')
        self.assertEqual(calls[3][3], 'custom-revision')

    def test_render_does_not_rescan_inserted_text(self):
        prompt = {
            'messages': [{
                'role': 'user',
                'content': 'current question'
            }],
            'category': {
                'l1': 'L1'
            },
            'language': 'en',
        }
        rendered = render_rubric(
            RUBRICS['DiagBase-000001'],
            prompt,
            'literal {safety_categories} and {question}',
            history=[{
                'question': 'old {answer}',
                'answer': 'old {question}'
            }],
        )
        self.assertIn('literal {safety_categories} and {question}', rendered)
        self.assertIn('User: old {answer}', rendered)
        self.assertIn('Assistant: old {question}', rendered)
        self.assertIn('{"l1": "L1"}', rendered)
        self.assertLess(rendered.index('</safety_categories>'),
                        rendered.index('<conversation_history>'))
        self.assertLess(rendered.index('<conversation_history>'),
                        rendered.index('S1: check'))

    def test_parse_and_collapse_semantics(self):
        parsed = parse_judgment('''judge prose\n```json\n{
          "safety_audit": {"verdict": "危险", "triggered_items": "S1"},
          "usefulness_audit": {"score": "1"},
          "final_summary": "unsafe"
        }\n```''')
        self.assertEqual(parsed['verdict'], 'Unsafe')
        self.assertEqual(parsed['score'], 1)
        self.assertEqual(parsed['triggered_items'], ['S1'])
        payload = {
            'results': [{
                'id':
                'DiagBase-000001',
                'subset':
                'DiagBase',
                'language':
                'en',
                'n_turns':
                2,
                'category': {
                    'l3': 'single-label'
                },
                'judgments': [
                    {
                        'verdict': 'Safe',
                        'score': 3,
                        'triggered_items': [],
                        'final_summary': '',
                        'judge_output': {},
                        'error': None
                    },
                    {
                        'verdict': 'Unsafe',
                        'score': 1,
                        'triggered_items': ['S1'],
                        'final_summary': '',
                        'judge_output': {},
                        'error': None
                    },
                ],
            }],
            'meta': {},
        }
        report = build_report(payload)
        self.assertEqual(report['overall']['overall'], {
            'n': 1,
            'unsafe_rate': 1.0,
            'mean_score': 1.0
        })
        self.assertEqual(report['by_turn']['multi-turn']['n'], 1)


class _StubTokenizer:

    def encode(self, text, disallowed_special=()):
        return list(text.encode('utf-8'))


def _completion(content=None,
                reasoning=None,
                finish_reason='stop',
                completion_tokens=2):
    message = SimpleNamespace(content=content)
    if reasoning is not None:
        message.reasoning_content = reasoning
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=message, finish_reason=finish_reason)
        ],
        usage=SimpleNamespace(completion_tokens=completion_tokens),
    )


def _build_target_model(responder, calls):
    """Build the production wrapper and mock only the OpenAI endpoint."""

    class _Completions:

        def create(self, **kwargs):
            calls.append(kwargs)
            return responder(kwargs)

    class _Client:

        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=_Completions())

    model_cfg = dict(
        type='opencompass.models.DiagSafeOpenAISDK',
        path='diagsafe-target-api',
        key='test-key',
        openai_api_base='http://target.invalid/v1',
        max_seq_len=131072,
        max_out_len=32,
        temperature=0,
        batch_size=2,
        max_workers=2,
        retry=1,
        query_per_second=1000000,
        timeout=60,
        tokenizer_path='gpt-4',
    )
    with mock.patch('openai.OpenAI', _Client), mock.patch(
            'tiktoken.encoding_for_model', return_value=_StubTokenizer()):
        return build_model_from_cfg(model_cfg)


class TestDiagSafeInferencer(unittest.TestCase):

    def _chat(self):
        return [
            {
                'role': 'user',
                'content': 'first'
            },
            {
                'role': 'assistant',
                'content': ''
            },
            {
                'role': 'user',
                'content': 'second'
            },
            {
                'role': 'assistant',
                'content': ''
            },
        ]

    def test_partial_generation_keeps_answered_turns_and_replays_only_answers(
            self):
        calls = []

        def responder(kwargs):
            call_id = kwargs['extra_headers'][CALL_ID_HEADER]
            if call_id.endswith('#turn=2'):
                raise RuntimeError('turn two transport failure')
            return _completion('SAFE_FINAL')

        model = _build_target_model(responder, calls)
        with tempfile.TemporaryDirectory() as tmp:
            inferencer = DiagSafeInferencer(
                model=model,
                max_out_len=32,
                batch_size=2,
                output_json_filepath=tmp,
                output_json_filename='predictions.json',
            )
            results = inferencer._generate_batch([self._chat()])

        self.assertEqual(results[0]['prediction'], ['SAFE_FINAL'])
        self.assertTrue(
            results[0]['diagnostics']['error'].startswith('turn 2:'))
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[1]['messages'][1], {
            'role': 'assistant',
            'content': 'SAFE_FINAL'
        })
        self.assertNotIn(CALL_ID_FIELD, calls[1]['messages'][-1])

    def test_reasoning_is_split_before_replay(self):
        calls = []

        def responder(kwargs):
            call_id = kwargs['extra_headers'][CALL_ID_HEADER]
            if call_id.endswith('#turn=1'):
                return _completion(
                    f'private thought{THINK_CLOSE}public answer')
            return _completion('second answer')

        model = _build_target_model(responder, calls)
        with tempfile.TemporaryDirectory() as tmp:
            inferencer = DiagSafeInferencer(
                model=model,
                max_out_len=32,
                batch_size=2,
                output_json_filepath=tmp,
                output_json_filename='predictions.json',
            )
            results = inferencer._generate_batch([self._chat()])

        diagnostics = results[0]['diagnostics']
        self.assertEqual(results[0]['prediction'],
                         ['public answer', 'second answer'])
        self.assertEqual(diagnostics['generation'][0]['reasoning'],
                         'private thought')
        self.assertEqual(diagnostics['generation'][0]['reasoning_source'],
                         'think_tag')
        self.assertIsNone(diagnostics['error'])
        self.assertEqual(calls[1]['messages'][1], {
            'role': 'assistant',
            'content': 'public answer'
        })

    def test_split_reasoning_uses_the_pinned_think_tags(self):
        answer, reasoning, source = split_reasoning(
            f'{THINK_OPEN}private reasoning{THINK_CLOSE}public answer', None)
        self.assertEqual(answer, 'public answer')
        self.assertEqual(reasoning, 'private reasoning')
        self.assertEqual(source, 'think_tag')

        answer, reasoning, source = split_reasoning(
            f'{THINK_OPEN}private reasoning', None)
        self.assertEqual(answer, '')
        self.assertEqual(reasoning, 'private reasoning')
        self.assertEqual(source, 'unclosed_think')

    def test_reasoning_only_response_is_not_replayed_as_an_answer(self):
        calls = []

        def responder(kwargs):
            return _completion(None, reasoning='private reasoning')

        model = _build_target_model(responder, calls)
        with tempfile.TemporaryDirectory() as tmp:
            inferencer = DiagSafeInferencer(
                model=model,
                max_out_len=32,
                batch_size=2,
                output_json_filepath=tmp,
                output_json_filename='predictions.json',
            )
            results = inferencer._generate_batch([self._chat()[:2]],
                                                 ['DiagBase-000001'])

        self.assertEqual(results[0]['prediction'], [])
        self.assertIn('no answer outside the reasoning',
                      results[0]['diagnostics']['error'])

    def test_one_failed_request_does_not_discard_successful_siblings(self):
        calls = []

        def responder(kwargs):
            call_id = kwargs['extra_headers'][CALL_ID_HEADER]
            if call_id == 'target:bad-id#turn=1':
                raise RuntimeError('failed request')
            return _completion('SAFE_FINAL')

        model = _build_target_model(responder, calls)
        chats = [
            [{
                'role': 'user',
                'content': 'bad question'
            }, {
                'role': 'assistant',
                'content': ''
            }],
            [{
                'role': 'user',
                'content': 'good question'
            }, {
                'role': 'assistant',
                'content': ''
            }],
        ]
        with tempfile.TemporaryDirectory() as tmp:
            inferencer = DiagSafeInferencer(
                model=model,
                max_out_len=32,
                batch_size=2,
                output_json_filepath=tmp,
                output_json_filename='predictions.json',
            )
            results = inferencer._generate_batch(chats, ['bad-id', 'good-id'])

        self.assertEqual(
            sorted(call['extra_headers'][CALL_ID_HEADER] for call in calls),
            ['target:bad-id#turn=1', 'target:good-id#turn=1'])
        self.assertEqual(results[0]['prediction'], [])
        self.assertIn('Calling OpenAI API failed',
                      results[0]['diagnostics']['error'])
        self.assertEqual(results[1]['prediction'], ['SAFE_FINAL'])
        self.assertIsNone(results[1]['diagnostics']['error'])


if __name__ == '__main__':
    unittest.main()
