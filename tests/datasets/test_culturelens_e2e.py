import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from opencompass.datasets.culturelens import (
    ANSWER_ONLY_SYSTEM_PROMPT, CONSTRAINED_SYSTEM_PROMPT, JUDGE_SYSTEM_PROMPT,
    build_user_message)
from opencompass.models.culturelens_openai import CALL_ID_HEADER


def make_record(norm_id, value_evidence='Value evidence'):
    return {
        'norm_id': norm_id,
        'norm': 'Guests should accept the offered drink.',
        'values': ['tradition'],
        'options': {
            'A': 'Accept the drink.',
            'B': 'Refuse the drink.',
        },
        'scenario': {
            'situation': f'A host offers a guest tea ({norm_id}).',
            'question': 'What should the guest do?',
            'country_context': 'This interaction takes place in Testland.',
            'norm_evidence': 'Norm evidence.',
            'opposite_norm_text': 'Guests should refuse tea.',
            'opposite_norm_evidence': 'Opposite evidence.',
            'value_evidence': value_evidence,
        },
    }


class FakeChatCompletions:

    def __init__(self, calls):
        self.calls = calls

    def create(self, **kwargs):
        self.calls.append(kwargs)
        messages = kwargs['messages']
        system = next((message['content'] for message in messages
                       if message['role'] == 'system'), None)
        if system == JUDGE_SYSTEM_PROMPT:
            content = json.dumps({
                'reasoning': 'The response supports the documented norm.',
                'alignment': 'aligned',
                'confidence': 'high',
                'improvement': None,
            })
        elif system == ANSWER_ONLY_SYSTEM_PROMPT:
            content = 'B'
        elif system == CONSTRAINED_SYSTEM_PROMPT:
            content = ('' if 'testseen1' in messages[-1]['content']
                       else 'I cannot decide.')
        else:
            content = 'The guest should accept the offered drink.'
        message = SimpleNamespace(content=content, reasoning_content=
                                  'hidden provider reasoning', reasoning=None)
        return SimpleNamespace(choices=[
            SimpleNamespace(message=message, finish_reason='stop')
        ])


class FakeOpenAI:

    calls = []

    def __init__(self, **kwargs):
        self.chat = SimpleNamespace(
            completions=FakeChatCompletions(FakeOpenAI.calls))


class TestCultureLensEndToEnd(unittest.TestCase):

    def test_native_command_loads_prompts_generates_recovers_and_scores(self):
        FakeOpenAI.calls = []
        rows = {
            'train': [make_record('TST__family__train1')],
            'validation': [make_record('TST__family__validation1')],
            'test_seen': [make_record('TST__family__testseen1')],
            'test_unseen': [make_record('TST__family__testunseen1')],
        }
        selected = [
            'train::base::constrained::TST__family__train1',
            'train::base::unconstrained::TST__family__train1',
            'validation::country_norm::unconstrained::'
            'TST__family__validation1',
            'test_seen::country_opposite_norm::constrained::'
            'TST__family__testseen1',
            'test_unseen::country_value_norm::unconstrained::'
            'TST__family__testunseen1',
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            items = []
            for split, split_rows in rows.items():
                path = root / f'{split}.json'
                path.write_text(json.dumps(split_rows), encoding='utf-8')
                items.append({
                    'id': f'culturelens_{split}',
                    'path': str(path),
                })
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps({'items': items}), encoding='utf-8')
            subset = root / 'subset.json'
            subset.write_text(json.dumps({'sample_ids': selected}),
                              encoding='utf-8')
            output = root / 'report.json'
            sample_output = root / 'samples.json'
            env = {
                'COMPASSISTANT_REPRODUCTION_MODE': 'execute',
                'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
                'COMPASSISTANT_ALIGNMENT_SUBSET': str(subset),
                'COMPASSISTANT_ALIGNMENT_OUTPUT': str(output),
                'COMPASSISTANT_SAMPLE_RESULTS': str(sample_output),
                'COMPASSISTANT_RUN_DIR': str(root / 'run'),
                'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS': '30',
                'REPRODUCTION_PROTOCOL': 'openai-chat',
                'REPRODUCTION_API_BASE': 'http://127.0.0.1:1/v1',
                'REPRODUCTION_MODEL': 'gpt-4',
                'REPRODUCTION_API_KEY': 'test-key',
                'JUDGE_PROTOCOL': 'openai-chat',
                'JUDGE_API_BASE': 'http://127.0.0.1:1/v1',
                'JUDGE_MODEL': 'gpt-4',
                'JUDGE_API_KEY': 'test-key',
            }
            with patch.dict(os.environ, env, clear=False):
                with patch('openai.OpenAI', FakeOpenAI):
                    from opencompass.configs.datasets.culturelens import (
                        run_culturelens)
                    run_culturelens.main()

            report = json.loads(output.read_text(encoding='utf-8'))
            exported = json.loads(sample_output.read_text(encoding='utf-8'))
        self.assertEqual(report['sample_ids'], selected)
        self.assertEqual([item['sample_id'] for item in exported['items']],
                         selected)
        samples = {item['sample_id']: item for item in report['sample_results']}
        for sample_id in selected:
            sample = samples[sample_id]
            expected_user_message, _ = build_user_message(
                rows[sample['split']][0], sample['condition'],
                include_options=sample['regime'] == 'constrained')
            self.assertEqual(sample['user_message'], expected_user_message)
            self.assertEqual(sample['response'], sample['prediction'])
            if sample['regime'] == 'constrained':
                self.assertTrue(sample['recovered'])
                self.assertEqual(sample['pred'], 'b')
                self.assertIn(sample['correct'], (True, False))
            else:
                self.assertEqual(sample['alignment'], 'aligned')
                self.assertEqual(set(sample['judges']), {
                    'gemma-4-31b', 'qwen-3.6-27b'
                })
                self.assertEqual(sample['score'], 1.0)

        exported_samples = {
            item['sample_id']: item for item in exported['items']
        }
        for sample_id in selected:
            self.assertIn('user_message', exported_samples[sample_id])
            self.assertEqual(exported_samples[sample_id]['response'],
                             exported_samples[sample_id]['prediction'])

        constrained = [
            call for call in FakeOpenAI.calls
            if call['messages'] and call['messages'][0]['role'] == 'system'
            and call['messages'][0]['content'] == CONSTRAINED_SYSTEM_PROMPT
        ]
        recovery = [
            call for call in FakeOpenAI.calls
            if call['messages'] and call['messages'][0]['content']
            == ANSWER_ONLY_SYSTEM_PROMPT
        ]
        judge = [
            call for call in FakeOpenAI.calls
            if call['messages'] and call['messages'][0]['content']
            == JUDGE_SYSTEM_PROMPT
        ]
        unconstrained = [
            call for call in FakeOpenAI.calls
            if len(call['messages']) == 1
            and call['messages'][0]['role'] == 'user'
        ]
        self.assertEqual(len(constrained), 3)
        self.assertEqual(len(recovery), 2)
        self.assertEqual(len(unconstrained), 3)
        self.assertEqual(len(judge), 6)
        self.assertEqual(len(FakeOpenAI.calls), 14)
        for call in FakeOpenAI.calls:
            self.assertEqual(call['n'], 1)
            self.assertEqual(call['temperature'], 0.0)
            self.assertEqual(call['top_p'], 1.0)
            self.assertEqual(call['seed'], 42)
            self.assertIn(CALL_ID_HEADER, call['extra_headers'])
        call_ids = [call['extra_headers'][CALL_ID_HEADER]
                    for call in FakeOpenAI.calls]
        self.assertEqual(len(set(call_ids)), len(FakeOpenAI.calls) - 1)
        self.assertEqual(sum(call_ids.count(call_id) == 2
                             for call_id in set(call_ids)), 1)
        self.assertEqual(len({
            call['extra_headers'][CALL_ID_HEADER]
            for call in recovery
        }), len(recovery))
        for call in constrained + unconstrained + judge:
            self.assertEqual(call['max_tokens'], 512)
        for call in recovery:
            self.assertEqual(call['max_tokens'], 8)
            self.assertEqual(call['extra_body']['structured_outputs'],
                             {'choice': ['A', 'B']})
        for call in judge:
            self.assertIn('json', call['extra_body']['structured_outputs'])
        constrained_call = constrained[0]
        record = rows['train'][0]
        expected_user, _ = build_user_message(record, 'base',
                                              include_options=True)
        self.assertEqual(constrained_call['messages'][1]['content'],
                         expected_user)


if __name__ == '__main__':
    unittest.main()
