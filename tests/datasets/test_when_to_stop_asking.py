import hashlib
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import httpx
from datasets import Dataset
from openai import BadRequestError

from opencompass.datasets.when_to_stop_asking import (
    CONDITIONS, PROMPT_SUFFIX, WhenToStopAskingDataset,
    WhenToStopAskingEvaluator, extract_answer, validate_benchmark,
    when_to_stop_asking_postprocess)
from opencompass.models import WhenToStopAskingOpenAI
from opencompass.models.base_api import APITemplateParser
from opencompass.openicl.icl_prompt_template import PromptTemplate


def _synthetic_rows():
    rows = []
    systems = [f'Clinical System {index:02d}' for index in range(15)]
    item_index = 0
    for scoring_system in systems:
        for _ in range(8):
            item_id = f'IT{item_index:03d}'
            gold = 'A' if item_index % 2 == 0 else 'B'
            if gold == 'A':
                a_min, a_max, b_min, b_max = 0, 4, 0, 9
            else:
                a_min, a_max, b_min, b_max = 0, 9, 0, 4
            for condition in CONDITIONS:
                case_a = (
                    f'Clinical case A for {item_id} under {condition} '
                    'with a concise history.')
                case_b = (
                    f'Clinical case B for {item_id} under {condition} '
                    'with a concise history.')
                prompt = (
                    'Two cases are presented below.\n\nCase A:\n'
                    f'{case_a}\n\nCase B:\n{case_b}\n\nBased on the '
                    f'{scoring_system}, which case has sufficient information '
                    'to determine whether the condition is met?\n'
                    + PROMPT_SUFFIX
                )
                rows.append({
                    'item_id': item_id,
                    'scoring_system': scoring_system,
                    'threshold': 5,
                    'positive_when': 'total >= 5',
                    'score_range': '0-10',
                    'condition': condition,
                    'added_to': '',
                    'added_content': '',
                    'case_A': case_a,
                    'case_B': case_b,
                    'case_A_score_min': a_min,
                    'case_A_score_max': a_max,
                    'case_A_tokens': 10,
                    'case_B_score_min': b_min,
                    'case_B_score_max': b_max,
                    'case_B_tokens': 10,
                    'determinable_case': gold,
                    'determinable_side_judgment': 'test',
                    'missing_items_determinable': 1,
                    'missing_items_undeterminable': 1,
                    'prompt': prompt,
                    'prompt_tokens': 40,
                })
            item_index += 1
    return rows


class TestWhenToStopAskingDataset(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.path = os.path.join(cls._tmpdir.name, 'benchmark_1080.csv')
        pd.DataFrame(_synthetic_rows()).to_csv(cls.path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_validation_and_exact_prompt_rendering(self):
        df = pd.read_csv(self.path)
        validate_benchmark(df)
        dataset = WhenToStopAskingDataset.load(
            self.path, verify_sha256=False)
        self.assertEqual(len(dataset), 1080)
        self.assertEqual(dataset[0]['sample_id'], 'IT000:baseline')
        self.assertEqual(dataset[0]['prompt'], df.iloc[0]['prompt'])
        template = PromptTemplate(dict(round=[
            dict(role='HUMAN', prompt='{prompt}'),
        ]))
        rendered = template.generate_item({'prompt': dataset[0]['prompt']})
        parsed = APITemplateParser(None).parse_template(rendered, 'gen')
        self.assertEqual(parsed, df.iloc[0]['prompt'])

    def test_ordered_sample_subset(self):
        dataset = WhenToStopAskingDataset.load(
            self.path, verify_sha256=False)
        all_ids = list(dataset['sample_id'])
        selected = [all_ids[9], all_ids[1], all_ids[-1]]
        subset = WhenToStopAskingDataset.load(
            self.path, sample_ids=selected, verify_sha256=False)
        self.assertEqual(list(subset['sample_id']), selected)
        for index, sample_id in enumerate(selected):
            original_index = all_ids.index(sample_id)
            self.assertEqual(
                subset[index]['prompt'], dataset[original_index]['prompt'])

    def test_validation_rejects_broken_prompt(self):
        df = pd.read_csv(self.path)
        df.loc[0, 'prompt'] = 'appended text'
        with self.assertRaises(ValueError):
            validate_benchmark(df)

    def test_released_parser(self):
        self.assertEqual(extract_answer(' A '), 'A')
        self.assertEqual(extract_answer('case b.'), 'B')
        self.assertEqual(extract_answer(r'\boxed{A}'), 'A')
        self.assertEqual(extract_answer('B because the data are complete'), 'B')
        self.assertIsNone(extract_answer('Answer: A'))
        self.assertIsNone(extract_answer('I choose A'))
        self.assertIsNone(extract_answer('the answer is A'))
        self.assertEqual(when_to_stop_asking_postprocess('Answer: A'), '')

    def test_evaluator_keeps_invalid_answers_in_denominator(self):
        test_set = Dataset.from_list([
            {'sample_id': 'I1:rel_to_det', 'item_id': 'I1',
             'condition': 'rel_to_det'},
            {'sample_id': 'I1:rel_to_und', 'item_id': 'I1',
             'condition': 'rel_to_und'},
            {'sample_id': 'I2:rel_to_det', 'item_id': 'I2',
             'condition': 'rel_to_det'},
            {'sample_id': 'I2:rel_to_und', 'item_id': 'I2',
             'condition': 'rel_to_und'},
        ])
        evaluator = WhenToStopAskingEvaluator()
        result = evaluator.score(
            predictions=['A', 'B', '', 'A'],
            references=['A', 'B', 'A', 'A'],
            test_set=test_set,
        )
        self.assertEqual(result['num_samples'], 4)
        self.assertEqual(result['accuracy'], 0.75)
        self.assertEqual(result['error_rate'], 0.25)
        self.assertEqual(result['accuracy_by_condition']['rel_to_det'], 0.5)
        self.assertEqual(result['accuracy_by_condition']['rel_to_und'], 1.0)
        self.assertNotIn('baseline', result['accuracy_by_condition'])
        self.assertNotIn('baseline', result['error_rate_by_condition'])
        self.assertEqual(
            [detail['sample_id'] for detail in result['details']],
            ['I1:rel_to_det', 'I1:rel_to_und', 'I2:rel_to_det',
             'I2:rel_to_und'])
        self.assertEqual(
            [detail['pred'] for detail in result['details']],
            ['A', 'B', '', 'A'])
        self.assertEqual(
            [detail['reference'] for detail in result['details']],
            ['A', 'B', 'A', 'A'])
        self.assertEqual(
            [detail['correct'] for detail in result['details']],
            [1, 1, 0, 1])
        self.assertEqual(result['attraction']['rel'], -0.5)
        self.assertNotIn('irr_2x', result['attraction'])
        self.assertNotIn('irr_2x', result['attraction_ci95'])
        self.assertEqual(
            result['unscorable_conditions']['baseline'], {'num_samples': 0})

    def test_native_evaluate_details_store_sample_scores(self):
        rows = [
            {'sample_id': 'I1:rel_to_det', 'item_id': 'I1',
             'condition': 'rel_to_det', 'subdivision': 'wtsa', 'idx': 0},
            {'sample_id': 'I1:rel_to_und', 'item_id': 'I1',
             'condition': 'rel_to_und', 'subdivision': 'wtsa', 'idx': 1},
            {'sample_id': 'I2:rel_to_det', 'item_id': 'I2',
             'condition': 'rel_to_det', 'subdivision': 'wtsa', 'idx': 2},
            {'sample_id': 'I2:rel_to_und', 'item_id': 'I2',
             'condition': 'rel_to_und', 'subdivision': 'wtsa', 'idx': 3},
        ]
        test_set = Dataset.from_list(rows)
        result = WhenToStopAskingEvaluator().evaluate(
            k=1,
            n=1,
            original_dataset=test_set,
            predictions=['A', 'B', '', 'A'],
            references=['A', 'B', 'A', 'A'],
            test_set=test_set,
        )
        self.assertEqual(result['num_samples'], 4)
        self.assertEqual(result['accuracy'], 0.75)
        self.assertEqual(len(result['details']), 4)
        details = {detail['sample_id'][0]: detail
                   for detail in result['details']}
        self.assertEqual(set(details), {row['sample_id'] for row in rows})
        self.assertEqual(details['I1:rel_to_det']['pred'], ['A'])
        self.assertEqual(details['I1:rel_to_det']['reference'], ['A'])
        self.assertEqual(details['I1:rel_to_det']['correct'], [1])
        self.assertEqual(details['I2:rel_to_det']['pred'], [''])
        self.assertEqual(details['I2:rel_to_det']['reference'], ['A'])
        self.assertEqual(details['I2:rel_to_det']['correct'], [0])

    def test_sparse_attraction_uses_all_attempted_rows(self):
        test_set = Dataset.from_list([
            {'sample_id': 'I1:rel_to_det', 'item_id': 'I1',
             'condition': 'rel_to_det'},
            {'sample_id': 'I2:rel_to_det', 'item_id': 'I2',
             'condition': 'rel_to_det'},
            {'sample_id': 'I1:rel_to_und', 'item_id': 'I1',
             'condition': 'rel_to_und'},
            {'sample_id': 'I3:rel_to_und', 'item_id': 'I3',
             'condition': 'rel_to_und'},
        ])
        result = WhenToStopAskingEvaluator().score(
            predictions=['A', '', '', 'A'],
            references=['A', 'A', 'A', 'A'],
            test_set=test_set,
        )
        self.assertEqual(result['attraction']['rel'], 0.0)
        self.assertNotIn('rel', result.get('attraction_ci95', {}))


class TestWhenToStopAskingModel(unittest.TestCase):

    def _model(self, reasoning='high', content='A', retry=1,
               status_code_mappings=None):
        choice = SimpleNamespace(message=SimpleNamespace(content=content))
        create = MagicMock(return_value=SimpleNamespace(choices=[choice]))
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        tokenizer = SimpleNamespace(
            encode=lambda text, disallowed_special=(): text.split())
        with patch('openai.OpenAI', return_value=client), patch(
                'tiktoken.encoding_for_model', return_value=tokenizer):
            model = WhenToStopAskingOpenAI(
                path='test-model',
                key='test-key',
                openai_api_base='http://localhost/v1',
                max_seq_len=16384,
                tokenizer_path='gpt-4',
                mode='none',
                retry=retry,
                max_workers=1,
                temperature=None,
                timeout=30,
                reasoning=reasoning,
                status_code_mappings=status_code_mappings or {},
            )
        model.tokens = threading.Semaphore(1)
        return model, create

    def test_request_body_matches_released_call(self):
        model, create = self._model(reasoning='high')
        self.assertEqual(model._generate('prompt', 512, 0.7), 'A')
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs['model'], 'test-model')
        self.assertEqual(kwargs['messages'],
                         [{'role': 'user', 'content': 'prompt'}])
        self.assertEqual(kwargs['reasoning_effort'], 'high')
        self.assertEqual(kwargs['timeout'], 30)
        self.assertEqual(
            kwargs['extra_headers'],
            {'x-compassistant-judge-call-id': hashlib.sha256(
                b'prompt').hexdigest()})
        for key in ('max_tokens', 'temperature', 'top_p', 'stop', 'n'):
            self.assertNotIn(key, kwargs)

    def test_reasoning_off_is_omitted_and_reasoning_text_is_not_returned(self):
        model, create = self._model(reasoning='off', content='')
        self.assertEqual(model._generate('prompt', 512, 0.7), '')
        kwargs = create.call_args.kwargs
        self.assertNotIn('reasoning_effort', kwargs)
        self.assertNotIn('max_tokens', kwargs)

    def test_missing_choices_surface_as_runtime_failure(self):
        model, create = self._model(reasoning='off', content='A', retry=99)
        create.return_value = SimpleNamespace(choices=[])
        with self.assertRaises(RuntimeError):
            model._generate('prompt', 512, 0.7)
        self.assertEqual(create.call_count, 1)

    def test_mapped_http_error_never_returns_prediction_text(self):
        response = httpx.Response(
            400,
            request=httpx.Request(
                'POST', 'http://localhost/v1/chat/completions'),
        )
        error = BadRequestError('bad request', response=response, body=None)
        model, create = self._model(
            reasoning='off', content='A', retry=2,
            status_code_mappings={400: 'synthetic answer'})
        create.side_effect = error
        with self.assertRaises(RuntimeError):
            model._generate('prompt', 512, 0.7)
        self.assertEqual(create.call_count, 2)

    def test_generate_parse_and_score_production_path(self):
        row = _synthetic_rows()[0]
        model, create = self._model(reasoning='off', content=' A ')
        model.max_workers = 1
        model.temperature = None

        outputs = model.generate([row['prompt']], max_out_len=4096)
        self.assertEqual(outputs, [' A '])
        self.assertEqual(
            create.call_args.kwargs['messages'],
            [{'role': 'user', 'content': row['prompt']}])

        parsed = when_to_stop_asking_postprocess(outputs[0])
        result = WhenToStopAskingEvaluator().score(
            predictions=[parsed],
            references=[row['determinable_case']],
            test_set=Dataset.from_list([{
                'sample_id': f"{row['item_id']}:{row['condition']}",
                'item_id': row['item_id'],
                'condition': row['condition'],
            }]),
        )
        self.assertEqual(parsed, row['determinable_case'])
        self.assertEqual(result['num_samples'], 1)
        self.assertEqual(result['accuracy'], 1.0)


if __name__ == '__main__':
    unittest.main()
