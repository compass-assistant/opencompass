"""Tests for the DescribeEvent benchmark integration."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from datasets import Dataset

from opencompass.datasets.describeevent import DATASET_SPECS
from opencompass.datasets.describeevent import DescribeEventEvaluator
from opencompass.datasets.describeevent import build_position_rows
from opencompass.datasets.describeevent import build_system_prompt
from opencompass.datasets.describeevent import build_user_message
from opencompass.datasets.describeevent import compute_metrics
from opencompass.datasets.describeevent import compute_per_step
from opencompass.datasets.describeevent import load_records
from opencompass.datasets.describeevent import parse_prediction
from opencompass.models.describeevent_api import DescribeEventOpenAISDK
from opencompass.models.describeevent_api import logical_call_id


class _Completions:

    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def _client(response):
    completions = _Completions(response)
    return SimpleNamespace(chat=SimpleNamespace(completions=completions)), completions


class TestDescribeEventParser(unittest.TestCase):

    def test_reverse_scan_case_insensitive_and_negative_time(self):
        text = ('{"event_type": "invalid", "time_days": 1}\n'
                '{"event_type": "north-america", "time_days": -2.5}')
        result = parse_prediction(
            text,
            ['North-America', 'NW-Pacific'],
            fallback_time=4.0,
            time_key='time_days')
        self.assertEqual(result, ('North-America', 2.5, True))

    def test_anonymous_id_mapping(self):
        result = parse_prediction(
            '{"event_type": "type_1", "time_hours": 0}',
            ['push', 'comment'],
            fallback_time=4.0,
            anon_to_type={'type_1': 'comment'},
            time_key='time_hours')
        self.assertEqual(result, ('comment', 0.0, True))

    def test_non_finite_candidate_continues_reverse_scan(self):
        text = ('{"event_type": "push", "time_hours": 3}\n'
                '{"event_type": "comment", "time_hours": NaN}')
        result = parse_prediction(text, ['push', 'comment'], 4.0,
                                  time_key='time_hours')
        self.assertEqual(result, ('push', 3.0, True))

    def test_non_finite_only_uses_fallback(self):
        for value in ('NaN', 'Infinity', '-Infinity'):
            with self.subTest(value=value):
                result = parse_prediction(
                    f'{{"event_type": "push", "time_hours": {value}}}',
                    ['push', 'comment'], 4.5, time_key='time_hours')
                self.assertEqual(result, ('push', 4.5, False))

    def test_malformed_response_uses_first_label_and_median(self):
        result = parse_prediction('not json', ['push', 'comment'], 7.25,
                                  time_key='time_hours')
        self.assertEqual(result, ('push', 7.25, False))

    def test_non_string_event_type_preserves_official_attribute_error(self):
        with self.assertRaises(AttributeError):
            parse_prediction(
                '{"event_type": 123, "time_hours": 1}',
                ['push', 'comment'], 4.0, time_key='time_hours')


class TestDescribeEventPrompts(unittest.TestCase):

    def test_description_is_truncated_at_500_characters(self):
        events = [{
            'type_event': 'push',
            'time_since_last_event': 1.25,
            'type_text': 'x' * 501,
        }]
        message = build_user_message(
            'github_repo_events_test', 'with_text', events,
            {'push': 'type_0'})
        history_line = message.splitlines()[1]
        self.assertEqual(history_line,
                         '1. [push] +1.250h | ' + ('x' * 500) + '...')
        self.assertTrue(message.endswith('time_hours.'))

    def test_anonymous_system_prompt_uses_type_ids(self):
        prompt = build_system_prompt(
            'github_repo_events_test', 'anon',
            DATASET_SPECS['github_repo_events_test']['event_types'])
        self.assertIn('Valid event types: type_0, type_1', prompt)
        self.assertNotIn('Valid event types: push', prompt)

    def test_position_rows_exclude_target_from_teacher_forced_history(self):
        record = {
            'type_event': ['North-America'] * 10,
            'time_since_last_event': [1.0] * 10,
            'type_text': ['event'] * 10,
            'description': 'not inserted into the prompt',
        }
        rows = build_position_rows(
            'earthquake_region_events_test', 'no_text', [record],
            ['earthquake_region_events_test::no_text::00000::00009'])
        self.assertEqual(len(rows), 1)
        row = rows[0]
        history = [
            line for line in row['user_prompt'].splitlines()
            if line.startswith(tuple(f'{idx}. [' for idx in range(1, 11)))
        ]
        self.assertEqual(len(history), 9)
        self.assertTrue(row['user_prompt'].endswith('time_days.'))
        self.assertNotIn('not inserted', row['user_prompt'])
        self.assertEqual(row['true_type'], 'North-America')


class TestDescribeEventLoader(unittest.TestCase):

    def test_directory_with_multiple_splits_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            for name in ('train-00000-of-00001.parquet',
                         'validation-00000-of-00001.parquet',
                         'test-00000-of-00001.parquet'):
                Path(directory, name).touch()
            with self.assertRaisesRegex(ValueError,
                                        'exactly one test parquet'):
                load_records(directory, 'repo', 'revision')


class TestDescribeEventMetrics(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                'true_type': 'push', 'pred_type': 'push',
                'true_time': 2.0, 'pred_time': 2.0, 'step': 0,
                'parse_success': True,
            },
            {
                'true_type': 'comment', 'pred_type': 'push',
                'true_time': 4.0, 'pred_time': 3.0, 'step': 1,
                'parse_success': False,
            },
        ]

    def test_metric_keys_and_values(self):
        metrics = compute_metrics(self.records, 'hours')
        self.assertEqual(
            set(metrics), {
                'n_predictions', 'type_accuracy', 'type_macro_f1',
                'type_weighted_f1', 'time_mae_hours', 'time_rmse_hours',
                'time_median_ae_hours', 'baseline_most_common_type',
                'baseline_accuracy', 'baseline_mean_mae_hours',
                'parse_failure_rate'
            })
        self.assertEqual(metrics['n_predictions'], 2)
        self.assertEqual(metrics['type_accuracy'], 0.5)
        self.assertEqual(metrics['time_mae_hours'], 0.5)
        self.assertEqual(metrics['parse_failure_rate'], 0.5)
        self.assertAlmostEqual(metrics['baseline_mean_mae_hours'], 1.0)

    def test_per_step_is_numeric_and_sorted(self):
        per_step = compute_per_step(self.records)
        self.assertEqual(list(per_step), ['0', '1'])
        self.assertEqual(per_step['0'], {
            'n': 1,
            'accuracy': 1.0,
            'mae': 0.0,
        })

    def test_evaluator_exports_raw_prediction_and_canonical_score(self):
        rows = [{
            'sample_id': 'github_repo_events_test::with_text::00000::00009',
            'dataset_id': 'github_repo_events_test',
            'condition': 'with_text',
            'seq_idx': 0,
            'step': 2,
            'target_pos': 9,
            'true_type': 'push',
            'true_time': 1.0,
            'event_types': ['push', 'comment'],
            'anon_to_type_json': '',
            'time_key': 'time_hours',
            'time_unit': 'hours',
            'fallback_time': 4.0,
            'system_prompt': 'system',
            'user_prompt': 'user',
            'subdivision': 'dataset',
            'idx': 0,
        }]
        test_set = Dataset.from_list(rows)
        evaluator = DescribeEventEvaluator()
        result = evaluator.score(
            ['{"event_type": "push", "time_hours": 2}'], test_set=test_set)
        detail = result['details'][0]
        self.assertEqual(detail['prediction'],
                         '{"event_type": "push", "time_hours": 2}')
        self.assertEqual(detail['score'], 1.0)
        self.assertTrue(detail['correct'])
        self.assertIn('per_step', result)


class TestDescribeEventModelAdapter(unittest.TestCase):

    def _model(self, response, retry=1):
        model = DescribeEventOpenAISDK(
            path='test/model',
            key='test-key',
            openai_api_base='http://127.0.0.1:1/v1',
            tokenizer_path='gpt-4',
            retry=retry,
            max_workers=1,
            timeout=3,
            extra_body={'reasoning': {'effort': 'none'}},
        )
        client, completions = _client(response)
        model.openai_client.chat.completions._completions = completions
        return model, completions

    @staticmethod
    def _messages(system_prompt):
        return [
            {'role': 'SYSTEM', 'prompt': system_prompt},
            {'role': 'HUMAN', 'prompt': 'Predict the next event.'},
        ]

    @staticmethod
    def _run(model, messages, sample_id):
        model._pending_call_ids[id(messages)] = logical_call_id(sample_id)
        return model._generate(messages, 4096, 0.7)

    def test_payload_omits_output_and_sampling_fields(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='ok'))])
        model, completions = self._model(response)
        result = self._run(
            model,
            self._messages('Each event shows days since previous event'),
            'github_repo_events_test::with_text::00000::00009')
        self.assertEqual(result, 'ok')
        call = completions.calls[0]
        self.assertNotIn('max_tokens', call)
        self.assertNotIn('max_completion_tokens', call)
        self.assertNotIn('temperature', call)
        self.assertNotIn('top_p', call)
        self.assertNotIn('n', call)
        self.assertEqual(call['extra_body'],
                         {'reasoning': {'effort': 'none'}})

    def test_gdelt_temperature_only(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='ok'))])
        model, completions = self._model(response)
        self._run(
            model, self._messages('time days since previous event'),
            'gdelt_news_events_test::with_text::00000::00009')
        self.assertEqual(completions.calls[0]['temperature'], 0.7)

    def test_only_first_content_is_returned(self):
        response = SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(
                content=None, reasoning_content='hidden reasoning'))
        ])
        model, completions = self._model(response)
        result = self._run(
            model, self._messages('hours since previous event'),
            'github_repo_events_test::with_text::00000::00009')
        self.assertEqual(result, '')
        self.assertEqual(len(completions.calls), 1)

    def test_no_choices_is_external_failure(self):
        response = SimpleNamespace(choices=[])
        model, completions = self._model(response, retry=2)
        with self.assertRaises(RuntimeError):
            self._run(
                model, self._messages('hours since previous event'),
                'github_repo_events_test::with_text::00000::00009')
        self.assertEqual(len(completions.calls), 2)

    def test_stable_call_id_and_api_version_headers(self):
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='ok'))])
        model = DescribeEventOpenAISDK(
            path='test/model',
            key='test-key',
            openai_api_base='http://127.0.0.1:1/v1',
            tokenizer_path='gpt-4',
            retry=1,
            max_workers=1,
            timeout=3,
            extra_body={'reasoning': {'effort': 'none'}},
            openai_extra_kwargs={
                'extra_headers': {'api-version': '2024-01-01'}
            },
        )
        client, completions = _client(response)
        model.openai_client.chat.completions._completions = completions
        messages = self._messages(
            'Each event shows hours since previous event')
        self._run(
            model, messages,
            'github_repo_events_test::with_text::00000::00009')
        self._run(
            model, messages,
            'github_repo_events_test::with_text::00000::00009')
        first_headers = completions.calls[0]['extra_headers']
        second_headers = completions.calls[1]['extra_headers']
        self.assertEqual(first_headers, second_headers)
        self.assertEqual(first_headers['api-version'], '2024-01-01')
        self.assertTrue(first_headers['x-compassistant-judge-call-id'])
        self._run(
            model, messages,
            'github_repo_events_test::with_text::00000::00010')
        third_headers = completions.calls[2]['extra_headers']
        self.assertNotEqual(
            first_headers['x-compassistant-judge-call-id'],
            third_headers['x-compassistant-judge-call-id'])

    def test_finite_time_fallback_has_no_nan(self):
        _, time_value, parsed = parse_prediction(
            '{"event_type": "push", "time_hours": Infinity}',
            ['push'], 2.0, time_key='time_hours')
        self.assertFalse(parsed)
        self.assertTrue(math.isfinite(time_value))


if __name__ == '__main__':
    unittest.main()

