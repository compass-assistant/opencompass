"""Tests for the permanent CopyGen integration."""

import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from mmengine.config import ConfigDict

from opencompass.configs.datasets.copygen.copygen_gen_89f13e import (
    copygen_datasets)
from opencompass.configs.summarizers.copygen import (
    COPYGEN_SUMMARY_GROUP, copygen_summary_groups,
    summarizer as copygen_summarizer)
from opencompass.datasets.copygen import (
    CODE_BLOCK_TARGET, COPYGEN_SYSTEM_PROMPT, CopyGenDataset,
    CopyGenEvaluator, CopyGenPromptTemplate, build_copygen_prompt_messages,
    get_prediction, normalize_task_text, strip_outer_fence,
    task_target_and_prediction, task_text_matches)
from opencompass.models import CopyGenOpenAISDK
from opencompass.models.copygen import (
    COPYGEN_CALL_ID_HEADER, copygen_logical_call_id)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.summarizers import DefaultSummarizer
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask


CODE_GOLD = ('    assert response.json() == snapshot(\n'
             '        {\n'
             '            "a": 1,\n'
             '        }\n'
             '    )')


def _row(task_id, *, is_code=False, context='context', instruction='copy'):
    row = {
        'task_id': task_id,
        'context': context,
        'instruction': instruction,
        'gold_answer': 'OK',
        'gold_evidence': 'OK',
        'metadata': {},
    }
    if is_code:
        row.update({
            'context': 'def test():\n' + CODE_GOLD,
            'gold_answer': ('Explanation:\n```python\n' + CODE_GOLD +
                            '\n```'),
            'gold_evidence': CODE_GOLD,
            'metadata': {
                'evaluation_target': CODE_BLOCK_TARGET,
                'anchor_text': 'assert response.json() == snapshot(',
            },
        })
    return row


def _write_jsonl(path, rows):
    path.write_text(
        ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        encoding='utf-8')


def _response(content, *, reasoning=None, finish_reason='stop'):
    message = SimpleNamespace(content=content, reasoning_content=reasoning)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=None, model='fake-model')


class TestCopyGenPrompt(unittest.TestCase):

    def test_prompt_matches_official_template_and_preserves_braces(self):
        context = 'A source with {literal} braces and \n a newline.'
        instruction = 'Copy {the} source.'
        messages = build_copygen_prompt_messages(context, instruction)
        self.assertEqual(messages[0], {
            'role': 'system',
            'content': COPYGEN_SYSTEM_PROMPT,
        })
        self.assertEqual(
            messages[1],
            {
                'role': 'user',
                'content': ('Instruction:\n\n' + instruction +
                            '\n\nSource text:\n\n' + context +
                            '\n\nConstraint:\nReturn only the requested '
                            'answer. Nothing else.'),
            })
        template = CopyGenPromptTemplate()
        self.assertEqual(
            template.generate_item({
                'context': context,
                'instruction': instruction,
            }), messages)

    def test_prompt_is_verbatim_when_fields_contain_placeholders(self):
        context = 'Source with {instruction} and {context} markers.'
        instruction = 'Copy {context} and {instruction} exactly.'
        self.assertEqual(
            build_copygen_prompt_messages(context, instruction)[1]['content'],
            ('Instruction:\n\n' + instruction + '\n\nSource text:\n\n' +
             context + '\n\nConstraint:\nReturn only the requested answer. '
             'Nothing else.'))


class TestCopyGenConfiguration(unittest.TestCase):

    def test_summarizer_defines_equal_weight_domain_group(self):
        expected_subsets = [
            [entry['abbr'], 'exact_match_rate'] for entry in copygen_datasets
        ]
        expected_abbrs = [
            COPYGEN_SUMMARY_GROUP,
            *[[entry['abbr'], 'exact_match_rate']
              for entry in copygen_datasets],
        ]
        self.assertEqual(copygen_summary_groups, [{
            'name': COPYGEN_SUMMARY_GROUP,
            'subsets': expected_subsets,
            'metric': 'naive_average',
        }])
        self.assertEqual(copygen_summarizer['dataset_abbrs'], expected_abbrs)
        self.assertEqual(copygen_summarizer['summary_groups'],
                         copygen_summary_groups)

    def test_native_summary_reports_domain_exact_match_rates(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            work_dir = Path(directory)
            model_abbr = 'copygen_summary_model'
            results_dir = work_dir / 'results' / model_abbr
            results_dir.mkdir(parents=True)
            counts = {
                'copygen_contract': (35, 141),
                'copygen_literature': (72, 145),
                'copygen_code': (171, 229),
                'copygen_random_sequence': (250, 250),
            }
            for abbr, (correct, total) in counts.items():
                (results_dir / f'{abbr}.json').write_text(
                    json.dumps({
                        'total_rows': total,
                        'exact_match_count': correct,
                        'exact_match_rate': correct / total,
                        'exact_match_percent': round(correct / total * 100,
                                                     2),
                    }),
                    encoding='utf-8')

            summarizer_datasets = copy.deepcopy(copygen_datasets)
            for entry in summarizer_datasets:
                for component in entry['infer_cfg'].values():
                    component['type'] = component['type'].__name__

            config = ConfigDict({
                'models': [ConfigDict({
                    'abbr': model_abbr
                })],
                'datasets': summarizer_datasets,
                'work_dir': str(work_dir),
            })
            summarizer = DefaultSummarizer(
                config=config,
                dataset_abbrs=copygen_summarizer['dataset_abbrs'],
                summary_groups=copygen_summary_groups,
            )
            summarizer.summarize(time_str='copygen_test')

            csv_path = work_dir / 'summary' / 'summary_copygen_test.csv'
            rows = {
                row[0]: row
                for row in (line.split(',') for line in
                            csv_path.read_text(encoding='utf-8').splitlines()
                            [1:])
            }
            for abbr, (correct, total) in counts.items():
                self.assertEqual(rows[abbr][2], 'exact_match_rate')
                self.assertEqual(rows[abbr][4], f'{correct / total:.2f}')
            macro_rate = sum(correct / total
                             for correct, total in counts.values()) / len(counts)
            self.assertEqual(rows[COPYGEN_SUMMARY_GROUP][2], 'naive_average')
            self.assertEqual(rows[COPYGEN_SUMMARY_GROUP][4],
                             f'{macro_rate:.2f}')


class TestCopyGenScoring(unittest.TestCase):

    def test_text_normalization_and_outer_fence(self):
        self.assertEqual(normalize_task_text('a  \r\n\r\nb\r'), 'a\nb')
        self.assertEqual(strip_outer_fence('```\nanswer\n```'), 'answer')
        self.assertEqual(strip_outer_fence('prefix\n```\nanswer\n```'),
                         'prefix\n```\nanswer\n```')

    def test_text_exact_match_and_prediction_fallback(self):
        self.assertTrue(task_text_matches('full_output', 'a  \n\nb', 'a\nb'))
        self.assertFalse(task_text_matches('full_output', 'a\nc', 'a\nb'))
        self.assertEqual(get_prediction({'prediction': 'answer'}), 'answer')
        self.assertEqual(
            get_prediction({
                'prediction': None,
                'model_edited_answer': 'edited'
            }), 'edited')
        self.assertEqual(get_prediction({'prediction': ['not', 'a', 'string']}),
                         '')

    def test_dict_prediction_is_handled(self):
        result = CopyGenEvaluator().score([{
            'prediction': 'OK'
        }], ['OK'], [_row('text-3')])
        self.assertEqual(result['exact_match_count'], 1)

    def test_reasoning_text_is_never_stripped_by_the_evaluator(self):
        raw = 'reasoning\n```\nOK\n```'
        result = CopyGenEvaluator().score([raw], ['OK'], [_row('text-4')])
        self.assertEqual(result['details']['0']['prediction'], raw)
        self.assertEqual(result['exact_match_count'], 0)

    def test_anchored_code_extraction(self):
        row = _row('code-anchor', is_code=True)
        prediction = 'Explanation\n' + CODE_GOLD + '\nTrailing text'
        target, gold, extracted, succeeded = task_target_and_prediction(
            row, prediction)
        self.assertEqual(target, CODE_BLOCK_TARGET)
        self.assertEqual(gold, CODE_GOLD)
        self.assertEqual(extracted, CODE_GOLD)
        self.assertTrue(succeeded)
        self.assertTrue(task_text_matches(target, extracted, gold))

    def test_token_anchor_allows_whitespace_layout_changes(self):
        row = _row('code-anchor-space', is_code=True)
        prediction = (
            '    assert response.json() == snapshot(\n'
            '        {\n'
            '            "a": 1,\n'
            '        }\n'
            '    )\n')
        target, gold, extracted, succeeded = task_target_and_prediction(
            row, prediction)
        self.assertTrue(succeeded)
        self.assertEqual(extracted, prediction.rstrip('\n'))
        self.assertTrue(task_text_matches(target, extracted, gold))

    def test_fenced_code_fallback(self):
        row = _row('code-fence', is_code=True)
        prediction = '```python\n' + CODE_GOLD + '\n```'
        _, gold, extracted, succeeded = task_target_and_prediction(
            row, prediction)
        self.assertTrue(succeeded)
        self.assertEqual(extracted, CODE_GOLD)
        self.assertTrue(task_text_matches(CODE_BLOCK_TARGET, extracted, gold))

    def test_trailing_comma_and_missing_code(self):
        gold = 'x = 1,'
        self.assertTrue(
            task_text_matches(CODE_BLOCK_TARGET, 'x = 1', gold))
        self.assertFalse(
            task_text_matches(CODE_BLOCK_TARGET, 'not python', gold))
        _, _, extracted, succeeded = task_target_and_prediction(
            _row('code-empty', is_code=True), 'not code')
        self.assertEqual(extracted, '')
        self.assertFalse(succeeded)

    def test_evaluator_returns_literal_metrics_and_details(self):
        rows = [_row('text-1'), _row('code-1', is_code=True)]
        predictions = ['```\nOK\n```', '```python\n' + CODE_GOLD + '\n```']
        result = CopyGenEvaluator().score(
            predictions, [row['gold_answer'] for row in rows], rows)
        self.assertEqual(result['total_rows'], 2)
        self.assertEqual(result['exact_match_count'], 2)
        self.assertEqual(result['exact_match_rate'], 1.0)
        self.assertEqual(result['exact_match_percent'], 100.0)
        self.assertTrue(result['details']['0']['correct'])
        self.assertTrue(result['details']['1']['correct'])
        self.assertEqual(result['details']['1']['gold'], CODE_GOLD)


class TestCopyGenDataset(unittest.TestCase):

    def test_load_and_sample_ids(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            rows = [_row('text-1'), _row('code-1', is_code=True)]
            _write_jsonl(path, rows)
            loaded = CopyGenDataset.load(str(path),
                                         expected_rows=2,
                                         require_code_metadata=False)
            self.assertEqual([row['task_id'] for row in loaded],
                             ['text-1', 'code-1'])
            selected = CopyGenDataset.load(str(path),
                                           expected_rows=None,
                                           require_code_metadata=False,
                                           sample_ids=['code-1'])
            self.assertEqual([row['task_id'] for row in selected], ['code-1'])

    def test_code_metadata_is_required(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'test.jsonl'
            row = _row('bad-code', is_code=True)
            row['metadata'] = {}
            _write_jsonl(path, [row])
            with self.assertRaises(ValueError):
                CopyGenDataset.load(str(path),
                                    expected_rows=1,
                                    require_code_metadata=True)


class TestCopyGenNativePipeline(unittest.TestCase):

    def _config(self, path):
        model_cfg = {
            'type': CopyGenOpenAISDK,
            'abbr': 'copygen_unit_model',
            'path': 'gpt-4.1-nano',
            'openai_api_base': 'http://fake/v1',
            'key': 'unit-test-key',
            'max_seq_len': 262144,
            'tokenizer_path': 'gpt-4',
            'query_per_second': 10000,
            'retry': 1,
            'max_workers': 2,
            'batch_size': 2,
            'max_out_len': 8192,
            'temperature': 0.0,
            'mode': 'none',
            'timeout': 10,
            'extra_body': {'thinking': {'type': 'disabled'}},
        }
        dataset_cfg = {
            'abbr': 'copygen_unit',
            'type': CopyGenDataset,
            'path': str(path),
            'expected_rows': 2,
            'require_code_metadata': False,
            'reader_cfg': {
                'input_columns': ['context', 'instruction'],
                'output_column': 'gold_answer',
            },
            'infer_cfg': {
                'prompt_template': {'type': CopyGenPromptTemplate},
                'retriever': {'type': ZeroRetriever},
                'inferencer': {
                    'type': GenInferencer,
                    'max_out_len': 8192,
                    'batch_size': 2,
                },
            },
            'eval_cfg': {'evaluator': {'type': CopyGenEvaluator}},
        }
        return model_cfg, dataset_cfg

    def test_native_infer_and_eval_with_provider_mock(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            data_path = directory / 'copygen.jsonl'
            rows = [
                _row('text-1',
                     context='Source with {literal} braces.',
                     instruction='Return the value.'),
                _row('code-1', is_code=True),
            ]
            _write_jsonl(data_path, rows)
            model_cfg, dataset_cfg = self._config(data_path)
            work_dir = directory / 'work'
            work_dir.mkdir()

            fake_client = MagicMock()

            def create(**kwargs):
                user_content = kwargs['messages'][1]['content']
                if 'assert response.json() == snapshot(' in user_content:
                    return _response('```python\n' + CODE_GOLD + '\n```')
                return _response('OK')

            fake_client.chat.completions.create.side_effect = create
            fake_openai = MagicMock()
            fake_openai.return_value = fake_client
            fake_httpx = MagicMock()

            with patch('openai.OpenAI', fake_openai):
                with patch('httpx.Client', fake_httpx.return_value):
                    infer_cfg = ConfigDict({
                        'models': [model_cfg],
                        'datasets': [[ConfigDict(dataset_cfg)]],
                        'work_dir': str(work_dir),
                    })
                    OpenICLInferTask(infer_cfg).run()

                    eval_cfg = ConfigDict({
                        'models': [model_cfg],
                        'datasets': [[ConfigDict(dataset_cfg)]],
                        'work_dir': str(work_dir),
                        'eval': {'runner': {'task': {'dump_details': True}}},
                    })
                    OpenICLEvalTask(eval_cfg).run()

            prediction_path = (work_dir / 'predictions' /
                               'copygen_unit_model' / 'copygen_unit.json')
            result_path = (work_dir / 'results' / 'copygen_unit_model' /
                           'copygen_unit.json')
            predictions = json.loads(prediction_path.read_text())
            result = json.loads(result_path.read_text())

            self.assertEqual(len(predictions), 2)
            self.assertEqual(result['exact_match_count'], 2)
            self.assertEqual(result['exact_match_rate'], 1.0)
            self.assertEqual(result['exact_match_percent'], 100.0)
            self.assertEqual(len(result['details']), 2)

            calls = fake_client.chat.completions.create.call_args_list
            self.assertEqual(len(calls), 2)
            expected_by_context = {
                row['context']: build_copygen_prompt_messages(
                    row['context'], row['instruction'])
                for row in rows
            }
            seen_contexts = set()
            for call in calls:
                kwargs = call.kwargs
                self.assertEqual(kwargs['temperature'], 0.0)
                self.assertEqual(kwargs['max_tokens'], 8192)
                self.assertEqual(kwargs['n'], 1)
                self.assertEqual(kwargs['extra_body'], {
                    'thinking': {'type': 'disabled'}
                })
                self.assertEqual(
                    kwargs['extra_headers'][COPYGEN_CALL_ID_HEADER],
                    copygen_logical_call_id(kwargs['messages']))
                user_content = kwargs['messages'][1]['content']
                matching_context = next(
                    context for context in expected_by_context
                    if user_content.endswith(
                        '\n\nSource text:\n\n' + context +
                        '\n\nConstraint:\nReturn only the requested answer. '
                        'Nothing else.'))
                seen_contexts.add(matching_context)
                self.assertEqual(kwargs['messages'],
                                 expected_by_context[matching_context])
            self.assertEqual(seen_contexts, set(expected_by_context))

    def test_reasoning_only_and_empty_completion_are_not_regenerated(self):
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            fake_client = MagicMock()
            fake_client.chat.completions.create.return_value = _response(
                None, reasoning='hidden reasoning', finish_reason='length')
            fake_openai = MagicMock(return_value=fake_client)
            with patch('openai.OpenAI', fake_openai):
                with patch('httpx.Client', MagicMock()):
                    model = CopyGenOpenAISDK(
                        path='fake-model',
                        openai_api_base='http://fake/v1',
                        key='fake-key',
                        max_seq_len=262144,
                        tokenizer_path='gpt-4',
                        retry=99,
                        mode='none',
                    )
                    result = model.generate([
                        build_copygen_prompt_messages('source', 'copy')
                    ], max_out_len=8192, temperature=0.0)
            self.assertEqual(result, [''])
            self.assertEqual(
                fake_client.chat.completions.create.call_count, 1)
            provider_call = fake_client.chat.completions.create.call_args
            self.assertEqual(provider_call.kwargs['max_tokens'], 8192)


if __name__ == '__main__':
    unittest.main()
