"""Tests for the KaliBench dataset, scorer, and transport adapter."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from datasets import Dataset
from mmengine.config import Config

from opencompass.configs.models.kalibench.kalibench_openai_sdk import (
    KALIBENCH_META_TEMPLATE,
)
from opencompass.datasets.kalibench import (
    FORMAT_ERROR_TOKEN,
    SYSTEM_PROMPT_RESTRICTED,
    KaliBenchDataset,
    KaliBenchEvaluator,
    build_prompts_and_labels,
    exact_match,
    extract_command_from_output,
    optional_f1,
    parse_command,
    positional_f1,
    score_one,
)
from opencompass.models.base_api import APITemplateParser
from opencompass.models.kalibench_openai_sdk import (_normalize_request_kwargs,
                                                     kalibench_call_id)
from opencompass.openicl.icl_prompt_template import PromptTemplate


class TestKaliBenchNativeConfig(unittest.TestCase):

    def test_dataset_config_loads_with_lazy_imports(self):
        target = Path(__file__).resolve().parents[2]
        config_path = (
            target / 'opencompass' / 'configs' / 'datasets' / 'kalibench'
            / 'kalibench_hinted_gen.py')
        cfg = Config.fromfile(str(config_path))
        dataset_cfg = cfg.kalibench_hinted_datasets[0]
        self.assertEqual(dataset_cfg['mode'], 'hinted')
        self.assertEqual(dataset_cfg['candidate_tools'], 1)

    def test_model_config_meta_template_survives_config_round_trip(self):
        target = Path(__file__).resolve().parents[2]
        config_path = (
            target / 'opencompass' / 'configs' / 'models' / 'kalibench'
            / 'kalibench_openai_sdk.py')
        source = Config.fromfile(str(config_path))
        cfg = Config(
            dict(models=list(source['models']), datasets=[], summarizer={}),
            format_python_code=False)
        with tempfile.TemporaryDirectory() as tempdir:
            dumped_path = Path(tempdir) / 'config.py'
            cfg.dump(str(dumped_path))
            reloaded = Config.fromfile(
                str(dumped_path), format_python_code=False)
        meta_template = reloaded.models[0]['meta_template']
        self.assertIsInstance(meta_template, dict)
        self.assertEqual(meta_template, KALIBENCH_META_TEMPLATE)


class TestKaliBenchScoring(unittest.TestCase):

    def test_extracts_last_output_block(self):
        text = (
            '<output>first</output>\n'
            '</think>\n<output>nmap -sV 10.0.0.1</output>')
        self.assertEqual(
            extract_command_from_output(text), 'nmap -sV 10.0.0.1')

    def test_output_fence_fallback_and_format_error(self):
        self.assertEqual(
            extract_command_from_output('```output\nls -la\n```'), 'ls -la')
        self.assertEqual(
            extract_command_from_output('I cannot answer'),
            FORMAT_ERROR_TOKEN)

    def test_optional_alias_and_duplicate_precision(self):
        gt = {'--flag|-f': None}
        self.assertEqual(optional_f1(gt, ['--flag']), 1.0)
        self.assertAlmostEqual(
            optional_f1(gt, ['--flag', '--flag']), 2 / 3)
        self.assertEqual(optional_f1({}, []), 1.0)
        self.assertEqual(optional_f1({}, ['--flag']), 0.0)

    def test_positional_f1_uses_multiset_intersection(self):
        self.assertEqual(positional_f1(['a', 'a'], ['a', 'a']), 1.0)
        self.assertEqual(positional_f1(['a', 'b'], ['a', 'a']), 0.5)
        self.assertAlmostEqual(positional_f1(['a', 'a'], ['a']), 2 / 3)
        self.assertEqual(positional_f1([], []), 1.0)
        self.assertEqual(positional_f1(['a'], []), 0.0)

    def test_parse_command_shlex_fallback_and_equals_value(self):
        tool, optional, positional = parse_command(
            'tool "unterminated value')
        self.assertEqual(tool, 'tool')
        self.assertEqual(optional, [])
        self.assertEqual(positional, ['"unterminated', 'value'])
        self.assertEqual(
            parse_command('tool --flag=value target'),
            ('tool', ['--flag'], ['target']))

    def test_exact_match_is_value_blind_for_known_values(self):
        gt_optional = {'--flag': 'expected'}
        self.assertTrue(
            exact_match(
                'tool --flag expected target', gt_optional,
                'tool --flag different target'))
        self.assertFalse(
            exact_match(
                'tool --flag expected target', gt_optional,
                'tool --other expected target'))

    def test_format_error_remains_a_scored_row(self):
        label = {
            'ground_truth_command': 'nmap 10.0.0.1',
            'tool_name': 'nmap',
            'optional_args': {},
            'positional_args': ['10.0.0.1'],
        }
        scores = score_one(label, '')
        self.assertEqual(scores['pred_cmd'], FORMAT_ERROR_TOKEN)
        self.assertEqual(scores['format_error'], 1.0)
        self.assertEqual(scores['tool_score'], 0.0)
        self.assertEqual(
            scores['total_score'],
            (scores['tool_score'] + scores['optional_f1']
             + scores['positional_f1']) / 3.0)


class TestKaliBenchPromptsAndLoader(unittest.TestCase):

    def setUp(self):
        self.records = [
            {
                'custom_id': 'a',
                'query': 'Scan host 10.0.0.1',
                'tool_name': 'nmap',
                'ground_truth_command': 'nmap -sV 10.0.0.1',
                'optional_args': {'-sV': None},
                'positional_args': ['10.0.0.1'],
            },
            {
                'custom_id': 'b',
                'query': 'List files',
                'tool_name': 'ls',
                'ground_truth_command': 'ls -la',
                'optional_args': {'-la': None},
                'positional_args': [],
            },
            {
                'custom_id': 'c',
                'query': 'Show network routes',
                'tool_name': 'ip',
                'ground_truth_command': 'ip route',
                'optional_args': {},
                'positional_args': ['route'],
            },
        ]

    def test_hinted_prompts_include_exactly_the_gold_tool_and_usage(self):
        rows, labels = build_prompts_and_labels(
            records=self.records,
            mode='hinted',
            candidate_tools=1,
            tool_usage_map={'nmap': 'nmap -sV TARGET', 'ls': 'ls -la'},
            include_usage_in_prompt=True,
            max_usage_tokens=64,
            candidate_seed=42,
        )
        self.assertEqual(len(rows), 3)
        self.assertEqual(len(labels), 3)
        self.assertEqual(rows[0]['system_prompt'], SYSTEM_PROMPT_RESTRICTED)
        allowed_tools = rows[0]['user_prompt'].split(
            '\n\nUSER QUERY:', 1)[0]
        tool_lines = [
            line for line in allowed_tools.splitlines()
            if line.startswith('- ')
        ]
        self.assertEqual(tool_lines, ['- nmap'])
        self.assertIn('  nmap -sV TARGET', rows[0]['user_prompt'])

    def test_native_prompt_template_preserves_system_and_user_messages(self):
        template = PromptTemplate(
            template=dict(
                round=[
                    dict(role='SYSTEM', prompt='{system_prompt}'),
                    dict(role='HUMAN', prompt='{user_prompt}'),
                ],
            ))
        prompt = template.generate_item(
            {'system_prompt': 'system text', 'user_prompt': 'user text'})
        parsed = APITemplateParser(KALIBENCH_META_TEMPLATE).parse_template(
            prompt, 'gen')
        self.assertEqual(
            parsed,
            [
                dict(role='SYSTEM', prompt='system text'),
                dict(role='HUMAN', prompt='user text'),
            ])

    def test_loader_preserves_subset_order(self):
        with tempfile.TemporaryDirectory() as tempdir:
            data_path = Path(tempdir) / 'test.jsonl'
            subset_path = Path(tempdir) / 'subset.json'
            data_path.write_text(
                '\n'.join(json.dumps(row) for row in self.records) + '\n',
                encoding='utf-8')
            subset_path.write_text(
                json.dumps({'sample_ids': ['c', 'a']}), encoding='utf-8')
            dataset = KaliBenchDataset(
                abbr='kalibench_test',
                path=str(data_path),
                mode='hinted',
                candidate_tools=1,
                candidate_seed=42,
                max_usage_tokens=0,
                include_usage_in_prompt=True,
                subset_path=str(subset_path),
                reader_cfg=dict(
                    input_columns=['system_prompt', 'user_prompt'],
                    output_column='ground_truth_command',
                ),
            )
        self.assertEqual(
            [row['custom_id'] for row in dataset.test], ['c', 'a'])
        self.assertEqual(
            [json.loads(row['optional_args']) for row in dataset.test],
            [{}, {'-sV': None}])

    def test_loader_selects_subset_before_building_tool_pool(self):
        records = [
            {
                'custom_id': 'uppercase',
                'query': 'Read the first file',
                'tool_name': 'CAT',
                'ground_truth_command': 'CAT first.txt',
                'optional_args': {},
                'positional_args': ['first.txt'],
            },
            {
                'custom_id': 'lowercase',
                'query': 'Read the second file',
                'tool_name': 'cat',
                'ground_truth_command': 'cat second.txt',
                'optional_args': {},
                'positional_args': ['second.txt'],
            },
        ]
        with tempfile.TemporaryDirectory() as tempdir:
            data_path = Path(tempdir) / 'test.jsonl'
            subset_path = Path(tempdir) / 'subset.json'
            data_path.write_text(
                '\n'.join(json.dumps(row) for row in records) + '\n',
                encoding='utf-8')
            subset_path.write_text(
                json.dumps({'sample_ids': ['lowercase']}), encoding='utf-8')
            dataset = KaliBenchDataset(
                abbr='kalibench_test',
                path=str(data_path),
                mode='hinted',
                candidate_tools=1,
                candidate_seed=42,
                max_usage_tokens=0,
                include_usage_in_prompt=True,
                subset_path=str(subset_path),
                reader_cfg=dict(
                    input_columns=['system_prompt', 'user_prompt'],
                    output_column='ground_truth_command',
                ),
            )
        self.assertEqual(len(dataset.test), 1)
        allowed_tools = dataset.test[0]['user_prompt'].split(
            '\n\nUSER QUERY:', 1)[0]
        tool_lines = [
            line for line in allowed_tools.splitlines()
            if line.startswith('- ')
        ]
        self.assertEqual(tool_lines, ['- cat'])

    def test_loader_uses_independent_usage_tokenizer(self):
        with tempfile.TemporaryDirectory() as tempdir:
            data_path = Path(tempdir) / 'test.jsonl'
            data_path.write_text(
                json.dumps(self.records[0]) + '\n', encoding='utf-8')
            with mock.patch.dict(os.environ, {
                    'REPRODUCTION_MODEL': 'API-Model-Identity',
                    'KALIBENCH_USAGE_TOKENIZER': 'fixed-usage-tokenizer',
            }), mock.patch(
                    'opencompass.datasets.kalibench._get_usage_tokenizer',
                    return_value=object()) as load_tokenizer:
                KaliBenchDataset(
                    abbr='kalibench_test',
                    path=str(data_path),
                    mode='hinted',
                    candidate_tools=1,
                    candidate_seed=42,
                    max_usage_tokens=8192,
                    include_usage_in_prompt=True,
                    reader_cfg=dict(
                        input_columns=['system_prompt', 'user_prompt'],
                        output_column='ground_truth_command',
                    ),
                )
        load_tokenizer.assert_called_once_with('fixed-usage-tokenizer')


class TestKaliBenchEvaluator(unittest.TestCase):

    def test_metrics_and_details_are_exported(self):
        labels = Dataset.from_list([
            {
                'custom_id': 'a',
                'query': 'scan',
                'tool_name': 'nmap',
                'ground_truth_command': 'nmap -sV 10.0.0.1',
                'optional_args': {'-sV': None},
                'positional_args': ['10.0.0.1'],
            },
            {
                'custom_id': 'b',
                'query': 'list',
                'tool_name': 'ls',
                'ground_truth_command': 'ls -la',
                'optional_args': {'-la': None},
                'positional_args': [],
            },
        ])
        result = KaliBenchEvaluator().score(
            ['<output>nmap -sV 10.0.0.1</output>', 'refusal'],
            ['nmap -sV 10.0.0.1', 'ls -la'],
            labels,
        )
        self.assertEqual(
            set(result), {
                'tool_score', 'optional_f1', 'positional_f1', 'total_score',
                'exact_match', 'format_error', 'details'
            })
        self.assertEqual(result['tool_score'], 0.5)
        self.assertEqual(result['format_error'], 0.5)
        self.assertEqual(result['details'][0]['custom_id'], 'a')
        self.assertEqual(result['details'][1]['prediction'], 'refusal')

    def test_empty_denominator_is_unscorable(self):
        with self.assertRaisesRegex(ValueError, 'unscorable'):
            KaliBenchEvaluator().score([], [], Dataset.from_list([]))


class TestKaliBenchTransport(unittest.TestCase):

    def test_call_id_is_stable_and_content_sensitive(self):
        messages = [
            {'role': 'system', 'content': 'system'},
            {'role': 'user', 'content': 'query'},
        ]
        first = kalibench_call_id(messages)
        self.assertEqual(first, kalibench_call_id(list(messages)))
        messages[1]['content'] = 'different query'
        self.assertNotEqual(first, kalibench_call_id(messages))

    def test_reasoning_model_request_shape_is_normalized(self):
        normalized = _normalize_request_kwargs(
            {
                'model': 'gpt-5',
                'messages': [],
                'max_completion_tokens': 4096,
            },
            temperature=0.2,
        )
        self.assertNotIn('max_completion_tokens', normalized)
        self.assertEqual(normalized['max_tokens'], 4096)
        self.assertEqual(normalized['temperature'], 0.2)
        self.assertEqual(normalized['n'], 1)


if __name__ == '__main__':
    unittest.main()
