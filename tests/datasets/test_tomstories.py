"""Focused tests for the frozen ToMStories integration semantics."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from datasets import Dataset
from mmengine.config import Config

from opencompass.datasets.tomstories import (
    MC_SYSTEM_PROMPT,
    OE_SYSTEM_PROMPT,
    ToMStoriesDataset,
    format_mc_user,
    format_oe_user,
    tomsstories_call_id,
)
from opencompass.models.tomstories_openai import (
    CALL_ID_HEADER,
    ToMStoriesOpenAISDK,
)
from opencompass.openicl.icl_evaluator.icl_tomstories_evaluator import (
    IncompleteEvaluationError,
    JUDGE_SYSTEM,
    JUDGE_USER_TEMPLATE,
    ToMStoriesMCEvaluator,
    ToMStoriesOEEvaluator,
    parse_judge_score,
    parse_mc_answer,
    parse_oe_answer,
)
REPO_ROOT = Path(__file__).resolve().parents[2]
MC_EXPECTED_SYSTEM = (
    'You are an expert at literary analysis. You will read a series of short '
    'vignettes and analyze the implicit meaning communicated by each scene. '
    'After reading the vignette, answer the multiple choice question which '
    'follows. First reason about your answer and then give your answer in '
    '<answer></answer> tags. Your answer should be the number of the correct '
    'choice (1, 2, 3, or 4).')
OE_EXPECTED_SYSTEM = (
    'You are an expert at literary analysis. You will read a series of short '
    'vignettes and analyze the implicit meaning communicated by each scene. '
    'After reading the vignette, answer the question with a concise phrase '
    '(a few words). First reason about your answer, then give your final '
    'answer in <answer></answer> tags.')


def _record(sample_id='1', question_type='wound', split='val', **extra):
    record = {
        'setting': 'a room',
        'relationship': 'friends',
        'answer': 'beta',
        'scenario': 'A short scene.',
        'question': 'What is felt?',
        'type': question_type,
        'answer_options': ['alpha', 'beta', 'gamma', 'delta'],
        'split': split,
        'style': 'implicit',
    }
    record.update(extra)
    return record


def _scope_fixture(tmpdir):
    records_by_artifact = {
        'tomstories-implicit-vignettes': {'2': {}, '18': {}},
        'tomstories-explicit-vignettes': {'1': {}, '5': {}},
        'tomstories-conflicted-vignettes': {'9': {}, '0': {}},
    }
    items = []
    for artifact_id, records in records_by_artifact.items():
        path = Path(tmpdir) / f'{artifact_id}.json'
        path.write_text(json.dumps(records), encoding='utf-8')
        items.append({'id': artifact_id, 'path': str(path)})
    manifest = Path(tmpdir) / 'manifest.json'
    manifest.write_text(json.dumps({'items': items}), encoding='utf-8')
    return manifest, records_by_artifact


class TestParsersAndPrompts(unittest.TestCase):

    def test_prompts_match_pinned_strings(self):
        self.assertEqual(MC_SYSTEM_PROMPT, MC_EXPECTED_SYSTEM)
        self.assertEqual(OE_SYSTEM_PROMPT, OE_EXPECTED_SYSTEM)
        record = _record()
        self.assertEqual(
            format_mc_user(record),
            'Vignette: A short scene.\nQuestion: What is felt?\n'
            '1. alpha\n2. beta\n3. gamma\n4. delta\n')
        self.assertEqual(
            format_oe_user(record),
            'Vignette: A short scene.\nQuestion: What is felt?')

    def test_mc_parser_exact_tag_and_fallback_rules(self):
        self.assertEqual(parse_mc_answer('reasoning <answer> 3 </answer>'), 3)
        self.assertEqual(parse_mc_answer('reasoning only, final 2'), 2)
        self.assertEqual(parse_mc_answer('<answer>none</answer> then 4'), 4)
        self.assertIsNone(parse_mc_answer('no choice here'))
        self.assertIsNone(parse_mc_answer('1' + 'x' * 40))

    def test_oe_and_judge_parsers(self):
        self.assertEqual(parse_oe_answer('reason\n<answer> joy </answer>'),
                         'joy')
        self.assertEqual(parse_oe_answer('reason\nlast line'), 'last line')
        self.assertEqual(parse_judge_score('score: 4'), 4)
        self.assertEqual(parse_judge_score('nothing numeric'), 0)


class TestDatasetLoader(unittest.TestCase):

    def test_loader_preserves_ids_fields_and_option_order(self):
        record = _record()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / 'vignettes.json'
            path.write_text(json.dumps({'7': record, '3': record}),
                            encoding='utf-8')
            dataset = ToMStoriesDataset.load(
                str(path), variant='implicit', split='val',
                selected_ids=['3', '7'])
        self.assertEqual([row['sample_id'] for row in dataset['test']],
                         ['3', '7'])
        row = dataset['test'][0]
        self.assertEqual(row['sample_id'], '3')
        self.assertEqual(row['answer_options'], ['alpha', 'beta', 'gamma',
                                                 'delta'])
        self.assertEqual(row['dataset_id'], 'tomstories-implicit-vignettes')
        self.assertEqual(row['variant'], 'implicit')
        self.assertEqual(
            row['mc_call_id'],
            tomsstories_call_id('tomstories-implicit-vignettes', '3', 'mc'))
        self.assertEqual(row['mc_prompt'], format_mc_user(record))
        self.assertEqual(row['oe_prompt'], format_oe_user(record))
        self.assertNotIn('gold', row)


class TestCanonicalOpenAIClient(unittest.TestCase):

    @patch('opencompass.models.openai_api.tiktoken', create=True)
    @patch('openai.OpenAI')
    @patch('httpx.Client')
    @patch.dict('os.environ', {'OPENAI_API_KEY': 'test-key'})
    def test_empty_content_is_a_successful_canonical_response(
            self, mock_httpx_client, mock_openai_class, mock_tiktoken):
        mock_encoder = MagicMock()
        mock_encoder.encode.return_value = [1, 2, 3]
        mock_tiktoken.encoding_for_model.return_value = mock_encoder
        response = MagicMock()
        response.choices = [MagicMock()]
        response.choices[0].message.content = ''
        response.choices[0].message.reasoning_content = 'hidden reasoning'
        client = MagicMock()
        client.chat.completions.create.return_value = response
        mock_openai_class.return_value = client
        mock_httpx_client.return_value = MagicMock()

        model = ToMStoriesOpenAISDK(
            path='served-model',
            max_seq_len=8192,
            temperature=0,
            tokenizer_path='gpt-4',
            key='test-key',
            openai_api_base='http://127.0.0.1:1/v1',
            retry=99,
            extra_body={'service_tier': 'default'},
            openai_extra_kwargs={
                'reasoning_effort': 'low',
                'extra_headers': {'x-test-header': 'present'},
            },
        )
        request_messages = [
            {'role': 'system', 'content': 'system text'},
            {
                'role': 'user',
                'content': 'user text',
                'compassistant_call_id': 'dataset:3:mc:round-0:inference',
            },
        ]
        messages = [request_messages]
        self.assertEqual(model.generate(messages, max_out_len=400), [''])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request['model'], 'served-model')
        self.assertEqual(request['max_tokens'], 400)
        self.assertEqual(request['temperature'], 0)
        self.assertEqual(request['messages'], [
            {'role': 'system', 'content': 'system text'},
            {'role': 'user', 'content': 'user text'},
        ])
        self.assertEqual(request['extra_headers'], {
            'x-test-header': 'present',
            CALL_ID_HEADER: 'dataset:3:mc:round-0:inference',
        })
        self.assertEqual(request['extra_body'], {'service_tier': 'default'})
        self.assertEqual(request['reasoning_effort'], 'low')
        self.assertEqual(request['timeout'], model.timeout)
        self.assertNotIn('n', request)


class TestMCEvaluator(unittest.TestCase):

    def test_prediction_scope_must_match_test_set(self):
        rows = [
            dict(_record('1', 'wound'), sample_id='1',
                 dataset_id='implicit', variant='implicit'),
            dict(_record('2', 'fear'), sample_id='2',
                 dataset_id='implicit', variant='implicit'),
        ]
        for predictions in (
                ['<answer>1</answer>'],
                ['<answer>1</answer>', '<answer>2</answer>',
                 '<answer>3</answer>'],
        ):
            with self.assertRaisesRegex(
                    IncompleteEvaluationError,
                    'Incomplete ToMStories evaluation'):
                ToMStoriesMCEvaluator().score(predictions, test_set=rows)

        result = ToMStoriesMCEvaluator().score([''], test_set=rows[:1])
        self.assertEqual(result['n'], 1)
        self.assertEqual(result['parse_failures'], 1)
        self.assertFalse(result['details'][0]['correct'])

    def test_gold_metrics_use_exact_options_and_sentinel(self):
        rows = [
            dict(_record('1', 'wound'), sample_id='1',
                 dataset_id='implicit', variant='implicit'),
            dict(_record('2', 'fear', answer='alpha'),
                 sample_id='2', dataset_id='implicit', variant='implicit'),
            dict(_record('3', 'fear', answer='gamma'),
                 sample_id='3', dataset_id='implicit', variant='implicit'),
        ]
        predictions = [
            '<answer>2</answer>',
            'the answer is 1',
            'malformed without a digit',
        ]
        result = ToMStoriesMCEvaluator().score(predictions, test_set=rows)
        self.assertAlmostEqual(result['overall']['accuracy'], 2 / 3)
        self.assertIn('bacc', result['overall'])
        self.assertIn('f1_macro', result['overall'])
        self.assertEqual(result['parse_failures'], 1)
        self.assertEqual(result['n'], 3)
        self.assertFalse(result['details'][2]['correct'])
        self.assertIsNone(result['details'][2]['pred'])
        self.assertEqual(result['fear']['accuracy'], 0.5)

        dataset = Dataset.from_list([
            dict(row, subdivision='tomstories-implicit-mc', idx=index)
            for index, row in enumerate(rows)
        ])
        evaluated = ToMStoriesMCEvaluator().evaluate(
            1, 1, dataset, predictions=predictions,
            references=dataset['answer'], test_set=dataset)
        self.assertIsInstance(evaluated['overall'], dict)
        self.assertEqual(evaluated['n'], 3)
        self.assertEqual(evaluated['details'][0]['sample_id'], '1')

    def test_conflicted_counts_are_exhaustive(self):
        rows = []
        for index, sample_id in enumerate(('1', '2', '3', '4')):
            record = _record(sample_id, 'emotion', type='emotion')
            record.pop('answer')
            record['dialogue_answer'] = 'beta'
            record['description_answer'] = 'gamma'
            record.update({
                'sample_id': sample_id,
                'dataset_id': 'conflicted',
                'variant': 'conflicted',
            })
            rows.append(record)
        result = ToMStoriesMCEvaluator().score(
            ['<answer>2</answer>', '<answer>3</answer>',
             '<answer>1</answer>', 'no digit'],
            test_set=rows)
        self.assertEqual(result['overall']['dialogue'], 1)
        self.assertEqual(result['overall']['description'], 1)
        self.assertEqual(result['overall']['distractor'], 1)
        self.assertEqual(result['overall']['no_parse'], 1)
        self.assertEqual(result['overall']['total'], 4)
        self.assertEqual(
            sum(result['overall'][key] for key in
                ('dialogue', 'description', 'distractor', 'no_parse')), 4)
        self.assertNotIn('accuracy', result)
        self.assertEqual(
            [detail['score'] for detail in result['details']],
            [3.0, 2.0, 1.0, 0.0])
        self.assertEqual(
            [detail['conflicted_outcome'] for detail in result['details']],
            ['dialogue', 'description', 'distractor', 'no_parse'])


class TestOEEvaluator(unittest.TestCase):

    def test_prediction_scope_must_match_test_set(self):
        rows = [
            dict(_record('1', 'wound'), sample_id='1',
                 dataset_id='implicit', variant='implicit'),
            dict(_record('2', 'fear'), sample_id='2',
                 dataset_id='implicit', variant='implicit'),
        ]
        evaluator = ToMStoriesOEEvaluator(oe_scorer='llm', judge_cfg={})
        for predictions in (
                ['<answer>beta</answer>'],
                ['<answer>beta</answer>', '<answer>alpha</answer>', 'extra'],
        ):
            with self.assertRaisesRegex(
                    IncompleteEvaluationError,
                    'Incomplete ToMStories evaluation'):
                evaluator.score(predictions, test_set=rows)

    @patch('opencompass.models.openai_api.tiktoken', create=True)
    @patch('openai.OpenAI')
    @patch('httpx.Client')
    def test_llm_only_prompt_and_metrics(self, mock_httpx_client,
                                         mock_openai_class, mock_tiktoken):
        rows = [
            dict(_record('1', 'wound'), sample_id='1',
                 dataset_id='implicit', variant='implicit'),
            dict(_record('2', 'fear', answer='alpha'),
                 sample_id='2', dataset_id='implicit', variant='implicit'),
        ]
        mock_encoder = MagicMock()
        mock_encoder.encode.return_value = [1, 2, 3]
        mock_tiktoken.encoding_for_model.return_value = mock_encoder
        mock_httpx_client.return_value = MagicMock()
        client = MagicMock()
        mock_openai_class.return_value = client

        def completion(**request):
            content = request['messages'][1]['content']
            response = MagicMock()
            response.choices = [MagicMock()]
            response.choices[0].message.content = (
                '4' if "Model's answer: beta\n" in content else
                'not a score')
            return response

        client.chat.completions.create.side_effect = completion
        evaluator = ToMStoriesOEEvaluator(
            oe_scorer='llm',
            judge_cfg={
                'type': ToMStoriesOpenAISDK,
                'path': 'judge-model',
                'max_seq_len': 8192,
                'temperature': 0,
                'tokenizer_path': 'gpt-4',
                'key': 'test-key',
                'openai_api_base': 'http://127.0.0.1:1/v1',
                'query_per_second': 1_000_000,
                'max_workers': 2,
                'retry': 99,
                'timeout': 30,
            })
        result = evaluator.score(['<answer>beta</answer>', ''], test_set=rows)
        self.assertEqual(mock_openai_class.call_count, 1)
        requests = {
            request['extra_headers'][CALL_ID_HEADER]: request
            for request in (
                call.kwargs
                for call in client.chat.completions.create.call_args_list)
        }
        self.assertEqual(set(requests), {
            'implicit:1:oe:round-0:judge',
            'implicit:2:oe:round-0:judge',
        })
        for request in requests.values():
            self.assertEqual(request['max_tokens'], 5)
            self.assertEqual(request['temperature'], 0)
            self.assertEqual(request['messages'][0], {
                'role': 'system',
                'content': JUDGE_SYSTEM,
            })
            self.assertNotIn('compassistant_call_id',
                             json.dumps(request['messages']))
        self.assertEqual(
            requests['implicit:1:oe:round-0:judge']['messages'][1]['content'],
            JUDGE_USER_TEMPLATE.format(
                question='What is felt?', gold='beta', pred='beta'))
        self.assertEqual(
            requests['implicit:2:oe:round-0:judge']['messages'][1]['content'],
            JUDGE_USER_TEMPLATE.format(
                question='What is felt?', gold='alpha', pred=''))
        self.assertEqual(result['llm_accuracy'], 0.5)
        self.assertEqual(result['mean_llm_score'], 2.0)
        self.assertNotIn('pred', result['details'][0])
        self.assertNotIn('parse_failures', result)


class TestReproductionConfig(unittest.TestCase):

    def test_native_config_uses_exact_prompt_and_frozen_budget(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest, _ = _scope_fixture(tmpdir)
            with patch.dict('os.environ', {
                    'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
                    'COMPASSISTANT_ALIGNMENT_SUBSET': '',
                    'COMPASSISTANT_REPRODUCTION_MODE': ''}):
                config = Config.fromfile(
                    REPO_ROOT /
                    'opencompass/configs/tomstories/'
                    'tomstories_mc_reproduction.py')
        model = config.models[0]
        self.assertEqual(model.batch_size, 128)
        self.assertEqual(model.max_workers, 128)
        self.assertEqual(model.retry, 99)
        self.assertEqual(model.temperature, 0)
        self.assertEqual(model.max_out_len, 400)
        self.assertEqual(len(config.datasets), 5)
        self.assertEqual([dataset['abbr'] for dataset in config.datasets], [
            'tomstories-conflicted-mc',
            'tomstories-explicit-mc',
            'tomstories-implicit-mc',
            'tomstories-implicit-oe',
            'tomstories-explicit-oe',
        ])
        by_abbr = {dataset['abbr']: dataset for dataset in config.datasets}
        dataset = by_abbr['tomstories-implicit-mc']
        messages = dataset['infer_cfg']['prompt_template']['messages']
        self.assertEqual(messages[0]['content'], '{mc_system_prompt}')
        self.assertEqual(messages[1]['content'], '{mc_prompt}')
        self.assertEqual(messages[1]['compassistant_call_id'], '{mc_call_id}')
        self.assertEqual(dataset['selected_ids'], ['18', '2'])
        self.assertEqual(dataset['reader_cfg']['output_column'], 'answer')
        self.assertIsNone(
            by_abbr['tomstories-conflicted-mc']['reader_cfg']['output_column'])
        for dataset in config.datasets:
            self.assertIsNotNone(dataset['reader_cfg']['test_range'])
        self.assertEqual(
            dataset['infer_cfg']['inferencer']['batch_size'], 128)
        self.assertEqual(dataset['infer_cfg']['inferencer']['max_out_len'], 400)
        oe_dataset = by_abbr['tomstories-implicit-oe']
        self.assertEqual(oe_dataset['selected_ids'], ['18', '2'])
        self.assertEqual(oe_dataset['reader_cfg']['test_range'], '[:2]')
        self.assertEqual(oe_dataset['eval_cfg']['evaluator']['oe_scorer'],
                         'both')

    def test_native_reader_test_range_consumes_ordered_subset(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest, records = _scope_fixture(tmpdir)
            subset = Path(tmpdir) / 'subset.json'
            subset.write_text(json.dumps({'items': [
                {'sample_id': 'tomstories-explicit-vignettes:1',
                 'dataset_id': 'tomstories-explicit-vignettes',
                 'native_sample_id': '1', 'mode': 'mc'},
                {'sample_id': 'tomstories-implicit-vignettes:18',
                 'dataset_id': 'tomstories-implicit-vignettes',
                 'native_sample_id': '18', 'mode': 'mc'},
                {'sample_id': 'tomstories-conflicted-vignettes:0',
                 'dataset_id': 'tomstories-conflicted-vignettes',
                 'native_sample_id': '0', 'mode': 'mc'},
                {'sample_id': 'tomstories-implicit-vignettes:2',
                 'dataset_id': 'tomstories-implicit-vignettes',
                 'native_sample_id': '2', 'mode': 'mc'},
            ]}), encoding='utf-8')
            with patch.dict('os.environ', {
                    'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
                    'COMPASSISTANT_ALIGNMENT_SUBSET': str(subset)}):
                config = Config.fromfile(
                    REPO_ROOT /
                    'opencompass/configs/tomstories/'
                    'tomstories_mc_reproduction.py')
        self.assertEqual([dataset['abbr'] for dataset in config.datasets], [
            'tomstories-explicit-mc',
            'tomstories-implicit-mc',
            'tomstories-conflicted-mc',
            'tomstories-implicit-oe',
            'tomstories-explicit-oe',
        ])
        expected = {
            'tomstories-explicit-mc': ['1'],
            'tomstories-implicit-mc': ['18', '2'],
            'tomstories-conflicted-mc': ['0'],
            'tomstories-implicit-oe': ['18', '2'],
            'tomstories-explicit-oe': ['1'],
        }
        artifact_by_abbr = {
            'tomstories-explicit-mc': 'tomstories-explicit-vignettes',
            'tomstories-implicit-mc': 'tomstories-implicit-vignettes',
            'tomstories-conflicted-mc': 'tomstories-conflicted-vignettes',
            'tomstories-implicit-oe': 'tomstories-implicit-vignettes',
            'tomstories-explicit-oe': 'tomstories-explicit-vignettes',
        }
        for dataset in config.datasets:
            source_ids = list(records[artifact_by_abbr[dataset['abbr']]])
            selected_ids = list(dataset['selected_ids'])
            self.assertEqual(selected_ids, expected[dataset['abbr']])
            self.assertEqual(dataset['reader_cfg']['test_range'],
                             f'[:{len(selected_ids)}]')
            self.assertEqual(
                len(eval(f'range({len(source_ids)})' +
                         dataset['reader_cfg']['test_range'],
                         {'range': range})),
                len(selected_ids))
            index_list = list(range(len(selected_ids)))
            indices = eval('index_list' + dataset['reader_cfg']['test_range'],
                           {'index_list': index_list})
            self.assertEqual([selected_ids[index] for index in indices],
                             expected[dataset['abbr']])

    def test_native_smoke_limit_maps_to_reader_test_range(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest, _ = _scope_fixture(tmpdir)
            with patch.dict('os.environ', {
                    'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
                    'COMPASSISTANT_ALIGNMENT_SUBSET': '',
                    'COMPASSISTANT_REPRODUCTION_MODE': 'smoke',
                    'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT': '1'}):
                config = Config.fromfile(
                    REPO_ROOT /
                    'opencompass/configs/tomstories/'
                    'tomstories_mc_reproduction.py')
        self.assertEqual(len(config.datasets), 5)
        for dataset in config.datasets:
            self.assertEqual(dataset['reader_cfg']['test_range'], '[:1]')

    def test_optional_oe_judge_uses_independent_native_settings(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            manifest, _ = _scope_fixture(tmpdir)
            with patch.dict('os.environ', {
                    'COMPASSISTANT_DATASET_MANIFEST': str(manifest),
                    'COMPASSISTANT_ALIGNMENT_SUBSET': '',
                    'COMPASSISTANT_REPRODUCTION_MODE': ''}):
                config = Config.fromfile(
                    REPO_ROOT /
                    'opencompass/configs/datasets/tomstories/'
                    'tomstories_oe.py')
        self.assertEqual(len(config.tomstories_oe_datasets), 2)
        dataset = config.tomstories_oe_datasets[0]
        messages = dataset['infer_cfg']['prompt_template']['messages']
        self.assertEqual(messages[0]['content'], '{oe_system_prompt}')
        self.assertEqual(messages[1]['content'], '{oe_prompt}')
        self.assertEqual(messages[1]['compassistant_call_id'], '{oe_call_id}')
        evaluator = dataset['eval_cfg']['evaluator']
        self.assertEqual(evaluator['oe_scorer'], 'both')
        judge_cfg = evaluator['judge_cfg']
        self.assertEqual(judge_cfg['temperature'], 0)
        self.assertEqual(judge_cfg['max_out_len'], 5)
        self.assertEqual(judge_cfg['batch_size'], 128)
        self.assertEqual(judge_cfg['max_workers'], 128)
        self.assertEqual(judge_cfg['retry'], 99)


if __name__ == '__main__':
    unittest.main()
