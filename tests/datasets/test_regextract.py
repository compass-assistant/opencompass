"""Tests for the RegExtract dataset loader, config, and deterministic scorer."""

import hashlib
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from datasets import Dataset

from opencompass.configs.datasets.regextract.regextract_gen_36decb import (
    REGEXTRACT_INPUT_TEMPLATE, REGEXTRACT_PROMPT, regextract_datasets)
from opencompass.configs.models.regextract.regextract_openai_sdk import (
    REGEXTRACT_MAX_NEW_TOKENS, REGEXTRACT_TEMPERATURE,
    build_regextract_model_cfg)
from opencompass.datasets.regextract import (
    METRIC_KEYS, REGEXTRACT_DATASET_ID, REGEXTRACT_FROZEN_FILES,
    REGEXTRACT_RAW_BASE, REGEXTRACT_REVISION, RegExtractDataset,
    RegExtractEvaluator)
from opencompass.models.regextract import RegExtractOpenAISDK
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.utils.build import build_model_from_cfg
from opencompass.utils.datasets_info import DATASETS_MAPPING


def _metadata(document_index):
    return {
        'title': {
            'value': f'Title {document_index}',
            'provenance': f'Title quote {document_index}',
        },
        'location': {
            'value': 'Kentucky',
            'provenance': f'Location quote {document_index}',
        },
        'reference': {
            'value': f'SB {document_index}',
            'provenance': f'Reference quote {document_index}',
        },
        'status': {
            'value': 'Law/Statute',
            'provenance': f'Status quote {document_index}',
        },
        'date': {
            'value': '2020-01-01',
            'provenance': f'Date quote {document_index}',
        },
        'pfas_definition': {
            'value': 'single_fluorinated_carbon',
            'provenance': f'PFAS quote {document_index}',
        },
    }


def _regulation(document_index, regulation_index):
    return {
        'type': {
            'value': 'Ban/Restrict',
            'provenance': f'Type quote {document_index}-{regulation_index}',
        },
        'date': {
            'value': '2021-07-15',
            'provenance': f'Date quote {document_index}-{regulation_index}',
        },
        'who': {
            'value': ['Manufacturer', 'Supplier'],
            'provenance': f'Who quote {document_index}-{regulation_index}',
        },
        'action': {
            'value': ['Sell'],
            'provenance': f'Action quote {document_index}-{regulation_index}',
        },
        'products': {
            'value': ['Class B firefighting foam'],
            'provenance': f'Products quote {document_index}-{regulation_index}',
        },
        'exceptions': {
            'value': [],
            'provenance': f'Exceptions quote {document_index}-{regulation_index}',
        },
        'currently_unavoidable': {
            'value': False,
            'provenance': f'Unavoidable quote {document_index}-{regulation_index}',
        },
        'intentionally_added': {
            'value': True,
            'provenance': f'Added quote {document_index}-{regulation_index}',
        },
    }


def _gold(document_index):
    gold = _metadata(document_index)
    if document_index == 2:
        gold['date'] = {'value': None, 'provenance': None}
    if document_index == 18:
        gold['pfas_definition'] = {
            'value': None,
            'provenance': 'PFAS quote 18',
        }
    regulation_count = 3 if document_index <= 6 else 2
    gold['regulations'] = [
        _regulation(document_index, index)
        for index in range(regulation_count)
    ]
    return gold


def _write_corpus(root, document_count=20):
    txt_dir = Path(root) / 'golden_dataset_txts'
    gold_dir = Path(root) / 'golden_dataset_json'
    txt_dir.mkdir(parents=True, exist_ok=True)
    gold_dir.mkdir(parents=True, exist_ok=True)
    for document_index in range(1, document_count + 1):
        suffix = f'{document_index:02d}'
        (txt_dir / f'document-{suffix}.txt').write_text(
            f'Document {suffix} discusses PFAS regulation.\n',
            encoding='utf-8')
        if document_index <= 20:
            gold = _gold(document_index)
        else:
            gold = {'regulations': []}
        (gold_dir / f'document-{suffix}.json').write_text(
            json.dumps(gold), encoding='utf-8')


def _single_gold(regulations=None, pfas_value='single_fluorinated_carbon',
                 date_value='2020-01-01'):
    gold = _metadata(1)
    gold['date'] = {'value': date_value, 'provenance': 'date provenance'}
    gold['pfas_definition'] = {
        'value': pfas_value,
        'provenance': 'pfas provenance',
    }
    gold['regulations'] = (
        [_regulation(1, 0)] if regulations is None else regulations)
    return gold


def _test_set(document_ids):
    return Dataset.from_list([
        {
            'document_id': document_id,
            'gold': '{}',
            'subdivision': 'regextract',
            'idx': index,
        } for index, document_id in enumerate(document_ids)
    ])


class TestRegExtractDataset(unittest.TestCase):

    def test_default_identifier_repairs_existing_working_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / 'seed'
            _write_corpus(seed)
            root = Path(tmp) / 'regextract' / REGEXTRACT_REVISION
            _write_corpus(root)
            missing = root / 'golden_dataset_txts' / 'document-01.txt'
            altered = root / 'golden_dataset_json' / 'document-02.json'
            missing.unlink()
            altered.write_text('{}', encoding='utf-8')
            downloads = []

            def fake_download(url, destination, hash_prefix=None,
                              progress=True):
                relative_path = url[len(REGEXTRACT_RAW_BASE):]
                downloads.append((relative_path, hash_prefix))
                target = Path(destination)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((seed / relative_path).read_bytes())

            previous_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                with patch.dict(os.environ, {}, clear=False), patch(
                        'opencompass.datasets.regextract.'
                        'download_url_to_file',
                        side_effect=fake_download):
                    os.environ.pop('COMPASS_DATA_CACHE', None)
                    dataset = RegExtractDataset.load(REGEXTRACT_DATASET_ID)
            finally:
                os.chdir(previous_cwd)

            self.assertEqual(len(dataset), 20)
            self.assertEqual(downloads, list(REGEXTRACT_FROZEN_FILES))
            self.assertEqual(
                missing.read_bytes(),
                (seed / 'golden_dataset_txts' / 'document-01.txt').read_bytes())
            self.assertEqual(
                altered.read_bytes(),
                (seed / 'golden_dataset_json' /
                 'document-02.json').read_bytes())

    def test_default_identifier_acquires_empty_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            seed = Path(tmp) / 'seed'
            _write_corpus(seed)
            cache_dir = Path(tmp) / 'cache'
            cache_dir.mkdir()
            downloads = []

            def fake_download(url, destination, hash_prefix=None,
                              progress=True):
                relative_path = url[len(REGEXTRACT_RAW_BASE):]
                downloads.append((relative_path, hash_prefix))
                target = Path(destination)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((seed / relative_path).read_bytes())

            with patch.dict(os.environ,
                            {'COMPASS_DATA_CACHE': str(cache_dir)}), patch(
                                'opencompass.datasets.regextract.'
                                'download_url_to_file',
                                side_effect=fake_download):
                dataset = RegExtractDataset.load(REGEXTRACT_DATASET_ID)

            self.assertEqual(len(dataset), 20)
            self.assertEqual(downloads, list(REGEXTRACT_FROZEN_FILES))
            root = cache_dir / 'regextract' / REGEXTRACT_REVISION
            for relative_path, _ in REGEXTRACT_FROZEN_FILES:
                self.assertTrue((root / relative_path).is_file(),
                                relative_path)

    def test_load_rows_and_ordered_subset(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_corpus(tmp)
            dataset = RegExtractDataset.load(tmp)
            self.assertEqual(len(dataset), 20)
            self.assertEqual(
                list(dataset['document_id']),
                [f'document-{index:02d}' for index in range(1, 21)])
            gold_two = json.loads(dataset[1]['gold'])
            self.assertIsNone(gold_two['date']['value'])
            self.assertIsNone(gold_two['date']['provenance'])
            gold_eighteen = json.loads(dataset[17]['gold'])
            self.assertIsNone(gold_eighteen['pfas_definition']['value'])
            self.assertEqual(
                gold_eighteen['pfas_definition']['provenance'],
                'PFAS quote 18')
            self.assertEqual(
                sum(len(json.loads(row)['regulations'])
                    for row in dataset['gold']), 46)

            subset = RegExtractDataset.load(
                tmp, sample_ids=['document-05', 'document-02'])
            self.assertEqual(list(subset['document_id']),
                             ['document-05', 'document-02'])

    def test_load_rejects_wrong_document_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_corpus(tmp, document_count=19)
            with self.assertRaises(ValueError):
                RegExtractDataset.load(tmp)

    def test_load_rejects_unknown_sample_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_corpus(tmp)
            with self.assertRaises(ValueError):
                RegExtractDataset.load(tmp, sample_ids=['document-99'])

    def test_load_rejects_noncanonical_document_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_corpus(tmp)
            txt_dir = Path(tmp) / 'golden_dataset_txts'
            gold_dir = Path(tmp) / 'golden_dataset_json'
            (txt_dir / 'document-01.txt').rename(txt_dir / 'document-21.txt')
            (gold_dir / 'document-01.json').rename(
                gold_dir / 'document-21.json')
            self.assertEqual(len(list(txt_dir.glob('document-*.txt'))), 20)
            self.assertEqual(
                sum(len(json.loads(path.read_text(encoding='utf-8'))
                        ['regulations'])
                    for path in gold_dir.glob('document-*.json')), 46)
            with self.assertRaisesRegex(ValueError, 'document-01'):
                RegExtractDataset.load(tmp)

    def test_registered_dataset_path_mapping(self):
        mapping = DATASETS_MAPPING['opencompass/RegExtract']
        self.assertEqual(
            mapping['local'],
            './regextract/842a78ca45a3d426a5b4613181268236b5c60593')


class TestRegExtractConfig(unittest.TestCase):

    def test_prompt_is_verbatim_and_paired_with_document(self):
        digest = hashlib.sha256(
            REGEXTRACT_PROMPT.encode('utf-8')).hexdigest()
        self.assertEqual(
            digest,
            '36decbebaa6d262cbb7e0bdecb9da9f364ba4dd8874c0c1d506b682604d4f381')
        self.assertTrue(REGEXTRACT_PROMPT.startswith('\n'))
        self.assertTrue(REGEXTRACT_PROMPT.endswith('\n'))
        self.assertEqual(REGEXTRACT_INPUT_TEMPLATE, '{prompt}')
        document = ('Example {gold} document with {document_text}, {idx}, '
                    '{prompt}, and {subdivision}.')
        with tempfile.TemporaryDirectory() as tmp:
            _write_corpus(tmp)
            Path(tmp, 'golden_dataset_txts', 'document-01.txt').write_text(
                document, encoding='utf-8')
            dataset = RegExtractDataset(
                abbr='regextract',
                path=tmp,
                prompt=REGEXTRACT_PROMPT,
                reader_cfg=dict(
                    input_columns=['prompt'], output_column='gold'))
            entry = dict(dataset.dataset[0])
            self.assertEqual(list(entry)[-1], 'prompt')
            self.assertEqual(
                entry['prompt'], REGEXTRACT_PROMPT + '\n\nDocument:\n' +
                document)
            rendered = PromptTemplate(
                template=REGEXTRACT_INPUT_TEMPLATE).generate_item(entry)
            self.assertEqual(
                rendered, REGEXTRACT_PROMPT + '\n\nDocument:\n' + document)

    def test_dataset_card_shape(self):
        self.assertEqual(len(regextract_datasets), 1)
        dataset_cfg = regextract_datasets[0]
        self.assertEqual(dataset_cfg['abbr'], 'regextract')
        self.assertEqual(dataset_cfg['path'], 'opencompass/RegExtract')
        self.assertEqual(dataset_cfg['reader_cfg']['output_column'], 'gold')
        self.assertEqual(dataset_cfg['reader_cfg']['input_columns'],
                         ['prompt'])
        self.assertEqual(dataset_cfg['prompt'], REGEXTRACT_PROMPT)
        inferencer = dataset_cfg['infer_cfg']['inferencer']
        self.assertEqual(inferencer['max_out_len'], 8192)
        self.assertEqual(inferencer['batch_size'], 128)
        evaluator = dataset_cfg['eval_cfg']['evaluator']
        self.assertIs(evaluator['type'], RegExtractEvaluator)
        self.assertNotIn('pred_postprocessor', dataset_cfg['eval_cfg'])


def _provider_message(content, reasoning_content=None, reasoning=None):
    message = types.SimpleNamespace(content=content)
    if reasoning_content is not None:
        message.reasoning_content = reasoning_content
    if reasoning is not None:
        message.reasoning = reasoning
    return message


def _provider_response(content, reasoning_content=None, reasoning=None,
                       finish_reason='stop'):
    return types.SimpleNamespace(choices=[
        types.SimpleNamespace(
            message=_provider_message(
                content, reasoning_content=reasoning_content,
                reasoning=reasoning),
            finish_reason=finish_reason),
    ])


class TestRegExtractOpenAISDK(unittest.TestCase):

    def _build_model(self, cfg, response):
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = response
        fake_tiktoken = MagicMock()
        fake_tiktoken.model.MODEL_TO_ENCODING = {'gpt-4': 'cl100k_base'}
        encoding = MagicMock()
        encoding.encode.return_value = [1, 2, 3]
        fake_tiktoken.encoding_for_model.return_value = encoding
        with patch.dict(sys.modules, {'tiktoken': fake_tiktoken}), \
                patch('openai.OpenAI', return_value=fake_client), \
                patch('httpx.Client'):
            model = build_model_from_cfg(dict(cfg))
        return model, fake_client

    def test_model_config_sets_temperature_in_both_request_branches(self):
        for path, token_field in (
                ('gpt-4o', 'max_tokens'),
                ('o1-mini', 'max_completion_tokens'),
        ):
            with self.subTest(path=path):
                cfg = build_regextract_model_cfg(
                    path=path,
                    key='test-key',
                    openai_api_base='https://example.invalid/v1',
                    timeout=7,
                    abbr='custom-abbr')
                self.assertIs(cfg['type'], RegExtractOpenAISDK)
                self.assertEqual(cfg['temperature'], REGEXTRACT_TEMPERATURE)
                self.assertEqual(cfg['openai_extra_kwargs'],
                                 {'temperature': REGEXTRACT_TEMPERATURE})
                self.assertEqual(cfg['max_out_len'],
                                 REGEXTRACT_MAX_NEW_TOKENS)
                self.assertEqual(cfg['path'], path)
                self.assertEqual(cfg['key'], 'test-key')
                self.assertEqual(cfg['openai_api_base'],
                                 'https://example.invalid/v1')
                self.assertEqual(cfg['timeout'], 7)
                self.assertEqual(cfg['abbr'], 'custom-abbr')

                response = _provider_response('final answer')
                model, client = self._build_model(cfg, response)
                self.assertEqual(
                    model.generate(['prompt'],
                                   max_out_len=cfg['max_out_len']),
                    ['final answer'])
                call_kwargs = client.chat.completions.create.call_args.kwargs
                self.assertIn(token_field, call_kwargs)
                self.assertNotIn(
                    'max_tokens' if token_field == 'max_completion_tokens'
                    else 'max_completion_tokens', call_kwargs)
                self.assertEqual(call_kwargs['temperature'], 0.0)

    def test_final_content_is_preserved_without_provider_reasoning(self):
        response = _provider_response(
            'final answer',
            reasoning_content='hidden reasoning',
            reasoning='alternate reasoning')
        model, client = self._build_model(
            build_regextract_model_cfg(
                path='gpt-4o', key='test-key',
                openai_api_base='https://example.invalid/v1', retry=1),
            response)
        self.assertEqual(model.generate(['prompt'], max_out_len=128),
                         ['final answer'])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        message = response.choices[0].message
        self.assertEqual(message.content, 'final answer')
        self.assertEqual(message.reasoning_content, '')
        self.assertEqual(message.reasoning, '')

    def test_reasoning_only_answer_is_completed_empty_parser_input(self):
        response = _provider_response(
            '', reasoning_content='{"title": "hidden"}',
            finish_reason='length')
        model, client = self._build_model(
            build_regextract_model_cfg(
                path='gpt-4o', key='test-key',
                openai_api_base='https://example.invalid/v1', retry=1),
            response)
        self.assertEqual(model.generate(['prompt'], max_out_len=128), [''])
        self.assertEqual(client.chat.completions.create.call_count, 1)
        self.assertEqual(response.choices[0].finish_reason, 'stop')
        self.assertEqual(response.choices[0].message.content, '')

    def test_missing_choice_or_message_is_a_request_failure(self):
        for response in (
                types.SimpleNamespace(choices=[]),
                types.SimpleNamespace(choices=[
                    types.SimpleNamespace(message=None),
                ]),
        ):
            with self.subTest(response=response):
                model, client = self._build_model(
                    build_regextract_model_cfg(
                        path='gpt-4o', key='test-key',
                        openai_api_base='https://example.invalid/v1',
                        retry=1),
                    response)
                with self.assertRaises(RuntimeError):
                    model.generate(['prompt'], max_out_len=128)
                self.assertEqual(
                    client.chat.completions.create.call_count, 1)


class TestRegExtractEvaluator(unittest.TestCase):

    def setUp(self):
        self.evaluator = RegExtractEvaluator()
        self.test_set = _test_set(['document-01'])

    def _score(self, prediction, gold=None, sample_ids=None):
        gold = _single_gold() if gold is None else gold
        return self.evaluator.score(
            [prediction], [json.dumps(gold)],
            test_set=_test_set(sample_ids or ['document-01']))

    def test_perfect_document_scores_all_metric_keys(self):
        gold = _single_gold()
        result = self._score(json.dumps(gold), gold)
        for key in METRIC_KEYS:
            self.assertEqual(result[key], 1.0, key)
        self.assertEqual(result['num_pred_regulations'], 1.0)
        self.assertEqual(result['valid_count'], 1)
        self.assertEqual(result['invalid_count'], 0)
        detail = result['details'][0]
        self.assertTrue(detail['valid'])
        self.assertEqual(detail['sample_id'], 'document-01')
        self.assertEqual(detail['score'], 1.0)

    def test_mpart_prediction_maps_to_single_fluorinated_carbon(self):
        gold = _single_gold(pfas_value='single_fluorinated_carbon')
        prediction = json.loads(json.dumps(gold))
        prediction['pfas_definition']['value'] = 'mpart-based definition'
        result = self._score(json.dumps(prediction), gold)
        self.assertEqual(result['pfas_definition_value'], 1.0)

    def test_null_pfas_value_does_not_crash(self):
        gold = _single_gold(pfas_value=None)
        prediction = json.loads(json.dumps(gold))
        prediction['pfas_definition'] = {
            'value': None,
            'provenance': 'pfas provenance',
        }
        result = self._score(json.dumps(prediction), gold)
        self.assertEqual(result['pfas_definition_value'], 1.0)
        self.assertEqual(result['valid_count'], 1)

    def test_null_gold_value_is_not_matched_by_string(self):
        gold = _single_gold(date_value=None)
        prediction = json.loads(json.dumps(gold))
        prediction['date']['value'] = 'not specified'
        result = self._score(json.dumps(prediction), gold)
        self.assertEqual(result['date_value'], 0.0)

    def test_non_dict_regulation_field_uses_direct_value(self):
        gold = _single_gold()
        prediction = json.loads(json.dumps(gold))
        prediction['regulations'][0]['who'] = ['manufacturer', 'supplier']
        result = self._score(json.dumps(prediction), gold)
        self.assertEqual(result['regulations_who_value_avg_score'], 1.0)
        self.assertEqual(result['regulations_who_provenance_avg_score'], 0.0)

    def test_scalar_list_field_is_not_wrapped_in_a_singleton_list(self):
        regulation = _regulation(1, 0)
        regulation['who']['value'] = ['Manufacturer']
        gold = _single_gold(regulations=[regulation])
        prediction = json.loads(json.dumps(gold))
        prediction['regulations'][0]['who']['value'] = 'Manufacturer'
        result = self._score(json.dumps(prediction), gold)
        self.assertEqual(result['regulations_who_value_avg_score'], 0.0)

    def test_non_dict_regulation_entry_is_not_repaired(self):
        gold = _single_gold()
        prediction = json.loads(json.dumps(gold))
        prediction['regulations'] = ['not a regulation object']
        with self.assertRaises(AttributeError):
            self._score(json.dumps(prediction), gold)

    def test_invalid_predictions_are_excluded_and_unscorable(self):
        gold = _single_gold()
        for bad in ['not JSON', '[1, 2]', '{"regulations": null}']:
            result = self._score(bad, gold)
            self.assertEqual(result['valid_count'], 0)
            self.assertEqual(result['invalid_count'], 1)
            self.assertIsNone(result['regulations_match_f1'])
            self.assertFalse(result['details'][0]['valid'])
            self.assertIsNotNone(
                result['details'][0].get('invalid_reason'))

    def test_raw_generated_text_envelope_is_invalid(self):
        gold = _single_gold()
        envelope = json.dumps({
            'results': [{
                'generated_text': json.dumps(gold)
            }]
        })
        result = self._score(envelope, gold)
        self.assertEqual(result['valid_count'], 0)
        self.assertEqual(result['invalid_count'], 1)
        self.assertIsNone(result['regulations_match_f1'])
        self.assertEqual(result['details'][0]['invalid_reason'],
                         'raw results[0].generated_text envelope')

    def test_invalid_document_is_excluded_from_mixed_mean(self):
        gold = _single_gold()
        result = self.evaluator.score(
            [json.dumps(gold), 'not JSON'],
            [json.dumps(gold), json.dumps(gold)],
            test_set=_test_set(['document-01', 'document-02']))
        self.assertEqual(result['valid_count'], 1)
        self.assertEqual(result['invalid_count'], 1)
        self.assertEqual(result['regulations_match_f1'], 1.0)

    def test_matching_is_order_independent(self):
        first = _regulation(1, 0)
        second = _regulation(1, 1)
        second['type']['value'] = 'Report'
        gold = _single_gold(regulations=[first, second])
        prediction = json.loads(json.dumps(gold))
        prediction['regulations'] = [second, first]
        result = self._score(json.dumps(prediction), gold)
        self.assertEqual(result['regulations_match_precision'], 1.0)
        self.assertEqual(result['regulations_match_recall'], 1.0)
        self.assertEqual(result['regulations_match_f1'], 1.0)

    def test_base_evaluator_flattens_details(self):
        gold = _single_gold()
        dataset = _test_set(['document-01'])
        result = self.evaluator.evaluate(
            1, 1, dataset,
            predictions=[json.dumps(gold)],
            references=[json.dumps(gold)],
            test_set=dataset)
        self.assertEqual(result['valid_count'], 1.0)
        self.assertIsInstance(result['details'], list)
        self.assertEqual(result['details'][0]['sample_id'],
                         ['document-01'])


if __name__ == '__main__':
    unittest.main()
