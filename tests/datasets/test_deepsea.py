import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from opencompass.datasets.deepsea import (ALL_LANGS, ALL_SEA_LANGS,
                                          DEEPSEA_REVISION,
                                          HIGH_SEA_LANGS, LOW_SEA_LANGS,
                                          DeepSEACrossSumEvaluator,
                                          DeepSEAIndoMMLUEvaluator,
                                          DeepSEAMGSMDataset,
                                          DeepSEAMGSMEvaluator,
                                          DeepSEAXQuADEvaluator,
                                          build_crosssum_prompt,
                                          build_indommlu_prompt,
                                          build_mgsm_prompt,
                                          build_wmt24_prompt,
                                          build_xquad_prompt,
                                          compute_token_f1,
                                          extract_number, extract_option,
                                          extract_qa_answer, extract_summary,
                                          load_task_json)
from opencompass.models.deepsea_api import (call_id_for_sample,
                                            normalize_chat_response,
                                            normalize_reasoning_message)
from opencompass.utils.build import build_dataset_from_cfg


class TestDeepSEAPromptsAndParsers(unittest.TestCase):

    def test_exact_prompt_builders(self):
        self.assertEqual(
            build_mgsm_prompt('Q'),
            'You are an expert in solving math reasoning problems. Please solve'
            ' the following math word problem. The problem is presented in its'
            ' original language. Please read it carefully. Please provide your'
            ' step-by-step reasoning and solution in the SAME language as the'
            ' problem. Please conclude with the final answer in the format: The'
            ' final answer is <answer>NUMERICAL_ANSWER</answer>\nQ')
        self.assertEqual(
            build_indommlu_prompt('college_biology', 'Q',
                                  ['a', 'b', 'c', 'd']),
            'You are an expert in solving scientific reasoning problems. Please'
            ' solve the following multiple choice problem. The problem is'
            ' presented in its original language. Please read it carefully.'
            ' Please provide your thinking process in the SAME language as the'
            ' problem. Please conclude with the final answer in the format: The'
            ' final answer is <answer>OPTION</answer>\nThe following are'
            ' multiple choice questions (with answers) about college_biology.\n'
            'Question: Q\nA. a\nB. b\nC. c\nD. d')
        self.assertTrue(
            build_xquad_prompt('C', 'Q').endswith(
                '<answer>ANSWER</answer>\nContext:\nC\nQuestion:\nQ'))
        self.assertTrue(
            build_crosssum_prompt('Doc', 'Thai').endswith(
                'Thai Summary:'))
        self.assertTrue(
            build_wmt24_prompt('Src', 'Burmese').endswith(
                'Burmese Translation:'))

    def test_official_extractors_and_erratum(self):
        self.assertEqual(
            extract_number('first <answer>5</answer> last <answer>1,200</answer>'),
            '1200')
        self.assertEqual(extract_option('B is wrong. <answer>C</answer>'), 'C')
        self.assertEqual(extract_qa_answer('The answer is ANSWER Paris.'),
                         'Paris')
        self.assertEqual(extract_summary(
            '<Target_Summary>kept text without close'), 'kept text without close')
        self.assertEqual(extract_summary('prefix Summary: final.'), 'final.')

    def test_provider_reasoning_never_reaches_final_content(self):
        from types import SimpleNamespace

        marker = '\n\n<DeepSEA_NATIVE_REASONING_BOUNDARY>\n\n'
        content = f'before{marker}<answer>7</answer> after'
        message = SimpleNamespace(
            content=content,
            reasoning_content=f'hidden{marker}<answer>99</answer>')
        normalized = normalize_reasoning_message(message)
        self.assertEqual(normalized.content, content)
        self.assertFalse(hasattr(normalized, 'reasoning_content'))

        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason='stop')],
            usage=None)
        normalized_response = normalize_chat_response(response)
        self.assertEqual(normalized_response.choices[0].message.content,
                         content)
        self.assertFalse(
            hasattr(normalized_response.choices[0].message,
                    'reasoning_content'))
        plain = normalize_reasoning_message(SimpleNamespace(content=' plain '))
        self.assertEqual(plain.content, ' plain ')

        message = SimpleNamespace(
            content='',
            reasoning_content=f'hidden{marker}<answer>7</answer>')
        normalized = normalize_reasoning_message(message)
        self.assertEqual(normalized.content, '')
        self.assertFalse(hasattr(normalized, 'reasoning_content'))

        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason='stop')],
            usage=None)
        normalized_response = normalize_chat_response(response)
        self.assertEqual(normalized_response.choices[0].message.content, '')

    def test_call_id_is_stable_and_sample_scoped(self):
        self.assertEqual(
            call_id_for_sample('mgsm/en/00000'),
            'deepsea:mgsm/en/00000:round0:subcall0')

    def test_token_f1_empty_reference_rule(self):
        self.assertEqual(compute_token_f1('   ', ''), 1.0)
        self.assertEqual(compute_token_f1('   ', 'nonempty'), 0.0)
        self.assertEqual(compute_token_f1('a b', 'a b'), 1.0)


class TestDeepSEADatasetAndMetrics(unittest.TestCase):

    def test_default_archive_download_preserves_cached_zip(self):
        payload = {'en': {'test': [{'question': 'What is 1+1?',
                                    'answer': '2'}]}}
        with tempfile.TemporaryDirectory() as tmp:

            def fake_download(url, root, filename=None, md5=None):
                Path(root).mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(Path(root) / filename, 'w') as archive:
                    archive.writestr('mgsm.json', json.dumps(payload))

            with patch.dict(os.environ, {'COMPASS_DATA_CACHE': tmp}), \
                    patch('opencompass.datasets.deepsea.download_url',
                          side_effect=fake_download) as mocked_download:
                loaded = load_task_json(None, 'mgsm', validate=False)
            archive_path = (Path(tmp) / 'deepsea' / DEEPSEA_REVISION /
                            'mgsm.zip')
            self.assertTrue(archive_path.is_file())
            self.assertEqual(loaded['en']['test'][0]['answer'], '2')
            mocked_download.assert_called_once_with(
                'https://raw.githubusercontent.com/google-research/deep-sea/'
                f'{DEEPSEA_REVISION}/data/mgsm.zip', str(archive_path.parent),
                'mgsm.zip')

    def test_zip_loader_subset_prompt_and_sample_id(self):
        payload = {
            'en': {
                'test': [{
                    'question': 'What is 1+1?',
                    'answer': '2',
                }]
            }
        }
        with tempfile.TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / 'mgsm.zip'
            with zipfile.ZipFile(zip_path, 'w') as archive:
                archive.writestr('mgsm.json', json.dumps(payload))
            subset_path = Path(tmp) / 'subset.json'
            subset_path.write_text(json.dumps({
                'selected_ids': ['mgsm/en/00000']
            }), encoding='utf-8')
            dataset = build_dataset_from_cfg(
                dict(
                    abbr='deepsea_mgsm',
                    type=DeepSEAMGSMDataset,
                    path=str(zip_path),
                    subset_file=str(subset_path),
                    validate=False,
                    reader_cfg=dict(
                        input_columns=['prompt'],
                        output_column='answer',
                        train_split='test',
                        test_split='test')))
            self.assertEqual(len(dataset.test), 1)
            row = dataset.test[0]
            self.assertEqual(row['sample_id'], 'mgsm/en/00000')
            self.assertEqual(row['prompt'], build_mgsm_prompt('What is 1+1?'))
            self.assertEqual(row['answer'], '2')

    def test_mgsm_language_accuracy_and_details(self):
        rows = [{
            'sample_id': 'mgsm/en/00000',
            'task': 'mgsm',
            'lang': 'en',
            'subject': '',
        }, {
            'sample_id': 'mgsm/en/00001',
            'task': 'mgsm',
            'lang': 'en',
            'subject': '',
        }]
        result = DeepSEAMGSMEvaluator().score(
            ['<answer>2</answer>', '<answer>99</answer>'],
            ['2', '3'],
            rows)
        self.assertEqual(result['en'], 50.0)
        self.assertEqual([detail['score'] for detail in result['details']],
                         [100.0, 0.0])

    def test_indommlu_subject_macro_not_pooled_accuracy(self):
        rows = []
        predictions = []
        references = []
        for subject, gold in (('college_biology', 'A'),
                              ('college_chemistry', 'B'),
                              ('high_school_physics', 'C')):
            rows.append({
                'sample_id': f'indommlu/en/{subject}/00000',
                'task': 'indommlu',
                'lang': 'en',
                'subject': subject,
            })
            predictions.append(f'<answer>{gold}</answer>')
            references.append(gold)
        predictions[0] = '<answer>D</answer>'
        result = DeepSEAIndoMMLUEvaluator().score(predictions, references, rows)
        self.assertAlmostEqual(result['en'], 200.0 / 3.0)

    def test_xquad_whitespace_reference_is_preserved(self):
        rows = [{
            'sample_id': 'xquad/en/00000',
            'task': 'xquad',
            'lang': 'en',
            'subject': '',
        }]
        result = DeepSEAXQuADEvaluator().score([''], ['   '], rows)
        self.assertEqual(result['en'], 100.0)

    def test_crosssum_corpus_metric_and_open_tag_erratum(self):
        rows = [{
            'sample_id': 'crosssum/en/00000',
            'task': 'crosssum',
            'lang': 'en',
            'subject': '',
        }]
        result = DeepSEACrossSumEvaluator().score(
            ['<Target_Summary>same summary'], ['same summary'], rows)
        self.assertEqual(result['en'], 100.0)
        self.assertEqual(result['details'][0]['parsed_prediction'],
                         'same summary')

    def test_sea_averages_are_unweighted_and_exclude_english(self):
        rows = []
        predictions = []
        references = []
        for language in ALL_LANGS:
            rows.append({
                'sample_id': f'mgsm/{language}/00000',
                'task': 'mgsm',
                'lang': language,
                'subject': '',
            })
            references.append('1')
            predictions.append('1' if language != 'en' else '2')
        result = DeepSEAMGSMEvaluator().score(predictions, references, rows)
        self.assertEqual(result['en'], 0.0)
        self.assertEqual(result['High SEA Avg'], 100.0)
        self.assertEqual(result['Low SEA Avg'], 100.0)
        self.assertEqual(result['All SEA Avg'], 100.0)
        self.assertEqual(set(HIGH_SEA_LANGS + LOW_SEA_LANGS),
                         set(ALL_SEA_LANGS))


if __name__ == '__main__':
    unittest.main()
