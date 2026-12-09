"""Unit tests for the permanent DecisionPivot core-track integration."""

import hashlib
import importlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

from datasets import Dataset, DatasetDict

from opencompass.datasets.decisionpivot import (
    CORE_FAMILIES,
    DATASET_REVISION,
    SYSTEM_PROMPT,
    DecisionPivotDataset,
    DecisionPivotEvaluator,
    _resolve_artifacts,
    aggregate_core,
    build_messages,
    collect_probabilities,
    load_decisionpivot_family,
    load_manifest_paths,
    logical_call_id,
    normalize_task_result,
    option_keys,
    option_map,
    parse_reply,
    probs_of,
    read_run,
    score_task,
    state_text,
    reader_test_range,
    user_prompt,
)


def _item(index, level, family='answerable_facts', group=None, gold='0'):
    position = index % 200
    return {
        'id': f'{family}:{index + 1:05d}',
        'state': f'state {index}',
        'questions': {
            'q': {
                'type': 'choice',
                'instructions': 'Pick the right option.',
                'criteria': {
                    '0': 'the first option',
                    '1': 'the second option',
                },
            }
        },
        'gold': gold if gold is not None else None,
        'soft': None,
        'group': group or f'{family}:pair:{level}:{position // 2}',
        'meta': {'level': level},
    }


def _family_payload(family='answerable_facts', levels=(1, 2, 3)):
    items = []
    for index in range(600):
        level = levels[index // 200]
        position = index % 200
        items.append(_item(index, level, family, gold=str(position % 2)))
    return items


def _write_family(root, family='answerable_facts', levels=(1, 2, 3),
                  groups=300):
    directory = Path(root) / 'tasks' / family
    directory.mkdir(parents=True, exist_ok=True)
    items = _family_payload(family, levels)
    items_path = directory / 'items.jsonl'
    with open(items_path, 'w', encoding='utf-8') as handle:
        for item in items:
            handle.write(json.dumps(item) + '\n')
    digest = hashlib.sha256(items_path.read_bytes()).hexdigest()
    task = {
        'task': family,
        'layer': 'A',
        'title': 'synthetic test family',
        'track': 'core',
        'metric': 'accuracy',
        'rows': 600,
        'groups': groups,
        'question_type': 'choice',
        'options': 2,
        'group_kind': 'contrast',
        'labels': 'programmatic',
        'licence': 'test fixture',
        'items_sha256': digest,
    }
    task_path = directory / 'task.json'
    task_path.write_text(json.dumps(task), encoding='utf-8')
    return str(items_path), str(task_path), digest


def _write_manifest(root):
    entries = []
    paths = {}
    for number, family in enumerate(CORE_FAMILIES):
        items_path, task_path, _ = _write_family(root, family)
        with open(items_path, 'rb') as handle:
            items_sha = hashlib.sha256(handle.read()).hexdigest()
        with open(task_path, 'rb') as handle:
            task_sha = hashlib.sha256(handle.read()).hexdigest()
        entries.append({
            'id': f'decisionpivot-core-{family}-items',
            'path': items_path,
            'sha256': items_sha,
        })
        entries.append({
            'id': f'decisionpivot-core-{family}-task',
            'path': task_path,
            'sha256': task_sha,
        })
        paths[family] = (items_path, task_path)
    manifest_path = Path(root) / 'manifest.json'
    manifest_path.write_text(
        json.dumps({'items': entries}), encoding='utf-8')
    return str(manifest_path), paths


class TestPromptAndParser(unittest.TestCase):

    def test_prompt_matches_official_shape(self):
        item = {
            'state': {'b': 1, 'a': 'value'},
            'questions': {
                'q': {
                    'type': 'choice',
                    'instructions': 'Which option is right?',
                    'criteria': {'z': 'last', 'a': 'first'},
                }
            },
        }
        messages = build_messages(item)
        self.assertEqual(messages[0]['role'], 'system')
        self.assertEqual(messages[0]['content'], SYSTEM_PROMPT)
        expected_state = json.dumps(
            item['state'], ensure_ascii=False, indent=1)
        expected = (
            f'STATE\n{expected_state}\n\n'
            'QUESTION\nWhich option is right?\n\n'
            'OPTIONS (key: meaning)\nz: last\na: first\n\n'
            'Reply with the JSON object, in this form:\n'
            '{"choice": "<key>", "probabilities": '
            '{"z": <p>, "a": <p>}}'
        )
        self.assertEqual(messages[1]['content'], expected)
        self.assertEqual(option_keys(item), ['z', 'a'])
        self.assertEqual(state_text(item), expected_state)

    def test_noul_options(self):
        item = {
            'state': 's',
            'questions': {
                'q': {
                    'type': 'noul',
                    'instructions': 'Is it true?',
                }
            },
        }
        self.assertEqual(option_map(item['questions']['q']),
                         {'yes': 'yes', 'no': 'no'})
        self.assertEqual(option_keys(item), ['yes', 'no'])
        self.assertIn('OPTIONS (key: meaning)\nyes: yes\nno: no',
                      user_prompt(item))

    def test_parse_json_and_percentages(self):
        keys = ['a', 'b']
        parsed = parse_reply(
            '{"choice": "b", "probabilities": {"a": 0.25, "b": 0.75}}',
            keys)
        self.assertEqual(parsed['status'], 'ok')
        self.assertEqual(parsed['choice'], 'b')
        self.assertAlmostEqual(parsed['p']['a'], 0.25)
        parsed = parse_reply(
            '{"choice": "a", "probabilities": {"a": "25%", "b": "75%"}}',
            keys)
        self.assertEqual(parsed['status'], 'ok')
        self.assertAlmostEqual(parsed['p']['a'], 0.25)

    def test_parse_fenced_single_quotes_and_list(self):
        keys = ['a', 'b', 'c']
        parsed = parse_reply(
            "```json\n{'choice': 'b', 'probabilities': [1, 2, 3],}\n```",
            keys)
        self.assertEqual(parsed['status'], 'ok')
        self.assertAlmostEqual(parsed['p']['a'], 1 / 6)
        self.assertAlmostEqual(parsed['p']['b'], 2 / 6)

    def test_parse_missing_choice_and_tie(self):
        keys = ['a', 'b']
        parsed = parse_reply('{"probabilities": {"a": 0.4, "b": 0.6}}', keys)
        self.assertEqual(parsed['choice'], 'b')
        parsed = parse_reply(
            '{"choice": "b", "probabilities": {"a": 0.5, "b": 0.5}}', keys)
        self.assertAlmostEqual(parsed['p']['b'], 0.5 + 1e-7 / 2)
        self.assertIn('tie_to_choice', parsed['notes'])

    def test_parse_choice_only_and_unparsed(self):
        keys = ['a', 'b']
        parsed = parse_reply('{"choice": "b"}', keys)
        self.assertEqual(parsed['status'], 'choice_only')
        self.assertEqual(parsed['p'], {'a': 0.0, 'b': 1.0})
        parsed = parse_reply('I cannot decide.', keys)
        self.assertEqual(parsed['status'], 'unparsed')
        self.assertIsNone(parsed['p'])

    def test_parse_preserves_non_finite_probability_path(self):
        parsed = parse_reply(
            '{"choice": "a", "probabilities": {"a": "1e309", "b": 0}}',
            ['a', 'b'])
        self.assertEqual(parsed['status'], 'ok')
        self.assertEqual(parsed['choice'], 'a')
        self.assertIsNone(collect_probabilities(parsed))

    def test_collected_probabilities_round_before_normalisation(self):
        collected = collect_probabilities({
            'p': {'a': 0.5000000004, 'b': 0.4999999996},
        })
        self.assertEqual(collected, {'a': 0.5, 'b': 0.5})
        self.assertIsNone(collect_probabilities({
            'p': {'a': float('nan')},
        }))


class TestPredictionReader(unittest.TestCase):

    def test_probs_of_normalisation_and_errata(self):
        self.assertEqual(probs_of({'p': {'a': -1, 'b': 2}}, ['a', 'b']),
                         {'a': 0.0, 'b': 1.0})
        self.assertEqual(probs_of({'p': {'b': 2}}, ['a', 'b']),
                         {'a': 0.0, 'b': 1.0})
        noul = probs_of(
            {'answers': {'q': {
                'type': 'noul', 'noul': '0.7'}}}, ['yes', 'no'])
        self.assertAlmostEqual(noul['yes'], 0.7)
        self.assertAlmostEqual(noul['no'], 0.3)
        self.assertIsNone(probs_of({'p': []}, ['a', 'b']))
        self.assertIsNone(probs_of({'p': ['a']}, ['a', 'b']))
        self.assertIsNone(probs_of({'answers': {'q': {}}}, ['a', 'b']))
        self.assertIsNone(
            probs_of({'answers': {'q': {
                'type': 'noul', 'noul': 'not-a-number'}}}, ['yes', 'no']))
        self.assertIsNone(probs_of({'p': {'a': float('nan')}}, ['a', 'b']))
        self.assertIsNone(probs_of({'p': {'a': float('inf')}}, ['a', 'b']))
        self.assertIsNone(probs_of({'p': {'a': 10 ** 10000}}, ['a', 'b']))
        self.assertIsNone(
            probs_of({'p': {'a': 1e308, 'b': 1e308}}, ['a', 'b']))
        self.assertIsNone(
            probs_of({'answers': {'q': {
                'type': 'noul', 'noul': 10 ** 10000}}}, ['yes', 'no']))
        self.assertIsNone(probs_of({'error': 'failed', 'p': {'a': 1}},
                                   ['a', 'b']))
        self.assertIsNone(probs_of([], ['a', 'b']))
        self.assertIsNone(probs_of('text', ['a', 'b']))
        self.assertIsNone(probs_of(None, ['a', 'b']))

    def test_read_run_skips_malformed_ids_and_unterminated_line(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'run.jsonl'
            path.write_text(
                json.dumps({'id': 'a', 'p': {'a': 1}}) + '\n'
                + json.dumps([]) + '\n'
                + 'not json\n'
                + json.dumps({'id': []}) + '\n'
                + json.dumps({'id': {}}) + '\n'
                + json.dumps({'id': 'b', 'error': 'x'}) + '\n'
                + json.dumps({'id': 'c', 'p': {'a': 1}}),
                encoding='utf-8')
            lines, present = read_run(str(path))
        self.assertEqual(set(lines), {'a'})
        self.assertEqual(present, {'a', 'b'})

    def test_read_run_missing_file(self):
        lines, present = read_run('/definitely/not/a/decisionpivot/run')
        self.assertEqual(lines, {})
        self.assertEqual(present, set())


class TestDatasetAndEvaluator(unittest.TestCase):

    def test_loader_validates_and_native_test_range_preserves_order(self):
        with tempfile.TemporaryDirectory() as root:
            items_path, task_path, _ = _write_family(root)
            rows, card = load_decisionpivot_family(
                family='answerable_facts',
                items_path=items_path, task_path=task_path)
            self.assertEqual(len(rows), 600)
            self.assertEqual(card['layer'], 'A')
            self.assertEqual(
                sorted({row['level'] for row in rows}), [1, 2, 3])
            self.assertTrue(all(row['layer'] == 'A' for row in rows))
            self.assertEqual(
                sum(row['level'] == 1 for row in rows), 200)
            expression = reader_test_range([0, 1, 5, 8, 9])
            index_list = list(range(10))
            self.assertEqual(eval(f'index_list{expression}'),
                             [0, 1, 5, 8, 9])

    def test_loader_rejects_wrong_level_counts_and_hash(self):
        with tempfile.TemporaryDirectory() as root:
            items_path, task_path, _ = _write_family(
                root, levels=(1, 1, 1))
            with self.assertRaises(ValueError):
                load_decisionpivot_family(
                    family='answerable_facts',
                    items_path=items_path, task_path=task_path)
            task = json.loads(Path(task_path).read_text())
            task['items_sha256'] = '0' * 64
            Path(task_path).write_text(json.dumps(task))
            with self.assertRaises(ValueError):
                load_decisionpivot_family(
                    family='answerable_facts',
                    items_path=items_path, task_path=task_path)

    def test_manifest_loading_and_dataset_wrapper(self):
        with tempfile.TemporaryDirectory() as root:
            manifest_path, paths = _write_manifest(root)
            resolved = load_manifest_paths(manifest_path)
            self.assertEqual(set(resolved), set(CORE_FAMILIES))
            dataset = DecisionPivotDataset.load(
                family='answerable_facts',
                manifest_path=manifest_path,
            )
            self.assertIsInstance(dataset, DatasetDict)
            self.assertEqual(len(dataset['test']), 600)
            self.assertEqual(
                dataset['test'][0]['id'], 'answerable_facts:00001')
            self.assertEqual(resolved['answerable_facts'][1], paths[
                'answerable_facts'][1])

    def test_hf_fallback_uses_dataset_repository_type_and_revision(self):
        with patch('huggingface_hub.hf_hub_download',
                   side_effect=['/cache/items.jsonl', '/cache/task.json']
                   ) as download:
            resolved = _resolve_artifacts(
                path='startlux-models/DecisionPivot',
                family='answerable_facts',
            )
        self.assertEqual(resolved, ('/cache/items.jsonl', '/cache/task.json'))
        self.assertEqual(download.call_args_list, [
            call(
                repo_id='startlux-models/DecisionPivot',
                filename='tasks/answerable_facts/items.jsonl',
                revision=DATASET_REVISION,
                repo_type='dataset',
            ),
            call(
                repo_id='startlux-models/DecisionPivot',
                filename='tasks/answerable_facts/task.json',
                revision=DATASET_REVISION,
                repo_type='dataset',
            ),
        ])

    def _evaluation_fixture(self):
        rows = []
        predictions = []
        references = []
        specs = [
            ('i0', 'g1', 0, 'yes', {'yes': 0.9, 'no': 0.1}),
            ('i1', 'g1', 1, 'no', {'yes': 0.1, 'no': 0.9}),
            ('i2', 'g2', 2, 'yes', {'yes': 0.6, 'no': 0.4}),
            ('i3', 'g2', 3, 'no', {'yes': 0.8, 'no': 0.2}),
        ]
        for item_id, group, index, gold, probability in specs:
            rows.append({
                'id': item_id,
                'subdivision': 'decisionpivot-test',
                'idx': index,
                'family': 'answerable_facts',
                'layer': 'A',
                'track': 'core',
                'metric': 'accuracy',
                'group_kind': 'contrast',
                'group': group,
                'level': 1,
                'option_keys': ['yes', 'no'],
                'gold': gold,
            })
            predictions.append(json.dumps({
                'choice': max(probability, key=probability.get),
                'probabilities': probability,
            }))
            references.append(gold)
        return Dataset.from_list(rows), predictions, references

    def test_evaluator_metrics_and_detail_shape(self):
        dataset, predictions, references = self._evaluation_fixture()
        evaluator = DecisionPivotEvaluator(resamples=4)
        result = evaluator.score(predictions, references, dataset)
        self.assertAlmostEqual(result['accuracy'], 0.75)
        self.assertAlmostEqual(result['value'], 0.75)
        self.assertAlmostEqual(result['pair_accuracy'], 0.5)
        self.assertAlmostEqual(result['pair_direction'], 0.5)
        self.assertAlmostEqual(result['level1_pair_accuracy'], 0.5)
        self.assertAlmostEqual(result['coverage'], 1.0)
        self.assertAlmostEqual(result['chance'], 0.5)
        self.assertAlmostEqual(result['score'], 50.0)
        for key in ('auto_at_5', 'auto_at_1', 'acc_at_090',
                    'share_at_090', 'aurc', 'trigger_recall_20', 'ece',
                    'brier', 'logscore', 'mean_top_p', 'rows', 'units'):
            self.assertIn(key, result)
        self.assertEqual(len(result['details']), 4)
        self.assertEqual(result['details'][0]['parse_status'], 'ok')
        self.assertTrue(result['details'][0]['correct'])

        wrapped = evaluator.evaluate(
            1, 1, dataset, predictions=predictions,
            references=references, test_set=dataset)
        normalized = normalize_task_result(wrapped)
        self.assertIsInstance(normalized['levels'], dict)
        self.assertIsInstance(normalized['_bootstrap'], dict)
        self.assertAlmostEqual(normalized['accuracy'], 0.75)
        self.assertEqual(normalized['details'][0]['id'], ['i0'])
        self.assertEqual(normalized['details'][0]['correct'], [True])

    def test_evaluator_keeps_malformed_items_in_denominator(self):
        dataset, predictions, references = self._evaluation_fixture()
        predictions[3] = 'not an answer'
        evaluator = DecisionPivotEvaluator(resamples=2)
        result = evaluator.score(predictions, references, dataset)
        self.assertAlmostEqual(result['coverage'], 0.75)
        self.assertAlmostEqual(result['accuracy'], 0.75)
        self.assertEqual(result['details'][3]['parse_status'], 'unparsed')
        self.assertFalse(result['details'][3]['correct'])
        self.assertAlmostEqual(result['details'][3]['probabilities']
                               if result['details'][3]['probabilities']
                               is not None else 0.0, 0.0)

    def test_unanswered_item_is_wrong_when_first_option_is_gold(self):
        dataset, predictions, references = self._evaluation_fixture()
        predictions[0] = ''
        evaluator = DecisionPivotEvaluator(resamples=2)
        result = evaluator.score(predictions, references, dataset)
        self.assertEqual(result['details'][0]['parse_status'], 'unparsed')
        self.assertFalse(result['details'][0]['correct'])
        self.assertEqual(result['details'][0]['score'], 0.0)
        self.assertIsNone(result['details'][0]['top_option'])

    def test_non_finite_probabilities_do_not_become_choice_only(self):
        dataset, predictions, references = self._evaluation_fixture()
        predictions[0] = json.dumps({
            'choice': 'yes',
            'probabilities': {'yes': float('inf'), 'no': 0},
        })
        evaluator = DecisionPivotEvaluator(resamples=2)
        result = evaluator.score(predictions, references, dataset)
        self.assertEqual(result['details'][0]['parse_status'], 'ok')
        self.assertIsNone(result['details'][0]['probabilities'])
        self.assertFalse(result['details'][0]['correct'])
        self.assertAlmostEqual(result['coverage'], 0.75)

    def test_overflowing_json_integer_stays_unanswered(self):
        dataset, predictions, references = self._evaluation_fixture()
        predictions[0] = (
            '{"choice": "yes", "probabilities": '
            '{"yes": ' + '9' * 401 + ', "no": 0}}')
        evaluator = DecisionPivotEvaluator(resamples=2)
        result = evaluator.score(predictions, references, dataset)
        detail = result['details'][0]
        self.assertEqual(detail['parse_status'], 'unparsed')
        self.assertIn('numeric_overflow', detail['parse_notes'])
        self.assertIsNone(detail['probabilities'])
        self.assertIsNone(detail['top_option'])
        self.assertFalse(detail['correct'])
        self.assertEqual(detail['score'], 0.0)
        self.assertAlmostEqual(result['coverage'], 0.75)
        self.assertAlmostEqual(result['accuracy'], 0.5)
        self.assertEqual(result['details'][1]['parse_status'], 'ok')
        self.assertTrue(result['details'][1]['correct'])

    def test_literal_content_marker_is_not_a_parse_boundary(self):
        dataset, predictions, references = self._evaluation_fixture()
        predictions[1] = (json.dumps({
            'choice': 'no',
            'probabilities': {'yes': 0, 'no': 1},
        }) + '<|decisionpivot_content|>')
        evaluator = DecisionPivotEvaluator(resamples=2)
        result = evaluator.score(predictions, references, dataset)
        self.assertEqual(result['details'][1]['parse_status'], 'ok')
        self.assertTrue(result['details'][1]['correct'])
        self.assertEqual(result['details'][1]['prediction'], predictions[1])

    def test_evaluator_all_unusable_is_explicit_error(self):
        dataset, predictions, references = self._evaluation_fixture()
        evaluator = DecisionPivotEvaluator(resamples=2)
        result = evaluator.score(
            ['', '', '', ''], references, dataset)
        self.assertEqual(result['error'], 'no usable answer')
        self.assertEqual(result['coverage'], 0.0)

    def test_score_task_reports_layer_and_required_keys(self):
        dataset, predictions, references = self._evaluation_fixture()
        rows = []
        for row in dataset:
            item = dict(row)
            rows.append(item)
        probabilities = {
            row['id']: ({
                'yes': 1.0, 'no': 0.0
            } if row['gold'] == 'yes' else {
                'yes': 0.0, 'no': 1.0
            })
            for row in rows
        }
        result = score_task(rows, probabilities, resamples=2)
        self.assertEqual(result['task'], 'answerable_facts')
        self.assertEqual(result['layer'], 'A')
        self.assertAlmostEqual(result['accuracy'], 1.0)
        self.assertAlmostEqual(result['pair_accuracy'], 1.0)

    def test_aggregate_core_macro_and_pooled_rules(self):
        results = {}
        for index, family in enumerate(CORE_FAMILIES):
            results[family] = {
                'task': family,
                'layer': 'A',
                'accuracy': 0.5 + index / 100,
                'pair_accuracy': 0.4 + index / 100,
                'auto_at_5': 0.3,
                'hi_n': 10,
                'hi_c': index + 1,
                'rows': 600,
                'ece': 0.1,
                'levels': {
                    '3': {'pair_accuracy': 0.2 + index / 100}
                },
                '_bootstrap': {
                    'accuracy': [0.5, 0.5],
                    'pair_accuracy': [0.4, 0.4],
                    'auto_at_5': [0.3, 0.3],
                    'ece': [0.1, 0.1],
                    'hi_n': [10, 10],
                    'hi_c': [index + 1, index + 1],
                    'n_items': [600, 600],
                    'level3_pair_accuracy': [0.2, 0.2],
                },
            }
        results[CORE_FAMILIES[0]]['levels'] = [results[
            CORE_FAMILIES[0]]['levels']]
        aggregate = aggregate_core(results)
        expected_accuracy = sum(0.5 + index / 100
                                for index in range(13)) / 13
        expected_pairs = sum(0.4 + index / 100
                             for index in range(13)) / 13
        self.assertAlmostEqual(aggregate['accuracy'], expected_accuracy)
        self.assertAlmostEqual(aggregate['pair_accuracy'], expected_pairs)
        self.assertAlmostEqual(aggregate['pair_accuracy_pct'],
                               100 * expected_pairs)
        self.assertAlmostEqual(aggregate['acc_at_090'],
                               sum(range(1, 14)) / 130)
        self.assertAlmostEqual(aggregate['share_at_090'], 130 / 7800)
        self.assertEqual(aggregate['rows'], 7800)
        self.assertIsNone(aggregate['tokens'])
        self.assertIsNone(aggregate['thought_share'])

        for index, family in enumerate(CORE_FAMILIES):
            results[family]['tokens_mean'] = 100 + index
            results[family]['thought_share'] = index / 100
        aggregate = aggregate_core(results)
        self.assertAlmostEqual(aggregate['tokens'], 106)
        self.assertAlmostEqual(aggregate['thought_share'], 0.06)

        results[CORE_FAMILIES[0]]['tokens_mean'] = None
        aggregate = aggregate_core(results)
        self.assertIsNone(aggregate['tokens'])
        self.assertAlmostEqual(aggregate['thought_share'], 0.06)
        results[CORE_FAMILIES[0]]['tokens_mean'] = 100

        results[CORE_FAMILIES[0]]['_bootstrap'][
            'level3_pair_accuracy'] = [None, None]
        results[CORE_FAMILIES[1]]['_bootstrap'][
            'level3_pair_accuracy'] = [0.3, 0.4]
        aggregate = aggregate_core(results)
        self.assertAlmostEqual(aggregate['level3_pair_accuracy_lo'],
                               (0.3 + 11 * 0.2) / 12)
        self.assertAlmostEqual(aggregate['level3_pair_accuracy_hi'],
                               (0.4 + 11 * 0.2) / 12)

        results[CORE_FAMILIES[-1]]['error'] = 'failed'
        self.assertIsNone(aggregate_core(results))


class TestModelAndConfig(unittest.TestCase):

    @staticmethod
    def _setup_tiktoken(mock_tiktoken):
        encoder = MagicMock()
        encoder.encode.return_value = [1, 2, 3]
        mock_tiktoken.model.MODEL_TO_ENCODING = {'gpt-4': 'cl100k_base'}
        mock_tiktoken.encoding_for_model.return_value = encoder
        mock_tiktoken.__spec__ = MagicMock()

    @patch('opencompass.models.openai_api.tiktoken', create=True)
    def test_openai_chat_request_fields(self, mock_tiktoken):
        from opencompass.models.decisionpivot import DecisionPivotOpenAISDK
        self._setup_tiktoken(mock_tiktoken)
        reply = ('{"choice": "1", "probabilities": '
                 '{"0": 0.25, "1": 0.75}}')
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=reply),
                    finish_reason='stop',
                )
            ]
        )
        messages = build_messages({
            'state': 'state',
            'questions': {
                'q': {
                    'type': 'choice',
                    'instructions': 'Pick.',
                    'criteria': {'0': 'first', '1': 'second'},
                }
            },
        })
        with patch.dict(sys.modules, {'tiktoken': mock_tiktoken}), patch(
                'openai.OpenAI', return_value=fake_client):
            model = DecisionPivotOpenAISDK(
                path='gpt-4',
                tokenizer_path='gpt-4',
                max_seq_len=131072,
                query_per_second=128,
                retry=99,
                key='test-key',
                openai_api_base='http://localhost:9/v1',
                temperature=0,
                extra_body={'thinking': {'type': 'disabled'}},
                max_workers=128,
                timeout=900,
            )
            model.set_logical_call_ids({
                id(messages): logical_call_id(
                    'answerable_facts', 'answerable_facts:00001')
            })
            outputs = model.generate_from_template(
                [messages], max_out_len=2048)
        self.assertEqual(outputs, [reply])
        kwargs = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs['model'], 'gpt-4')
        self.assertEqual(kwargs['messages'], messages)
        self.assertEqual(kwargs['max_tokens'], 2048)
        self.assertEqual(kwargs['temperature'], 0)
        self.assertEqual(kwargs['n'], 1)
        self.assertEqual(kwargs['extra_body'],
                         {'thinking': {'type': 'disabled'}})
        self.assertEqual(
            kwargs['extra_headers']['x-compassistant-judge-call-id'],
            logical_call_id('answerable_facts', 'answerable_facts:00001'))
        self.assertNotIn('top_p', kwargs)
        self.assertNotIn('stop', kwargs)
        parsed = parse_reply(outputs[0], ['0', '1'])
        self.assertEqual(parsed['status'], 'ok')
        self.assertEqual(parsed['choice'], '1')

    @patch('opencompass.models.openai_api.tiktoken', create=True)
    def test_reasoning_only_reply_stays_empty(self, mock_tiktoken):
        from opencompass.models.decisionpivot import DecisionPivotOpenAISDK
        self._setup_tiktoken(mock_tiktoken)
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=None,
                        reasoning_content=(
                            '{"choice": "0", "probabilities": '
                            '{"0": 1, "1": 0}}'),
                    ),
                    finish_reason='stop',
                )
            ]
        )
        messages = build_messages({
            'state': 'state',
            'questions': {
                'q': {
                    'type': 'choice',
                    'instructions': 'Pick.',
                    'criteria': {'0': 'first', '1': 'second'},
                }
            },
        })
        with patch.dict(sys.modules, {'tiktoken': mock_tiktoken}), patch(
                'openai.OpenAI', return_value=fake_client):
            model = DecisionPivotOpenAISDK(
                path='gpt-4',
                tokenizer_path='gpt-4',
                max_seq_len=131072,
                query_per_second=128,
                retry=99,
                key='test-key',
                openai_api_base='http://localhost:9/v1',
                temperature=0,
                extra_body={'thinking': {'type': 'disabled'}},
                max_workers=128,
                timeout=900,
            )
            model.set_logical_call_ids({
                id(messages): logical_call_id(
                    'answerable_facts', 'answerable_facts:00001')
            })
            outputs = model.generate_from_template(
                [messages], max_out_len=2048)
        self.assertEqual(outputs, [''])
        self.assertEqual(
            fake_client.chat.completions.create.call_count, 1)

    def test_dataset_and_model_configs(self):
        with patch.dict(os.environ, {
                'COMPASSISTANT_ALIGNMENT_SUBSET': '',
                'COMPASSISTANT_DATASET_MANIFEST': '',
                'COMPASSISTANT_REPRODUCTION_MODE': 'execute',
                'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT': '13',
                'REPRODUCTION_MODEL': 'model-name',
                'REPRODUCTION_API_KEY': 'key',
                'REPRODUCTION_API_BASE': 'http://localhost:9/v1',
        }):
            dataset_module = importlib.reload(importlib.import_module(
                'opencompass.configs.datasets.DecisionPivot.'
                'decisionpivot_gen'))
            model_module = importlib.reload(importlib.import_module(
                'opencompass.configs.models.decisionpivot.'
                'decisionpivot_chat'))
        datasets = dataset_module.decisionpivot_datasets
        self.assertEqual(len(datasets), 13)
        self.assertEqual(
            [entry['abbr'] for entry in datasets],
            [f'decisionpivot-{family}' for family in CORE_FAMILIES])
        first = datasets[0]
        self.assertEqual(first['type'], DecisionPivotDataset)
        self.assertEqual(first['family'], CORE_FAMILIES[0])
        self.assertIsNone(first['reader_cfg']['test_range'])
        self.assertNotIn('subset_path', first)
        self.assertEqual(
            first['infer_cfg']['prompt_template']['messages'][0]['content'],
            SYSTEM_PROMPT)
        self.assertEqual(
            first['infer_cfg']['prompt_template']['messages'][1]['content'],
            '{prompt}')
        self.assertEqual(
            first['eval_cfg']['evaluator']['type'],
            DecisionPivotEvaluator)
        self.assertEqual(first['eval_cfg']['evaluator'],
                         {'type': DecisionPivotEvaluator})
        model = model_module.decisionpivot_model
        self.assertEqual(model['path'], 'model-name')
        self.assertEqual(model['openai_api_base'],
                         'http://localhost:9/v1')
        self.assertEqual(model['batch_size'], 128)
        self.assertEqual(model['max_workers'], 128)
        self.assertEqual(model['retry'], 99)
        self.assertEqual(model['max_out_len'], 2048)
        self.assertEqual(model['temperature'], 0)
        self.assertEqual(model['openai_extra_kwargs'],
                         {'temperature': 0, 'max_tokens': 2048})
        self.assertEqual(model['extra_body'],
                         {'thinking': {'type': 'disabled'}})
        self.assertNotIn('think_tag', model)

    def test_summary_group_scales_pair_accuracy_without_changing_scores(self):
        from mmengine.config import Config
        with patch.dict(os.environ, {
                'COMPASSISTANT_ALIGNMENT_SUBSET': '',
                'COMPASSISTANT_DATASET_MANIFEST': '',
                'COMPASSISTANT_REPRODUCTION_MODE': 'execute',
                'REPRODUCTION_MODEL': 'model-name',
                'REPRODUCTION_API_KEY': 'key',
                'REPRODUCTION_API_BASE': 'http://localhost:9/v1',
        }):
            config = Config.fromfile('examples/eval_decisionpivot.py')
        group = config.summarizer['summary_groups'][0]
        self.assertEqual(group['name'], 'decisionpivot-core')
        self.assertEqual(group['metric'], 'pair_accuracy_pct')
        self.assertEqual(group['transforms'], {
            f'decisionpivot-{family}': '100 * x'
            for family in CORE_FAMILIES
        })
        self.assertTrue(all(
            subset[1] == 'pair_accuracy' for subset in group['subsets']))

    @patch('opencompass.models.openai_api.tiktoken', create=True)
    def test_reasoning_model_name_keeps_reasoning_off_request_fields(
            self, mock_tiktoken):
        from openai import NOT_GIVEN
        from opencompass.models.decisionpivot import DecisionPivotOpenAISDK
        self._setup_tiktoken(mock_tiktoken)
        reply = ('{"choice": "1", "probabilities": '
                 '{"0": 0.25, "1": 0.75}}')
        fake_client = MagicMock()
        fake_client.chat.completions.create.return_value = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=reply),
                    finish_reason='stop',
                )
            ]
        )
        messages = build_messages({
            'state': 'state',
            'questions': {
                'q': {
                    'type': 'choice',
                    'instructions': 'Pick.',
                    'criteria': {'0': 'first', '1': 'second'},
                }
            },
        })
        with patch.dict(sys.modules, {'tiktoken': mock_tiktoken}), patch(
                'openai.OpenAI', return_value=fake_client):
            model = DecisionPivotOpenAISDK(
                path='gpt-5',
                tokenizer_path='gpt-4',
                max_seq_len=131072,
                query_per_second=128,
                retry=99,
                key='test-key',
                openai_api_base='http://localhost:9/v1',
                temperature=0,
                openai_extra_kwargs=dict(temperature=0, max_tokens=2048),
                extra_body={'thinking': {'type': 'disabled'}},
                max_workers=128,
                timeout=900,
            )
            model.set_logical_call_ids({
                id(messages): logical_call_id(
                    'answerable_facts', 'answerable_facts:00001')
            })
            outputs = model.generate_from_template(
                [messages], max_out_len=2048)
        self.assertEqual(outputs, [reply])
        kwargs = fake_client.chat.completions.create.call_args.kwargs
        self.assertEqual(kwargs['max_tokens'], 2048)
        self.assertEqual(kwargs['temperature'], 0)
        self.assertIs(kwargs['max_completion_tokens'], NOT_GIVEN)
        self.assertEqual(kwargs['extra_body'],
                         {'thinking': {'type': 'disabled'}})

    def test_dataset_config_uses_native_test_range_for_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            subset_path = Path(root) / 'subset.json'
            subset_path.write_text(json.dumps({
                'items': {'answerable_facts': [
                    'answerable_facts:00003',
                    'answerable_facts:00011',
                ]},
                'positions': {'answerable_facts': [2, 10]},
            }), encoding='utf-8')
            with patch.dict(os.environ, {
                    'COMPASSISTANT_ALIGNMENT_SUBSET': str(subset_path),
                    'COMPASSISTANT_DATASET_MANIFEST': '',
                    'COMPASSISTANT_REPRODUCTION_MODE': 'execute',
            }):
                dataset_module = importlib.reload(importlib.import_module(
                    'opencompass.configs.datasets.DecisionPivot.'
                    'decisionpivot_gen'))
        self.assertEqual(len(dataset_module.decisionpivot_datasets), 1)
        self.assertEqual(
            dataset_module.decisionpivot_datasets[0]['reader_cfg'][
                'test_range'],
            '[2:3] + index_list[10:11]')

    def test_smoke_config_uses_native_test_range(self):
        with patch.dict(os.environ, {
                'COMPASSISTANT_ALIGNMENT_SUBSET': '',
                'COMPASSISTANT_DATASET_MANIFEST': '',
                'COMPASSISTANT_REPRODUCTION_MODE': 'smoke',
                'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT': '13',
        }):
            dataset_module = importlib.reload(importlib.import_module(
                'opencompass.configs.datasets.DecisionPivot.'
                'decisionpivot_gen'))
        self.assertEqual(len(dataset_module.decisionpivot_datasets), 13)
        self.assertTrue(all(
            entry['reader_cfg']['test_range'] == '[:1]'
            for entry in dataset_module.decisionpivot_datasets))


if __name__ == '__main__':
    unittest.main()
