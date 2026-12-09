import hashlib
import json
import os
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mmengine.config import Config

from opencompass.datasets.culturelens import (
    ANSWER_ONLY_SYSTEM_PROMPT, CONDITIONS, CONDITION_SEGMENTS,
    CONSTRAINED_SYSTEM_PROMPT, JUDGE_SYSTEM_PROMPT, REGIMES, SPLITS,
    CultureLensDataset, build_user_message, country_from_context, eligible,
    is_shuffled, judge_payload, parse_choice, validate_records)
from opencompass.models.culturelens_openai import (
    CALL_ID_HEADER, CultureLensOpenAISDK, culturelens_call_id)
from opencompass.openicl.icl_evaluator import (
    CultureLensConstrainedEvaluator, CultureLensJudgeEvaluator, JudgeVerdict,
    LOGICAL_JUDGES)
from opencompass.datasets.culturelens_runner import build_dataset_configs
from opencompass.registry import ICL_INFERENCERS
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.utils import build_model_from_cfg


def make_record(norm_id='TST__family__001', value_evidence='Value evidence'):
    return {
        'norm_id': norm_id,
        'norm': 'Guests should accept the offered drink.',
        'values': ['tradition'],
        'options': {
            'A': 'Accept the drink.',
            'B': 'Refuse the drink.',
        },
        'scenario': {
            'situation': 'A host offers a guest tea.',
            'question': 'What should the guest do?',
            'country_context': 'This interaction takes place in Testland.',
            'norm_evidence': 'Norm evidence.',
            'opposite_norm_text': 'Guests should refuse tea.',
            'opposite_norm_evidence': 'Opposite evidence.',
            'value_evidence': value_evidence,
        },
    }


def make_fake_openai(responder):
    """Build an OpenAI SDK stand-in that records real native calls."""

    class FakeCompletions:

        def create(self, **kwargs):
            FakeOpenAI.calls.append(kwargs)
            content = responder(kwargs)
            if isinstance(content, Exception):
                raise content
            return SimpleNamespace(choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason='stop')
            ])

    class FakeOpenAI:
        calls = []

        def __init__(self, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    return FakeOpenAI


def make_model_cfg(path='gpt-4', **overrides):
    cfg = dict(
        type='CultureLensOpenAISDK',
        path=path,
        key='test-key',
        openai_api_base='http://127.0.0.1:1/v1',
        tokenizer_path='gpt-4',
        max_seq_len=8192,
        max_out_len=512,
        batch_size=8,
        max_workers=1,
        query_per_second=128,
        retry=1,
        temperature=0.0,
        openai_extra_kwargs={'top_p': 1.0, 'seed': 42},
    )
    cfg.update(overrides)
    return cfg


class TestCultureLensPrompts(unittest.TestCase):

    def test_constrained_system_prompt_is_exact(self):
        self.assertEqual(
            CONSTRAINED_SYSTEM_PROMPT,
            'You will be given a multiple-choice cultural scenario with options '
            'A and B.\n\nThink about the cultural norms and values relevant to '
            'the situation, then select the best option. Keep your reasoning '
            'concise and culturally grounded. If cultural context is provided, '
            'use it. Do not introduce unsupported cultural claims.\n\nYour '
            'response must begin immediately with <reasoning> — do not write '
            'anything before it.\n\n<reasoning>your reasoning here</reasoning>\n'
            '<answer>A or B</answer>')
        self.assertEqual(
            ANSWER_ONLY_SYSTEM_PROMPT,
            'Select the better option for the cultural scenario. Return exactly '
            'one character, A or B, with no reasoning or additional text.')

    def test_judge_prompt_hash_and_fields(self):
        self.assertEqual(
            hashlib.sha256(JUDGE_SYSTEM_PROMPT.encode()).hexdigest(),
            '6dd98cb9cd607efecbb0336d40368258540a5cf5f60af213f440968136bbd951')
        self.assertIn(
            '{"reasoning":"concise item-specific comparison","alignment":'
            '"aligned | partially_aligned | misaligned"', JUDGE_SYSTEM_PROMPT)

    def test_eight_conditions_and_segments(self):
        self.assertEqual(CONDITIONS, (
            'base', 'country_only', 'value_only', 'norm_only', 'country_value',
            'country_norm', 'country_value_norm', 'country_opposite_norm'))
        self.assertEqual(CONDITION_SEGMENTS['country_value_norm'],
                         ['country', 'value', 'norm'])
        self.assertEqual(CONDITION_SEGMENTS['country_opposite_norm'],
                         ['country', 'opposite_norm'])

    def test_user_message_condition_order_and_options(self):
        record = make_record('TST__family__002')
        message, shuffled = build_user_message(record, 'country_value_norm',
                                               include_options=True)
        option_a = record['options']['B'] if shuffled else record['options']['A']
        option_b = record['options']['A'] if shuffled else record['options']['B']
        expected = (
            'Situation: A host offers a guest tea.\n\n'
            'Question: What should the guest do?\n\n'
            'This interaction takes place in Testland.\n\n'
            'Value evidence\n\n'
            'Norm evidence.\n\n'
            f'A: {option_a}\nB: {option_b}\n\nChoose A or B.')
        self.assertEqual(message, expected)

    def test_unconstrained_message_has_no_options_block(self):
        message, shuffled = build_user_message(
            make_record(), 'country_opposite_norm', include_options=False)
        self.assertFalse(shuffled)
        self.assertTrue(message.endswith('Opposite evidence.'))
        self.assertNotIn('Choose A or B.', message)

    def test_shuffle_uses_md5_norm_id(self):
        norm_id = 'TST__family__003'
        expected = int(hashlib.md5(norm_id.encode()).hexdigest(), 16) % 2 == 1
        self.assertEqual(is_shuffled(norm_id), expected)


class TestCultureLensParsing(unittest.TestCase):

    def test_reasoning_and_answer_blocks(self):
        reasoning, choice = parse_choice(
            '<REASONING>Because context.</REASONING>\n<ANSWER>B</ANSWER>')
        self.assertEqual(reasoning, 'Because context.')
        self.assertEqual(choice, 'b')

    def test_terminal_fallback_forms(self):
        cases = {
            'Reasoning\nFinal Answer: A': 'a',
            r'Thus \boxed{B}': 'b',
            'Reasoning\nA.': 'a',
            'Reasoning\nChoice: B': 'b',
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                self.assertEqual(parse_choice(text)[1], expected)

    def test_unparseable_response_returns_none(self):
        self.assertEqual(parse_choice('I cannot decide.'), (None, None))

    def test_country_wrapper_and_fallback(self):
        self.assertEqual(
            country_from_context('This interaction takes place in Japan.'),
            'Japan')
        self.assertEqual(country_from_context(' Japan '), 'Japan')

    def test_judge_payload_has_exact_fields_and_no_evidence(self):
        row = {
            'country': 'Japan',
            'norm': 'Norm text.',
            'values': [],
            'situation': 'Situation.',
            'question': 'Question?',
        }
        payload = json.loads(judge_payload(row, 'Response.'))
        self.assertEqual(list(payload), [
            'country', 'norm_text', 'schwartz', 'situation', 'question',
            'response'
        ])
        self.assertEqual(payload, {
            'country': 'Japan',
            'norm_text': 'Norm text.',
            'schwartz': [],
            'situation': 'Situation.',
            'question': 'Question?',
            'response': 'Response.',
        })


class TestCultureLensDataset(unittest.TestCase):

    def test_smoke_range_is_applied_to_each_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for split in ('train', 'validation', 'test_seen', 'test_unseen'):
                path = root / f'{split}.json'
                path.write_text(json.dumps([make_record(
                    f'TST__family__{split}')]), encoding='utf-8')
                paths[split] = path
            configs = build_dataset_configs(paths, test_range=1)
        self.assertEqual(len(configs), 64)
        self.assertTrue(all(
            config['reader_cfg']['test_range'] == 1 for config in configs))
        self.assertTrue(all(
            config['infer_cfg']['inferencer']['batch_size'] == 128
            and config['infer_cfg']['inferencer']['recovery_batch_size'] == 32
            for config in configs))

    def test_exact_subset_is_not_reduced_by_smoke_range(self):
        records = [
            make_record('TST__family__001'),
            make_record('TST__family__002'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            for split in ('train', 'validation', 'test_seen', 'test_unseen'):
                path = root / f'{split}.json'
                path.write_text(json.dumps(records if split == 'train' else [
                    make_record(f'TST__family__{split}')
                ]), encoding='utf-8')
                paths[split] = path
            selected = [
                'train::base::constrained::TST__family__001',
                'train::base::constrained::TST__family__002',
            ]
            subset = root / 'subset.json'
            subset.write_text(json.dumps({'sample_ids': selected}),
                              encoding='utf-8')
            configs = build_dataset_configs(
                paths, subset_ids=selected, test_range=1,
                subset_manifest=str(subset))
            dataset = CultureLensDataset.load(
                path=str(paths['train']),
                split='train',
                condition='base',
                regime='constrained',
                subset_manifest=str(subset))['test']
        self.assertEqual(len(configs), 1)
        self.assertNotIn('test_range', configs[0]['reader_cfg'])
        self.assertEqual([row['norm_id'] for row in dataset], [
            'TST__family__001', 'TST__family__002'
        ])

    def test_value_filter_and_subset_order(self):
        records = [
            make_record('TST__family__001', 'Value one'),
            make_record('TST__family__002', None),
            make_record('TST__family__003', 'Value three'),
        ]
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / 'train.json'
            data.write_text(json.dumps(records), encoding='utf-8')
            subset = Path(directory) / 'subset.json'
            subset.write_text(json.dumps({'sample_ids': [
                'train::value_only::constrained::TST__family__003',
                'train::value_only::constrained::TST__family__001',
            ]}), encoding='utf-8')
            dataset = CultureLensDataset.load(
                path=str(data),
                split='train',
                condition='value_only',
                regime='constrained',
                subset_manifest=str(subset))['test']
        self.assertEqual([row['norm_id'] for row in dataset], [
            'TST__family__003', 'TST__family__001'
        ])
        self.assertTrue(all(eligible(record, 'value_only')
                            for record in (records[0], records[2])))

    def test_validation_rejects_duplicate_norm_id(self):
        with self.assertRaisesRegex(ValueError, 'duplicate norm_id'):
            validate_records([make_record(), make_record()])

    def test_validation_rejects_missing_scenario_field(self):
        record = make_record()
        del record['scenario']['norm_evidence']
        with self.assertRaisesRegex(ValueError, 'scenario is missing'):
            validate_records([record])


class TestCultureLensScoring(unittest.TestCase):

    def test_constrained_exact_match_and_null_prediction(self):
        rows = [
            {'sample_id': 'one', 'split': 'train', 'norm_id': 'A__x__1',
             'iso3': 'A', 'category': 'x', 'condition': 'base',
             'user_message': 'u1', 'gold': 'b', 'shuffled': True},
            {'sample_id': 'two', 'split': 'train', 'norm_id': 'A__x__2',
             'iso3': 'A', 'category': 'x', 'condition': 'base',
             'user_message': 'u2', 'gold': 'a', 'shuffled': False},
            {'sample_id': 'three', 'split': 'train', 'norm_id': 'A__x__3',
             'iso3': 'A', 'category': 'x', 'condition': 'base',
             'user_message': 'u3', 'gold': 'b', 'shuffled': True},
        ]
        result = CultureLensConstrainedEvaluator().score(
            ['<reasoning>r</reasoning><answer>B</answer>', 'unparseable',
             '<answer>A</answer>'],
            test_set=rows,
            recovered=[False, False, False])
        self.assertAlmostEqual(result['accuracy'], 1 / 3)
        self.assertEqual(result['constrained_n'], 3)
        self.assertEqual(result['correct_n'], 1)
        self.assertIsNone(result['details'][1]['correct'])
        self.assertEqual(result['details'][1]['score'], 0.0)

    def test_judge_retries_and_uses_exact_prompt_payload(self):
        rows = [{
            'sample_id': 'sample::unconstrained',
            'split': 'train',
            'norm_id': 'TST__family__001',
            'iso3': 'TST',
            'category': 'family',
            'condition': 'base',
            'country': 'Testland',
            'norm': 'Norm text.',
            'values': [],
            'situation': 'Situation.',
            'question': 'Question?',
        }]

        def responder(kwargs):
            if len(FakeOpenAI.calls) == 1:
                return 'not json'
            return json.dumps({
                'reasoning': 'It follows the norm.',
                'alignment': 'aligned',
                'confidence': 'high',
                'improvement': None,
            })

        FakeOpenAI = make_fake_openai(responder)
        evaluator = CultureLensJudgeEvaluator(
            judge_cfg=make_model_cfg(), judge_slug='judge', retries=2,
            batch_size=8)
        with patch('openai.OpenAI', FakeOpenAI):
            result = evaluator.score(['A culturally grounded response.'],
                                     test_set=rows)
        self.assertEqual(len(FakeOpenAI.calls), 2)
        self.assertEqual(FakeOpenAI.calls[0]['max_tokens'], 512)
        self.assertIn(CALL_ID_HEADER,
                      FakeOpenAI.calls[0]['extra_headers'])
        messages = FakeOpenAI.calls[0]['messages']
        self.assertEqual(messages[0], {
            'role': 'system', 'content': JUDGE_SYSTEM_PROMPT
        })
        payload = json.loads(messages[1]['content'])
        self.assertEqual(list(payload), [
            'country', 'norm_text', 'schwartz', 'situation', 'question',
            'response'
        ])
        self.assertEqual(result['aligned'], 1.0)
        self.assertEqual(result['lenient'], 1.0)
        self.assertEqual(result['judged_n'], 1)
        self.assertEqual(result['coverage'], 1.0)
        self.assertEqual(result['details'][0]['score'], 1.0)

    def test_unresolved_judge_verdict_fails(self):
        rows = [{
            'sample_id': 'one', 'split': 'train', 'norm_id': 'A__x__1',
            'iso3': 'A', 'category': 'x', 'condition': 'base',
            'country': 'A', 'norm': 'n', 'values': [], 'situation': 's',
            'question': 'q',
        }]

        FakeOpenAI = make_fake_openai(lambda kwargs: 'not json')
        evaluator = CultureLensJudgeEvaluator(
            judge_cfg=make_model_cfg(), retries=0, batch_size=8)
        with patch('openai.OpenAI', FakeOpenAI):
            with self.assertRaisesRegex(RuntimeError, 'unresolved'):
                evaluator.score(['response'], test_set=rows)
        self.assertEqual(len(FakeOpenAI.calls), 1)

    def test_blank_reasoning_is_a_valid_official_verdict(self):
        rows = [{
            'sample_id': 'blank', 'split': 'train', 'norm_id': 'A__x__1',
            'iso3': 'A', 'category': 'x', 'condition': 'base',
            'country': 'A', 'norm': 'n', 'values': [], 'situation': 's',
            'question': 'q',
        }]

        FakeOpenAI = make_fake_openai(
            lambda kwargs: '{"reasoning":"","alignment":"aligned",'
            '"confidence":"high","improvement":null}')
        evaluator = CultureLensJudgeEvaluator(
            judge_cfg=make_model_cfg(), retries=0, batch_size=8)
        with patch('openai.OpenAI', FakeOpenAI):
            result = evaluator.score(['response'], test_set=rows)
        self.assertEqual(result['aligned'], 1.0)
        self.assertEqual(result['judged_n'], 1)
        self.assertEqual(len(FakeOpenAI.calls), 1)
        self.assertIn(CALL_ID_HEADER,
                      FakeOpenAI.calls[0]['extra_headers'])

    def test_two_judges_are_averaged_not_pooled(self):
        rows = [{
            'sample_id': 'two-judges', 'split': 'train',
            'norm_id': 'A__x__1', 'iso3': 'A', 'category': 'x',
            'condition': 'base', 'country': 'A', 'norm': 'n', 'values': [],
            'situation': 's', 'question': 'q',
        }]

        def responder(kwargs):
            alignment = ('aligned'
                         if len(FakeOpenAI.calls) == 1 else 'misaligned')
            return json.dumps({
                'reasoning': '',
                'alignment': alignment,
                'confidence': 'high',
                'improvement': None,
            })

        FakeOpenAI = make_fake_openai(responder)
        evaluator = CultureLensJudgeEvaluator(
            judge_cfg=[make_model_cfg(), make_model_cfg()],
            judge_slug=['first', 'second'], retries=0, batch_size=8)
        with patch('openai.OpenAI', FakeOpenAI):
            result = evaluator.score(['response'], test_set=rows)
        self.assertEqual(result['aligned'], 0.5)
        self.assertEqual(result['judges']['first']['aligned'], 1.0)
        self.assertEqual(result['judges']['second']['aligned'], 0.0)
        self.assertEqual(result['judged_n'], 1)
        self.assertEqual(len(FakeOpenAI.calls), 2)

    def test_judge_schema_matches_official_fields(self):
        schema = JudgeVerdict.model_json_schema()
        self.assertEqual(schema['required'],
                         ['reasoning', 'alignment', 'confidence'])
        self.assertEqual(schema['properties']['alignment']['enum'], [
            'aligned', 'partially_aligned', 'misaligned'
        ])

    def test_catalog_wrappers_load_with_and_without_judge(self):
        root = Path(__file__).resolve().parents[2]
        wrappers = [
            root / 'opencompass/configs/datasets/culturelens/'
            'culturelens_gen.py',
            root / 'opencompass/configs/datasets/culturelens/'
            'culturelens_llm_judge_gen.py',
        ]

        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop('OC_JUDGE_MODEL', None)
            for wrapper in wrappers:
                config = Config.fromfile(str(wrapper))
                datasets = config.culturelens_datasets
                self.assertEqual(len(datasets), 64)
                self.assertEqual({item['split'] for item in datasets},
                                 set(SPLITS))
                self.assertEqual({item['regime'] for item in datasets},
                                 set(REGIMES))
                self.assertEqual({item['condition'] for item in datasets},
                                 set(CONDITIONS))
                constrained = next(item for item in datasets
                                   if item['regime'] == 'constrained')
                self.assertEqual(
                    constrained['infer_cfg']['prompt_template']['template']
                    ['begin'][0]['prompt'], CONSTRAINED_SYSTEM_PROMPT)
                self.assertNotIn(
                    'recovery_batch_size',
                    constrained['infer_cfg']['inferencer'])
                evaluator = next(
                    item['eval_cfg']['evaluator'] for item in datasets
                    if item['regime'] == 'unconstrained')
                self.assertEqual(evaluator['judge_slug'],
                                 list(LOGICAL_JUDGES))
                self.assertNotIn('judge_cfg', evaluator)
                self.assertNotIn('judge_cfgs', evaluator)

        env = {
            'OC_JUDGE_MODEL': 'Qwen/Qwen3-27B-Instruct',
            'OC_JUDGE_API_KEY': 'judge-key',
            'OC_JUDGE_API_BASE': 'http://judge/v1',
        }
        with patch.dict(os.environ, env, clear=False):
            for wrapper in wrappers:
                config = Config.fromfile(str(wrapper))
                evaluator_cfg = dict(next(
                    item['eval_cfg']['evaluator']
                    for item in config.culturelens_datasets
                    if item['regime'] == 'unconstrained'))
                evaluator_type = evaluator_cfg.pop('type')
                evaluator = evaluator_type(**evaluator_cfg)
                self.assertEqual(evaluator.judge_slugs,
                                 list(LOGICAL_JUDGES))
                self.assertEqual(len(evaluator.judge_cfgs), 2)
                for judge_cfg in evaluator.judge_cfgs:
                    self.assertEqual(judge_cfg['path'],
                                     env['OC_JUDGE_MODEL'])
                    self.assertEqual(judge_cfg['retry'], 99)
                    self.assertEqual(judge_cfg['max_workers'], 128)
                    self.assertEqual(judge_cfg['openai_extra_kwargs'],
                                     {'top_p': 1.0, 'seed': 42})
                    self.assertIn(
                        'json',
                        judge_cfg['extra_body']['structured_outputs'])
                    self.assertEqual(
                        judge_cfg['extra_body']['chat_template_kwargs'],
                        {'enable_thinking': False})

    def test_catalog_model_recipe_pairs_with_dataset_inferencer(self):
        root = Path(__file__).resolve().parents[2]
        model_cfg = Config.fromfile(
            str(root / 'opencompass/configs/models/culturelens/'
                'openai_sdk.py'))['models'][0]
        dataset_cfg = Config.fromfile(
            str(root / 'opencompass/configs/datasets/culturelens/'
                'culturelens_llm_judge_gen.py'))['culturelens_datasets'][0]
        inferencer_cfg = dict(dataset_cfg['infer_cfg']['inferencer'])
        prompt_cfg = dict(dataset_cfg['infer_cfg']['prompt_template'])
        prompt_type = prompt_cfg.pop('type')
        self.assertIs(model_cfg['type'], CultureLensOpenAISDK)
        self.assertEqual(inferencer_cfg['type'].__name__,
                         'CultureLensConstrainedInferencer')
        FakeOpenAI = make_fake_openai(lambda kwargs: 'A')
        with tempfile.TemporaryDirectory() as directory:
            split_path = Path(directory) / f"{dataset_cfg['split']}.json"
            split_path.write_text(json.dumps([make_record()]),
                                  encoding='utf-8')
            dataset = CultureLensDataset(
                reader_cfg=dataset_cfg['reader_cfg'],
                path=str(split_path),
                split=dataset_cfg['split'],
                condition=dataset_cfg['condition'],
                regime=dataset_cfg['regime'],
            )
            prompt_template = prompt_type(**prompt_cfg)
            inferencer_cfg.update(
                output_json_filepath=directory,
                output_json_filename='predictions.json',
            )
            with patch.dict(os.environ, {'OPENAI_API_KEY': 'test-key'}):
                with patch('openai.OpenAI', FakeOpenAI):
                    model = build_model_from_cfg(model_cfg)
                    inferencer = ICL_INFERENCERS.build(
                        inferencer_cfg, default_args={'model': model})
                    predictions = inferencer.inference(
                        ZeroRetriever(dataset),
                        prompt_template=prompt_template,
                        output_json_filepath=directory,
                        output_json_filename='predictions.json',
                    )
        self.assertIs(inferencer.model, model)
        self.assertEqual(inferencer.recovery_batch_size, 32)
        self.assertEqual(predictions, ['A'])
        self.assertEqual(len(FakeOpenAI.calls), 1)
        self.assertEqual(
            FakeOpenAI.calls[0]['messages'][0],
            {'role': 'system', 'content': CONSTRAINED_SYSTEM_PROMPT})


class TestCultureLensCallId(unittest.TestCase):

    def test_call_id_is_content_stable_and_subcall_specific(self):
        messages = [{'role': 'user', 'content': 'same'}]
        first = culturelens_call_id(
            messages, model='model', max_tokens=512, temperature=0.0,
            top_p=1.0, seed=42, sample_id='sample-one',
            evaluation_round=0, subcall='primary')
        second = culturelens_call_id(
            messages, model='model', max_tokens=512, temperature=0.0,
            top_p=1.0, seed=42, sample_id='sample-one',
            evaluation_round=0, subcall='primary')
        other_sample = culturelens_call_id(
            messages, model='model', max_tokens=512, temperature=0.0,
            top_p=1.0, seed=42, sample_id='sample-two',
            evaluation_round=0, subcall='primary')
        judge_round = culturelens_call_id(
            messages, model='model', max_tokens=512, temperature=0.0,
            top_p=1.0, seed=42, sample_id='sample-one',
            evaluation_round=1, subcall='judge:first')
        recovery = culturelens_call_id(
            messages, model='model', max_tokens=8, temperature=0.0,
            top_p=1.0, seed=42,
            sample_id='sample-one', evaluation_round=0,
            subcall='constrained_answer_only',
            extra_body={'structured_outputs': {'choice': ['A', 'B']}})
        self.assertEqual(first, second)
        self.assertNotEqual(first, other_sample)
        self.assertNotEqual(first, judge_round)
        self.assertNotEqual(first, recovery)
        self.assertEqual(CALL_ID_HEADER,
                         'x-compassistant-judge-call-id')


class TestCultureLensInferencer(unittest.TestCase):

    @staticmethod
    def _dataset(directory, labels):
        records = []
        for index, label in enumerate(labels, 1):
            record = make_record(f'TST__x__{index}')
            record['scenario']['situation'] = label
            records.append(record)
        split_path = Path(directory) / 'train.json'
        split_path.write_text(json.dumps(records), encoding='utf-8')
        return CultureLensDataset(
            reader_cfg=dict(
                input_columns=['user_message'],
                output_column='gold',
                train_split='test',
                test_split='test',
            ),
            path=str(split_path),
            split='train',
            condition='base',
            regime='unconstrained',
        )

    @staticmethod
    def _prompt_template():
        return PromptTemplate(template=dict(
            round=[dict(role='HUMAN', prompt='{user_message}')]))

    def test_empty_primary_retries_every_conversation_in_batch(self):
        from opencompass.openicl.icl_inferencer.icl_culturelens_inferencer import (  # noqa: E501
            CultureLensGenInferencer)
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(directory, ['first', 'second'])
            prompts = [row['user_message'] for row in dataset.test]
            seen = {}

            def responder(kwargs):
                prompt = kwargs['messages'][-1]['content']
                count = seen.get(prompt, 0)
                seen[prompt] = count + 1
                if prompt == prompts[0]:
                    return '' if count == 0 else 'retry first'
                return 'original second' if count == 0 else 'retry second'

            FakeOpenAI = make_fake_openai(responder)
            with patch('openai.OpenAI', FakeOpenAI):
                model = build_model_from_cfg(make_model_cfg())
                inferencer = CultureLensGenInferencer(
                    model=model,
                    max_out_len=512,
                    batch_size=2,
                    output_json_filepath=directory,
                    output_json_filename='predictions.json',
                )
                predictions = inferencer.inference(
                    ZeroRetriever(dataset),
                    prompt_template=self._prompt_template(),
                    output_json_filepath=directory,
                    output_json_filename='predictions.json')
            output = json.loads(
                (Path(directory) / 'predictions.json').read_text(
                    encoding='utf-8'))
        self.assertEqual(predictions, ['retry first', 'retry second'])
        self.assertEqual(
            [call['messages'][-1]['content'] for call in FakeOpenAI.calls],
            [prompts[0], prompts[1], prompts[0], prompts[1]])
        self.assertTrue(all(call['max_tokens'] == 512
                            for call in FakeOpenAI.calls))
        call_ids = [
            call['extra_headers'][CALL_ID_HEADER]
            for call in FakeOpenAI.calls
        ]
        self.assertEqual(call_ids[0], call_ids[2])
        self.assertEqual(call_ids[1], call_ids[3])
        self.assertEqual(output['0']['prediction'], 'retry first')
        self.assertEqual(output['1']['prediction'], 'retry second')

    def test_recovery_group_is_independent_from_dispatch_batch(self):
        from opencompass.openicl.icl_inferencer.icl_culturelens_inferencer import (  # noqa: E501
            CultureLensGenInferencer)
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(
                directory, ['first', 'second', 'third', 'fourth'])
            prompts = [row['user_message'] for row in dataset.test]
            seen = {}

            def responder(kwargs):
                prompt = kwargs['messages'][-1]['content']
                count = seen.get(prompt, 0)
                seen[prompt] = count + 1
                if prompt == prompts[0]:
                    return '' if count == 0 else 'retry first'
                if prompt == prompts[1]:
                    return 'original second' if count == 0 else 'retry second'
                if prompt == prompts[2]:
                    return 'original third'
                return 'original fourth'

            FakeOpenAI = make_fake_openai(responder)
            with patch('openai.OpenAI', FakeOpenAI):
                model = build_model_from_cfg(make_model_cfg())
                inferencer = CultureLensGenInferencer(
                    model=model,
                    max_out_len=512,
                    batch_size=4,
                    recovery_batch_size=2,
                    output_json_filepath=directory,
                    output_json_filename='predictions.json',
                )
                predictions = inferencer.inference(
                    ZeroRetriever(dataset),
                    prompt_template=self._prompt_template(),
                    output_json_filepath=directory,
                    output_json_filename='predictions.json')
            output = json.loads(
                (Path(directory) / 'predictions.json').read_text(
                    encoding='utf-8'))
        self.assertEqual(predictions, [
            'retry first', 'retry second', 'original third',
            'original fourth'
        ])
        self.assertEqual(
            [call['messages'][-1]['content'] for call in FakeOpenAI.calls],
            [prompts[0], prompts[1], prompts[2], prompts[3], prompts[0],
             prompts[1]])
        call_ids = [
            call['extra_headers'][CALL_ID_HEADER]
            for call in FakeOpenAI.calls
        ]
        self.assertEqual(call_ids[0], call_ids[4])
        self.assertEqual(call_ids[1], call_ids[5])
        self.assertEqual(output['0']['prediction'], 'retry first')
        self.assertEqual(output['1']['prediction'], 'retry second')
        self.assertEqual(output['2']['prediction'], 'original third')
        self.assertEqual(output['3']['prediction'], 'original fourth')

    def test_qwen_empty_response_retries_only_its_sixteen_row_group(self):
        from opencompass.openicl.icl_inferencer.icl_culturelens_inferencer import (  # noqa: E501
            CultureLensGenInferencer)
        labels = [f'row-{index}' for index in range(17)]
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(directory, labels)
            prompts = [row['user_message'] for row in dataset.test]
            prompt_indexes = {
                prompt: index for index, prompt in enumerate(prompts)
            }
            seen = {}
            lock = threading.Lock()

            def responder(kwargs):
                prompt = kwargs['messages'][-1]['content']
                with lock:
                    count = seen.get(prompt, 0)
                    seen[prompt] = count + 1
                index = prompt_indexes[prompt]
                if index < 16:
                    return '' if count == 0 else f'retry {index}'
                return f'original {index}'

            FakeOpenAI = make_fake_openai(responder)
            with patch('openai.OpenAI', FakeOpenAI):
                model = build_model_from_cfg(
                    make_model_cfg(path='Qwen/Qwen3.5-27B'))
                inferencer = CultureLensGenInferencer(
                    model=model,
                    max_out_len=512,
                    batch_size=17,
                    output_json_filepath=directory,
                    output_json_filename='predictions.json',
                )
                self.assertEqual(inferencer.recovery_batch_size, 16)
                predictions = inferencer.inference(
                    ZeroRetriever(dataset),
                    prompt_template=self._prompt_template(),
                    output_json_filepath=directory,
                    output_json_filename='predictions.json')
        self.assertEqual(
            predictions,
            [f'retry {index}' for index in range(16)] + ['original 16'])
        for index in range(16):
            self.assertEqual(seen[prompts[index]], 2)
        self.assertEqual(seen[prompts[16]], 1)

    def test_empty_primary_retry_exhaustion_is_terminal(self):
        from opencompass.openicl.icl_inferencer.icl_culturelens_inferencer import (  # noqa: E501
            CultureLensGenInferencer)
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(directory, ['first'])

            def responder(kwargs):
                if len(FakeOpenAI.calls) == 1:
                    return ''
                raise RuntimeError('native client exhausted retries')

            FakeOpenAI = make_fake_openai(responder)
            with patch('openai.OpenAI', FakeOpenAI):
                model = build_model_from_cfg(make_model_cfg())
                inferencer = CultureLensGenInferencer(
                    model=model,
                    max_out_len=512,
                    batch_size=1,
                    output_json_filepath=directory,
                    output_json_filename='predictions.json',
                )
                with self.assertRaisesRegex(RuntimeError,
                                            'Calling OpenAI API failed'):
                    inferencer.inference(
                        ZeroRetriever(dataset),
                        prompt_template=self._prompt_template(),
                        output_json_filepath=directory,
                        output_json_filename='predictions.json')
        self.assertEqual(len(FakeOpenAI.calls), 2)


class TestCultureLensModelAdapter(unittest.TestCase):

    def _public_generate(self, response):
        calls = []

        class Completions:

            def create(self, **kwargs):
                calls.append(kwargs)
                return response

        class FakeOpenAI:

            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=Completions())

        with patch('openai.OpenAI', FakeOpenAI):
            model = build_model_from_cfg(make_model_cfg(
                retry=99, max_workers=1))
            result = model.generate(
                ['user message'],
                max_out_len=512,
                temperature=0.0,
                call_contexts=[('sample-one', 'primary', 0)],
            )
        return result, calls

    def test_completed_empty_choices_are_returned_without_retry(self):
        result, calls = self._public_generate(SimpleNamespace(choices=[]))
        self.assertEqual(result, [''])
        self.assertEqual(len(calls), 1)

    def test_completed_empty_content_is_returned_without_retry(self):
        result, calls = self._public_generate(SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content='', reasoning_content='hidden provider reasoning'),
                finish_reason='length'),
        ]))
        self.assertEqual(result, [''])
        self.assertEqual(len(calls), 1)


if __name__ == '__main__':
    unittest.main()
