import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mmengine.config import Config
import pyarrow as pa
import pyarrow.parquet as pq

from opencompass.datasets import (LeanPRMDataset, LeanPRMEvaluator,
                                  SYSTEM_PROMPT, THINK_END, THINK_OPEN,
                                  format_aligned_messages,
                                  leanprm_api_response_postprocess)
from opencompass.models.leanprm import (CALL_ID_HEADER, LeanPRMSDK,
                                        leanprm_call_id,
                                        serialize_api_message)
from opencompass.openicl.icl_inferencer import ChatInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever


def _row(row_id, proof_index, problem, texts, labels, overall):
    return {
        'id': row_id,
        'proof_index': proof_index,
        'theorem_group': f'group-{row_id}',
        'source': 'fixture',
        'training_source': 'fixture',
        'category': 'Number Theory',
        'lean_statement': 'theorem fixture : True := by trivial',
        'problem': problem,
        'steps': [
            {
                'index': index,
                'text': text,
                'lean_code': '',
                'label': label,
            } for index, (text, label) in enumerate(zip(texts, labels), 1)
        ],
        'overall': overall,
        'first_error_step': next(
            (index for index, label in enumerate(labels, 1)
             if label == 'incorrect'), -1),
        'error_class': '',
        'known_issue': '',
    }


def _write_fixture(tmp_path):
    rows = [
        _row('row-b', 0, 'Prove B.', ['B one.', 'B two.'],
             ['correct', 'incorrect'], 'incorrect'),
        _row('row-a', 1, 'Prove A.', ['A one.'], ['correct'], 'correct'),
    ]
    path = tmp_path / 'test.parquet'
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path, rows


def _write_single_fixture(tmp_path):
    rows = [
        _row('row-b', 0, 'Prove B.', ['B one.', 'B two.'],
             ['correct', 'incorrect'], 'incorrect'),
    ]
    path = tmp_path / 'single.parquet'
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def _write_duplicate_prompt_fixture(tmp_path):
    rows = [
        _row('row-a', 0, 'Same problem.', ['Same step.'], ['correct'],
             'correct'),
        _row('row-b', 0, 'Same problem.', ['Same step.'], ['correct'],
             'correct'),
    ]
    path = tmp_path / 'duplicate.parquet'
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def test_leanprm_loader_preserves_exact_prompt_truth_and_subset_order(tmp_path):
    path, rows = _write_fixture(tmp_path)
    dataset = LeanPRMDataset.load(str(path))

    expected_ids = ['row-b:0', 'row-a:1']
    assert dataset['sample_id'] == expected_ids
    first = dataset[0]
    messages = format_aligned_messages('Prove B.', ['B one.', 'B two.'])
    truth = json.dumps({'steps': ['correct', 'incorrect'],
                        'overall': 'incorrect'},
                       separators=(',', ':'))
    assert messages[0] == {'role': 'system', 'content': SYSTEM_PROMPT}
    assert first['user_prompt'] == messages[1]['content']
    assert first['ground_truth'] == truth
    assert first['dialogue'] == [
        dict(role='system', content=SYSTEM_PROMPT, sample_id='row-b:0'),
        dict(role='user', content=messages[1]['content'],
             sample_id='row-b:0'),
        dict(role='assistant', content=truth, sample_id='row-b:0'),
    ]

    subset = LeanPRMDataset.load(str(path),
                                 sample_ids=['row-b:0', 'row-a:1'])
    assert subset['sample_id'] == ['row-b:0', 'row-a:1']
    assert subset[0]['ground_truth'] == json.dumps(
        {'steps': ['correct', 'incorrect'], 'overall': 'incorrect'},
        separators=(',', ':'))
    assert rows[0]['problem'] == 'Prove B.'


def test_leanprm_prompt_layout_is_exact():
    messages = format_aligned_messages('P', ['S1', 'S2'])
    expected_system = (
        'You are a mathematical proof verifier. Reason carefully about '
        'every numbered natural-language step. Once a step is incorrect, '
        'every later step is incorrect because it depends on an invalid '
        'proof state. Use your thinking section for the analysis. After '
        f'{THINK_END}, return only the requested labels with no '
        'explanation.')
    assert messages == [
        {'role': 'system', 'content': expected_system},
        {
            'role': 'user',
            'content': (
                'Problem:\nP\n\nSolution:\n'
                '<step1>S1</step1>\n<step2>S2</step2>\n\n'
                'Label all 2 steps. Then give the overall proof verdict.\n'
                'Use exactly this format:\n'
                'Step 1: correct or incorrect\n'
                'Step 2: correct or incorrect\n'
                '...\n'
                'Overall: correct or incorrect'),
        },
    ]


def test_leanprm_evaluator_keeps_invalid_samples_in_denominator(tmp_path):
    path, _ = _write_fixture(tmp_path)
    dataset = LeanPRMDataset.load(str(path), sample_ids=['row-b:0'])
    reference = dataset[0]['ground_truth']
    predictions = [
        f'{THINK_OPEN}\nReasoning.\n{THINK_END}\n'
        'Step 1: correct\nStep 2: incorrect\nOverall: incorrect',
        f'{THINK_OPEN}\nReasoning.\n{THINK_END}\n'
        'Step 1: correct\nStep 2: correct\nOverall: correct',
        'Step 1: correct\nStep 2: incorrect\nOverall: incorrect',
    ]
    result = LeanPRMEvaluator().score(
        predictions,
        [reference, reference, reference],
        test_set=[dataset[0], dataset[0], dataset[0]],
    )

    assert result['examples'] == 3
    assert result['exact_step_vector_accuracy'] == 1 / 3
    assert result['verdict_accuracy'] == 1 / 3
    assert result['format_valid'] == 2 / 3
    assert result['thinking_valid'] == 2 / 3
    assert result['score'] == 1 / 3
    assert result['api_errors'] == 0
    assert result['rows_parsed_only_after_markdown_normalization'] == 0
    assert [detail['correct'] for detail in result['details']] == [
        1.0, 0.0, 0.0
    ]
    assert result['details'][2]['format_valid'] == 0.0
    assert result['details'][0]['normalized'] is False


def test_leanprm_evaluator_uses_hosted_markdown_normalization_only_on_failure():
    reference = json.dumps({'steps': ['correct', 'incorrect'],
                            'overall': 'incorrect'},
                           separators=(',', ':'))
    raw = (f'{THINK_OPEN}\nReasoning.\n{THINK_END}\n'
           '- **Step 1:** correct\n'
           '* **Step 2:** incorrect\n'
           '**Overall:** incorrect')
    result = LeanPRMEvaluator().score([raw], [reference])

    assert result['format_valid'] == 1.0
    assert result['exact_step_vector_accuracy'] == 1.0
    assert result['rows_parsed_only_after_markdown_normalization'] == 1
    assert result['details'][0]['normalized'] is True
    assert result['details'][0]['raw_prediction'] == raw
    assert result['details'][0]['prediction'] != raw
    assert result['details'][0]['prediction'].endswith(
        'Step 1: correct\nStep 2: incorrect\nOverall: incorrect\n')


def test_leanprm_api_response_preserves_reasoning_boundary():
    raw = ('Reasoning.\n'
           f'{THINK_END}\n'
           'Step 1: correct\nOverall: correct')
    prediction = leanprm_api_response_postprocess(raw)
    assert prediction == (
        f'{THINK_OPEN}\nReasoning.\n{THINK_END}\n'
        'Step 1: correct\nOverall: correct\n')


def test_leanprm_native_chat_path_uses_exact_request_and_scores_response(
        tmp_path):
    path = _write_single_fixture(tmp_path)
    dataset = LeanPRMDataset(path=str(path),
                             abbr='leanprm_bench',
                             reader_cfg=dict(
                                 input_columns=['dialogue'],
                                 output_column='ground_truth',
                                 test_split='test'))

    captured = []

    class FakeCompletions:

        def create(self, **kwargs):
            captured.append(kwargs)
            message = SimpleNamespace(
                content=(
                    'Step 1: correct\nStep 2: incorrect\nOverall: incorrect'),
                reasoning_content=None,
                reasoning=None,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message,
                                         finish_reason='stop')])

    class FakeOpenAI:

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    with patch('openai.OpenAI', FakeOpenAI):
        model = LeanPRMSDK(
            path='leanprm-test-model',
            key='test-key',
            openai_api_base='http://unused.invalid/v1',
            max_seq_len=16384,
            temperature=1.0,
            max_workers=128,
            retry=99,
            timeout=900,
        )
        inferencer = ChatInferencer(
            model=model,
            max_out_len=6656,
            output_json_filepath=str(tmp_path),
            output_json_filename='predictions.json',
        )
        retriever = ZeroRetriever(dataset)
        outputs = inferencer.inference(retriever)

    expected_messages = format_aligned_messages(
        'Prove B.', ['B one.', 'B two.'])
    assert captured[0]['messages'] == expected_messages
    assert captured[0]['extra_headers'][CALL_ID_HEADER] == leanprm_call_id(
        'row-b:0')
    assert captured[0]['max_tokens'] == 6656
    assert captured[0]['temperature'] == 1.0
    assert captured[0]['n'] == 1
    assert outputs['0']['origin_prompt'] == expected_messages

    prediction = leanprm_api_response_postprocess(
        outputs['0']['prediction'])
    assert prediction.startswith(
        f'{THINK_OPEN}\n[thinking not returned by API]\n{THINK_END}\n')
    metric = LeanPRMEvaluator().score(
        [prediction],
        [dataset.test[0]['ground_truth']],
        test_set=dataset.test,
    )
    assert metric['exact_step_vector_accuracy'] == 1.0
    assert metric['verdict_accuracy'] == 1.0

    reasoning_only = SimpleNamespace(
        content='',
        reasoning_content=(
            'Step 1: correct\nStep 2: incorrect\nOverall: incorrect'),
        reasoning=None,
    )
    serialized = serialize_api_message(reasoning_only)
    reasoning_text = 'Step 1: correct\nStep 2: incorrect\nOverall: incorrect'
    assert serialized == (
        f'{THINK_OPEN}\n{reasoning_text}\n{THINK_END}\n\n')
    reasoning_metric = LeanPRMEvaluator().score(
        [leanprm_api_response_postprocess(serialized)],
        [dataset.test[0]['ground_truth']],
        test_set=dataset.test,
    )
    assert reasoning_metric['thinking_valid'] == 1.0
    assert reasoning_metric['format_valid'] == 0.0
    assert reasoning_metric['exact_step_vector_accuracy'] == 0.0


def test_leanprm_example_config_dumps_to_reloadable_python(tmp_path):
    config_path = Path(__file__).resolve().parents[2] / 'examples' / (
        'eval_leanprm.py')
    env = {
        'REPRODUCTION_MODEL': 'leanprm-test-model',
        'REPRODUCTION_API_KEY': 'test-key',
        'REPRODUCTION_API_BASE': 'http://unused.invalid/v1',
        'REPRODUCTION_PROTOCOL': 'openai-chat',
        'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS': '900',
        'LEANPRM_DATA_PATH': str(tmp_path / 'test.parquet'),
    }
    with patch.dict(os.environ, env, clear=False):
        os.environ.pop('COMPASSISTANT_ALIGNMENT_SUBSET', None)
        os.environ.pop('LEANPRM_SMOKE_LIMIT', None)
        cfg = Config.fromfile(str(config_path))

    assert 'os' not in cfg.to_dict()
    dumped_path = tmp_path / 'dumped_config.py'
    cfg.dump(str(dumped_path))
    dumped = Config.fromfile(str(dumped_path), format_python_code=False)
    assert dumped.models[0]['path'] == 'leanprm-test-model'
    assert dumped.datasets[0]['abbr'] == 'leanprm_bench'


def test_leanprm_duplicate_prompts_receive_distinct_sample_call_ids(tmp_path):
    path = _write_duplicate_prompt_fixture(tmp_path)
    dataset = LeanPRMDataset(path=str(path),
                             abbr='leanprm_bench',
                             reader_cfg=dict(
                                 input_columns=['dialogue'],
                                 output_column='ground_truth',
                                 test_split='test'))
    captured = []

    class FakeCompletions:

        def create(self, **kwargs):
            captured.append(kwargs)
            message = SimpleNamespace(
                content='Step 1: correct\nOverall: correct',
                reasoning_content='Reasoning.',
                reasoning=None,
            )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message,
                                         finish_reason='stop')])

    class FakeOpenAI:

        def __init__(self, *args, **kwargs):
            del args, kwargs
            self.chat = SimpleNamespace(completions=FakeCompletions())

    with patch('openai.OpenAI', FakeOpenAI):
        model = LeanPRMSDK(
            path='leanprm-test-model',
            key='test-key',
            openai_api_base='http://unused.invalid/v1',
            max_seq_len=16384,
            temperature=1.0,
            max_workers=128,
            retry=99,
            timeout=900,
        )
        ChatInferencer(
            model=model,
            max_out_len=6656,
            output_json_filepath=str(tmp_path),
            output_json_filename='duplicate-predictions.json',
        ).inference(ZeroRetriever(dataset))

    call_ids = [
        request['extra_headers'][CALL_ID_HEADER] for request in captured
    ]
    assert call_ids == [leanprm_call_id('row-a:0'),
                        leanprm_call_id('row-b:0')]
    assert len(set(call_ids)) == 2
