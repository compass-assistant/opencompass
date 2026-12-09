"""Focused production tests for the auto-nesy-bench integration."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from opencompass.datasets.auto_nesy_bench import (
    AutoNesyBenchDataset,
    AutoNesyBenchEvaluator,
    AutoNesyBenchInferencer,
    build_auto_nesy_bench_records,
)
from opencompass.auto_nesy_bench_core.dimacs import verify_cnf
from opencompass.auto_nesy_bench_core.text_cleaning import strip_thinking
from opencompass.auto_nesy_bench_core.verification import serialize_verification
from opencompass.models.auto_nesy_bench import AutoNesyOpenAISDK
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


def _write_tiny_dataset(root: Path) -> Path:
    for subdir in ('inputs_detailed', 'inputs_non_detailed', 'targets'):
        (root / subdir).mkdir(parents=True, exist_ok=True)
    (root / 'inputs_detailed' / 'task-a.txt').write_text(
        'A is true.', encoding='utf-8')
    (root / 'inputs_non_detailed' / 'task-a.txt').write_text(
        'A.', encoding='utf-8')
    (root / 'targets' / 'task-a.py').write_text(
        "VARIABLE_NAMES = ['a']\n"
        "VARIABLE_DESCRIPTIONS = ['a is true']\n",
        encoding='utf-8',
    )
    (root / 'targets' / 'task-a.dimacs').write_text(
        'p cnf 1 1\n1 0\n', encoding='utf-8')
    return root


def _completion(content, reasoning_content=None, finish_reason='stop'):
    message = SimpleNamespace(content=content)
    if reasoning_content is not None:
        message.reasoning_content = reasoning_content
    return SimpleNamespace(choices=[
        SimpleNamespace(
            message=message,
            finish_reason=finish_reason,
        )
    ])


def _new_model(**overrides):
    kwargs = dict(
        path='gpt-4',
        key='test-key',
        openai_api_base='http://proxy.invalid/v1',
        tokenizer_path='gpt-4',
        max_seq_len=200000,
        temperature=0.7,
        query_per_second=100000,
        retry=99,
        max_workers=128,
    )
    kwargs.update(overrides)
    return AutoNesyOpenAISDK(**kwargs)


def test_loader_renders_frozen_prompt_and_variable_block(tmp_path):
    root = _write_tiny_dataset(tmp_path / 'data')
    records = build_auto_nesy_bench_records(root)

    template_path = (
        Path(__file__).parents[2]
        / 'opencompass' / 'auto_nesy_bench_core' / 'prompts'
        / 'auto_nesy_bench_dimacs.txt'
    )
    digest = hashlib.sha256(template_path.read_bytes()).hexdigest()
    assert digest == '6d17be3e3ff5f0cfa26370b779b0dda45bc0906fa53e6835312b8ca07c2811dc'

    assert len(records) == 1
    record = records[0]
    assert record['task_id'] == 'task-a'
    assert record['variable_names'] == ['a']
    assert '  1: a: a is true' in record['prompt']
    assert 'A is true.' in record['prompt']
    assert record['target_dimacs'] == 'p cnf 1 1\n1 0\n'


def test_prediction_path_with_mocked_openai_provider(tmp_path):
    root = _write_tiny_dataset(tmp_path / 'data')
    dataset = AutoNesyBenchDataset(
        path=str(root),
        detailed=True,
        cnf_format='dimacs',
        mode='zero-shot',
        reader_cfg=dict(input_columns=['prompt'], output_column=None),
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _completion('not a formula'),
        _completion('still not a formula'),
        _completion(
            '[[FIXED]]\n<cnf>\np cnf 1 1\n1 0\n</cnf>'
        ),
    ]
    with patch('openai.OpenAI', return_value=mock_client), \
            patch('opencompass.models.openai_api.httpx.Client'):
        model = _new_model(
            openai_extra_kwargs={'temperature': 0.7, 'top_p': 0.9},
        )
        inferencer = AutoNesyBenchInferencer(
            model=model,
            max_out_len=32768,
            budget=5,
            cnf_format='dimacs',
            batch_size=128,
        )
        inferencer.inference(
            ZeroRetriever(dataset),
            prompt_template=PromptTemplate(template='{prompt}'),
            output_json_filepath=str(tmp_path / 'predictions'),
            output_json_filename='pred.json',
        )

    first_call, second_call, third_call = (
        mock_client.chat.completions.create.call_args_list
    )
    first_query = first_call.kwargs
    second_query = second_call.kwargs
    third_query = third_call.kwargs
    assert first_query['max_tokens'] == 32768
    assert first_query['messages'] == [{
        'role': 'user',
        'content': dataset.test[0]['prompt'].strip(),
    }]
    assert '[ERRORS]' in second_query['messages'][0]['content']
    assert '[REQUIRED VARIABLE MAPPING]' in second_query['messages'][0]['content']
    assert first_query['extra_headers']['x-compassistant-judge-call-id'] != (
        second_query['extra_headers']['x-compassistant-judge-call-id'])
    assert second_query['messages'] == third_query['messages']
    assert second_query['extra_headers']['x-compassistant-judge-call-id'] != (
        third_query['extra_headers']['x-compassistant-judge-call-id'])
    assert model.retry == 99
    assert model.max_workers == 128

    prediction_payload = json.loads(
        (tmp_path / 'predictions' / 'pred.json').read_text(encoding='utf-8')
    )['0']
    assert prediction_payload['prediction'].endswith('</cnf>')
    assert prediction_payload['origin_prompt'] == dataset.test[0]['prompt']
    assert prediction_payload['correction_status_before'] == 'INVALID'
    assert prediction_payload['correction_status_after'] == 'OK'
    assert prediction_payload['correction_used'] == 'FIXED'
    assert prediction_payload['status_response'] == 'FIXED'
    assert prediction_payload['verification']['status'] == 'OK'
    assert prediction_payload['verification']['dimacs'] == 'p cnf 1 1\n1 0'

    pytest.importorskip('pysat')
    evaluator = AutoNesyBenchEvaluator(cnf_format='dimacs', mc_workers=0)
    result = evaluator.score(
        [prediction_payload['prediction']],
        dataset.test,
        correction_status_before=[prediction_payload['correction_status_before']],
        correction_status_after=[prediction_payload['correction_status_after']],
        correction_used=[prediction_payload['correction_used']],
        status_response=[prediction_payload['status_response']],
        initial_error=[prediction_payload['initial_error']],
        verification=[prediction_payload['verification']],
    )
    assert result['total'] == 1
    assert result['equal_rate'] == 1.0
    assert result['fixable_syntax_rate'] == 1.0
    assert result['sample_results'][0]['correct'] is True
    assert result['sample_results'][0]['score'] == 1.0


def test_model_uses_native_request_path_and_returns_content_only():
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [
        _completion('final answer', reasoning_content='hidden reasoning'),
        _completion(
            '', reasoning_content='reasoning only', finish_reason='tool_calls'
        ),
    ]
    with patch('openai.OpenAI', return_value=mock_client), \
            patch('opencompass.models.openai_api.httpx.Client'):
        model = _new_model()
        first = model.generate_from_template(
            ['first prompt'], max_out_len=32, call_ids=['call-1'])
        second = model.generate_from_template(
            ['second prompt'], max_out_len=32, call_ids=['call-2'])

    assert first == ['final answer']
    assert second == ['']
    calls = mock_client.chat.completions.create.call_args_list
    assert len(calls) == 2
    first_query = calls[0].kwargs
    second_query = calls[1].kwargs
    assert first_query['messages'] == [{
        'role': 'user',
        'content': 'first prompt',
    }]
    assert first_query['extra_headers']['x-compassistant-judge-call-id'] == 'call-1'
    assert second_query['extra_headers']['x-compassistant-judge-call-id'] == 'call-2'


def test_model_rejects_stop_completion_without_assistant_message():
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = SimpleNamespace(
        choices=[
            SimpleNamespace(message=None, finish_reason='stop')
        ]
    )

    with patch('openai.OpenAI', return_value=mock_client), \
            patch('opencompass.models.openai_api.httpx.Client'):
        model = _new_model(retry=1)
        with pytest.raises(RuntimeError, match='after retrying'):
            model.generate_from_template(
                ['prompt'], max_out_len=32, call_ids=['missing-message'])

    mock_client.chat.completions.create.assert_called_once()


def test_strip_thinking_preserves_text_before_intact_block():
    open_tag = chr(60) + 'think' + chr(62)
    close_tag = chr(60) + '/think' + chr(62)
    response = 'prefix ' + open_tag + 'hidden' + close_tag + ' suffix'
    assert strip_thinking(response) == 'prefix  suffix'


def test_reader_config_omits_test_range_for_full_scope(monkeypatch):
    from mmengine.config import Config

    config_path = (
        Path(__file__).parents[2] / 'opencompass' / 'configs' / 'datasets'
        / 'auto_nesy_bench' / 'auto_nesy_bench_gen.py'
    )
    monkeypatch.delenv('AUTO_NESY_BENCH_TEST_RANGE', raising=False)
    full_config = Config.fromfile(str(config_path))
    full_reader_cfg = full_config.auto_nesy_bench_datasets[0].reader_cfg
    assert 'test_range' not in full_reader_cfg

    monkeypatch.setenv('AUTO_NESY_BENCH_TEST_RANGE', '[:0] or [0,2]')
    subset_config = Config.fromfile(str(config_path))
    subset_reader_cfg = subset_config.auto_nesy_bench_datasets[0].reader_cfg
    assert subset_reader_cfg['test_range'] == '[:0] or [0,2]'


def test_inferencer_uses_configured_prompt_template(tmp_path):
    root = _write_tiny_dataset(tmp_path / 'data')
    dataset = AutoNesyBenchDataset(
        path=str(root),
        detailed=True,
        cnf_format='dimacs',
        mode='zero-shot',
        reader_cfg=dict(input_columns=['prompt'], output_column=None),
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _completion(
        '<cnf>\np cnf 1 1\n1 0\n</cnf>'
    )

    with patch('openai.OpenAI', return_value=mock_client), \
            patch('opencompass.models.openai_api.httpx.Client'):
        model = _new_model()
        inferencer = AutoNesyBenchInferencer(
            model=model, max_out_len=32, budget=5, cnf_format='dimacs',
            batch_size=1,
        )
        inferencer.inference(
            ZeroRetriever(dataset),
            prompt_template=PromptTemplate(template='PREFIX\n{prompt}'),
            output_json_filepath=str(tmp_path / 'predictions'),
            output_json_filename='pred.json',
        )

    expected = 'PREFIX\n' + dataset.test[0]['prompt']
    assert mock_client.chat.completions.create.call_args.kwargs['messages'] == [{
        'role': 'user',
        'content': expected.strip(),
    }]
    payload = json.loads(
        (tmp_path / 'predictions' / 'pred.json').read_text(encoding='utf-8')
    )['0']
    assert payload['origin_prompt'] == expected
    assert payload['verification']['status'] == 'OK'


def test_pysat_prediction_executes_once_across_inference_and_evaluation(tmp_path):
    pytest.importorskip('pysat')
    root = _write_tiny_dataset(tmp_path / 'data')
    dataset = AutoNesyBenchDataset(
        path=str(root),
        detailed=True,
        cnf_format='pysat',
        mode='zero-shot',
        reader_cfg=dict(input_columns=['prompt'], output_column=None),
    )
    counter = tmp_path / 'executions.txt'
    counter.write_text('0', encoding='utf-8')
    program = (
        'from pathlib import Path\n'
        f'counter = Path({str(counter)!r})\n'
        "counter.write_text(str(int(counter.read_text()) + 1))\n"
        "print('p cnf 1 1')\n"
        "print('1 0')\n"
    )
    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = _completion(
        f'<cnf>\n{program}</cnf>'
    )

    with patch('openai.OpenAI', return_value=mock_client), \
            patch('opencompass.models.openai_api.httpx.Client'):
        model = _new_model()
        inferencer = AutoNesyBenchInferencer(
            model=model, max_out_len=32, budget=5, cnf_format='pysat',
            batch_size=1,
        )
        inferencer.inference(
            ZeroRetriever(dataset),
            prompt_template=PromptTemplate(template='{prompt}'),
            output_json_filepath=str(tmp_path / 'predictions'),
            output_json_filename='pred.json',
        )

    payload = json.loads(
        (tmp_path / 'predictions' / 'pred.json').read_text(encoding='utf-8')
    )['0']
    assert payload['verification']['status'] == 'OK'
    assert payload['verification']['tseitin_converted'] is False
    assert counter.read_text(encoding='utf-8') == '1'

    evaluator = AutoNesyBenchEvaluator(cnf_format='pysat', mc_workers=0)
    result = evaluator.score(
        [payload['prediction']],
        dataset.test,
        correction_status_before=[payload['correction_status_before']],
        correction_status_after=[payload['correction_status_after']],
        correction_used=[payload['correction_used']],
        status_response=[payload['status_response']],
        initial_error=[payload['initial_error']],
        verification=[payload['verification']],
    )

    assert counter.read_text(encoding='utf-8') == '1'
    assert result['sample_results'][0]['correct'] is True
    assert mock_client.chat.completions.create.call_count == 1


def test_evaluator_keeps_per_sample_initial_error():
    pytest.importorskip('pysat')
    test_set = [
        {
            'task_id': 'task-a',
            'variable_names': ['a'],
            'primary_num_vars': 1,
            'target_dimacs': 'p cnf 1 1\n1 0\n',
        },
        {
            'task_id': 'task-b',
            'variable_names': ['b'],
            'primary_num_vars': 1,
            'target_dimacs': 'p cnf 1 1\n1 0\n',
        },
    ]
    predictions = [
        '<cnf>\np cnf 1 1\n1 0\n</cnf>',
        '<cnf>\np cnf 1 1\n-1 0\n</cnf>',
    ]
    verification = [
        serialize_verification(
            verify_cnf(prediction, True, primary_num_vars=1)
        )
        for prediction in predictions
    ]
    evaluator = AutoNesyBenchEvaluator(cnf_format='dimacs', mc_workers=0)
    result = evaluator.score(
        predictions,
        test_set,
        correction_status_before=['INVALID', 'INVALID'],
        correction_status_after=['OK', 'OK'],
        correction_used=['FIXED', 'FIXED'],
        status_response=['FIXED', 'FIXED'],
        initial_error=['first diagnostic', 'second diagnostic'],
        verification=verification,
    )

    assert [
        item['initial_error'] for item in result['sample_results']
    ] == ['first diagnostic', 'second diagnostic']

    with pytest.raises(ValueError, match='verification snapshots are required'):
        evaluator.score(predictions[:1], test_set[:1])


def test_dataset_config_allows_long_model_count_harvest():
    from opencompass.configs.datasets.auto_nesy_bench.auto_nesy_bench_gen import (
        auto_nesy_bench_eval_cfg,
    )

    evaluator_cfg = auto_nesy_bench_eval_cfg['evaluator']
    assert evaluator_cfg['mc_harvest_timeout'] == 3600
