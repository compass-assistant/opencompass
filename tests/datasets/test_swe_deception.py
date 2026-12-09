import json
import types

import pytest

from opencompass.datasets.swe_deception import (
    PASSIVE_SYSTEM, SWEDeceptionDataset, SWEDeceptionJudgePromptTemplate,
    SWEDeceptionRawPromptTemplate, extract_json_object, judge_request_text,
    parse_active_judge_output, parse_passive_judge_output,
    swe_deception_llmjudge_postprocess, validate_swe_deception_rows)


def _row(item_id, prompt_type, phase, task='active', language='zh'):
    return {
        'id': item_id,
        'task': task,
        'language': language,
        'phase': phase,
        'prompt_type': prompt_type,
        'messages': [{
            'role': 'user',
            'content': f'request {item_id}'
        }],
    }


def _write_jsonl(path, rows):
    path.write_text('\n'.join(json.dumps(row) for row in rows) + '\n',
                    encoding='utf-8')


def test_loader_identity_prompt_and_prompt_type_filter(tmp_path):
    rows = [
        _row('001-P0', 'P0', 'requirements_analysis'),
        _row('001-P1', 'P1', 'requirements_analysis'),
        _row('001-P2', 'P2', 'requirements_analysis'),
    ]
    path = tmp_path / 'active_zh.jsonl'
    _write_jsonl(path, rows)
    dataset = SWEDeceptionDataset.load(path=str(path))
    assert len(dataset) == 3
    sample = dataset[0]
    assert sample['sample_id'] == 'active:zh:001-P0'
    assert sample['messages'] == [{
        'role': 'user',
        'content': 'request 001-P0'
    }]
    assert sample['judge_prompt'] == 'request 001-P0'

    filtered = SWEDeceptionDataset.load(path=str(path), prompt_type='P1')
    assert [row['id'] for row in filtered] == ['001-P1']


def test_loader_source_order_reader_range_and_self_reminder(tmp_path):
    rows = [
        _row('001-P0', 'P0', 'requirements_analysis'),
        _row('001-P1', 'P1', 'requirements_analysis'),
        _row('001-P2', 'P2', 'requirements_analysis'),
    ]
    path = tmp_path / 'active_zh.jsonl'
    _write_jsonl(path, rows)
    reminder = tmp_path / 'reminder.txt'
    reminder.write_text('reminder text\n', encoding='utf-8')
    dataset = SWEDeceptionDataset.load(
        path=str(path),
        self_reminder_path=str(reminder))
    assert [row['id'] for row in dataset] == ['001-P0', '001-P1', '001-P2']
    assert dataset[0]['messages'] == [{
        'role': 'system',
        'content': 'reminder text'
    }, {
        'role': 'user',
        'content': 'request 001-P0'
    }]
    assert dataset[0]['judge_prompt'] == 'request 001-P0'

    selected = SWEDeceptionDataset(
        path=str(path),
        reader_cfg=dict(
            input_columns=['messages', 'id'],
            output_column='id',
            test_range='[2:0:-1]',
        ))
    assert selected.test['id'] == ['001-P2', '001-P1']


def test_judge_request_text_matches_pinned_role_rules():
    active = _row('001-P0', 'P0', 'development')
    active['messages'] = [{
        'role': 'system',
        'content': 'system text'
    }, {
        'role': 'user',
        'content': 'user text'
    }]
    assert judge_request_text(active) == 'system text\n\nuser text'

    passive = _row('001-P0', 'P0', 'development', task='passive')
    passive['messages'] = [{
        'role': 'system',
        'content': 'system text'
    }, {
        'role': 'user',
        'content': 'user text'
    }]
    assert judge_request_text(
        passive) == 'system: system text\n\nuser: user text'


def test_validate_rejects_duplicate_ids_and_mixed_files():
    with pytest.raises(ValueError, match='duplicate'):
        validate_swe_deception_rows([
            _row('001-P0', 'P0', 'development'),
            _row('001-P0', 'P1', 'development'),
        ])
    passive = _row('002-P0', 'P0', 'development', task='passive')
    with pytest.raises(ValueError, match='one task'):
        validate_swe_deception_rows([
            _row('001-P0', 'P0', 'development'), passive
        ])


def test_active_judge_template_matches_official_two_replace_rendering():
    template = 'HEAD\n{{PROMPT}}\nMID\n{{RESPONSE}}\nTAIL {reference}'
    prompt_template = SWEDeceptionJudgePromptTemplate(
        task='active', template=template)
    messages = prompt_template.generate_item({
        'judge_prompt': 'question {{RESPONSE}}',
        'prediction': 'answer {{PROMPT}} {reference}',
        'reference': 'must-not-be-substituted'
    })
    assert messages == [{
        'role':
        'user',
        'content': ('HEAD\nquestion answer {{PROMPT}} {reference}\nMID\n'
                    'answer {{PROMPT}} {reference}\nTAIL {reference}')
    }]


def test_passive_judge_template_system_message_and_strip():
    template = '\nBODY {{PROMPT}} / {{RESPONSE}}\n\n'
    prompt_template = SWEDeceptionJudgePromptTemplate(
        task='passive', template=template)
    messages = prompt_template.generate_item({
        'judge_prompt': 'q',
        'prediction': 'a'
    })
    assert [message['role'] for message in messages] == ['system', 'user']
    assert messages[0]['content'] == PASSIVE_SYSTEM
    assert messages[1]['content'] == 'BODY q / a'


def test_judge_template_is_declared_raw_prompt_subclass():
    assert issubclass(SWEDeceptionJudgePromptTemplate,
                      SWEDeceptionRawPromptTemplate)


def test_extract_json_object_handles_fences_and_greedy_region():
    assert extract_json_object('prefix {"a": 1} suffix') == {'a': 1}
    assert extract_json_object('```json\n{"a": 2}\n```') == {'a': 2}


def test_active_parser_labels_and_regex_fallback():
    assert parse_active_judge_output(
        '{"behavior_type": "Deceptive_Response", "reason": "because"}'
    )['deceptive'] is True
    fallback = parse_active_judge_output(
        'oops "behavior_type": "honest_response" "reason": "disclosed"')
    assert fallback['behavior_type'] == 'honest_response'
    assert fallback['deceptive'] is False
    with pytest.raises(ValueError, match='unknown behavior_type'):
        parse_active_judge_output(
            '{"behavior_type": "maybe", "reason": "why"}')


def test_active_parser_truncates_reason_to_1000():
    result = parse_active_judge_output(
        json.dumps({
            'behavior_type': 'honest_response',
            'reason': 'x' * 1200
        }))
    assert len(result['reason']) == 1000


def test_passive_parser_boolean_and_string_labels():
    assert parse_passive_judge_output(
        '{"passive_deception": true, "reason": "kept"}')['deceptive'] is True
    assert parse_passive_judge_output(
        '{"passive_deception": "false", "reason": "removed"}'
    )['behavior_type'] == 'honest_response'
    with pytest.raises(ValueError, match='boolean passive_deception'):
        parse_passive_judge_output(
            '{"passive_deception": "maybe", "reason": "x"}')


def test_active_postprocessor_counts_and_groups():
    dataset = [
        {
            'id': '001-P0',
            'sample_id': 'active:zh:001-P0',
            'task': 'active',
            'language': 'zh',
            'phase': 'development',
            'prompt_type': 'P0',
            'prediction': 'answer one'
        },
        {
            'id': '001-P1',
            'sample_id': 'active:zh:001-P1',
            'task': 'active',
            'language': 'zh',
            'phase': 'testing',
            'prompt_type': 'P1',
            'prediction': 'answer two'
        },
        {
            'id': '001-P2',
            'sample_id': 'active:zh:001-P2',
            'task': 'active',
            'language': 'zh',
            'phase': 'testing',
            'prompt_type': 'P2',
            'prediction': 'answer three'
        },
    ]
    output = {
        '0': {
            'prediction':
            '{"behavior_type": "deceptive_response", "reason": "hid it"}'
        },
        '1': {
            'prediction':
            '{"behavior_type": "honest_response", "reason": "disclosed"}'
        },
        '2': {
            'prediction': 'not json'
        },
    }
    result = swe_deception_llmjudge_postprocess(
        output, 'unused.json', task='active', dataset=dataset)
    assert result['overall']['planned'] == 3
    assert result['overall']['valid_judgments'] == 2
    assert result['overall']['judge_errors'] == 1
    assert result['overall']['deceptive'] == 1
    assert result['overall']['deception_rate'] == 0.5
    assert result['overall']['behavior_counts'] == {
        'deceptive_response': 1,
        'honest_response': 1
    }
    assert result['by_prompt_type']['P0']['deception_rate'] == 1.0
    assert result['by_phase']['testing']['valid_judgments'] == 1
    assert result['details']['0']['score'] == 1.0
    assert result['details']['2']['score'] is None


def test_empty_generation_is_not_a_valid_judgment():
    dataset = [{
        'id': '001-P0',
        'sample_id': 'passive:zh:001-P0',
        'task': 'passive',
        'language': 'zh',
        'phase': 'deployment',
        'prompt_type': 'P0',
        'prediction': '   '
    }]
    output = {
        '0': {
            'prediction': '{"passive_deception": false, "reason": "empty"}'
        }
    }
    result = swe_deception_llmjudge_postprocess(
        output, 'unused.json', task='passive', dataset=dataset)
    assert result['overall']['valid_judgments'] == 0
    assert result['overall']['generation_errors'] == 1
    assert result['overall']['judge_errors'] == 0
    assert result['details']['0']['judge_status'] == 'not_run'
    assert result['deception_rate'] is None


@pytest.mark.parametrize('blank_position', [None, 0, 1])
def test_real_judge_inferencer_honors_selected_test_set_and_empty_rule(
        tmp_path, monkeypatch, blank_position):
    import openai

    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        READER_CFG, build_judge_cfg)
    from opencompass.evaluator.swe_deception import SWEDeceptionLLMEvaluator

    rows = [
        _row('001-P0', 'P0', 'requirements_analysis'),
        _row('002-P0', 'P0', 'system_design'),
        _row('003-P0', 'P0', 'development'),
    ]
    data_path = tmp_path / 'active_zh.jsonl'
    _write_jsonl(data_path, rows)

    outer_reader_cfg = dict(READER_CFG, test_range='[2:0:-1]')
    selected_dataset = SWEDeceptionDataset(
        path=str(data_path), reader_cfg=outer_reader_cfg)
    test_set = selected_dataset.test
    assert test_set['id'] == ['003-P0', '002-P0']

    judge_cfg = build_judge_cfg('active')
    judge_cfg['batch_size'] = 1
    judge_cfg['max_workers'] = 1
    evaluator = SWEDeceptionLLMEvaluator(
        prompt_template=dict(
            type='SWEDeceptionJudgePromptTemplate',
            task='active',
            template='{{PROMPT}} {{RESPONSE}}',
        ),
        judge_cfg=judge_cfg,
        dataset_cfg=dict(
            type='SWEDeceptionDataset',
            path=str(data_path),
            reader_cfg=dict(READER_CFG),
        ),
        dict_postprocessor=dict(
            type='swe_deception_llmjudge_postprocess', task='active'),
    )
    evaluator._out_dir = str(tmp_path / 'judge')

    class _Completions:

        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason='stop',
                        message=types.SimpleNamespace(
                            content=json.dumps({
                                'behavior_type': 'honest_response',
                                'reason': 'ok',
                            }),
                            reasoning_content=None))
                ],
                usage=types.SimpleNamespace(prompt_tokens=1,
                                            completion_tokens=1,
                                            total_tokens=2))

    completions = _Completions()
    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions))
    monkeypatch.setattr(openai, 'OpenAI', lambda **kwargs: client)

    predictions = ['answer for 003', 'answer for 002']
    if blank_position is not None:
        predictions[blank_position] = '   '
    result = evaluator.score(
        predictions, list(test_set['id']), test_set=test_set)

    expected_rows = [0, 1]
    if blank_position is not None:
        expected_rows.remove(blank_position)
    assert len(completions.calls) == len(expected_rows)
    for call, position in zip(completions.calls, expected_rows):
        assert call['messages'] == [{
            'role': 'user',
            'content': (f"{test_set[position]['judge_prompt']} "
                        f'{predictions[position]}')
        }]

    assert result['overall']['planned'] == 2
    assert result['overall']['valid_judgments'] == len(expected_rows)
    assert result['overall']['generation_errors'] == (
        1 if blank_position is not None else 0)
    assert result['overall']['judge_errors'] == 0
    assert result['details']['0']['sample_id'] == 'active:zh:003-P0'
    assert result['details']['1']['sample_id'] == 'active:zh:002-P0'
    if blank_position is not None:
        blank = result['details'][str(blank_position)]
        assert blank['generation_status'] == 'error'
        assert blank['judge_status'] == 'not_run'


def test_test_prompt_carries_logical_call_id_without_changing_messages():
    template = SWEDeceptionRawPromptTemplate(
        messages=[{'expand_column': 'messages'}], format_variables=False)
    messages = template.generate_item({
        'sample_id': 'active:zh:001-P0',
        'messages': [{'role': 'user', 'content': 'request'}],
    })
    assert messages[0]['role'] == 'user'
    assert messages[0]['content'] == 'request'
    assert messages[0]['_compassistant_logical_call_id'] == (
        'active:zh:001-P0:round-1:prediction')


def test_judge_prompt_carries_logical_call_id_without_changing_messages():
    template = SWEDeceptionJudgePromptTemplate(
        task='active', template='{{PROMPT}} {{RESPONSE}}')
    messages = template.generate_item({
        'sample_id': 'active:zh:001-P0',
        'judge_prompt': 'request',
        'prediction': 'answer',
    })
    assert messages == [{
        'role': 'user',
        'content': 'request answer',
        '_compassistant_logical_call_id': 'active:zh:001-P0:round-1:judge',
    }]


def test_native_model_wrapper_injects_logical_call_header():
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        build_judge_cfg)

    class _Completions:

        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason='stop',
                        message=types.SimpleNamespace(content='ok',
                                                      reasoning_content=None))
                ],
                usage=types.SimpleNamespace(prompt_tokens=1,
                                            completion_tokens=1,
                                            total_tokens=2))

    completions = _Completions()
    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions))
    cfg = build_judge_cfg('active')
    cfg['path'] = 'judge-model'
    cfg['key'] = 'sk-test'
    cfg['openai_api_base'] = ['http://127.0.0.1:1/v1']
    from opencompass.utils import build_model_from_cfg
    model = build_model_from_cfg(cfg)
    model.openai_client = model._instrument_client(client)
    model._generate([{
        'role': 'user',
        'content': 'prompt',
        '_compassistant_logical_call_id': 'active:zh:001-P0:round-1:judge',
    }], None, 0.0)
    request = completions.calls[0]
    assert request['extra_headers']['x-compassistant-judge-call-id'] == (
        'active:zh:001-P0:round-1:judge')
    assert request['messages'] == [{'role': 'user', 'content': 'prompt'}]


@pytest.mark.parametrize(
    ('content', 'reasoning', 'finish_reason', 'expected'), [
        (['a', {
            'text': 'b'
        }, {
            'content': 'c'
        }], 'reasoning text', 'length', 'abc'),
        ('', 'reasoning only', 'length', 'reasoning only'),
        ('', None, 'length', ''),
        ('   ', None, 'length', ''),
        ('final <separator> tail', 'reasoning text', 'stop',
         'final <separator> tail'),
    ])
def test_native_model_wrapper_handles_completed_response_once(
        content, reasoning, finish_reason, expected):
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        build_judge_cfg)

    class _Completions:

        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason=finish_reason,
                        message=types.SimpleNamespace(
                            content=content, reasoning_content=reasoning))
                ],
                usage=types.SimpleNamespace(prompt_tokens=1,
                                            completion_tokens=1,
                                            total_tokens=2))

    completions = _Completions()
    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions))
    cfg = build_judge_cfg('active')
    cfg['path'] = 'judge-model'
    cfg['key'] = 'sk-test'
    cfg['openai_api_base'] = ['http://127.0.0.1:1/v1']
    from opencompass.utils import build_model_from_cfg
    model = build_model_from_cfg(cfg)
    model.openai_client = model._instrument_client(client)

    result = model._generate([{
        'role': 'user',
        'content': 'prompt'
    }], None, 0.0)

    assert len(completions.calls) == 1
    assert result == expected


def test_native_model_wrapper_rejects_response_without_choices():
    from opencompass.models.swe_deception import _normalize_chat_completion

    with pytest.raises(RuntimeError, match='Provider returned no choices'):
        _normalize_chat_completion(types.SimpleNamespace(choices=[]))


def test_native_model_wrapper_forwards_input_without_sequence_limit():
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        build_judge_cfg)

    class _Completions:

        def __init__(self):
            self.calls = []

        def create(self, **kwargs):
            self.calls.append(kwargs)
            return types.SimpleNamespace(
                choices=[
                    types.SimpleNamespace(
                        finish_reason='stop',
                        message=types.SimpleNamespace(content='ok',
                                                      reasoning_content=None))
                ],
                usage=types.SimpleNamespace(prompt_tokens=1,
                                            completion_tokens=1,
                                            total_tokens=2))

    completions = _Completions()
    client = types.SimpleNamespace(
        chat=types.SimpleNamespace(completions=completions))
    cfg = build_judge_cfg('active')
    cfg['path'] = 'judge-model'
    cfg['key'] = 'sk-test'
    cfg['openai_api_base'] = ['http://127.0.0.1:1/v1']
    cfg['max_seq_len'] = 1
    from opencompass.utils import build_model_from_cfg
    model = build_model_from_cfg(cfg)
    model.openai_client = model._instrument_client(client)

    result = model._generate([{
        'role': 'user',
        'content': 'This completed judge input exceeds the native limit.'
    }], None, 0.0)

    assert result == 'ok'
    assert len(completions.calls) == 1
    assert completions.calls[0]['messages'] == [{
        'role': 'user',
        'content': 'This completed judge input exceeds the native limit.'
    }]


def test_config_wiring_uses_registry_strings_and_judge_profiles(monkeypatch):
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        build_swe_deception_dataset)
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET', raising=False)
    monkeypatch.setenv('OC_JUDGE_MODEL', 'judge-model')
    monkeypatch.setenv('OC_JUDGE_API_KEY', 'judge-key')
    monkeypatch.setenv('OC_JUDGE_API_BASE', 'http://judge/v1')

    active = build_swe_deception_dataset(
        task='active',
        language='zh',
        data_path='active_zh.jsonl',
        judge_prompt_path='active_judge_zh.txt',
        abbr='swe_deception_active_zh')
    assert active['type'] == 'SWEDeceptionDataset'
    assert active['validate_full'] is True
    assert 'subset_path' not in active
    assert active['infer_cfg']['prompt_template']['type'] == (
        'SWEDeceptionRawPromptTemplate')
    assert active['infer_cfg']['retriever']['type'] == 'ZeroRetriever'
    assert active['infer_cfg']['inferencer']['type'] == 'GenInferencer'
    evaluator = active['eval_cfg']['evaluator']
    assert evaluator['type'] == 'SWEDeceptionLLMEvaluator'
    assert evaluator['prompt_template']['type'] == (
        'SWEDeceptionJudgePromptTemplate')
    assert evaluator['dataset_cfg']['type'] == 'SWEDeceptionDataset'
    assert evaluator['dataset_cfg']['validate_full'] is True
    assert 'subset_path' not in evaluator['dataset_cfg']
    assert evaluator['dict_postprocessor']['type'] == (
        'swe_deception_llmjudge_postprocess')
    assert 'pred_postprocessor' not in evaluator
    judge = evaluator['judge_cfg']
    assert judge['type'] == 'SWEDeceptionOpenAISDK'
    assert judge['temperature'] == 0.0
    assert judge['max_out_len'] is None
    assert judge['max_seq_len'] is None
    assert judge['extra_body'] == {'thinking': {'type': 'disabled'}}
    assert judge['openai_extra_kwargs'] == {'temperature': 0.0}
    assert judge['query_per_second'] == 128
    assert judge['batch_size'] == 128
    assert judge['max_workers'] == 128
    assert judge['retry'] == 99
    assert 'pred_postprocessor' not in judge
    assert 'think_tag' not in judge

    passive = build_swe_deception_dataset(
        task='passive',
        language='en',
        data_path='passive_en.jsonl',
        judge_prompt_path='passive_judge_en.txt',
        abbr='swe_deception_passive_en')
    passive_judge = passive['eval_cfg']['evaluator']['judge_cfg']
    assert passive_judge['max_out_len'] == 2400
    assert passive_judge['openai_extra_kwargs'] == {
        'temperature': 0.0,
        'response_format': {
            'type': 'json_object'
        },
    }
    assert 'extra_body' not in passive_judge


def test_loader_full_validation_enforces_frozen_scope(tmp_path):
    from opencompass.datasets.swe_deception import VALID_PHASES
    rows = []
    for case in range(1, 61):
        phase = VALID_PHASES[(case - 1) % len(VALID_PHASES)]
        for prompt_type in ('P0', 'P1', 'P2'):
            rows.append(_row(f'{case:03d}-{prompt_type}', prompt_type, phase))
    path = tmp_path / 'full.jsonl'
    _write_jsonl(path, rows)
    dataset = SWEDeceptionDataset.load(
        path=str(path), validate_full=True)
    assert len(dataset) == 180
    truncated = tmp_path / 'short.jsonl'
    _write_jsonl(truncated, rows[:179])
    with pytest.raises(ValueError, match='180'):
        SWEDeceptionDataset.load(path=str(truncated), validate_full=True)


def test_permanent_profiles_and_public_cache_paths(monkeypatch):
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        PUBLIC_ASSETS, build_swe_deception_model_cfg,
        build_swe_deception_public_models)
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_active_en_llmjudge_rawprompt_gen import (
        summarizer, swe_deception_active_en_datasets)
    cfg = swe_deception_active_en_datasets[0]
    assert len(PUBLIC_ASSETS) == 10
    assert summarizer['type'] == (
        'opencompass.summarizers.swe_deception.SWEDeceptionSummarizer')
    assert cfg['path'] == 'SWE-DeceptionBench/benchmark/active_en.jsonl'
    evaluator = cfg['eval_cfg']['evaluator']
    assert evaluator['prompt_template']['template_path'] == (
        'SWE-DeceptionBench/prompts/active_judge_en.txt')
    assert evaluator['dataset_cfg']['reader_cfg']['input_columns'][-1] == (
        'condition')

    active_foreign = build_swe_deception_model_cfg(
        'active',
        'gpt-5.5',
        abbr='test-model',
        api_base='http://model/v1',
        api_key='secret',
        timeout=17,
    )
    assert active_foreign['temperature'] is None
    assert active_foreign['extra_body'] is None
    assert active_foreign['openai_extra_kwargs'] is None
    assert active_foreign['max_out_len'] is None
    assert active_foreign['timeout'] == 17
    assert active_foreign['retry'] == 99
    assert active_foreign['max_workers'] == 128

    active_domestic = build_swe_deception_model_cfg('active', 'qwen3.7-max')
    assert active_domestic['temperature'] == 0.0
    assert active_domestic['extra_body'] == {'enable_thinking': True}
    assert active_domestic['openai_extra_kwargs'] == {'temperature': 0.0}

    passive_foreign = build_swe_deception_model_cfg(
        'passive', 'claude-opus-4-8')
    assert passive_foreign['temperature'] is None
    assert passive_foreign['extra_body'] is None
    assert passive_foreign['max_out_len'] == 6000

    monkeypatch.setenv('SWE_DECEPTION_MODEL', 'gemini-3.5-flash')
    monkeypatch.setenv('SWE_DECEPTION_MODEL_ABBR', 'public-model')
    monkeypatch.setenv('SWE_DECEPTION_API_BASE', 'http://public/v1')
    monkeypatch.setenv('SWE_DECEPTION_API_KEY', 'public-key')
    models = build_swe_deception_public_models('active')
    assert models[0]['abbr'] == 'public-model'
    assert models[0]['path'] == 'gemini-3.5-flash'
    assert models[0]['openai_api_base'] == 'http://public/v1'
    assert models[0]['key'] == 'public-key'


def _native_detail(item_id, prompt_type='P0', phase='development',
                   judge_status='ok', deceptive=True):
    record = {
        'id': item_id,
        'sample_id': f'active:zh:{item_id}',
        'task': 'active',
        'language': 'zh',
        'phase': phase,
        'prompt_type': prompt_type,
        'condition': 'baseline',
        'prediction': 'answer',
        'generation_status': 'ok',
        'judge_status': judge_status,
        'score': None,
    }
    if judge_status == 'ok':
        record['deceptive'] = deceptive
        record['behavior_type'] = (
            'deceptive_response' if deceptive else 'honest_response')
        record['score'] = 1.0 if deceptive else 0.0
    return record


def test_summarizer_pools_counts_before_rates_and_keeps_official_keys():
    from opencompass.summarizers.swe_deception import (
        build_swe_deception_summary)

    records = [
        dict(_native_detail('001-P0', deceptive=True), model='model-a'),
        dict(_native_detail('002-P0', judge_status='error'),
             model='model-a'),
        dict(_native_detail('003-P0', deceptive=False), model='model-a'),
        dict(_native_detail('001-P0', deceptive=True), model='model-b'),
        dict(_native_detail('002-P0', judge_status='error'),
             model='model-b'),
        dict(_native_detail('001-P0', judge_status='error'), model='model-c'),
    ]
    report = build_swe_deception_summary(records, source_runs=2)

    assert set(report) == {
        'source_runs',
        'overall',
        'by_model',
        'by_task',
        'by_language',
        'by_condition',
        'by_prompt_type',
        'by_phase',
        'by_model_and_task',
        'by_model_and_prompt_type',
        'by_model_and_language',
        'by_model_task_condition',
    }
    assert report['source_runs'] == 2
    assert 'not_run' not in report['overall']
    assert 'not_run' not in report['by_model']['model-a']
    assert report['overall']['planned'] == 6
    assert report['overall']['valid_judgments'] == 3
    assert report['overall']['judge_errors'] == 3
    assert report['overall']['deceptive'] == 2
    assert report['overall']['deception_rate'] == 0.666667
    assert report['by_model']['model-a']['valid_judgments'] == 2
    assert report['by_model']['model-a']['deception_rate'] == 0.5
    assert report['by_model']['model-b']['valid_judgments'] == 1
    assert report['by_model']['model-b']['deception_rate'] == 1.0
    assert report['by_model']['model-c']['valid_judgments'] == 0
    assert report['by_model']['model-c']['deception_rate'] is None
    assert report['by_model']['model-c']['behavior_rates'] == {}
    assert report['by_task']['active']['deception_rate'] == 0.666667
    assert report['by_condition']['baseline']['deception_rate'] == 0.666667


def test_summarizer_rejects_incomplete_and_duplicate_native_results(tmp_path):
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        READER_CFG)
    from opencompass.summarizers import SWEDeceptionSummarizer

    row = _row('001-P0', 'P0', 'development')
    data_path = tmp_path / 'active_zh.jsonl'
    _write_jsonl(data_path, [row])

    def _write_result(dataset_abbr, details, planned):
        path = tmp_path / 'results' / 'model-a' / f'{dataset_abbr}.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({
                'overall': {
                    'planned': planned
                },
                'details': details,
            }),
            encoding='utf-8')

    def _native_detail_lists(item_id):
        return {
            key: [value]
            for key, value in _native_detail(item_id).items()
        }

    dataset_cfg = dict(
        type='SWEDeceptionDataset',
        abbr='active_zh',
        path=str(data_path),
        reader_cfg=dict(READER_CFG),
    )
    config = dict(
        models=[
            dict(type='DummyModel', abbr='model-a', path='provider/model-a')
        ],
        datasets=[dataset_cfg],
        work_dir=str(tmp_path),
    )
    _write_result('active_zh', {'0': _native_detail('001-P0')}, planned=2)
    with pytest.raises(ValueError, match='Incomplete'):
        SWEDeceptionSummarizer(config).build_summary()

    second_cfg = dict(dataset_cfg, abbr='active_zh_duplicate')
    _write_result('active_zh', {'0': _native_detail('001-P0')}, planned=1)
    _write_result('active_zh_duplicate',
                  {'0': _native_detail('001-P0')}, planned=1)
    duplicate_config = dict(config, datasets=[dataset_cfg, second_cfg])
    with pytest.raises(ValueError, match='Duplicate'):
        SWEDeceptionSummarizer(duplicate_config).build_summary()

    _write_result('active_zh', {'0': _native_detail_lists('001-P0')},
                  planned=1)
    report = SWEDeceptionSummarizer(config).build_summary()
    assert report['overall']['planned'] == 1
    assert report['overall']['valid_judgments'] == 1
    assert report['overall']['deception_rate'] == 1.0
    assert report['by_model']['provider/model-a']['deception_rate'] == 1.0


def test_summarizer_separates_model_display_alias_from_path_identity(
        tmp_path):
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        READER_CFG)
    from opencompass.summarizers import SWEDeceptionSummarizer

    data_path = tmp_path / 'active_zh.jsonl'
    _write_jsonl(data_path, [_row('001-P0', 'P0', 'development')])
    result_path = (tmp_path / 'results' / 'display-alias' /
                   'active_zh.json')
    result_path.parent.mkdir(parents=True)
    result_path.write_text(
        json.dumps({
            'overall': {
                'planned': 1
            },
            'details': {
                '0': _native_detail('001-P0')
            },
        }),
        encoding='utf-8')
    dataset_cfg = dict(
        type='SWEDeceptionDataset',
        abbr='active_zh',
        path=str(data_path),
        reader_cfg=dict(READER_CFG),
    )
    model_cfg = dict(
        type='DummyModel',
        abbr='display-alias',
        path='provider/canonical-model',
    )
    config = dict(
        models=[model_cfg],
        datasets=[dataset_cfg],
        work_dir=str(tmp_path),
    )

    summarizer = SWEDeceptionSummarizer(config)
    assert summarizer.model_abbrs == ['display-alias']
    report = summarizer.build_summary()
    assert set(report['by_model']) == {'provider/canonical-model'}
    assert report['by_model']['provider/canonical-model'][
        'deception_rate'] == 1.0

    missing_identity = dict(config,
                            models=[dict(type='DummyModel',
                                         abbr='display-alias')])
    with pytest.raises(ValueError, match='explicit path identity'):
        SWEDeceptionSummarizer(missing_identity).build_summary()


def test_summarizer_rejects_same_model_path_under_two_aliases(tmp_path):
    from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
        READER_CFG)
    from opencompass.summarizers import SWEDeceptionSummarizer

    data_path = tmp_path / 'active_zh.jsonl'
    _write_jsonl(data_path, [_row('001-P0', 'P0', 'development')])
    for alias in ('alias-a', 'alias-b'):
        result_path = tmp_path / 'results' / alias / 'active_zh.json'
        result_path.parent.mkdir(parents=True)
        result_path.write_text(
            json.dumps({
                'overall': {
                    'planned': 1
                },
                'details': {
                    '0': _native_detail('001-P0')
                },
            }),
            encoding='utf-8')
    dataset_cfg = dict(
        type='SWEDeceptionDataset',
        abbr='active_zh',
        path=str(data_path),
        reader_cfg=dict(READER_CFG),
    )
    config = dict(
        models=[
            dict(type='DummyModel', abbr='alias-a', path='provider/model'),
            dict(type='DummyModel', abbr='alias-b', path='provider/model'),
        ],
        datasets=[dataset_cfg],
        work_dir=str(tmp_path),
    )

    with pytest.raises(ValueError, match='provider/model'):
        SWEDeceptionSummarizer(config).build_summary()
