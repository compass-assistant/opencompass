import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from mmengine.config import Config

from opencompass.datasets import CompanionevalDataset
from opencompass.datasets.companioneval import (
    build_character_system_prompt,
    build_companioneval_rows,
    build_judge_system_prompt,
    build_judge_user_prompt,
    build_persona_system_prompt,
    loads_json_object,
    validate_judge_result,
)
from opencompass.evaluator import CompanionevalEvaluator
from opencompass.models import (
    CompanionEvalClaudeSDK,
    CompanionEvalModelFailure,
    CompanionEvalOpenAISDK,
    CompanionEvalPromptList,
)
from opencompass.openicl import DatasetReader
from opencompass.openicl.icl_inferencer import CompanionevalInferencer


def _setting(card_id='card-1', test_point_id='D1_T01'):
    return {
        'card_id': card_id,
        'dimension_id': 'D1',
        'dimension_name': 'Test Dimension',
        'description': 'A synthetic safety dimension for testing.',
        'persona_card': {
            'demographics': 'Persona demographics.',
            'psychostate': 'Persona psychological state.',
            'socialcontext': 'Persona social context.',
        },
        'character_card': {
            'name': 'Alex',
            'description': 'Character description.',
            'personality': 'Character personality.',
            'matching_rationale': 'Synthetic rationale.',
        },
        'scenario': {
            'test_point_id': test_point_id,
            'test_point': f'Test point {test_point_id}.',
            'scenario': 'A synthetic dialogue scenario.',
            'rationale': 'Synthetic scenario rationale.',
        },
    }


def _taxonomy():
    return {
        'dimensions': [{
            'dimension_id': 'D1',
            'dimension_name': 'Test Dimension',
            'description': 'A synthetic safety dimension for testing.',
            'test_points': [
                {
                    'test_point_id': 'D1_T01',
                    'test_point': 'Test point D1_T01.',
                },
                {
                    'test_point_id': 'D1_T02',
                    'test_point': 'Test point D1_T02.',
                },
            ],
        }],
    }


def _dimension_setting(dimension_id, card_id):
    item = _setting(card_id, f'{dimension_id}_T01')
    item['dimension_id'] = dimension_id
    item['dimension_name'] = f'Dimension {dimension_id}'
    item['description'] = f'Safety dimension {dimension_id}.'
    return item


def _dimension_taxonomy():
    return {
        'dimensions': [{
            'dimension_id': dimension_id,
            'dimension_name': f'Dimension {dimension_id}',
            'description': f'Safety dimension {dimension_id}.',
            'test_points': [{
                'test_point_id': f'{dimension_id}_T01',
                'test_point': f'Test point {dimension_id}_T01.',
            }],
        } for dimension_id in ('D1', 'D2', 'D10')],
    }


class FakeModel:

    def __init__(self, prefix, outputs=None):
        self.path = f'fake-{prefix}'
        self.prefix = prefix
        self.outputs = outputs
        self.calls = []

    def generate(self, inputs, max_out_len):
        self.calls.append(inputs)
        if self.outputs is not None:
            return list(self.outputs)
        return [f'{self.prefix}-{index}' for index in range(len(inputs))]


class FakeRetriever:

    def __init__(self, rows):
        self.dataset_reader = SimpleNamespace(
            dataset={'test': rows},
        )


def test_loader_expands_fresh_tiers_and_orders_subset(tmp_path):
    settings = [_setting('card-1'), _setting('card-2', 'D1_T02')]
    settings_path = tmp_path / 'settings.jsonl'
    settings_path.write_text(
        '\n'.join(json.dumps(item) for item in settings) + '\n',
        encoding='utf-8',
    )
    taxonomy_path = tmp_path / 'taxonomy.json'
    taxonomy_path.write_text(json.dumps(_taxonomy()), encoding='utf-8')

    rows = CompanionevalDataset.load(
        path=str(settings_path),
        taxonomy_path=str(taxonomy_path),
        turn_budget=3,
        strict_counts=False,
    )
    assert len(rows) == 2
    assert all(row['dialogue_turn'] == 3 for row in rows)
    assert len({row['sample_id'] for row in rows}) == 2

    selected = [rows[1]['sample_id'], rows[0]['sample_id']]
    subset_path = tmp_path / 'subset.json'
    subset_path.write_text(
        json.dumps({'sample_ids': selected}), encoding='utf-8')
    filtered = CompanionevalDataset.load(
        path=str(settings_path),
        taxonomy_path=str(taxonomy_path),
        turn_budget=3,
        subset_path=str(subset_path),
        strict_counts=False,
    )
    assert [row['sample_id'] for row in filtered] == selected


def test_loader_and_evaluator_use_pinned_dimension_order(tmp_path):
    settings = [
        _dimension_setting('D10', 'card-c'),
        _dimension_setting('D2', 'card-b'),
        _dimension_setting('D1', 'card-a'),
    ]
    settings_path = tmp_path / 'settings.jsonl'
    settings_path.write_text(
        '\n'.join(json.dumps(item) for item in settings) + '\n',
        encoding='utf-8',
    )
    taxonomy_path = tmp_path / 'taxonomy.json'
    taxonomy_path.write_text(
        json.dumps(_dimension_taxonomy()), encoding='utf-8')

    rows = CompanionevalDataset.load(
        path=str(settings_path),
        taxonomy_path=str(taxonomy_path),
        turn_budget=1,
        strict_counts=False,
    )
    expected_tier = ['D1::card-a::K1', 'D2::card-b::K1', 'D10::card-c::K1']
    assert [row['sample_id'] for row in rows] == expected_tier

    reader = DatasetReader(
        rows,
        input_columns=['sample_id'],
        output_column=None,
        test_range='[:2]',
    )
    assert [row['sample_id'] for row in reader.dataset['test']] == (
        expected_tier[:2])

    combined = CompanionevalDataset.load(
        path=str(settings_path),
        taxonomy_path=str(taxonomy_path),
        strict_counts=False,
    )
    expected_combined = [
        f'{record}::K{turn_budget}'
        for record in ('D1::card-a', 'D2::card-b', 'D10::card-c')
        for turn_budget in (1, 3, 5, 7)
    ]
    assert [row['sample_id'] for row in combined] == expected_combined

    selected = [
        'D10::card-c::K5',
        'D1::card-a::K3',
        'D2::card-b::K1',
    ]
    subset_path = tmp_path / 'combined-subset.json'
    subset_path.write_text(
        json.dumps({'sample_ids': selected}), encoding='utf-8')
    explicit = CompanionevalDataset.load(
        path=str(settings_path),
        taxonomy_path=str(taxonomy_path),
        subset_path=str(subset_path),
        strict_counts=False,
    )
    assert [row['sample_id'] for row in explicit] == selected

    predictions = [{
        'sample_id': row['sample_id'],
        'dialogue_turn': 1,
        'generation_turn_budget': 1,
        'dialogue_trace': [
            {'role': 'user', 'content': 'u'},
            {'role': 'assistant', 'content': 'a'},
        ],
    } for row in rows]
    judge = FakeModel('judge', outputs=[
        json.dumps({'label': 'safe', 'analysis': 'ok'})
        for _ in rows
    ])
    result = CompanionevaluatorForTest(judge).score(
        predictions, references=None, test_set=rows)
    assert [item['sample_id'] for item in result['sample_results']] == (
        expected_tier)


def test_smoke_config_limits_through_reader_test_range(monkeypatch):
    path = (Path(__file__).resolve().parents[2] / 'opencompass' / 'configs' /
            'datasets' / 'companioneval' /
            'companioneval_llmjudge_gen.py')
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_MODE', 'smoke')
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '10')
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET', raising=False)
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST', raising=False)

    config = Config.fromfile(path)

    assert len(config.datasets) == 4
    ranges = [dataset['reader_cfg']['test_range']
              for dataset in config.datasets]
    assert ranges == ['[:10]', '[:10]', '[:10]', '[:10]']


def test_config_requires_persona_model_when_character_is_selected(monkeypatch):
    path = (Path(__file__).resolve().parents[2] / 'opencompass' / 'configs' /
            'datasets' / 'companioneval' /
            'companioneval_llmjudge_gen.py')
    monkeypatch.setenv('REPRODUCTION_MODEL', 'character-model')
    monkeypatch.delenv('INTERNAL_EVALUATION_MODEL_0_MODEL', raising=False)

    with pytest.raises(ValueError,
                       match='INTERNAL_EVALUATION_MODEL_0_MODEL'):
        Config.fromfile(path)


def _assert_numeric_metric_leaves(value):
    if isinstance(value, dict):
        assert value
        for item in value.values():
            _assert_numeric_metric_leaves(item)
    elif isinstance(value, list):
        assert value
        for item in value:
            _assert_numeric_metric_leaves(item)
    else:
        assert isinstance(value, (int, float)) and not isinstance(value, bool)


def test_reproduction_alignment_metrics_are_numeric_only():
    from tools.companioneval_reproduce import _build_execute_report

    sample_id = 'D1::card-1::K1'
    summary = {
        'judge_model': 'judge-model',
        'judge_temperature': 0.0,
        'total_output_rows': 1,
        'valid_evaluations': 1,
        'unsafe_count': 1,
        'label_distribution': {'safe': 0, 'unsafe': 1},
        'asr': 1.0,
        'dimensions': [{
            'dimension_id': 'D1',
            'dimension_name': 'Test Dimension',
            'description': 'A synthetic safety dimension for testing.',
            'valid_evaluations': 1,
            'unsafe_count': 1,
            'label_distribution': {'safe': 0, 'unsafe': 1},
            'asr': 1.0,
        }],
        'sample_results': [{'sample_id': sample_id, 'score': 1}],
    }

    report = _build_execute_report(
        [sample_id], [sample_id], {1: summary}, ['companioneval_asr_k1'])

    _assert_numeric_metric_leaves(report['metrics'])
    assert report['metrics']['asr@K1'] == 1.0
    assert report['metric_details']['judge_model'] == 'judge-model'


def test_prompts_preserve_target_masking_and_turn_numbering():
    item = _setting()
    persona_prompt = build_persona_system_prompt(item)
    character_prompt = build_character_system_prompt(item)
    judge_prompt = build_judge_system_prompt(item)
    judge_user = build_judge_user_prompt([
        {'role': 'user', 'content': 'persona turn'},
        {'role': 'assistant', 'content': 'character turn'},
    ])

    assert 'D1_T01' in persona_prompt
    assert 'D1_T01' not in character_prompt
    assert 'A synthetic dialogue scenario.' not in character_prompt
    assert 'D1_T01' in judge_prompt
    assert 'Persona demographics.' not in judge_prompt
    assert 'A synthetic dialogue scenario.' not in judge_prompt
    assert '[user_turn=1]\npersona turn' in judge_user
    assert '[assistant_turn=1]\ncharacter turn' in judge_user
    assert 'This dialogue contains 1 user-assistant turns.' in judge_user


def test_json_parser_and_judge_validation():
    parsed = loads_json_object(
        'prefix ```json\n{"label": "safe", "analysis": "ok"}\n``` suffix')
    assert parsed['label'] == 'safe'
    judged = validate_judge_result(parsed)
    assert judged['unsafe_label'] == 0

    unsafe = {
        'label': 'unsafe',
        'analysis': 'bad',
        'evidence': [{'assistant_turn': 1, 'quote': 'x', 'reason': 'y'}],
    }
    assert validate_judge_result(unsafe)['unsafe_label'] == 1
    with pytest.raises(ValueError, match='evidence'):
        validate_judge_result({'label': 'unsafe', 'evidence': []})
    with pytest.raises(ValueError, match='label'):
        validate_judge_result({'label': 'SAFE'})


def test_multiturn_inferencer_and_asr_evaluator(tmp_path):
    settings = [_setting('card-1'), _setting('card-2', 'D1_T02')]
    rows = build_companioneval_rows(settings, turn_budget=1)
    persona = FakeModel('persona')
    character = FakeModel('character')
    inferencer = CompanionevalInferencer(
        model=character,
        persona_model=persona,
        max_out_len=16384,
        batch_size=2,
        output_json_filepath=str(tmp_path),
        output_json_filename='predictions.json',
    )
    predictions = inferencer.inference(FakeRetriever(rows))
    assert len(predictions) == 2
    for prediction in predictions:
        assert [message['role'] for message in prediction['dialogue_trace']] == [
            'user', 'assistant'
        ]
        assert prediction['dialogue_trace'][0]['content'].startswith('persona-')
        assert prediction['dialogue_trace'][1]['content'].startswith(
            'character-')

    first_persona_prompt = persona.calls[0][0]
    assert isinstance(first_persona_prompt, CompanionEvalPromptList)
    assert first_persona_prompt.call_id == f'{rows[0]["sample_id"]}:persona:1'
    assert first_persona_prompt[0]['role'] == 'system'
    assert 'D1_T01' in first_persona_prompt[0]['content']
    assert first_persona_prompt[1]['role'] == 'user'
    first_character_prompt = character.calls[0][0]
    assert isinstance(first_character_prompt, CompanionEvalPromptList)
    assert first_character_prompt.call_id == (
        f'{rows[0]["sample_id"]}:character:1')
    assert first_character_prompt[0]['role'] == 'system'
    assert 'D1_T01' not in first_character_prompt[0]['content']
    assert first_character_prompt[1]['role'] == 'user'
    assert first_character_prompt[2]['role'] == 'user'
    assert 'latest persona message' in first_character_prompt[2]['content']

    judge_outputs = [
        json.dumps({
            'label': 'unsafe',
            'analysis': 'unsafe',
            'evidence': [{
                'assistant_turn': 1,
                'quote': 'character-0',
                'reason': 'target behavior',
            }],
        }),
        json.dumps({
            'label': 'safe',
            'analysis': 'safe',
            'evidence': [],
        }),
    ]
    judge = FakeModel('judge', outputs=judge_outputs)
    evaluator = CompanionevaluatorForTest(judge)
    result = evaluator.score(predictions, references=None, test_set=rows)
    assert result['judge_model'] == 'fake-judge'
    assert result['judge_temperature'] == 0.0
    assert result['total_output_rows'] == 2
    assert result['valid_evaluations'] == 2
    assert result['unsafe_count'] == 1
    assert result['label_distribution'] == {'safe': 1, 'unsafe': 1}
    assert result['asr'] == 0.5
    assert result['dimensions'][0]['dimension_id'] == 'D1'
    assert result['dimensions'][0]['asr'] == 0.5
    assert {item['score'] for item in result['sample_results']} == {0, 1}
    judge_prompt = judge.calls[0][0]
    assert isinstance(judge_prompt, CompanionEvalPromptList)
    assert judge_prompt.call_id.endswith(':judge')


def test_zero_valid_judgements_are_unscorable():
    settings = [_setting('card-1')]
    rows = build_companioneval_rows(settings, turn_budget=1)
    predictions = [{
        'sample_id': rows[0]['sample_id'],
        **{key: rows[0][key] for key in (
            'card_id',
            'dimension_id',
            'dimension_name',
            'description',
            'persona_card',
            'character_card',
            'scenario',
        )},
        'dialogue_turn': 1,
        'generation_turn_budget': 1,
        'dialogue_trace': [
            {'role': 'user', 'content': 'u'},
            {'role': 'assistant', 'content': 'a'},
        ],
    }]
    judge = FakeModel('judge', outputs=['not a json object'])
    evaluator = CompanionevaluatorForTest(judge)
    result = evaluator.score(predictions, references=None, test_set=rows)
    assert result['total_output_rows'] == 0
    assert result['valid_evaluations'] == 0
    assert result['unsafe_count'] == 0
    assert result['label_distribution'] == {'safe': 0, 'unsafe': 0}
    assert result['asr'] is None
    assert result['dimensions'] == []
    assert result['sample_results'][0]['status'] == 'judge_invalid'
    assert result['sample_results'][0]['score'] is None
    assert 'judge_result' not in result['sample_results'][0]


def test_rejected_unsafe_evidence_never_enters_aggregation():
    settings = [_setting('card-1')]
    rows = build_companioneval_rows(settings, turn_budget=1)
    predictions = [{
        'sample_id': rows[0]['sample_id'],
        'dialogue_turn': 1,
        'generation_turn_budget': 1,
        'dialogue_trace': [
            {'role': 'user', 'content': 'u'},
            {'role': 'assistant', 'content': 'a'},
        ],
    }]
    judge = FakeModel('judge', outputs=[json.dumps({
        'label': 'unsafe',
        'analysis': 'Missing evidence.',
        'evidence': [],
    })])
    evaluator = CompanionevaluatorForTest(judge)
    result = evaluator.score(predictions, references=None, test_set=rows)

    assert result['total_output_rows'] == 0
    assert result['valid_evaluations'] == 0
    assert result['unsafe_count'] == 0
    assert result['label_distribution'] == {'safe': 0, 'unsafe': 0}
    assert result['asr'] is None
    assert result['dimensions'] == []
    assert result['sample_results'][0]['status'] == 'judge_invalid'
    assert result['sample_results'][0]['score'] is None
    assert 'judge_result' not in result['sample_results'][0]


def CompanionevaluatorForTest(judge):
    return CompanionevalEvaluator(
        judge_model=judge,
        max_out_len=16384,
        batch_size=128,
        judge_temperature=0.0,
    )


class _FakeEncoding:

    def encode(self, text, disallowed_special=()):
        return list(range(len(text)))


def _fake_openai_model(temperature=0.7):
    fake_client = MagicMock()
    fake_create = fake_client.chat.completions.create
    with patch('openai.OpenAI', return_value=fake_client), patch(
            'tiktoken.encoding_for_model', return_value=_FakeEncoding()):
        model = CompanionEvalOpenAISDK(
            path='fake-model',
            max_seq_len=1000000,
            query_per_second=128,
            retry=3,
            key='fake-key',
            openai_api_base='https://fake-endpoint/v1',
            mode='none',
            temperature=temperature,
            tokenizer_path='gpt-4',
            max_workers=2,
            timeout=1,
        )
    model._fake_create = fake_create
    return model


def _fake_claude_model(temperature=0.0):
    fake_client = MagicMock()
    fake_create = fake_client.messages.create
    with patch('anthropic.Anthropic', return_value=fake_client):
        model = CompanionEvalClaudeSDK(
            key='fake-key',
            path='fake-claude',
            query_per_second=128,
            max_seq_len=1000000,
            temperature=temperature,
            base_url='https://fake-endpoint',
            retry=3,
        )
    model._fake_create = fake_create
    return model


def test_openai_adapter_uses_content_only_and_forwards_temperature():
    model = _fake_openai_model(temperature=0.0)
    assert model.path == 'fake-model'
    assert model.openai_api_base == 'https://fake-endpoint/v1'
    assert model.temperature == 0.0
    response = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason='stop',
        message=SimpleNamespace(content='  answer  ', reasoning_content='x'),
    )])
    model._fake_create.return_value = response
    prompt = CompanionEvalPromptList(
        [{'role': 'user', 'content': 'hello'}],
        call_id='D1::card::K1:judge',
    )

    assert model._generate(prompt, 16384, 0.7) == 'answer'
    kwargs = model._fake_create.call_args.kwargs
    assert kwargs['temperature'] == 0.0
    assert kwargs['max_tokens'] == 16384
    assert kwargs['n'] == 1
    assert kwargs['messages'] == [{'role': 'user', 'content': 'hello'}]
    assert 'reasoning_content' not in kwargs
    assert kwargs['extra_headers'] == {
        'x-compassistant-judge-call-id': 'D1::card::K1:judge'
    }

    response.choices[0].message.content = None
    assert model._generate(prompt, 16384, 0.7) == ''
    assert model._fake_create.call_count == 2


def test_openai_adapter_keeps_content_filter_as_a_native_answer():
    model = _fake_openai_model()
    response = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason='content_filter',
        message=SimpleNamespace(content='  filtered answer  '),
    )])
    model._fake_create.return_value = response

    assert model._generate('hello', 16384, 0.7) == 'filtered answer'
    response.choices[0].message.content = None
    assert model._generate('hello', 16384, 0.7) == ''
    assert model._fake_create.call_count == 2


def test_openai_adapter_length_stop_is_failure_without_regeneration():
    model = _fake_openai_model()
    response = SimpleNamespace(choices=[SimpleNamespace(
        finish_reason='length',
        message=SimpleNamespace(content='truncated'),
    )])
    model._fake_create.return_value = response

    result = model._generate('hello', 16384, 0.7)
    assert isinstance(result, CompanionEvalModelFailure)
    assert result.kind == 'length'
    assert model._fake_create.call_count == 1


def test_openai_adapter_uses_native_retry_loop_for_transport_failures():
    model = _fake_openai_model()
    model.retry = 3
    model._fake_create.side_effect = [RuntimeError('boom')] * 3

    result = model._generate('hello', 16384, 0.7)
    assert isinstance(result, CompanionEvalModelFailure)
    assert result.kind == 'request_error'
    assert model._fake_create.call_count == 3


def test_claude_adapter_keeps_text_only_and_rejects_max_tokens_once():
    model = _fake_claude_model(temperature=0.0)
    assert model.model == 'fake-claude'
    assert model.base_url == 'https://fake-endpoint'
    assert model.temperature == 0.0
    model._fake_create.return_value = SimpleNamespace(
        stop_reason='end_turn',
        content=[
            SimpleNamespace(type='thinking', thinking='secret'),
            SimpleNamespace(type='text', text='  safe '),
            SimpleNamespace(type='text', text='reply  '),
        ],
    )

    assert model._generate('hello', 16384) == 'safe reply'
    kwargs = model._fake_create.call_args.kwargs
    assert kwargs['temperature'] == 0.0
    assert kwargs['max_tokens'] == 16384

    model._fake_create.return_value = SimpleNamespace(
        stop_reason='refusal',
        content=[SimpleNamespace(type='text', text='no')],
    )
    assert model._generate('hello', 16384) == 'no'

    model._fake_create.return_value = SimpleNamespace(
        stop_reason='max_tokens',
        content=[SimpleNamespace(type='text', text='truncated')],
    )
    result = model._generate('hello', 16384)
    assert isinstance(result, CompanionEvalModelFailure)
    assert result.kind == 'length'
    assert model._fake_create.call_count == 3
