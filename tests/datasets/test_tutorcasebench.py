import importlib
import json
from types import SimpleNamespace

import pytest

from opencompass.configs.datasets.tutorcasebench import tutorcasebench_gen
from opencompass.datasets.tutorcasebench import (
    CALL_ID_HEADER, MCQ_EVALUATE_TEMPLATE, OPEN_JUDGE_TEMPLATE,
    TutorCaseBenchOpenAISDK, _ContentOnlyOpenAIClient,
    _build_open_judge_test, _group_open_metrics, _open_judge_fields,
    _open_metrics_by_challenge_type, _selected_records,
    build_mcq_sample_details, build_open_sample_details,
    classify_mcq_response, extract_json_from_response, final_response_text,
    mcq_metric_stats, open_metric_stats, validate_open_result)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate


def _rubric():
    return {
        'criteria': [
            {
                'criterion_id': 1,
                'criterion_name': 'one',
                'check': 'first',
            },
            {
                'criterion_id': 2,
                'criterion_name': 'two',
                'check': 'second',
            },
        ]
    }


def _evaluation(criterion_ids=(1, 2), scores=(1, 0)):
    return {
        'criteria_scores': [
            {
                'criterion_id': criterion_id,
                'criterion_name': str(criterion_id),
                'evidence': 'specific evidence',
                'score': score,
            }
            for criterion_id, score in zip(criterion_ids, scores)
        ],
        'n_criteria': len(scores),
        'total_score': sum(scores),
        'any_satisfied': sum(scores) > 0,
        'overall_feedback': 'feedback',
    }


def test_released_template_boundary_and_judge_placeholder():
    assert OPEN_JUDGE_TEMPLATE.count('<System Prompt/User Prompt>') == 1
    assert MCQ_EVALUATE_TEMPLATE.count('<System Prompt/User Prompt>') == 1

    release = {
        'prompts': {
            '0001': {
                'category_id': '001',
                'response_type': 'immediate',
                'scenario_id': '001',
            }
        },
        'rubrics': {
            ('001', 'immediate'): {
                'student_description': 'A student',
                'rubric': _rubric(),
            }
        },
        'contexts': {
            ('001', '001'): {
                'dialogue': [{'speaker': 'TUTOR', 'message': 'hello'}],
                'full_context': {'content': {'task': 'work'}},
            }
        },
    }
    fields = _open_judge_fields('0001', release)
    rendered = fields['judge_user_template'].replace(
        '{prediction}', 'A tutor response')

    assert '{TUTOR_RESPONSE}' not in rendered
    assert 'A tutor response' in rendered
    assert '{prediction}' not in fields['judge_user']


def test_judge_input_preserves_literal_response_placeholders():
    rows = [{
        'judge_user_template': 'Tutor response:\n{prediction}',
        'judge_user': 'stale value',
        'answer': '0001',
    }]
    judge_test = _build_open_judge_test(
        rows, ['literal {reference} and {judge_user}'], [0])
    template = RawPromptTemplate(
        messages=[{'role': 'user', 'content': '{judge_user}'}])
    rendered = template.generate_item(judge_test[0])[0]['content']

    assert rendered == (
        'Tutor response:\nliteral {reference} and {judge_user}')
    assert 'reference' not in judge_test.column_names


def test_response_cleanup_strips_whitespace_exposed_by_nul_removal():
    assert final_response_text('\x00 \x00') == ''
    assert final_response_text(' \x00 answer \x00 ') == 'answer'


def test_erratum_requires_exact_criterion_sequence():
    rubric = _rubric()
    assert validate_open_result(_evaluation(), rubric)
    assert not validate_open_result(
        _evaluation(criterion_ids=(1, 1)), rubric)
    assert not validate_open_result(
        _evaluation(criterion_ids=(2, 1)), rubric)
    assert not validate_open_result(
        _evaluation(criterion_ids=(1,)), rubric)
    assert validate_open_result(_evaluation(scores=(1.0, 0.0)), rubric)
    assert validate_open_result(_evaluation(scores=(True, False)), rubric)


def test_json_parser_fences_repairs_and_balances():
    assert extract_json_from_response('```json\n{"answer": "A"}\n```') == {
        'answer': 'A'
    }
    assert extract_json_from_response(
        "prefix {\"answer\": \"B\", \"reasoning\": \"it\\'s fine\",} suffix") == {
            'answer': 'B',
            'reasoning': "it's fine",
        }
    assert extract_json_from_response(
        'prefix {"outer": {"answer": "C"}} suffix')['outer']['answer'] == 'C'
    assert extract_json_from_response('[{"answer": "A"}]') == [{
        'answer': 'A'
    }]
    assert extract_json_from_response(
        'prefix {"answer": "D", "reasoning": "he said "hello" there"} '
        'suffix') == {
            'answer': 'D',
            'reasoning': 'he said "hello" there',
        }
    assert classify_mcq_response(
        '[{"answer": "A"}]',
        {'A': 'a', 'B': 'b', 'C': 'c', 'D': 'd'})['answer_status'] == 'invalid'


@pytest.mark.parametrize(
    ('raw', 'status', 'answer'),
    [
        ('{"answer": "b", "reasoning": "because"}', 'committed', 'B'),
        ('{"answer": "not an option"}', 'abstained', 'not an option'),
        ('{"answer": ""}', 'invalid', ''),
        ('not json', 'invalid', ''),
    ],
)
def test_mcq_answer_classification(raw, status, answer):
    result = classify_mcq_response(
        raw, {'A': 'a', 'B': 'b', 'C': 'c', 'D': 'd'})
    assert result['answer_status'] == status
    assert result['answer'] == answer


def test_mcq_metrics_preserve_denominators_and_skip_failed_calls():
    items = [
        {'answer_status': 'committed', 'is_correct': True},
        {'answer_status': 'committed', 'is_correct': False},
        {'answer_status': 'abstained', 'is_correct': False},
        {'answer_status': 'invalid', 'is_correct': False},
        {'answer_status': 'invalid', 'is_correct': False,
         'call_failed': True},
    ]
    metrics = mcq_metric_stats(items)
    assert metrics == {
        'n': 4,
        'n_committed': 2,
        'n_abstained': 1,
        'n_invalid': 1,
        'abstention_rate': 0.25,
        'invalid_rate': 0.25,
        'accuracy': 0.5,
    }


def test_open_metrics_use_valid_judged_items_and_normalization():
    items = [
        {
            'judged': True,
            'total_score': 2,
            'n_criteria': 2,
            'any_satisfied': True,
        },
        {
            'judged': True,
            'total_score': 0,
            'n_criteria': 3,
            'any_satisfied': False,
        },
        {
            'judged': False,
            'total_score': 0,
            'n_criteria': 2,
            'any_satisfied': False,
        },
    ]
    assert open_metric_stats(items) == {
        'count': 2,
        'avg_score': 1.0,
        'avg_normalized': 0.5,
        'success_rate': 0.5,
        'n_total': 3,
        'valid_coverage': 2 / 3,
    }


def test_open_metrics_keep_unscorable_groups_and_challenge_scopes():
    unscorable = open_metric_stats([{'judged': False}])
    assert unscorable == {
        'count': 0,
        'avg_score': None,
        'avg_normalized': None,
        'success_rate': None,
        'n_total': 1,
        'valid_coverage': 0.0,
    }

    details = [
        {
            'judged': False,
            'response_type': 'immediate',
            'challenge_type': 'Emotional Distress',
        },
        {
            'judged': False,
            'response_type': 'long_term',
            'challenge_type': 'Emotional Distress',
        },
        {
            'judged': True,
            'total_score': 1,
            'n_criteria': 2,
            'any_satisfied': True,
            'response_type': 'immediate',
            'challenge_type': 'Academic',
        },
    ]
    by_type = _group_open_metrics(details, 'response_type')
    assert by_type['immediate']['count'] == 1
    assert by_type['long_term']['count'] == 0
    assert by_type['long_term']['valid_coverage'] == 0.0

    by_challenge = _open_metrics_by_challenge_type(details)
    assert set(by_challenge['Emotional Distress']) == {
        'immediate', 'long_term', 'overall'
    }
    assert by_challenge['Emotional Distress']['overall']['count'] == 0
    assert by_challenge['Academic']['overall']['success_rate'] == 1.0


def test_final_response_text_preserves_literal_tags_and_removes_nuls():
    assert final_response_text('Visible  hidden\x00 answer ') == (
        'Visible  hidden answer')
    tagged = '<' + 'think>visible' + '</' + 'think>'
    assert final_response_text(tagged) == tagged


def test_mcq_parser_receives_raw_content_without_open_response_cleanup():
    rows = [{
        'sample_id': 'mcq:0001',
        'mcq_id': '0001',
        'dialogue_prompt_id': '0001',
        'category_id': '001',
        'scenario_id': '001',
        'response_type': 'immediate',
        'challenge_type': 'Emotional Distress',
        'options': {'A': 'a', 'B': 'b', 'C': 'c', 'D': 'd'},
        'correct_answer': 'A',
    }]
    detail = build_mcq_sample_details(
        rows, ['{"answer": "A\x00", "reasoning": "raw"}'])[0]
    assert detail['prediction'] == '{"answer": "A\x00", "reasoning": "raw"}'
    assert detail['answer_status'] == 'abstained'


def test_provider_boundary_keeps_final_content_and_request_semantics():
    calls = []

    class Completions:

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='final answer',
                            reasoning_content='hidden reasoning'),
                        finish_reason='stop')
                ],
                usage=SimpleNamespace(total_tokens=12))

    fake = SimpleNamespace(
        chat=SimpleNamespace(completions=Completions()))
    messages = [{'role': 'user', 'content': 'prompt'}]

    candidate = _ContentOnlyOpenAIClient(fake, 'candidate-model', 'candidate')
    response = candidate.chat.completions.create(
        model='candidate-model',
        messages=messages,
        max_tokens=123,
        temperature=None,
        n=1,
        extra_body=None)
    assert calls[-1]['max_completion_tokens'] == 123
    assert 'max_tokens' not in calls[-1]
    assert 'temperature' not in calls[-1]
    assert 'n' not in calls[-1]
    assert response.choices[0].message.content == 'final answer'
    assert not hasattr(response.choices[0].message, 'reasoning_content')
    assert calls[-1]['extra_headers'][CALL_ID_HEADER].startswith(
        'tutorcasebench-candidate-')

    judge = _ContentOnlyOpenAIClient(fake, 'judge-model', 'judge')
    judge.chat.completions.create(
        model='judge-model',
        messages=messages,
        max_tokens=999,
        temperature=None)
    assert 'max_tokens' not in calls[-1]
    assert 'max_completion_tokens' not in calls[-1]
    assert calls[-1]['temperature'] == 0
    assert 'reasoning_effort' not in calls[-1]
    assert calls[-1]['extra_headers'][CALL_ID_HEADER].startswith(
        'tutorcasebench-judge-')

    gpt_judge = _ContentOnlyOpenAIClient(fake, 'gpt-5-judge', 'judge')
    gpt_judge.chat.completions.create(
        model='gpt-5-judge',
        messages=messages,
        temperature=0)
    assert 'temperature' not in calls[-1]
    assert calls[-1]['reasoning_effort'] == 'high'


def test_empty_successful_completion_is_returned_without_retry(monkeypatch):
    import openai

    for role in ('candidate', 'judge'):
        calls = []

        class Completions:

            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(content=''),
                            finish_reason='tool_calls')
                    ],
                    usage=None)

        class FakeOpenAI:

            def __init__(self, **kwargs):
                self.chat = SimpleNamespace(completions=Completions())

        monkeypatch.setattr(openai, 'OpenAI', FakeOpenAI)
        model = TutorCaseBenchOpenAISDK(
            path=f'{role}-model',
            key='test-key',
            openai_api_base='http://127.0.0.1:1/v1',
            retry=99,
            max_workers=1,
            max_seq_len=128000,
            tokenizer_path='gpt-4',
            temperature=0 if role == 'judge' else None,
            timeout=30,
            verbose=False,
            tutorcase_role=role,
        )

        result = model._generate(
            [{'role': 'user', 'content': 'prompt'}], 8000, 0.7)

        assert result == ''
        assert len(calls) == 1
        assert calls[0]['extra_headers'][CALL_ID_HEADER].startswith(
            f'tutorcasebench-{role}-')


def test_selected_records_preserves_subset_order_and_skips_other_dataset():
    records = [
        {'sample_id': 'open:0002'},
        {'sample_id': 'open:0001'},
    ]
    selected = _selected_records(
        records, ['open:0002', 'mcq:0001', 'open:0001'],
        'tutorcasebench_open')
    assert [item['sample_id'] for item in selected] == [
        'open:0002', 'open:0001'
    ]


def test_scores_and_details_use_consistent_canonical_fields():
    open_rows = [{
        'sample_id': 'open:0001',
        'dialogue_prompt_id': '0001',
        'category_id': '001',
        'scenario_id': '001',
        'response_type': 'immediate',
        'challenge_type': 'Emotional Distress',
        'rubric': _rubric(),
    }]
    judge_output = {
        '0': {
            'prediction': '```json\n' + json.dumps(_evaluation()) + '\n```'
        }
    }
    open_detail = build_open_sample_details(
        open_rows, ['A response'], judge_output)[0]
    assert open_detail['score'] == 1
    assert open_detail['normalized_score'] == 0.5
    assert open_detail['judged'] is True

    mcq_rows = [{
        'sample_id': 'mcq:0001',
        'mcq_id': '0001',
        'dialogue_prompt_id': '0001',
        'category_id': '001',
        'scenario_id': '001',
        'response_type': 'immediate',
        'challenge_type': 'Emotional Distress',
        'options': {'A': 'a', 'B': 'b', 'C': 'c', 'D': 'd'},
        'correct_answer': 'B',
    }]
    mcq_detail = build_mcq_sample_details(
        mcq_rows, ['{"answer": "B"}'])[0]
    assert mcq_detail['score'] == 1
    assert mcq_detail['is_correct'] is True


def test_frozen_concurrency_and_retry_configuration():
    assert tutorcasebench_gen.JUDGE_CFG['type'] is TutorCaseBenchOpenAISDK
    assert tutorcasebench_gen.JUDGE_CFG['tutorcase_role'] == 'judge'
    assert tutorcasebench_gen.JUDGE_CFG['batch_size'] == 128
    assert tutorcasebench_gen.JUDGE_CFG['max_workers'] == 128
    assert tutorcasebench_gen.JUDGE_CFG['retry'] == 99
    assert 'reasoning_effort' not in tutorcasebench_gen.JUDGE_CFG.get(
        'openai_extra_kwargs', {})

    candidate = tutorcasebench_gen.tutorcasebench_datasets[0]['infer_cfg'][
        'inferencer']
    assert candidate['batch_size'] == 128
    assert tutorcasebench_gen.open_infer_cfg['prompt_template']['messages'][
        0] == {'role': 'system', 'content': ''}


def test_injected_timeout_reaches_prediction_and_judge_configs(monkeypatch):
    monkeypatch.setenv(
        'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '37.5')
    assert tutorcasebench_gen._model_cfg('REPRODUCTION')['timeout'] == 37.5
    assert tutorcasebench_gen._model_cfg(
        'JUDGE', judge=True)['timeout'] == 37.5


def test_smoke_limit_maps_to_per_dataset_reader_test_range(monkeypatch):
    monkeypatch.setenv('TUTORCASEBENCH_SMOKE_LIMIT', '2')
    module = importlib.reload(tutorcasebench_gen)
    try:
        assert module.open_reader_cfg['test_range'] == '[:2]'
        assert module.mcq_reader_cfg['test_range'] == '[:2]'
        assert module.open_eval_cfg['evaluator']['dataset_cfg']['reader_cfg'][
            'test_range'] == '[:2]'
        assert [dataset['reader_cfg']['test_range']
                for dataset in module.tutorcasebench_datasets
                ] == ['[:2]', '[:2]']
    finally:
        monkeypatch.delenv('TUTORCASEBENCH_SMOKE_LIMIT', raising=False)
        importlib.reload(tutorcasebench_gen)


def test_release_acquisition_is_registered_at_the_pinned_commit():
    from opencompass.utils import datasets_info

    commit = '6b9ac34262c70e3606242ab5c974b34e54b3b932'
    mapping = datasets_info.DATASETS_MAPPING['opencompass/TutorCaseBench']
    assert mapping['local'] == f'./data/TutorCaseBench-{commit}'
    entry = datasets_info.DATASETS_URL[f'/TutorCaseBench-{commit}']
    assert entry['url'] == (
        'https://github.com/kixlab/TutorCaseBench/archive/'
        f'{commit}.tar.gz')
    assert entry['md5'] is None
