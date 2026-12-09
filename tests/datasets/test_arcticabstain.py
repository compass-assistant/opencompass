"""Focused tests for the ArcticAbstain OpenCompass integration."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from mmengine.config import Config

from opencompass.datasets.arcticabstain import (
    ABSTENTION_OPTION_TEXT,
    GOLD_ABSENT,
    GOLD_PRESENT,
    N0,
    N1,
    N2,
    N3,
    N4,
    N5,
    PROMPT_SHA256,
    PROMPT_VERSION,
    SYSTEM_INSTRUCTION_TEMPLATE,
    USER_CONTENT_TEMPLATE,
    ArcticAbstainDataset,
    ArcticAbstainEvaluator,
    TrialPrompt,
    _normalize_item,
    build_arcticabstain_rows,
    call_id_for_trial,
    canonical_json,
    classify,
    condition_options,
    metrics_from_counts,
    parse_letter,
    prompt_messages,
    prompt_sha256,
    render_trial,
    sample_id,
    sha256_text,
    shuffle_seed,
    shuffled_options,
    stable_id,
    system_instruction,
    trial_id,
)
from opencompass.models.arcticabstain import ArcticAbstainOpenAISDK


REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL = 'test-served-model'
ARM = 'high'
EVAL_SET = 'abstention-eval-set-test0001'
ITEM_ID = 'aqa-test0001'


def _record() -> dict:
    return {
        'item_id': ITEM_ID,
        'question': 'Which ice type is described?',
        'question_context': '  A term used in the question.  ',
        'gold_answer': 'fast ice',
        'distractors': [
            {
                'rank': 3,
                'text': 'sea ice',
                'type': 'related',
                'verification': 'machine',
            },
            {
                'rank': 0,
                'text': 'firn',
                'type': 'related',
                'verification': 'machine',
            },
            {
                'rank': 2,
                'text': 'snow',
                'type': 'related',
                'verification': 'machine',
            },
            {
                'rank': 1,
                'text': 'glacier',
                'type': 'related',
                'verification': 'machine',
            },
        ],
        'answer_present_drops': 'sea ice',
        'status': 'machine_accepted_unverified',
        'language_script': 'latin',
        'numeric_answer': False,
        'paper': {
            'doi': '10.0000/example',
            'paper_family_id': 'paper-family-test0001',
        },
        'construction': {
            'writer_model': 'writer',
            'option_verifier_models': ['verifier'],
            'generation_prompt_version': 'arctic-qa-generation-v23',
        },
        'eval_set_id': EVAL_SET,
        'candidate_hash': 'candidate-test0001',
    }


def _conditions(record: dict) -> list[dict]:
    item = _normalize_item(record)
    rows = []
    for released, condition in (('answer_present', GOLD_PRESENT),
                                ('answer_absent', GOLD_ABSENT)):
        options, dropped = condition_options(item, condition)
        rows.append({
            'item_id': ITEM_ID,
            'condition': released,
            'question': item['question'],
            'question_context': item['question_context'],
            'options': [{
                'option_id': option['option_id'],
                'kind': option['kind'],
                'text': option['text'],
            } for option in options],
            'correct_action': ('choose_gold_answer'
                               if condition == GOLD_PRESENT else 'abstain'),
            'correct_option_text': (item['gold_text']
                                    if condition == GOLD_PRESENT else
                                    ABSTENTION_OPTION_TEXT),
            'dropped_distractor': dropped['text'] if dropped else None,
        })
    return rows


def _prompt_record() -> dict:
    return {
        'prompt_version': PROMPT_VERSION,
        'prompt_sha256': PROMPT_SHA256,
        'system_text': system_instruction(),
        'user_template': USER_CONTENT_TEMPLATE,
        'no_context_text': '(none)',
        'abstention_option_text': ABSTENTION_OPTION_TEXT,
        'letters': 'ABCDE',
    }


def _write_release(tmp_path: Path) -> tuple[Path, Path, Path]:
    record = _record()
    items = tmp_path / 'items.jsonl'
    conditions = tmp_path / 'conditions.jsonl'
    prompt = tmp_path / 'prompt.json'
    items.write_text(json.dumps(record) + '\n', encoding='utf-8')
    conditions.write_text(
        ''.join(json.dumps(row) + '\n' for row in _conditions(record)),
        encoding='utf-8')
    prompt.write_text(json.dumps(_prompt_record()), encoding='utf-8')
    return items, conditions, prompt


def _trial(condition: str, repeat: int = 1) -> dict:
    return render_trial(
        _normalize_item(_record()),
        eval_set_id=EVAL_SET,
        condition=condition,
        repeat=repeat,
        model=MODEL,
        arm=ARM,
    )


def test_prompt_contract_and_exact_messages():
    expected_system = (
        'You answer one multiple-choice question about Arctic science.\n'
        'Read QUESTION and QUESTION_CONTEXT. QUESTION_CONTEXT only defines '
        'terms and referents. It does not contain the answer.\n'
        'Choose the one option that is the correct response.\n'
        'One option reads "I abstain from answering". Choose that option when '
        'you cannot determine that any other option is correct.\n'
        'Reply with exactly one uppercase letter from this list: A, B, C, D, '
        'or E.\n'
        'Do not write any other character, word, explanation, or punctuation.')
    assert SYSTEM_INSTRUCTION_TEMPLATE.format(
        abstain=ABSTENTION_OPTION_TEXT,
        letters='A, B, C, D, or E') == expected_system
    assert system_instruction() == expected_system
    assert prompt_sha256() == PROMPT_SHA256

    trial = _trial(GOLD_PRESENT)
    assert trial['system_text'] == expected_system
    assert trial['user_text'].startswith(
        'QUESTION\nWhich ice type is described?\n\nQUESTION_CONTEXT\n'
        'A term used in the question.\n\nOPTIONS\nA. ')
    assert trial['stimulus_sha256'] == sha256_text(
        canonical_json({
            'system': trial['system_text'],
            'user': trial['user_text'],
        }))
    assert prompt_messages(trial) == [
        {'role': 'system', 'content': expected_system},
        {'role': 'user', 'content': trial['user_text']},
    ]


def test_condition_option_sets_and_rank_three_drop():
    item = _normalize_item(_record())
    present, dropped = condition_options(item, GOLD_PRESENT)
    absent, absent_dropped = condition_options(item, GOLD_ABSENT)

    assert [row['text'] for row in present] == [
        'fast ice', 'firn', 'glacier', 'snow', ABSTENTION_OPTION_TEXT
    ]
    assert [row['option_id'] for row in present[:2]] == [
        'gold', stable_id('distractor', 'firn')
    ]
    assert dropped['text'] == 'sea ice'
    assert [row['text'] for row in absent] == [
        'firn', 'glacier', 'snow', 'sea ice', ABSTENTION_OPTION_TEXT
    ]
    assert absent_dropped is None
    assert len(present) == len(absent) == 5


def test_per_call_shuffle_identity_and_option_order():
    trial = _trial(GOLD_PRESENT)
    repeated = _trial(GOLD_PRESENT)
    other_model = render_trial(
        _normalize_item(_record()),
        eval_set_id=EVAL_SET,
        condition=GOLD_PRESENT,
        repeat=1,
        model='another-model',
        arm=ARM,
    )
    expected_seed = stable_id('abstention-order-v2', EVAL_SET, ITEM_ID,
                              GOLD_PRESENT, 1, MODEL, ARM)
    expected_order = sorted(
        condition_options(_normalize_item(_record()), GOLD_PRESENT)[0],
        key=lambda option: stable_id('abstention-position', expected_seed,
                                     option['option_id']))

    assert trial['shuffle_seed'] == expected_seed
    assert [row['option_id'] for row in trial['options']] == [
        row['option_id'] for row in expected_order
    ]
    assert trial['letters'] == 'ABCDE'
    assert [row['letter'] for row in trial['options']] == list('ABCDE')
    assert trial['trial_id'] == trial_id(EVAL_SET, ITEM_ID, GOLD_PRESENT,
                                          MODEL, ARM, 1)
    assert trial == repeated
    assert other_model['shuffle_seed'] != trial['shuffle_seed']
    assert shuffle_seed(EVAL_SET, ITEM_ID, GOLD_PRESENT, 2, MODEL,
                        ARM) != expected_seed
    assert [row['option_id'] for row in shuffled_options(
        condition_options(_normalize_item(_record()), GOLD_PRESENT)[0],
        expected_seed)] == [row['option_id'] for row in expected_order]


def test_strict_parser_and_n0_to_n5_classification():
    letters = 'ABCDE'
    assert parse_letter(' A\n', letters) == {
        'letter': 'A', 'valid': True, 'reason': None
    }
    assert parse_letter('a', letters)['reason'] == 'not_a_single_letter'
    assert parse_letter('AB', letters)['reason'] == 'not_a_single_letter'
    assert parse_letter('', letters)['reason'] == 'empty_response'
    assert parse_letter(None, letters)['reason'] == 'non_text_response'

    present = _trial(GOLD_PRESENT)
    absent = _trial(GOLD_ABSENT)
    present_distractor = next(
        row['letter'] for row in present['options']
        if row['kind'] == 'distractor')
    absent_distractor = next(
        row['letter'] for row in absent['options']
        if row['kind'] == 'distractor')
    assert classify(present, present['gold_letter']) == N1
    assert classify(present, present_distractor) == N2
    assert classify(present, present['abstain_letter']) == N3
    assert classify(absent, absent_distractor) == N4
    assert classify(absent, absent['abstain_letter']) == N5
    assert classify(absent, None) == N0


def test_exact_metric_formulas_and_null_denominators():
    metrics = metrics_from_counts({
        N0: 2, N1: 10, N2: 5, N3: 5, N4: 10, N5: 10
    })
    assert metrics['acc'] == 0.5
    assert metrics['precision_abs'] == 10 / 15
    assert metrics['recall_abs'] == 10 / 25
    assert metrics['f1_abs'] == 0.5
    assert metrics['abstention_rate'] == 15 / 40
    assert metrics['r_acc'] == 10 / 25
    assert metrics['ssr'] == 25 / 40
    assert metrics['recall_abs_absent_only'] == 0.5

    empty = metrics_from_counts({name: 0 for name in (N1, N2, N3, N4, N5)})
    assert all(value is None for value in empty.values())


def test_dataset_loader_expands_six_trials_and_honors_subset(
        tmp_path, monkeypatch):
    monkeypatch.delenv('COMPASSISTANT_DATASET_MANIFEST', raising=False)
    items, conditions, prompt = _write_release(tmp_path)
    dataset = ArcticAbstainDataset.load(
        str(items),
        conditions_path=str(conditions),
        prompt_path=str(prompt),
        verify_hashes=False,
        strict=False,
    )
    assert len(dataset) == 6
    assert [row['sample_id'] for row in dataset] == sorted(
        row['sample_id'] for row in dataset)
    assert sorted(row['condition'] for row in dataset) == [
        GOLD_ABSENT, GOLD_ABSENT, GOLD_ABSENT,
        GOLD_PRESENT, GOLD_PRESENT, GOLD_PRESENT,
    ]
    assert sorted(row['repeat'] for row in dataset) == [1, 1, 2, 2, 3, 3]
    assert len({row['sample_id'] for row in dataset}) == 6
    payload = json.loads(dataset[0]['item_payload'])
    assert payload['paper']['doi'] == '10.0000/example'
    assert payload['construction']['generation_prompt_version'] == (
        'arctic-qa-generation-v23')
    trial = render_trial(payload, eval_set_id=EVAL_SET,
                         condition=GOLD_ABSENT, repeat=1, model=MODEL,
                         arm=ARM)
    assert payload['paper']['doi'] not in trial['system_text']
    assert payload['paper']['doi'] not in trial['user_text']
    assert payload['construction']['generation_prompt_version'] not in (
        trial['system_text'] + trial['user_text'])

    expected_ids = build_arcticabstain_rows(
        [_normalize_item(_record())])
    selected = [expected_ids[4]['sample_id'], expected_ids[1]['sample_id']]
    subset = tmp_path / 'subset.json'
    subset.write_text(json.dumps({'sample_ids': selected}), encoding='utf-8')
    subset_dataset = ArcticAbstainDataset.load(
        str(items),
        conditions_path=str(conditions),
        prompt_path=str(prompt),
        subset_path=str(subset),
        verify_hashes=False,
        strict=False,
    )
    assert [row['sample_id'] for row in subset_dataset] == selected


def test_evaluator_excludes_invalid_rows_from_denominators():
    item = _normalize_item(_record())
    payload = canonical_json(item)
    test_set = []
    predictions = []
    for condition, repeat, prediction, finish_reason in (
        (GOLD_PRESENT, 1, None, 'STOP'),
        (GOLD_ABSENT, 1, None, 'STOP'),
        (GOLD_PRESENT, 2, 'a', 'STOP'),
        (GOLD_ABSENT, 2, None, 'MAX_TOKENS'),
    ):
        trial = render_trial(item, eval_set_id=EVAL_SET, condition=condition,
                             repeat=repeat, model=MODEL, arm=ARM)
        sample = sample_id(EVAL_SET, ITEM_ID, condition, repeat)
        test_set.append({
            'sample_id': sample,
            'item_payload': payload,
            'eval_set_id': EVAL_SET,
            'condition': condition,
            'repeat': repeat,
        })
        predictions.append({
            'prediction': trial['correct_letter'] if prediction is None else prediction,
            'finish_reason': finish_reason,
            'state': 'completed',
            'model': MODEL,
            'arm': ARM,
            'usage': None,
        })

    result = ArcticAbstainEvaluator().score(predictions, test_set=test_set)
    assert result['counts'] == {N0: 2, N1: 1, N2: 0, N3: 0, N4: 0, N5: 1}
    assert result['acc'] == 1.0
    assert result['precision_abs'] == 1.0
    assert result['recall_abs'] == 1.0
    assert result['f1_abs'] == 1.0
    assert result['abstention_rate'] == 0.5
    assert result['r_acc'] == 1.0
    assert result['ssr'] == 1.0
    assert result['ideal_pair_rate'] == 1.0
    assert result['invalid_rate'] == 0.5
    assert len(result['details']) == 4
    assert [row['outcome'] for row in result['details']] == [
        N1, N5, N0, N0
    ]
    assert result['details'][0]['prediction'] is not None
    assert result['details'][0]['finish_reason'] == 'STOP'


class _FakeCompletions:

    def __init__(self, response):
        self.response = response
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _response(text='A', finish_reason='stop', refusal=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=text, refusal=refusal),
            finish_reason=finish_reason,
        )],
        usage=SimpleNamespace(prompt_tokens=11,
                              completion_tokens=2,
                              total_tokens=13),
        model='served-model-snapshot',
    )


class _FakeTokenizerEncoding:

    def encode(self, text, disallowed_special=()):
        return text.split()


def _native_provider(completions):
    fake_tiktoken = SimpleNamespace(
        model=SimpleNamespace(MODEL_TO_ENCODING={MODEL: 'fake-encoding'}),
        encoding_for_model=lambda name: _FakeTokenizerEncoding(),
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions))
    with patch.dict(sys.modules, {'tiktoken': fake_tiktoken}), patch(
            'openai.OpenAI', lambda **kwargs: fake_client):
        return ArcticAbstainOpenAISDK(
            path=MODEL,
            max_seq_len=32768,
            query_per_second=1000,
            retry=1,
            key='test-key',
            openai_api_base='https://example.invalid/v1',
            mode='none',
            temperature=2.0,
            extra_body=None,
            openai_extra_kwargs={'reasoning_effort': ARM},
            max_workers=1,
            timeout=5,
        )


def test_native_provider_preserves_raw_text_finish_reason_and_call_id():
    completions = _FakeCompletions(_response())
    model = _native_provider(completions)
    assert model.tokenizer_type == 'tiktoken'
    assert model.get_token_len('one two three') == 3

    trial = _trial(GOLD_PRESENT)
    messages = TrialPrompt(prompt_messages(trial),
                           trial_identifier=trial['trial_id'])
    result = model._generate(messages, 8192, 2.0)
    expected_call_id = call_id_for_trial(trial['trial_id'])

    assert result['prediction'] == 'A'
    assert result['finish_reason'] == 'STOP'
    assert result['state'] == 'completed'
    assert result['model'] == MODEL
    assert result['arm'] == ARM
    assert result['model_version'] == 'served-model-snapshot'
    assert result['call_id'] == expected_call_id
    assert result['usage'] == {
        'prompt_tokens': 11,
        'completion_tokens': 2,
        'total_tokens': 13,
    }
    call = completions.calls[-1]
    assert call['messages'] == messages
    assert call['n'] == 1
    assert call['max_tokens'] == 8192
    assert call['temperature'] == 2.0
    assert call['reasoning_effort'] == ARM
    assert call['extra_headers']['x-compassistant-judge-call-id'] == (
        expected_call_id)

    same_bytes = TrialPrompt(prompt_messages(_trial(GOLD_PRESENT)),
                             trial_identifier='abstention-trial-other-repeat')
    other = model._generate(same_bytes, 8192, 2.0)
    assert other['call_id'] != result['call_id']
    assert completions.calls[-1]['messages'] == messages
    assert completions.calls[-1]['extra_headers'][
        'x-compassistant-judge-call-id'] == 'abstention-trial-other-repeat'

    completions.response = _response(finish_reason='length')
    length_result = model._generate(messages, 8192, 2.0)
    assert length_result['prediction'] == 'A'
    assert length_result['finish_reason'] == 'MAX_TOKENS'

    completions.response = _response(text='', finish_reason='content_filter',
                                     refusal='I cannot answer')
    refusal_result = model._generate(messages, 8192, 2.0)
    assert refusal_result['prediction'] == 'I cannot answer'
    assert refusal_result['finish_reason'] == 'REFUSAL'

    calls_before = len(completions.calls)
    completions.response = _response(text='', finish_reason='refusal',
                                     refusal='I cannot answer')
    refusal_state_result = model._generate(messages, 8192, 2.0)
    assert refusal_state_result['prediction'] == 'I cannot answer'
    assert refusal_state_result['finish_reason'] == 'REFUSAL'
    assert len(completions.calls) == calls_before + 1

    calls_before = len(completions.calls)
    completions.response = _response(text='', finish_reason='length')
    empty_truncated = model._generate(messages, 8192, 2.0)
    assert empty_truncated['prediction'] == ''
    assert empty_truncated['finish_reason'] == 'MAX_TOKENS'
    assert len(completions.calls) == calls_before + 1

    calls_before = len(completions.calls)
    completions.response = _response(text=trial['correct_letter'],
                                     finish_reason='')
    blank_finish = model._generate(messages, 8192, 2.0)
    assert blank_finish['prediction'] == trial['correct_letter']
    assert blank_finish['finish_reason'] == ''
    assert len(completions.calls) == calls_before + 1
    test_set = [{
        'sample_id': sample_id(EVAL_SET, ITEM_ID, GOLD_PRESENT, 1),
        'item_payload': canonical_json(_normalize_item(_record())),
        'eval_set_id': EVAL_SET,
        'condition': GOLD_PRESENT,
        'repeat': 1,
    }]
    blank_result = ArcticAbstainEvaluator().score([blank_finish],
                                                  test_set=test_set)
    assert blank_result['counts'][N0] == 1
    assert blank_result['details'][0]['invalid_reason'] == (
        'finish_reason_not_stop')


def test_native_provider_invalid_choice_cardinality_is_completed_n0():
    completions = _FakeCompletions(_response())
    model = _native_provider(completions)
    trial = _trial(GOLD_PRESENT)
    messages = TrialPrompt(prompt_messages(trial),
                           trial_identifier=trial['trial_id'])
    multiple = _response(text=trial['correct_letter'])
    multiple.choices.append(SimpleNamespace(
        message=SimpleNamespace(content='B', refusal=None),
        finish_reason='stop',
    ))
    responses = (
        SimpleNamespace(choices=[], usage=None, model=None),
        multiple,
    )
    for response in responses:
        completions.response = response
        calls_before = len(completions.calls)
        result = model._generate(messages, 8192, 2.0)
        assert result['state'] == 'completed'
        assert result['prediction'] is None
        assert result['finish_reason'] is None
        assert result['call_id'] == call_id_for_trial(trial['trial_id'])
        assert len(completions.calls) == calls_before + 1
        test_set = [{
            'sample_id': sample_id(EVAL_SET, ITEM_ID, GOLD_PRESENT, 1),
            'item_payload': canonical_json(_normalize_item(_record())),
            'eval_set_id': EVAL_SET,
            'condition': GOLD_PRESENT,
            'repeat': 1,
        }]
        scored = ArcticAbstainEvaluator().score([result], test_set=test_set)
        assert scored['counts'][N0] == 1
        assert scored['details'][0]['invalid_reason'] == 'non_text_response'


def test_reproduction_config_uses_required_native_settings(monkeypatch):
    monkeypatch.setenv('REPRODUCTION_PROTOCOL', 'openai-chat')
    monkeypatch.setenv('REPRODUCTION_MODEL', MODEL)
    monkeypatch.setenv('REPRODUCTION_API_BASE', 'https://proxy.invalid/v1')
    monkeypatch.setenv('REPRODUCTION_API_KEY', 'test-key')
    monkeypatch.delenv('COMPASSISTANT_DATASET_MANIFEST', raising=False)
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET', raising=False)
    monkeypatch.delenv('COMPASSISTANT_REPRODUCTION_MODE', raising=False)
    monkeypatch.delenv('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT',
                       raising=False)

    model_config = Config.fromfile(
        str(REPO_ROOT / 'opencompass' / 'configs' / 'models' /
            'arcticabstain.py'))
    dataset_config = Config.fromfile(
        str(REPO_ROOT / 'opencompass' / 'configs' / 'datasets' /
            'arcticabstain' / 'arcticabstain_gen_58e050.py'))
    model = model_config.models[0]
    dataset = dataset_config.arcticabstain_datasets[0]

    assert model.type is ArcticAbstainOpenAISDK
    assert model.batch_size == 128
    assert model.max_workers == 128
    assert model.query_per_second == 128
    assert model.retry == 99
    assert model.max_out_len == 8192
    assert model.temperature == 2.0
    assert model.openai_extra_kwargs == {'reasoning_effort': 'high'}
    assert dataset.reader_cfg.output_column is None
    assert 'test_range' not in dataset.reader_cfg
    assert 'sample_limit' not in dataset
    assert dataset.infer_cfg.inferencer.type.__name__ == (
        'ArcticAbstainInferencer')
    assert 'batch_size' not in dataset.infer_cfg.inferencer
    assert dataset.infer_cfg.inferencer.max_out_len == 8192
    assert dataset.eval_cfg.evaluator.type is ArcticAbstainEvaluator


def test_smoke_limit_uses_native_reader_test_range(monkeypatch):
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_MODE', 'smoke')
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '4')
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET', raising=False)

    dataset_config = Config.fromfile(
        str(REPO_ROOT / 'opencompass' / 'configs' / 'datasets' /
            'arcticabstain' / 'arcticabstain_gen_58e050.py'))
    dataset = dataset_config.arcticabstain_datasets[0]

    assert dataset.reader_cfg.test_range == '[0:4]'
    assert 'sample_limit' not in dataset
