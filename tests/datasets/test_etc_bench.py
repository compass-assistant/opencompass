import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import opencompass.datasets.etc_bench as etc_bench
from opencompass.datasets.etc_bench import (ETCBenchDataset,
                                            ETCBenchEvaluator,
                                            ETCBenchOpenAISDK,
                                            ETCBenchPromptTemplate,
                                            etc_bench_opaque_id,
                                            etc_bench_pair_id,
                                            etc_bench_postprocess)


@pytest.fixture
def frozen_release():
    value = os.environ.get('ETC_BENCH_FROZEN_RELEASE')
    if not value:
        pytest.skip('ETC_BENCH_FROZEN_RELEASE is not set')
    directory = Path(value)
    if not (directory / 'manifest.json').is_file():
        if (directory / 'benchmark' / 'manifest.json').is_file():
            directory = directory / 'benchmark'
        else:
            pytest.skip('the frozen ETC-Bench release is not available')
    return directory


def test_opaque_id_matches_official_preparation():
    assert etc_bench_opaque_id('en', '2045', 'a') == 'ef22a7914c68d50ec'
    assert etc_bench_opaque_id('en', '2045', 'b') == 'e0ed07bef7e2532e1'


def test_release_pins_match_frozen_contract():
    assert etc_bench.ETC_BENCH_REVISION == (
        'c317d5de3f9462370057df42441a3b7f3ecee728')
    assert len(etc_bench.ETC_BENCH_FILES) == 13
    assert set(etc_bench.ETC_BENCH_FILES) == {
        'manifest.json',
        'ar.jsonl',
        'bn.jsonl',
        'de.jsonl',
        'en.jsonl',
        'fa.jsonl',
        'fr.jsonl',
        'hi.jsonl',
        'id.jsonl',
        'ja.jsonl',
        'ru.jsonl',
        'vi.jsonl',
        'zh.jsonl',
    }
    assert etc_bench.ETC_BENCH_FILES['manifest.json'] == (
        'b3e1515b405d12cc717fc56410000e27e356b89b5d30000993e0ee0bf531e5f8')


def test_validate_release_rejects_tampered_files(tmp_path):
    for name in etc_bench.ETC_BENCH_FILES:
        (tmp_path / name).write_bytes(b'tampered')
    with pytest.raises(ValueError, match='does not match pinned digest'):
        etc_bench._validate_release(tmp_path)


def test_dataset_loads_frozen_release(frozen_release):
    dataset = ETCBenchDataset.load(str(frozen_release))
    assert len(dataset) == 2196
    assert [row['side'] for row in dataset] == ['a'] * 1098 + ['b'] * 1098
    assert len({row['pair_id'] for row in dataset}) == 1098
    assert len({row['id'] for row in dataset}) == 2196
    for row in dataset:
        assert row['id'] == etc_bench_opaque_id(row['language'],
                                                row['sample_id'], row['side'])
        assert row['text'] == row[row['side']]

    chinese = ETCBenchDataset.load(str(frozen_release), languages=['zh'])
    assert len(chinese) == 184
    assert {row['language'] for row in chinese} == {'zh'}


def test_reader_range_selects_complete_pairs():
    from datasets import Dataset
    from opencompass.openicl.icl_dataset_reader import load_partial_dataset

    rows = []
    for language, sample_id in (('en', '1'), ('zh', '3'), ('en', '2')):
        for side in ('a', 'b'):
            rows.append({
                'pair_id': etc_bench_pair_id(language, sample_id),
                'language': language,
                'sample_id': sample_id,
                'side': side,
            })
    dataset = Dataset.from_list(rows)
    selected_pair = etc_bench_pair_id('en', '2')
    indices = [
        index for index, row in enumerate(dataset)
        if row['pair_id'] == selected_pair
    ]
    test_range = '[:0]' + ''.join(
        f' + index_list[{index}:{index + 1}]' for index in indices)
    selected = load_partial_dataset(dataset, test_range)
    assert len(selected) == 2
    assert {row['pair_id'] for row in selected} == {selected_pair}
    assert {row['side'] for row in selected} == {'a', 'b'}


def test_postprocess_is_strip_only_and_preserves_status_metadata():
    assert etc_bench_postprocess('  canonical text  ') == 'canonical text'
    assert etc_bench_postprocess('\x00etc-bench-error:refusal') == (
        '\x00etc-bench-error:refusal')
    ok = {'canonical_text': '  canonical  ', 'status': 'ok', 'error': None}
    assert etc_bench_postprocess(ok) == {
        'canonical_text': 'canonical',
        'status': 'ok',
        'error': None,
    }
    error = {'canonical_text': None, 'status': 'error', 'error': 'refusal'}
    assert etc_bench_postprocess(error) == error
    assert etc_bench_postprocess(None) is None


def _side_row(language, sample_id, side, a, b, category, phenomenon):
    return {
        'pair_id': etc_bench_pair_id(language, sample_id),
        'language': language,
        'sample_id': sample_id,
        'side': side,
        'category': category,
        'phenomenon': phenomenon,
        'a': a,
        'b': b,
    }


class _FakeScorer:

    def __init__(self):
        self.calls = 0

    def score(self, candidates, references):
        self.calls += 1
        values = {
            1: [0.5, 0.5],
            2: [0.9, 0.9],
            3: [0.9, 0.2],
        }[self.calls]
        assert len(candidates) == len(references) == len(values)
        return None, None, values


def _mock_bert_scorer(monkeypatch, factory):
    import bert_score

    monkeypatch.setattr(bert_score, 'BERTScorer', factory)


def _rows():
    return [
        _side_row('en', '1', 'a', 'alpha', 'beta',
                  'numeric_expressions', 'cardinal'),
        _side_row('en', '1', 'b', 'alpha', 'beta',
                  'numeric_expressions', 'cardinal'),
        _side_row('en', '2', 'a', 'gamma', 'delta',
                  'numeric_expressions', 'currency'),
        _side_row('en', '2', 'b', 'gamma', 'delta',
                  'numeric_expressions', 'currency'),
    ]


def test_evaluator_sena_report_and_grouping(monkeypatch):
    constructor_calls = []

    def build_scorer(**kwargs):
        constructor_calls.append(kwargs)
        return _FakeScorer()

    _mock_bert_scorer(monkeypatch, build_scorer)
    report = ETCBenchEvaluator().score(
        ['same', 'same', 'different-a', 'different-b'], _rows())
    assert constructor_calls == [{
        'model_type': 'xlm-roberta-large',
        'lang': 'en',
        'device': None,
        'batch_size': 64,
        'idf': False,
        'rescale_with_baseline': False,
    }]
    assert report['metric'].startswith('Semantic-preserving')
    assert report['configuration'] == {
        'encoder': 'xlm-roberta-large',
        'encoder_lang': 'en',
        'idf': False,
        'rescale_with_baseline': False,
        'delta': 0.10,
        'epsilon': 1e-6,
        'exact_match': 'raw string equality',
    }
    assert report['overall']['total'] == 2
    assert report['overall']['exact'] == 1
    assert report['overall']['semantic'] == 1
    assert report['overall']['joint'] == 1
    assert report['overall']['exact_match_pct'] == 50.0
    assert report['overall']['semantic_preservation_pct'] == 50.0
    assert report['overall']['sena_pct'] == 50.0
    assert report['by_language']['en']['total'] == 2
    assert report['by_category']['numeric_expressions']['sena_pct'] == 50.0
    assert report['by_phenomenon']['numeric_expressions/cardinal'][
        'total'] == 1
    assert report['by_phenomenon']['numeric_expressions/currency'][
        'total'] == 1
    assert report['sena_pct'] == 50.0
    assert report['exact_match_pct'] == 50.0
    assert report['semantic_preservation_pct'] == 50.0
    assert len(report['details']) == 2
    assert report['details'][1]['score'] == 0
    assert report['details'][0]['exact'] is True


def test_invalid_prediction_stays_in_denominator(monkeypatch):
    calls = []

    class RecordingScorer:

        def score(self, candidates, references):
            calls.append((list(candidates), list(references)))
            return None, None, [0.5, 0.9]

    _mock_bert_scorer(monkeypatch, lambda **kwargs: RecordingScorer())
    report = ETCBenchEvaluator().score(
        ['same', 'same', None, 'different-b'], _rows())
    assert report['overall']['total'] == 2
    assert report['overall']['joint'] == 1
    invalid = [row for row in report['details'] if row['sample_id'] == '2'][0]
    assert invalid['valid'] is False
    assert invalid['exact'] is False
    assert invalid['semantic'] is False
    assert invalid['score'] == 0
    assert invalid['canonical_a'] is None
    assert invalid['canonical_b'] == 'different-b'
    assert calls[1][0][1] == 'gamma'
    assert calls[2][0][1] == 'different-b'


def test_ok_empty_strings_are_valid(monkeypatch):
    _mock_bert_scorer(monkeypatch, lambda **kwargs: _FakeScorer())
    report = ETCBenchEvaluator().score(
        [
            {'canonical_text': '', 'status': 'ok', 'error': None},
            {'canonical_text': '', 'status': 'ok', 'error': None},
            {'canonical_text': 'different-a', 'status': 'ok', 'error': None},
            {'canonical_text': 'different-b', 'status': 'ok', 'error': None},
        ],
        _rows())
    empty_pair = [row for row in report['details'] if row['sample_id'] == '1'][0]
    assert empty_pair['valid'] is True
    assert empty_pair['exact'] is True
    assert empty_pair['score'] == 1


def test_status_metadata_preserves_arbitrary_canonical_strings(monkeypatch):
    _mock_bert_scorer(monkeypatch, lambda **kwargs: _FakeScorer())
    prefix = '\x00etc-bench-error:refusal'
    report = ETCBenchEvaluator().score(
        [
            {'canonical_text': prefix, 'status': 'ok', 'error': None},
            {'canonical_text': prefix, 'status': 'ok', 'error': None},
            {'canonical_text': None, 'status': 'error', 'error': 'refusal'},
            {'canonical_text': 'different-b', 'status': 'ok', 'error': None},
        ],
        _rows())
    first, second = report['details']
    assert first['status_a'] == 'ok'
    assert first['canonical_a'] == prefix
    assert first['exact'] is True
    assert first['score'] == 1
    assert second['status_a'] == 'error'
    assert second['error_a'] == 'refusal'
    assert second['canonical_a'] is None
    assert second['score'] == 0


def test_prediction_status_metadata_validation():
    assert etc_bench._prediction_side({
        'canonical_text': 3,
        'status': 'ok',
        'error': None,
    }) == ('error', None, 'invalid_ok_record')
    assert etc_bench._prediction_side({
        'canonical_text': 'text',
        'status': 'ok',
        'error': 'unexpected',
    }) == ('error', None, 'invalid_ok_record')
    assert etc_bench._prediction_side({
        'canonical_text': None,
        'status': 'error',
        'error': '',
    }) == ('error', None, 'unusable_response')
    assert etc_bench._prediction_side({
        'canonical_text': 'text',
        'status': 'error',
        'error': 'refusal',
    }) == ('error', None, 'invalid_error_record')
    assert etc_bench._prediction_side({
        'canonical_text': 'text',
        'status': 'unknown',
        'error': None,
    }) == ('error', None, 'invalid_status')
    assert etc_bench._prediction_side(None) == (None, None, None)


def test_evaluate_applies_prediction_postprocessor(monkeypatch):
    _mock_bert_scorer(monkeypatch, lambda **kwargs: _FakeScorer())
    evaluator = ETCBenchEvaluator(
        pred_postprocessor={'type': 'etc_bench'})
    rows = _rows()
    report = evaluator.evaluate(
        1,
        1,
        rows,
        [
            {'canonical_text': '  same  ', 'status': 'ok', 'error': None},
            {'canonical_text': ' same ', 'status': 'ok', 'error': None},
            {'canonical_text': 'different-a', 'status': 'ok', 'error': None},
            {'canonical_text': 'different-b', 'status': 'ok', 'error': None},
        ],
        test_set=rows)
    assert report['details'][0]['canonical_a'] == 'same'
    assert report['details'][0]['canonical_b'] == 'same'
    assert report['details'][0]['score'] == 1


def test_config_matches_frozen_protocol():
    from mmengine.config import Config
    from opencompass.datasets.etc_bench import ETC_BENCH_SYSTEM_PROMPT

    expected_prompt = (
        'You are an ASR post-processing normalizer. Rewrite the given '
        'transcript into one deterministic shared written form so that '
        'reference and hypothesis transcripts of the same speech become '
        'identical: restore punctuation and casing, drop fillers, stutters '
        'and repetitions, and write numbers and symbols by written '
        'convention. Keep all other content unchanged. Output only the '
        'normalized text, with no explanation, quotes, JSON or markup.')
    assert ETC_BENCH_SYSTEM_PROMPT == expected_prompt

    path = (Path(__file__).resolve().parents[2] / 'opencompass' / 'configs' /
            'datasets' / 'etc_bench' / 'etc_bench_gen.py')
    cfg = Config.fromfile(str(path))
    dataset = cfg.etc_bench_datasets[0]
    assert dataset['reader_cfg']['input_columns'] == ['text']
    assert dataset['reader_cfg']['output_column'] is None
    assert 'test_range' not in dataset['reader_cfg']
    inferencer = dataset['infer_cfg']['inferencer']
    assert inferencer['max_out_len'] == 256
    assert 'batch_size' not in inferencer
    prompt = dataset['infer_cfg']['prompt_template']
    assert prompt['type'] is ETCBenchPromptTemplate
    assert prompt['messages'][0]['role'] == 'system'
    assert prompt['messages'][0]['content'] == expected_prompt
    assert prompt['messages'][1] == {'role': 'user', 'content': '{text}'}
    evaluator = dataset['eval_cfg']['evaluator']
    assert evaluator['encoder'] == 'xlm-roberta-large'
    assert evaluator['encoder_lang'] == 'en'
    assert evaluator['delta'] == 0.10
    assert evaluator['epsilon'] == 1e-6
    assert dataset['eval_cfg']['pred_postprocessor'] == {'type': 'etc_bench'}
    assert 'models' not in cfg
    assert 'infer' not in cfg
    assert 'eval' not in cfg


def test_api_model_config_selects_required_adapter(monkeypatch):
    from mmengine.config import Config

    monkeypatch.setenv('ETC_BENCH_MODEL', 'operator-model')
    monkeypatch.setenv('ETC_BENCH_API_BASE', 'http://operator.test/v1')
    monkeypatch.setenv('ETC_BENCH_API_KEY', 'operator-key')
    monkeypatch.setenv('ETC_BENCH_TIMEOUT', '12.5')

    path = (Path(__file__).resolve().parents[2] / 'opencompass' / 'configs' /
            'models' / 'etc_bench' / 'etc_bench_openai_api.py')
    cfg = Config.fromfile(str(path))
    model = cfg.models[0]
    assert model['type'] is ETCBenchOpenAISDK
    assert model['path'] == 'operator-model'
    assert model['openai_api_base'] == 'http://operator.test/v1'
    assert model['key'] == 'operator-key'
    assert model['timeout'] == 12.5
    assert model['max_out_len'] == 256
    assert model['temperature'] == 0.0
    assert model['batch_size'] == 128
    assert model['max_workers'] == 128
    assert model['retry'] == 99
    assert model['extra_body'] == {
        'chat_template_kwargs': {
            'enable_thinking': False
        }
    }


def test_evaluator_is_registered_for_opencompass():
    from opencompass.registry import (ICL_EVALUATORS, ICL_PROMPT_TEMPLATES,
                                      MODELS)

    assert ICL_EVALUATORS.get('ETCBenchEvaluator') is ETCBenchEvaluator
    assert ICL_EVALUATORS.get(
        'opencompass.datasets.ETCBenchEvaluator') is ETCBenchEvaluator
    assert MODELS.get('ETCBenchOpenAISDK') is ETCBenchOpenAISDK
    assert ICL_PROMPT_TEMPLATES.get(
        'ETCBenchPromptTemplate') is ETCBenchPromptTemplate


def test_refusal_becomes_invalid_prediction(monkeypatch):
    import openai

    captured = []

    class FakeCompletions:

        def create(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=None, refusal='refused'),
                    finish_reason='stop')
            ])

    class FakeOpenAI:

        def __init__(self, *args, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(openai, 'OpenAI', FakeOpenAI)
    model = ETCBenchOpenAISDK(
        path='test-model',
        key='test-key',
        openai_api_base='http://unit.test/v1',
        tokenizer_path='gpt-4',
        max_seq_len=4096,
        max_workers=1,
        query_per_second=1000,
        retry=99,
        timeout=5,
        temperature=0.0,
    )
    template = ETCBenchPromptTemplate(messages=[
        {'role': 'system', 'content': 'canonicalize'},
        {'role': 'user', 'content': '{text}'},
    ])
    messages = template.generate_item({'text': 'canonicalize',
                                       'id': 'eabc'})
    raw = model.generate_from_template(
        [messages], max_out_len=256)
    prediction = etc_bench_postprocess(raw[0])
    assert prediction == {
        'canonical_text': None,
        'status': 'error',
        'error': 'refusal',
    }
    assert len(captured) == 1
    assert captured[0]['extra_headers'][
        'x-compassistant-judge-call-id'] == 'eabc:inference:canonicalize'
    assert captured[0]['messages'][-1] == {
        'role': 'user',
        'content': 'canonicalize',
    }

    class OnePairScorer:

        def score(self, candidates, references):
            return None, None, [0.5] * len(candidates)

    _mock_bert_scorer(monkeypatch, lambda **kwargs: OnePairScorer())
    report = ETCBenchEvaluator().score(
        [prediction, 'same'], [
            _side_row('en', '1', 'a', 'alpha', 'beta', 'category',
                      'phenomenon'),
            _side_row('en', '1', 'b', 'alpha', 'beta', 'category',
                      'phenomenon'),
        ])
    detail = report['details'][0]
    assert detail['valid'] is False
    assert detail['status_a'] == 'error'
    assert detail['error_a'] == 'refusal'
    assert detail['canonical_a'] is None
    assert detail['canonical_b'] == 'same'
    assert detail['score'] == 0


def test_response_classification_preserves_final_content():
    def response(content,
                 finish_reason='stop',
                 reasoning=None,
                 refusal=None):
        message = SimpleNamespace(content=content, refusal=refusal)
        if reasoning is not None:
            message.reasoning_content = reasoning
        return SimpleNamespace(choices=[
            SimpleNamespace(message=message, finish_reason=finish_reason)
        ])

    assert etc_bench._unusable_response_reason(response('')) is None
    assert etc_bench._unusable_response_reason(
        response('', finish_reason='length')) is None
    assert etc_bench._unusable_response_reason(
        response('', finish_reason='tool_calls')
    ) == 'no_final_content:tool_calls'
    assert etc_bench._unusable_response_reason(
        response(None)) == 'no_final_content:stop'
    assert etc_bench._unusable_response_reason(
        response('answer', reasoning={'unexpected': 'shape'})) is None
    assert etc_bench._unusable_response_reason(
        response(None, reasoning='thinking')) == 'reasoning_only'
    assert etc_bench._unusable_response_reason(
        response('', finish_reason='content_filter')) == 'content_filter'
    assert etc_bench._unusable_response_reason(
        response('answer', refusal='refused')) == 'refusal'
    assert etc_bench._unusable_response_reason(
        response(['not', 'text'])) == 'invalid_content'


@pytest.mark.parametrize(
    'choices',
    [{'unexpected': []}, 7],
    ids=['mapping', 'numeric'],
)
def test_malformed_choices_are_invalid_without_retry(monkeypatch, choices):
    calls = []

    class FakeCompletions:

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=choices)

    class OnePairScorer:

        def score(self, candidates, references):
            return None, None, [0.5] * len(candidates)

    model = _provider_model(monkeypatch, FakeCompletions(), retry=99)
    outputs = _canonicalize(model, 'canonicalize me')
    assert outputs == [{
        'canonical_text': None,
        'status': 'error',
        'error': 'invalid_choices',
    }]
    assert len(calls) == 1

    _mock_bert_scorer(monkeypatch, lambda **kwargs: OnePairScorer())
    report = ETCBenchEvaluator().score(
        [outputs[0], 'same'], [
            _side_row('en', '1', 'a', 'alpha', 'beta', 'category',
                      'phenomenon'),
            _side_row('en', '1', 'b', 'alpha', 'beta', 'category',
                      'phenomenon'),
        ])
    detail = report['details'][0]
    assert report['overall']['total'] == 1
    assert detail['valid'] is False
    assert detail['status_a'] == 'error'
    assert detail['error_a'] == 'invalid_choices'
    assert detail['canonical_a'] is None
    assert detail['score'] == 0


def test_production_prediction_path_with_mocked_provider(monkeypatch):
    import openai
    from opencompass.datasets.etc_bench import ETC_BENCH_SYSTEM_PROMPT

    captured = []

    class FakeCompletions:

        def create(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='  canonical  ',
                                            refusal=None,
                                            reasoning_content='thinking'),
                    finish_reason='stop')
            ])

    class FakeOpenAI:

        def __init__(self, *args, **kwargs):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(openai, 'OpenAI', FakeOpenAI)
    model = ETCBenchOpenAISDK(
        path='test-model',
        key='test-key',
        openai_api_base='http://unit.test/v1',
        tokenizer_path='gpt-4',
        max_seq_len=4096,
        max_workers=1,
        query_per_second=1000,
        retry=1,
        timeout=5,
        temperature=0.0,
        extra_body={'chat_template_kwargs': {
            'enable_thinking': False
        }},
    )
    template = ETCBenchPromptTemplate(messages=[
        {'role': 'system', 'content': ETC_BENCH_SYSTEM_PROMPT},
        {'role': 'user', 'content': '{text}'},
    ])
    messages = template.generate_item({'text': 'canonicalize me',
                                       'id': 'eabc'})
    outputs = model.generate_from_template([messages], max_out_len=256)
    assert outputs == [{
        'canonical_text': '  canonical  ',
        'status': 'ok',
        'error': None,
    }]
    assert etc_bench_postprocess(outputs[0]) == {
        'canonical_text': 'canonical',
        'status': 'ok',
        'error': None,
    }
    request = captured[0]
    assert request['messages'] == [
        {'role': 'system', 'content': ETC_BENCH_SYSTEM_PROMPT},
        {'role': 'user', 'content': 'canonicalize me'},
    ]
    assert request['max_tokens'] == 256
    assert request['temperature'] == 0.0
    assert request['extra_body'] == {
        'chat_template_kwargs': {
            'enable_thinking': False
        }
    }
    assert request['extra_headers'][
        'x-compassistant-judge-call-id'] == 'eabc:inference:canonicalize'


def _provider_model(monkeypatch, completions, retry=1):
    import openai

    class FakeOpenAI:

        def __init__(self, *args, **kwargs):
            self.chat = SimpleNamespace(completions=completions)

    monkeypatch.setattr(openai, 'OpenAI', FakeOpenAI)
    return ETCBenchOpenAISDK(
        path='test-model',
        key='test-key',
        openai_api_base='http://unit.test/v1',
        tokenizer_path='gpt-4',
        max_seq_len=4096,
        max_workers=1,
        query_per_second=1000,
        retry=retry,
        timeout=5,
        temperature=0.0,
    )


def _canonicalize(model, text):
    template = ETCBenchPromptTemplate(messages=[
        {'role': 'system', 'content': 'canonicalize'},
        {'role': 'user', 'content': '{text}'},
    ])
    messages = template.generate_item({'text': text, 'id': 'eabc'})
    return model.generate_from_template([messages], max_out_len=256)


def test_non_string_reasoning_does_not_invalidate_final_content(monkeypatch):
    calls = []

    class FakeCompletions:

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=' final text ',
                        refusal=None,
                        reasoning_content={'unexpected': 'shape'},
                    ),
                    finish_reason='stop')
            ])

    model = _provider_model(monkeypatch, FakeCompletions())
    outputs = _canonicalize(model, 'canonicalize me')
    assert outputs == [{
        'canonical_text': ' final text ',
        'status': 'ok',
        'error': None,
    }]
    assert len(calls) == 1


def test_empty_length_response_is_ok_without_retry(monkeypatch):
    calls = []

    class FakeCompletions:

        def create(self, **kwargs):
            calls.append(kwargs)
            return SimpleNamespace(choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content='', refusal=None),
                    finish_reason='length')
            ])

    model = _provider_model(monkeypatch, FakeCompletions(), retry=99)
    outputs = _canonicalize(model, 'canonicalize me')
    assert outputs == [{
        'canonical_text': '',
        'status': 'ok',
        'error': None,
    }]
    assert len(calls) == 1
