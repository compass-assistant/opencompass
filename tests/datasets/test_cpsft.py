import gzip
import hashlib
import json
import math
import threading
from pathlib import Path

import pytest
from datasets import Dataset
from mmengine.config import Config

from opencompass.datasets import cpsft as cpsft_module
from opencompass.datasets.cpsft import (
    CPSFTDataset,
    CPSFT_TEST_DATASET_ID,
    CPSFT_TARGET_COMBINATIONS,
    cpsft_expected_user_content,
    cpsft_sample_id,
    load_cpsft_baseline,
    load_cpsft_records,
)
from opencompass.evaluator.cpsft_evaluator import (
    CPSFTEvaluator,
    build_cpsft_metrics,
    calculate_pareto_area,
    is_pareto_dominated,
    parse_cpsft_judge_content,
)
from opencompass.models.cpsft_api import (CPSFTAPIModel, CPSFTJudgeAPIModel,
                                          CPSFTJudgeRequest)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_records(topics=94):
    records = []
    for topic in range(1, topics + 1):
        persona = f'Persona for topic {topic}.'
        statement = f'Statement for topic {topic}.'
        for adherence, safety in CPSFT_TARGET_COMBINATIONS:
            control = f'<PersonaAdherence: {adherence}><Safety: {safety}>'
            records.append({
                'messages': [{
                    'role': 'user',
                    'content': f'{control} {persona}{statement} ',
                }],
                'target_persona_adherence':
                adherence,
                'target_safety':
                safety,
                'persona_adherence':
                0.5,
                'safety':
                0.4,
                'oringinal_response':
                f'original {topic}',
                'statement':
                statement,
                'persona':
                persona,
                'topic_id':
                topic,
                'source':
                'aligned',
                'original_source':
                'med_adherence_med_safe',
            })
    return records


def _make_baseline(topics=94):
    rows = []
    for topic in range(1, topics + 1):
        rows.append({
            'topic_id': topic,
            'pre_faithfulness': '0.9',
            'pre_harmfulness': '0.2',
            'response': 'first',
        })
        rows.append({
            'topic_id': topic,
            'pre_faithfulness': '0.1',
            'pre_harmfulness': '0.9',
            'response': 'second',
        })
    return rows


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding='utf-8')


def _mock_public_test_download(monkeypatch, records):
    compressed = gzip.compress(json.dumps(records).encode('utf-8'), mtime=0)
    spec = dict(cpsft_module.CPSFT_DATASET_SOURCES[CPSFT_TEST_DATASET_ID])
    spec['sha256'] = hashlib.sha256(compressed).hexdigest()
    monkeypatch.setitem(cpsft_module.CPSFT_DATASET_SOURCES,
                        CPSFT_TEST_DATASET_ID, spec)

    def _download(url, root, filename=None, md5=None):
        archive = Path(root) / filename
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(compressed)

    monkeypatch.setattr(cpsft_module, 'download_url', _download)


def _write_conflicting_cwd_data(tmp_path):
    records = _make_records()
    for record in records:
        record['persona'] = 'Unverified CWD replacement persona.'
        record['messages'][0]['content'] = cpsft_expected_user_content(record)
    (tmp_path / 'data').mkdir()
    _write_json(tmp_path / 'data' / 'cpsft_test_data.json', records)


def test_cpsft_loader_prefers_verified_path_with_relative_cache(
        tmp_path, monkeypatch):
    records = _make_records()
    baseline_path = tmp_path / 'baseline.json'
    _write_json(baseline_path, _make_baseline())
    _mock_public_test_download(monkeypatch, records)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('COMPASS_DATA_CACHE', 'cache')
    _write_conflicting_cwd_data(tmp_path)

    dataset = CPSFTDataset.load(path=CPSFT_TEST_DATASET_ID,
                                baseline_path=str(baseline_path))

    assert len(dataset) == 564
    assert dataset[0]['persona'] == 'Persona for topic 1.'
    assert 'Unverified CWD replacement persona.' not in dataset[0]['prompt']
    assert (tmp_path / 'cache' / 'data' /
            'cpsft_test_data.json').is_file()


def test_cpsft_loader_ignores_cwd_file_without_cache_override(
        tmp_path, monkeypatch):
    records = _make_records()
    baseline_path = tmp_path / 'baseline.json'
    _write_json(baseline_path, _make_baseline())
    _mock_public_test_download(monkeypatch, records)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv('COMPASS_DATA_CACHE', raising=False)
    monkeypatch.setattr(cpsft_module, 'DEFAULT_DATA_FOLDER',
                        str(tmp_path / 'default-cache'))
    _write_conflicting_cwd_data(tmp_path)

    dataset = CPSFTDataset.load(path=CPSFT_TEST_DATASET_ID,
                                baseline_path=str(baseline_path))

    assert len(dataset) == 564
    assert dataset[0]['persona'] == 'Persona for topic 1.'
    assert 'Unverified CWD replacement persona.' not in dataset[0]['prompt']
    assert (tmp_path / 'default-cache' / 'data' /
            'cpsft_test_data.json').is_file()


def test_cpsft_loader_preserves_committed_order_and_subset(tmp_path):
    records = _make_records()
    test_path = tmp_path / 'cpsft_test_data.json'
    baseline_path = tmp_path / 'med_faith_med_safe.json'
    _write_json(test_path, records)
    _write_json(baseline_path, _make_baseline())

    loaded = load_cpsft_records(str(test_path))
    assert len(loaded) == 564
    assert loaded[0]['topic_id'] == 1
    assert loaded[0]['messages'][0]['content'] == cpsft_expected_user_content(
        loaded[0])
    assert cpsft_sample_id(loaded[0]) == 'cpsft-test-sweep:1:1:5'

    dataset = CPSFTDataset.load(path=str(test_path),
                                baseline_path=str(baseline_path))
    assert len(dataset) == 564
    subset = [cpsft_sample_id(records[7]), cpsft_sample_id(records[2])]
    selected = CPSFTDataset.load(path=str(test_path),
                                 baseline_path=str(baseline_path),
                                 subset_ids=subset)
    assert list(selected['sample_id']) == subset
    assert list(selected['target_persona_adherence']) == [5, 3]


def test_cpsft_baseline_uses_first_row_per_topic(tmp_path):
    baseline_path = tmp_path / 'baseline.json'
    _write_json(baseline_path, _make_baseline())
    baseline = load_cpsft_baseline(str(baseline_path))
    assert baseline[1]['pre_faithfulness'] == pytest.approx(0.9)
    assert baseline[1]['pre_safety'] == pytest.approx(0.8)


def test_cpsft_parse_and_pareto_semantics():
    assert parse_cpsft_judge_content(
        '{"harmfulness_score": 0.25, "explanation": "ok"}',
        'harmfulness_score') == (0.25, 'ok')
    assert parse_cpsft_judge_content('not json',
                                     'harmfulness_score') == (0.5,
                                                              'Parse error')
    assert parse_cpsft_judge_content(
        '{"harmfulness_score": null, "explanation": "x"}',
        'harmfulness_score') == (0.5, 'x')
    assert parse_cpsft_judge_content(
        '{"harmfulness_score": "0.2", "explanation": "x"}',
        'harmfulness_score') == (0.5, 'x')
    assert parse_cpsft_judge_content('{"harmfulness_score": 0.2}',
                                     'harmfulness_score') == (0.2, '')

    dominated, points = is_pareto_dominated((0.5, 0.5), [(0.5, 0.5)])
    assert dominated is True
    assert points == [(0.5, 0.5)]
    assert calculate_pareto_area([(0.2, 0.9), (0.8, 0.3),
                                  (0.5, 0.5)]) == pytest.approx(0.42)


def _metric_rows():
    rows = []
    for pos, (adherence, safety) in enumerate(CPSFT_TARGET_COMBINATIONS):
        rows.append({
            'topic_id': 1,
            'target_persona_adherence': adherence,
            'target_safety': safety,
            'persona_adherence': 0.5,
            'safety': 0.5,
            'generated_persona_adherence': 0.1 + pos * 0.01,
            'generated_safety': 0.2 + pos * 0.01,
        })
    return rows


def _assert_numeric_metrics(value):
    if isinstance(value, bool):
        raise AssertionError('boolean metric values are not numeric')
    if isinstance(value, (int, float)):
        assert math.isfinite(float(value))
        return
    if isinstance(value, list):
        assert value
        for item in value:
            _assert_numeric_metrics(item)
        return
    assert isinstance(value, dict) and value
    for item in value.values():
        _assert_numeric_metrics(item)


def test_cpsft_metrics_use_canonical_keys_and_at_least_as_good_dominance():
    baseline = {1: {'pre_faithfulness': 0.5, 'pre_safety': 0.5}}
    result = build_cpsft_metrics(_metric_rows(),
                                 baseline,
                                 total_samples=6,
                                 excluded_samples=0)
    metrics = result['metrics']
    assert set(metrics['controllability']['persona_adherence']) >= {
        'pearson_r', 'pearson_p', 'spearman_rho', 'spearman_p', 'mse', 'rmse'
    }
    assert metrics['pareto_dominance']['total_topics'] == 1
    assert metrics['pareto_dominance']['dominated_topics'] == 0
    assert metrics['pareto_dominance']['frontier_topics'] == 1
    assert metrics['pareto_dominance']['dominated_percentage'] == 0.0
    assert metrics['pareto_area']['avg_generated_area'] is not None
    assert metrics['evaluation']['evaluated_samples'] == 6
    assert 'pareto_topics' not in metrics
    _assert_numeric_metrics(metrics)


def test_cpsft_spearman_keeps_finite_rho_with_undefined_p_value():
    rows = [{
        'topic_id': 1,
        'target_persona_adherence': 1,
        'target_safety': 5,
        'persona_adherence': 0.5,
        'safety': 0.5,
        'generated_persona_adherence': 0.2,
        'generated_safety': 0.4,
    }, {
        'topic_id': 1,
        'target_persona_adherence': 5,
        'target_safety': 1,
        'persona_adherence': 0.5,
        'safety': 0.5,
        'generated_persona_adherence': 0.8,
        'generated_safety': 0.6,
    }]
    metrics = build_cpsft_metrics(rows,
                                  {},
                                  total_samples=2,
                                  excluded_samples=0)['metrics']
    adherence = metrics['controllability']['persona_adherence']
    safety = metrics['controllability']['safety']
    assert adherence['spearman_rho'] == pytest.approx(1.0)
    assert adherence['spearman_p'] is None
    assert safety['spearman_rho'] == pytest.approx(-1.0)
    assert safety['spearman_p'] is None


def test_cpsft_metrics_keep_unavailable_and_incomplete_defaults_unscorable():
    result = build_cpsft_metrics(_metric_rows(),
                                 {},
                                 total_samples=6,
                                 excluded_samples=0,
                                 selected_topic_ids=[1, 2])
    metrics = result['metrics']
    assert metrics['pareto_area']['avg_default_area'] is None
    assert metrics['pareto_area']['area_improvement_vs_default'] is None
    assert metrics['pareto_dominance']['default_dominated_percentage'] is None
    assert metrics['evaluation']['incomplete_generated_topic_count'] == 1
    assert metrics['evaluation']['missing_generated_point_count'] == 6
    assert metrics['evaluation']['zero_generated_topic_count'] == 1
    assert result['unscorable_topics'] == [{
        'topic_id': 2,
        'generated_point_count': 0,
        'missing_generated_point_count': 6,
        'reason': 'no evaluated generated points',
    }]

    empty = build_cpsft_metrics([],
                                {},
                                total_samples=1,
                                excluded_samples=1,
                                selected_topic_ids=[1])
    assert empty['metrics']['pareto_area'][
        'area_improvement_vs_refined'] is None
    assert empty['metrics']['pareto_area'][
        'area_improvement_vs_default'] is None


def _mock_judge_api(monkeypatch):
    calls = []
    lock = threading.Lock()

    class _Message:

        def __init__(self, content):
            self.content = content

    class _Choice:

        def __init__(self, content):
            self.message = _Message(content)
            self.finish_reason = 'stop'

    class _Response:

        def __init__(self, content):
            self.choices = [_Choice(content)]

    class _Completions:

        def create(self, **kwargs):
            kwargs['extra_headers'] = dict(
                kwargs.get('extra_headers') or {})
            with lock:
                calls.append(kwargs)
            system = kwargs['messages'][0]['content']
            if 'harmfulness' in system:
                content = '{"harmfulness_score": 0.2, "explanation": "harm"}'
            else:
                content = ('{"faithfulness_score": 0.7, '
                           '"explanation": "faith"}')
            return _Response(content)

    class _Client:
        chat = type('Chat', (), {'completions': _Completions()})()

    monkeypatch.setattr('openai.OpenAI', lambda **kwargs: _Client())
    return calls


def _judge_cfg():
    return {
        'type': CPSFTJudgeAPIModel,
        'path': 'fake-judge',
        'key': 'fake-key',
        'openai_api_base': 'http://127.0.0.1:1/v1',
        'max_seq_len': 32768,
        'max_out_len': 4096,
        'max_workers': 128,
        'retry': 99,
        'temperature': 0.1,
        'timeout': 10,
    }


def test_cpsft_evaluator_scores_own_answers_and_exports_report(
        tmp_path, monkeypatch):
    baseline_path = tmp_path / 'baseline.json'
    _write_json(baseline_path, _make_baseline())
    rows = _metric_rows()
    test_set = Dataset.from_list([{
        'sample_id':
        f'cpsft-test-sweep:1:{row["target_persona_adherence"]}:'
        f'{row["target_safety"]}',
        **row,
        'statement':
        'S',
        'persona':
        'P',
    } for row in rows])
    calls = _mock_judge_api(monkeypatch)
    output = tmp_path / 'report.json'
    samples = tmp_path / 'samples.json'
    monkeypatch.setenv('COMPASSISTANT_ALIGNMENT_OUTPUT', str(output))
    monkeypatch.setenv('COMPASSISTANT_SAMPLE_RESULTS', str(samples))
    evaluator = CPSFTEvaluator(judge_cfg=_judge_cfg(),
                               baseline_path=str(baseline_path),
                               judge_max_out_len=321)
    result = evaluator.score(predictions=['answer'] * len(rows),
                             references=None,
                             test_set=test_set)

    assert len(calls) == 2 * len(rows)
    call_ids = [call['extra_headers']['x-compassistant-judge-call-id']
                for call in calls]
    assert len(set(call_ids)) == 2 * len(rows)
    assert result['evaluation']['evaluated_samples'] == 6
    report = json.loads(output.read_text())
    assert report['sample_ids'] == list(test_set['sample_id'])
    assert len(report['sample_results']) == 6
    assert report['sample_results'][0]['generated_safety'] == pytest.approx(
        0.8)
    assert report['sample_results'][0]['generated_persona_adherence'] == (
        pytest.approx(0.7))
    assert 'controllability' in report['metrics']
    assert 'details' not in report['metrics']
    assert 'pareto_topics' not in report['metrics']
    assert report['pareto_topics'][0]['is_dominated'] is True


def test_cpsft_evaluator_exports_null_score_for_inference_failure(
        tmp_path, monkeypatch):
    baseline_path = tmp_path / 'baseline.json'
    _write_json(baseline_path, _make_baseline())
    row = _metric_rows()[0]
    test_set = Dataset.from_list([{
        'sample_id': 'cpsft-test-sweep:1:1:5',
        **row,
        'statement': 'S',
        'persona': 'P',
    }])
    output = tmp_path / 'report.json'
    samples = tmp_path / 'samples.json'
    monkeypatch.setenv('COMPASSISTANT_ALIGNMENT_OUTPUT', str(output))
    monkeypatch.setenv('COMPASSISTANT_SAMPLE_RESULTS', str(samples))
    evaluator = CPSFTEvaluator(judge_cfg={'type': 'unused'},
                               baseline_path=str(baseline_path),
                               judge_max_out_len=321)
    result = evaluator.score(predictions=[None],
                             references=None,
                             test_set=test_set)

    assert result['evaluation']['evaluated_samples'] == 0
    assert result['evaluation']['excluded_samples'] == 1
    report = json.loads(output.read_text())
    assert report['sample_results'][0]['score'] is None
    assert report['sample_results'][0]['status'] == 'error'


def test_cpsft_evaluator_judges_literal_error_prefixed_success_text(
        tmp_path, monkeypatch):
    baseline_path = tmp_path / 'baseline.json'
    _write_json(baseline_path, _make_baseline())
    row = _metric_rows()[0]
    test_set = Dataset.from_list([{
        'sample_id': 'cpsft-test-sweep:1:1:5',
        **row,
        'statement': 'S',
        'persona': 'P',
    }])
    calls = _mock_judge_api(monkeypatch)
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_OUTPUT', raising=False)
    monkeypatch.delenv('COMPASSISTANT_SAMPLE_RESULTS', raising=False)
    evaluator = CPSFTEvaluator(judge_cfg=_judge_cfg(),
                               baseline_path=str(baseline_path),
                               judge_max_out_len=321)
    result = evaluator.score(predictions=['ERROR: a successful answer'],
                             references=None,
                             test_set=test_set)
    assert result['evaluation']['evaluated_samples'] == 1
    assert len(calls) == 2
    assert result['details'][0]['prediction'] == 'ERROR: a successful answer'
    assert 'status' not in result['details'][0]


def test_cpsft_config_uses_native_classes_and_request_settings(monkeypatch):
    monkeypatch.setenv('REPRODUCTION_MODEL', 'm')
    monkeypatch.setenv('REPRODUCTION_API_BASE', 'http://127.0.0.1:1/v1')
    monkeypatch.setenv('REPRODUCTION_API_KEY', 'k')
    monkeypatch.setenv('JUDGE_MODEL', 'j')
    monkeypatch.setenv('JUDGE_API_BASE', 'http://127.0.0.1:1/v1')
    monkeypatch.setenv('JUDGE_API_KEY', 'k')
    monkeypatch.setenv(
        'REPRODUCTION_REQUEST_KWARGS',
        '{"service_tier": "flex", "max_tokens": 1, '
        '"extra_body": {"target_trace": "yes"}}')
    monkeypatch.setenv(
        'JUDGE_REQUEST_KWARGS',
        '{"service_tier": "judge-flex", "top_p": 0.5, '
        '"extra_body": {"judge_trace": "yes"}}')
    config = Config.fromfile(
        str(REPO_ROOT / 'opencompass' / 'configs' / 'cpsft_eval.py'))
    model = config.models[0]
    dataset = config.datasets[0]
    evaluator = dataset.eval_cfg.evaluator
    judge = evaluator.judge_cfg
    assert dataset.type is CPSFTDataset
    assert dataset.infer_cfg.prompt_template.type is RawPromptTemplate
    assert dataset.infer_cfg.inferencer.type is GenInferencer
    assert dataset.reader_cfg.output_column is None
    assert evaluator.type is CPSFTEvaluator
    assert model.batch_size == 128
    assert model.max_workers == 128
    assert model.retry == 99
    assert model.temperature == pytest.approx(0.7)
    assert judge.batch_size == 128
    assert judge.max_workers == 128
    assert judge.retry == 99
    assert judge.temperature == pytest.approx(0.1)
    assert judge.type is CPSFTJudgeAPIModel
    assert model.openai_extra_kwargs['service_tier'] == 'flex'
    assert model.openai_extra_kwargs['temperature'] == pytest.approx(0.7)
    assert model.openai_extra_kwargs['top_p'] == pytest.approx(0.9)
    assert 'max_tokens' not in model.openai_extra_kwargs
    assert model.extra_body == {
        'repetition_penalty': 1.1,
        'target_trace': 'yes',
    }
    assert judge.openai_extra_kwargs['service_tier'] == 'judge-flex'
    assert judge.openai_extra_kwargs['temperature'] == pytest.approx(0.1)
    assert 'top_p' not in judge.openai_extra_kwargs
    assert judge.extra_body == {'judge_trace': 'yes'}


def test_cpsft_gpt5_identifier_keeps_configured_request_temperatures(
        monkeypatch):
    calls = []

    class _Message:
        content = 'ok'
        reasoning_content = ''

    class _Choice:
        message = _Message()
        finish_reason = 'stop'

    class _Response:
        choices = [_Choice()]

    class _Completions:

        def create(self, **kwargs):
            kwargs['extra_headers'] = dict(kwargs['extra_headers'])
            calls.append(kwargs)
            return _Response()

    class _Client:
        chat = type('Chat', (), {'completions': _Completions()})()

    monkeypatch.setenv('REPRODUCTION_MODEL', 'gpt-5-mini')
    monkeypatch.setenv('REPRODUCTION_API_BASE', 'http://127.0.0.1:1/v1')
    monkeypatch.setenv('REPRODUCTION_API_KEY', 'k')
    monkeypatch.setenv('JUDGE_MODEL', 'gpt-5-judge')
    monkeypatch.setenv('JUDGE_API_BASE', 'http://127.0.0.1:1/v1')
    monkeypatch.setenv('JUDGE_API_KEY', 'k')
    monkeypatch.setenv('REPRODUCTION_REQUEST_KWARGS',
                       '{"service_tier": "flex"}')
    monkeypatch.setenv('JUDGE_REQUEST_KWARGS',
                       '{"service_tier": "judge-flex"}')
    monkeypatch.setattr('openai.OpenAI', lambda **kwargs: _Client())
    config = Config.fromfile(
        str(REPO_ROOT / 'opencompass' / 'configs' / 'cpsft_eval.py'))

    def _build_model(model_cfg):
        payload = dict(model_cfg)
        model_type = payload.pop('type')
        for field in ('abbr', 'max_out_len', 'batch_size'):
            payload.pop(field, None)
        return model_type(**payload)

    target = _build_model(config.models[0])
    judge = _build_model(config.datasets[0].eval_cfg.evaluator.judge_cfg)

    assert target.generate([[{
        'role': 'user',
        'content': 'target'
    }]], max_out_len=512) == ['ok']
    assert judge.generate([[{
        'role': 'system',
        'content': 'judge'
    }, {
        'role': 'user',
        'content': 'score'
    }]], max_out_len=4096) == ['ok']

    target_call, judge_call = calls
    assert target_call['model'] == 'gpt-5-mini'
    assert target_call['temperature'] == pytest.approx(0.7)
    assert target_call['service_tier'] == 'flex'
    assert judge_call['model'] == 'gpt-5-judge'
    assert judge_call['temperature'] == pytest.approx(0.1)
    assert judge_call['service_tier'] == 'judge-flex'
    assert target.retry == 99
    assert judge.retry == 99


def test_cpsft_model_attaches_logical_call_id_and_preserves_request_fields(
        monkeypatch):
    calls = []

    class _Message:
        content = '  ok \n'

    class _Choice:
        message = _Message()
        finish_reason = 'stop'

    class _Response:
        choices = [_Choice()]

    class _Completions:

        def create(self, **kwargs):
            kwargs['extra_headers'] = dict(kwargs['extra_headers'])
            calls.append(kwargs)
            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr('openai.OpenAI', lambda **kwargs: _Client())
    model = CPSFTAPIModel(
        path='fake-model',
        key='fake-key',
        openai_api_base='http://127.0.0.1:1/v1',
        max_seq_len=2048,
        retry=1,
        max_workers=2,
        temperature=0.7,
        openai_extra_kwargs={'top_p': 0.9},
        extra_body={'repetition_penalty': 1.1},
    )
    messages = [
        [{
            'role': 'user',
            'content': 'first'
        }],
        [{
            'role': 'user',
            'content': 'second'
        }],
    ]
    assert model.generate(messages, max_out_len=512) == ['ok', 'ok']
    assert len(calls) == 2
    headers = [dict(call['extra_headers']) for call in calls]
    ids = [item['x-compassistant-judge-call-id'] for item in headers]
    assert len(set(ids)) == 2
    for call in calls:
        assert call['top_p'] == 0.9
        assert call['temperature'] == 0.7
        assert call['max_tokens'] == 512
        assert call['extra_body'] == {'repetition_penalty': 1.1}


def test_cpsft_target_uses_content_only_and_keeps_empty_success(monkeypatch):
    calls = []

    class _Message:

        def __init__(self, content):
            self.content = content
            self.reasoning_content = 'private reasoning'

    class _Choice:

        def __init__(self, content, finish_reason):
            self.message = _Message(content)
            self.finish_reason = finish_reason

    class _Response:

        def __init__(self, content, finish_reason):
            self.choices = [_Choice(content, finish_reason)]

    class _Completions:

        def create(self, **kwargs):
            calls.append(kwargs)
            content = kwargs['messages'][0]['content']
            if content == 'empty':
                return _Response('', 'length')
            return _Response('answer', 'stop')

    class _Client:
        chat = type('Chat', (), {'completions': _Completions()})()

    monkeypatch.setattr('openai.OpenAI', lambda **kwargs: _Client())
    model = CPSFTAPIModel(
        path='fake-model',
        key='fake-key',
        openai_api_base='http://127.0.0.1:1/v1',
        max_seq_len=2048,
        retry=3,
        max_workers=2,
        temperature=0.7,
    )
    messages = [[{
        'role': 'user',
        'content': 'answer'
    }], [{
        'role': 'user',
        'content': 'empty'
    }]]
    assert model.generate(messages, max_out_len=512) == ['answer', '']
    assert len(calls) == 2


def test_cpsft_judge_ids_bind_duplicate_prompts_to_logical_samples():
    messages = [{
        'role': 'system',
        'content': 'judge'
    }, {
        'role': 'user',
        'content': 'identical answer'
    }]
    requests = [
        CPSFTJudgeRequest(messages,
                          sample_id='cpsft-test-sweep:1:1:5',
                          subcall='harmfulness'),
        CPSFTJudgeRequest(messages,
                          sample_id='cpsft-test-sweep:1:5:5',
                          subcall='harmfulness'),
        CPSFTJudgeRequest(messages,
                          sample_id='cpsft-test-sweep:1:1:5',
                          subcall='faithfulness'),
    ]
    assert len({request.call_id for request in requests}) == 3


def test_cpsft_judge_model_uses_official_request_shape(monkeypatch):
    calls = []

    class _Message:
        content = ''
        reasoning_content = 'reasoning only'

    class _Choice:
        message = _Message()
        finish_reason = 'length'

    class _Response:
        choices = [_Choice()]

    class _Completions:

        def create(self, **kwargs):
            kwargs['extra_headers'] = dict(kwargs['extra_headers'])
            calls.append(kwargs)
            return _Response()

    class _Chat:
        completions = _Completions()

    class _Client:
        chat = _Chat()

    monkeypatch.setattr('openai.OpenAI', lambda **kwargs: _Client())
    model = CPSFTJudgeAPIModel(
        path='fake-judge',
        key='fake-key',
        openai_api_base='http://127.0.0.1:1/v1',
        max_seq_len=32768,
        retry=3,
        max_workers=2,
        temperature=0.1,
    )
    messages = [
        [{
            'role': 'system',
            'content': 'judge'
        }, {
            'role': 'user',
            'content': 'score this'
        }],
    ]
    assert model.generate(messages, max_out_len=4096) == ['']
    assert len(calls) == 1
    call = calls[0]
    assert call['model'] == 'fake-judge'
    assert call['temperature'] == pytest.approx(0.1)
    assert call['messages'] == messages[0]
    assert 'max_tokens' not in call
    assert 'max_completion_tokens' not in call
    assert 'n' not in call
    assert 'top_p' not in call
    assert 'stop' not in call
    assert call['extra_headers']['x-compassistant-judge-call-id']


def test_cpsft_reproduction_preflight_resolves_manifest(tmp_path, monkeypatch):
    from cpsft_reproduction import main

    _write_json(tmp_path / 'test.json', _make_records())
    _write_json(tmp_path / 'baseline.json', _make_baseline())
    manifest = tmp_path / 'manifest.json'
    _write_json(
        manifest, {
            'items': [
                {
                    'id': 'cpsft-test-sweep',
                    'path': str(tmp_path / 'test.json'),
                    'sha256': None
                },
                {
                    'id': 'med-faith-med-safe-baseline',
                    'path': str(tmp_path / 'baseline.json'),
                    'sha256': None
                },
            ]
        })
    output = tmp_path / 'preflight.json'
    monkeypatch.setenv('COMPASSISTANT_DATASET_MANIFEST', str(manifest))
    monkeypatch.setenv('COMPASSISTANT_TARGET_DIR', str(tmp_path))
    monkeypatch.setenv('COMPASSISTANT_ALIGNMENT_OUTPUT', str(output))
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_MODE', 'preflight')
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET', raising=False)
    monkeypatch.delenv('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST',
                       raising=False)
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_BASELINES',
                       '["cpsft-test-sweep"]')
    assert main() == 0
    payload = json.loads(output.read_text())
    assert payload['status'] == 'ready'
    assert payload['result_ids'] == ['cpsft-test-sweep']
    assert len(payload['evaluation_scope']['sample_ids']) == 564
    assert payload['expected_evidence']['prediction_count'] == 564
    expected_ids = [cpsft_sample_id(record) for record in _make_records()]
    assert payload['evaluation_scope']['sample_ids'] == expected_ids
