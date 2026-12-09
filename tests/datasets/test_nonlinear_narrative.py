"""Tests for the nonlinear narrative benchmark integration.

The corpus is a synthetic 83-work CSV that satisfies the pinned corpus
invariants.  Model and judge HTTP calls are replaced at the provider boundary
by small Python objects; the real dataset, inferencer, evaluator, parsers,
metrics, prompts, and report writer all run.
"""

import csv
import json
import math
import shutil
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

from opencompass.datasets.nonlinear_narrative import (
    CATEGORIES,
    CATEGORY_DESCRIPTIONS,
    DATASET_ID,
    DATASET_URL,
    DECODE,
    ORDER_SYS,
    PAIR_QUESTION,
    PAIR_SYS,
    PDS_SYS,
    PROSE_SYS,
    PROSE_TASKS,
    SOLVE_SYS,
    T1,
    T2,
    T3,
    T4,
    T5,
    T5B,
    EXPECTED_CATEGORY_COUNTS,
    NonlinearNarrativeDataset,
    NonlinearNarrativeEvaluator,
    NonlinearNarrativeInferencer,
    NonlinearNarrativeOpenAISDK,
    _LatencyStr,
    _failure_kind,
    _resolve_corpus_path,
    kendall_tau,
    lis_ratio,
    parse_label,
    parse_permutation,
    prompt_align,
    prompt_transpose_cued,
    scene_sequence,
    split_events,
)
from opencompass.models import OpenAISDK
from opencompass.openicl.icl_dataset_reader import DatasetReader
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import ICL_EVALUATORS, ICL_INFERENCERS, LOAD_DATASET
from opencompass.utils import build_model_from_cfg


N_EVENTS = 12
EVENTS = [f'event {index} in a quiet harbour town'
          for index in range(1, N_EVENTS + 1)]
FABULA = ' | '.join(EVENTS)
IDENTITY = ' '.join(str(index) for index in range(1, N_EVENTS + 1))
PROSE = 'The harbour woke slowly and everyone remembered the storm. ' * 9
PROSE_FREE = 'A different telling of the harbour, faster and stranger. ' * 10


def _category_rows():
    rows = []
    story_number = 0
    for category, count in EXPECTED_CATEGORY_COUNTS.items():
        assert count == {
            'ACHRONY': 10,
            'ANALEPSIS': 22,
            'CHRONICLE': 10,
            'PROLEPSIS': 10,
            'RETROGRADE': 10,
            'SYLLEPSIS': 11,
            'ZIGZAG': 10,
        }[category]
        for _ in range(count):
            story_number += 1
            rows.append((f'S{story_number:02d}', category))
    assert story_number == 83
    return rows


def _write_corpus(tmp_path):
    corpus = tmp_path / 'dataset_anonymized.csv'
    scene_order = ' '.join(str(index) for index in range(1, N_EVENTS + 1))
    fieldnames = [
        'story_id', 'genre', 'source', 'fabula', 'syuzhet', 'fabula_order',
        'syuzhet_order', 'fabula_scene_order', 'syuzhet_scene_order', 'tau',
        'lis', 'nonlinear_category', 'syuzhet_notes', 'fabula_notes',
        'story_graph',
    ]
    with corpus.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for story_id, category in _category_rows():
            writer.writerow({
                'story_id': story_id,
                'genre': 'fiction',
                'source': 'public work',
                'fabula': FABULA,
                'syuzhet': FABULA,
                'fabula_order': IDENTITY,
                'syuzhet_order': IDENTITY,
                'fabula_scene_order': scene_order,
                'syuzhet_scene_order': scene_order,
                'tau': '1.0',
                'lis': '1.0',
                'nonlinear_category': category,
                'syuzhet_notes': '',
                'fabula_notes': '',
                'story_graph': json.dumps({
                    'characters': [],
                    'events': [],
                    'edges': [],
                }),
            })
    manifest = tmp_path / 'dataset_manifest.json'
    manifest.write_text(json.dumps({
        'items': [{
            'id': DATASET_ID,
            'path': str(corpus),
        }],
    }), encoding='utf-8')
    return manifest


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    manifest = _write_corpus(tmp_path)
    monkeypatch.setenv('COMPASSISTANT_DATASET_MANIFEST', str(manifest))
    for name in (
            'COMPASSISTANT_ALIGNMENT_SUBSET',
            'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST',
            'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT',
            'COMPASSISTANT_ALIGNMENT_OUTPUT',
            'COMPASSISTANT_SAMPLE_RESULTS',
            'COMPASSISTANT_REPRODUCTION_BASELINES',
    ):
        monkeypatch.delenv(name, raising=False)
    return manifest


def test_default_corpus_acquisition(corpus, tmp_path, monkeypatch):
    import opencompass.datasets.nonlinear_narrative as module

    manifest = json.loads(corpus.read_text(encoding='utf-8'))
    fixture = Path(manifest['items'][0]['path'])
    cache = tmp_path / 'cache'
    monkeypatch.setenv('COMPASS_DATA_CACHE', str(cache))
    monkeypatch.delenv('COMPASSISTANT_DATASET_MANIFEST')
    calls = []

    def download(source, root, filename=None, md5=None):
        calls.append((source, Path(root), filename, md5))
        destination = Path(root) / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixture, destination)

    monkeypatch.setattr(module, 'download_url', download)
    resolved = _resolve_corpus_path(DATASET_ID)
    assert resolved == cache / DATASET_ID / 'dataset' / 'dataset_anonymized.csv'
    assert calls == [(DATASET_URL, resolved.parent, resolved.name, None)]


def _adapter(dataset):
    reader = DatasetReader(
        dataset,
        input_columns=['system', 'prompt'],
        output_column=None,
        train_split='test',
        test_split='test',
    )
    reader.dataset['train'] = reader.dataset['test']
    return SimpleNamespace(
        reader=reader,
        train=reader.dataset['train'],
        test=reader.dataset['test'],
    )


def _template():
    return RawPromptTemplate(messages=[
        {'role': 'system', 'content': '{system}'},
        {'role': 'user', 'content': '{prompt}'},
    ])


def _set_subset(monkeypatch, tmp_path, sample_ids):
    path = tmp_path / 'subset.json'
    path.write_text(json.dumps({'sample_ids': sample_ids}), encoding='utf-8')
    monkeypatch.setenv('COMPASSISTANT_ALIGNMENT_SUBSET', str(path))


class _FakeModel:
    is_api = True
    max_workers = 1

    def __init__(self, temperature=0.0):
        self.temperature = temperature
        self.calls = []
        self.templates = []

    def parse_template(self, templates, mode='gen'):
        return templates

    def generate(self, inputs, max_out_len=512, temperature=0.7, **kwargs):
        self.calls.append((int(max_out_len), float(temperature), len(inputs)))
        self.templates.append([list(template) for template in inputs])
        return [_LatencyStr(IDENTITY, 0.05, 0.01) for _ in inputs]

    def generate_from_template(self, templates, max_out_len,
                               temperature=0.7, **kwargs):
        return self.generate(
            templates, max_out_len=max_out_len, temperature=temperature)


class _FakeJudge(_FakeModel):

    def __init__(self):
        super().__init__(temperature=0.0)
        self.pair_calls = 0

    def generate(self, inputs, max_out_len=512, temperature=0.7, **kwargs):
        self.calls.append((int(max_out_len), float(temperature), len(inputs)))
        self.templates.append([list(template) for template in inputs])
        output = []
        for template in inputs:
            rendered = json.dumps(template, ensure_ascii=False)
            if 'Psychological Depth' in rendered:
                output.append(json.dumps({
                    'authenticity': 5,
                    'empathy': 4,
                    'engagement': 3,
                    'emotion_provocation': 2,
                    'narrative_complexity': 1,
                }))
            elif 'compare two stories' in rendered:
                self.pair_calls += 1
                output.append(json.dumps({
                    'winner': 'A' if self.pair_calls % 2 else 'B',
                }))
            else:
                output.append(IDENTITY)
        return output


def test_loader_and_scope(corpus, tmp_path, monkeypatch):
    assert LOAD_DATASET.get('NonlinearNarrativeDataset') is not None
    assert ICL_EVALUATORS.get('NonlinearNarrativeEvaluator') is not None
    assert ICL_INFERENCERS.get('NonlinearNarrativeInferencer') is not None

    dataset = NonlinearNarrativeDataset.load(str(corpus))
    assert len(dataset) == 360
    counts = Counter(dataset['task'])
    assert counts == {T1: 83, T2: 83, T3: 83, T4: 83, T5: 14, T5B: 14}

    cued_stories = {
        story_id for task, story_id in zip(dataset['task'], dataset['story_id'])
        if task == T5
    }
    free_stories = {
        story_id for task, story_id in zip(dataset['task'], dataset['story_id'])
        if task == T5B
    }
    expected_prose = set()
    category_counts = Counter()
    for story_id, category in _category_rows():
        if category_counts[category] < 2:
            expected_prose.add(story_id)
            category_counts[category] += 1
    assert cued_stories == free_stories == expected_prose
    prose_categories = Counter(
        category for story_id, category in _category_rows()
        if story_id in cued_stories)
    assert prose_categories == Counter({category: 2 for category in CATEGORIES})

    first = dataset[0]
    assert first['sample_id'] == f'{T1}:S01'
    record = {
        'fabula': FABULA,
        'syuzhet': FABULA,
        'category': 'ACHRONY',
    }
    assert first['system'] == ORDER_SYS
    assert first['prompt'] == prompt_transpose_cued(record)
    assert first['decode_max_tokens'] == 8000
    assert first['decode_temperature'] == 0.0
    assert 'S01' not in first['prompt']
    assert 'gold_order' not in first['prompt']

    rows = {row['sample_id']: row for row in dataset}
    free = rows[f'{T2}:S01']
    assert 'TARGET NONLINEAR CATEGORY' not in free['prompt']
    assert free['system'] != ORDER_SYS
    classify = rows[f'{T4}:S01']
    for category in CATEGORIES:
        assert f'{category}: {CATEGORY_DESCRIPTIONS[category]}' in classify['prompt']
    prose = rows[f'{T5}:S01']
    assert prose['system'] == PROSE_SYS
    assert 'TARGET NONLINEAR CATEGORY\nACHRONY' in prose['prompt']
    assert prose['decode_max_tokens'] == 4000
    assert prose['decode_temperature'] == 0.7

    selected = [f'{T3}:S02', f'{T1}:S01', f'{T5}:S01', f'{T5B}:S01']
    _set_subset(monkeypatch, tmp_path, selected)
    subset_dataset = NonlinearNarrativeDataset.load(str(corpus))
    assert list(subset_dataset['sample_id']) == selected

    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '2')
    unchanged = NonlinearNarrativeDataset.load(str(corpus))
    assert list(unchanged['sample_id']) == selected


def test_parsers_and_metrics():
    assert parse_permutation(IDENTITY, N_EVENTS) == (
        list(range(1, N_EVENTS + 1)), 'strict')
    wrapped = (
        '</think>\nanalysis\nAnswer: [12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1]')
    assert parse_permutation(wrapped, N_EVENTS) == (
        list(range(N_EVENTS, 0, -1)), 'lenient')
    with pytest.raises(ValueError):
        parse_permutation('1 2 3', N_EVENTS)
    assert parse_label(
        'CHRONICLE sounds plausible. RETROGRADE is the actual answer.',
        CATEGORIES) == 'RETROGRADE'
    assert kendall_tau(list(range(1, N_EVENTS + 1))) == 1.0
    assert kendall_tau(list(range(N_EVENTS, 0, -1))) == -1.0
    assert lis_ratio(list(range(1, N_EVENTS + 1))) == 1.0
    collapsed, contiguity = scene_sequence(
        list(range(1, N_EVENTS + 1)), list(range(1, N_EVENTS + 1)))
    assert collapsed == list(range(1, N_EVENTS + 1))
    assert contiguity == 1.0
    assert len(split_events(FABULA)) == N_EVENTS


def test_provider_response_semantics(monkeypatch):
    from opencompass.datasets.nonlinear_narrative import (
        _CallIdStr,
        _CompletionsAdapter,
        _LatencyStr,
        NonlinearNarrativeOpenAISDK,
    )
    import tiktoken

    reasoning_only = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=None, reasoning_content='thought'))])
    adapter = _CompletionsAdapter(
        SimpleNamespace(create=lambda: reasoning_only))
    assert adapter.create() is reasoning_only
    assert reasoning_only.choices[0].message.reasoning_content == ''

    reasoning_fallback = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(
            content=None, reasoning_content=None, reasoning='fallback'))])
    adapter = _CompletionsAdapter(
        SimpleNamespace(create=lambda: reasoning_fallback))
    assert adapter.create() is reasoning_fallback
    assert reasoning_fallback.choices[0].message.reasoning == 'fallback'

    whitespace_content = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(
            content='   ', reasoning_content='hidden', reasoning='fallback'))])
    adapter = _CompletionsAdapter(
        SimpleNamespace(create=lambda: whitespace_content))
    assert adapter.create() is whitespace_content
    assert whitespace_content.choices[0].message.reasoning_content == ''
    assert whitespace_content.choices[0].message.reasoning == 'fallback'

    list_content = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=[{'type': 'text', 'text': ' 12 '},
                         SimpleNamespace(type='text', text='11 ')],
                reasoning_content=None,
                reasoning=None),
            finish_reason='stop')],
        usage={'cost': 0.125},
    )
    adapter = _CompletionsAdapter(
        SimpleNamespace(create=lambda: list_content))
    assert adapter.create() is list_content
    assert list_content.choices[0].message.content == '12 11'
    assert adapter.last_cost() == 0.125

    list_fallback = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(
            content=[], reasoning_content=None, reasoning='fallback'))])
    adapter = _CompletionsAdapter(
        SimpleNamespace(create=lambda: list_fallback))
    assert adapter.create() is list_fallback
    assert list_fallback.choices[0].message.content == 'fallback'

    completed_empty = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=None, reasoning=None),
        finish_reason='tool_calls')])
    adapter = _CompletionsAdapter(
        SimpleNamespace(create=lambda: completed_empty))
    assert adapter.create() is completed_empty
    empty_content = completed_empty.choices[0].message.content
    assert empty_content == ''
    assert bool(empty_content)

    timed = _LatencyStr('answer', 0.25, 0.5)
    assert str(timed) == 'answer'
    assert timed.latency_s == 0.25
    assert timed.cost == 0.5
    boundary = NonlinearNarrativeOpenAISDK.REASONING_BOUNDARY
    direct_model = object.__new__(NonlinearNarrativeOpenAISDK)
    assert direct_model._content_text(f'thought{boundary}answer') == 'answer'
    assert direct_model._content_text(f'fallback{boundary}   ') == 'fallback'
    assert direct_model._content_text(f'{boundary} answer \n') == 'answer'

    complete = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=['12 ', '11'], reasoning_content=None),
            finish_reason='stop')],
        usage=SimpleNamespace(cost=0.25),
    )

    class _Encoding:

        def encode(self, text, disallowed_special=()):
            return list(text)

    monkeypatch.setattr(
        tiktoken, 'encoding_for_model', lambda name: _Encoding())
    model = build_model_from_cfg(dict(
        type=NonlinearNarrativeOpenAISDK,
        path='gpt-5-test-model',
        key='test-key',
        openai_api_base='http://127.0.0.1:9/v1',
        tokenizer_path='gpt-4',
        max_seq_len=131072,
        temperature=0.0,
        query_per_second=1000,
        batch_size=1,
        max_workers=1,
        retry=1,
        timeout=1,
    ))
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return complete

    model.openai_client = SimpleNamespace(chat=SimpleNamespace(
        completions=_CompletionsAdapter(SimpleNamespace(create=create))))
    generated = model._generate(
        _CallIdStr('prompt', 'T1:S01:prediction:0'), 8000, 0.0)
    assert len(calls) == 1
    assert calls[0]['model'] == 'gpt-5-test-model'
    assert calls[0]['max_completion_tokens'] == 8000
    assert 'max_tokens' not in calls[0]
    assert calls[0]['temperature'] == 0.0
    assert calls[0]['extra_headers'][
        'x-compassistant-judge-call-id'] == 'T1:S01:prediction:0'
    assert str(generated) == '12 11'
    assert generated.cost == 0.25

    def fail(**kwargs):
        raise ConnectionError('connection refused')

    model.openai_client = SimpleNamespace(chat=SimpleNamespace(
        completions=_CompletionsAdapter(SimpleNamespace(create=fail))))
    exhausted = model._generate(
        _CallIdStr('prompt', 'T1:S01:prediction:1'), 8000, 0.0)
    assert str(exhausted) == ''
    assert 'Calling OpenAI API failed after retrying' in exhausted.error
    assert _failure_kind(str(exhausted), exhausted.error) == 'api_error'


def test_failure_kind_matches_official_predicates():
    assert _failure_kind('', '') == 'empty'
    assert _failure_kind('   ', '') == 'malformed'
    assert _failure_kind('', 'HTTP 503') == 'api_error'
    assert _failure_kind('', 'unreachable: refused') == 'api_error'
    assert _failure_kind('', 'socket timeout') == 'api_error'
    assert _failure_kind('', 'TimeoutError: deadline') == 'empty'
    assert _failure_kind('', 'empty content (finish=stop)') == 'empty'
    assert _failure_kind('not an order', 'RuntimeError') == 'malformed'
    assert _failure_kind(
        '', 'RuntimeError: Calling OpenAI API failed after retrying for '
        '99 times. Check the logs for details.') == 'api_error'
    assert _failure_kind('I am sorry, I cannot help', 'HTTP 500') == 'refusal'


def test_completed_empty_response_is_final(monkeypatch):
    import tiktoken

    from opencompass.datasets.nonlinear_narrative import (
        _CallIdStr,
        _CompletionsAdapter,
    )

    class _Encoding:

        def encode(self, text, disallowed_special=()):
            return list(text)

    monkeypatch.setattr(
        tiktoken, 'encoding_for_model', lambda name: _Encoding())
    model = build_model_from_cfg(dict(
        type=NonlinearNarrativeOpenAISDK,
        path='test-model',
        key='test-key',
        openai_api_base='http://127.0.0.1:9/v1',
        tokenizer_path='gpt-4',
        max_seq_len=131072,
        temperature=0.0,
        query_per_second=1000,
        batch_size=1,
        max_workers=1,
        retry=3,
        timeout=1,
    ))
    empty = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=None, reasoning=None),
            finish_reason='tool_calls')],
        usage=SimpleNamespace(cost=0.125),
    )
    answer = SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content='1 2 3', reasoning=None),
            finish_reason='stop')],
        usage=SimpleNamespace(cost=0.25),
    )
    responses = [empty, answer]
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return responses[len(calls) - 1]

    model.openai_client = SimpleNamespace(chat=SimpleNamespace(
        completions=_CompletionsAdapter(
            SimpleNamespace(create=create))))
    generated = model._generate(
        _CallIdStr('prompt', 'T1:S01:prediction:0'), 16, 0.0)
    assert len(calls) == 1
    assert str(generated) == ''
    assert generated.cost is None


def test_inferencer_per_task_decoding(corpus, tmp_path, monkeypatch):
    selected = [f'{T1}:S01', f'{T2}:S01', f'{T5}:S01']
    _set_subset(monkeypatch, tmp_path, selected)
    dataset = NonlinearNarrativeDataset.load(str(corpus))
    model = _FakeModel()
    inferencer = NonlinearNarrativeInferencer(
        model=model,
        max_out_len=8000,
        batch_size=128,
        output_json_filepath=str(tmp_path),
        output_json_filename='predictions.json',
    )
    predictions = inferencer.inference(
        ZeroRetriever(_adapter(dataset)), prompt_template=_template())

    assert predictions == [IDENTITY, IDENTITY, IDENTITY]
    assert model.calls == [(8000, 0.0, 2), (4000, 0.7, 1)]
    assert model.temperature == 0.0
    assert DECODE[T1]['max_tokens'] == 8000
    assert DECODE[T5]['temperature'] == 0.7
    saved = json.loads((tmp_path / 'predictions.json').read_text())
    assert sorted(saved, key=int) == ['0', '1', '2']
    assert saved['2']['prediction'] == IDENTITY
    assert saved['2']['sample_id'] == f'{T5}:S01'
    assert saved['2']['cost'] == 0.01
    assert saved['2']['latency_s'] == 0.05


def test_inferencer_checkpoint_resume_preserves_completed_batches(
        corpus, tmp_path, monkeypatch):
    selected = [f'{T1}:S01', f'{T2}:S01', f'{T5}:S01']
    _set_subset(monkeypatch, tmp_path, selected)
    dataset = NonlinearNarrativeDataset.load(str(corpus))

    class _InterruptingModel(_FakeModel):

        def generate(self, inputs, max_out_len=512, temperature=0.7,
                     **kwargs):
            self.calls.append(
                (int(max_out_len), float(temperature), len(inputs)))
            self.templates.append([list(template) for template in inputs])
            if len(self.calls) == 1:
                return [
                    _LatencyStr('', 0.11, 0.21),
                    _LatencyStr('not an order', 0.12, 0.22),
                ]
            raise RuntimeError('interrupted')

    model = _InterruptingModel()
    inferencer = NonlinearNarrativeInferencer(
        model=model,
        max_out_len=8000,
        batch_size=128,
        output_json_filepath=str(tmp_path),
        output_json_filename='predictions.json',
    )
    with pytest.raises(RuntimeError, match='interrupted'):
        inferencer.inference(
            ZeroRetriever(_adapter(dataset)), prompt_template=_template())

    checkpoint = tmp_path / 'tmp_predictions.jsonl'
    restored = [
        json.loads(line) for line in checkpoint.read_text().splitlines()
    ]
    assert model.calls == [(8000, 0.0, 2), (4000, 0.7, 1)]
    assert [(row['idx'], row['prediction']) for row in restored] == [
        ('0', ''),
        ('1', 'not an order'),
    ]
    assert restored[0]['latency_s'] == 0.11
    assert restored[1]['cost'] == 0.22

    resumed_model = _FakeModel()
    resumed = NonlinearNarrativeInferencer(
        model=resumed_model,
        max_out_len=8000,
        batch_size=128,
        output_json_filepath=str(tmp_path),
        output_json_filename='predictions.json',
    )
    predictions = resumed.inference(
        ZeroRetriever(_adapter(dataset)), prompt_template=_template())

    assert resumed_model.calls == [(4000, 0.7, 1)]
    assert predictions == ['', 'not an order', IDENTITY]
    saved = json.loads((tmp_path / 'predictions.json').read_text())
    assert sorted(saved, key=int) == ['0', '1', '2']
    assert saved['0']['prediction'] == ''
    assert saved['0']['latency_s'] == 0.11
    assert saved['1']['prediction'] == 'not an order'
    assert saved['1']['cost'] == 0.22
    assert saved['2']['sample_id'] == f'{T5}:S01'
    assert saved['2']['latency_s'] == 0.05
    assert not checkpoint.exists()


def test_evaluator_and_report(corpus, tmp_path, monkeypatch):
    selected = [f'{T1}:S01', f'{T2}:S01', f'{T3}:S01', f'{T4}:S01']
    _set_subset(monkeypatch, tmp_path, selected)
    dataset = NonlinearNarrativeDataset.load(str(corpus))
    report_path = tmp_path / 'report.json'
    sample_path = tmp_path / 'samples.json'
    monkeypatch.setenv('COMPASSISTANT_ALIGNMENT_OUTPUT', str(report_path))
    monkeypatch.setenv('COMPASSISTANT_SAMPLE_RESULTS', str(sample_path))

    reverse = ' '.join(str(index) for index in range(N_EVENTS, 0, -1))
    predictions = [IDENTITY, reverse, IDENTITY, 'CHRONICLE']
    evaluator = NonlinearNarrativeEvaluator(
        model_id='candidate', corpus_path=str(corpus))
    result = evaluator.evaluate(
        1,
        1,
        dataset,
        predictions=predictions,
        references=None,
        test_set=dataset,
        latency_s=[0.1, 0.2, 0.3, 0.4],
        cost=[0.1, 0.2, 0.3, 0.4],
    )

    report = json.loads(report_path.read_text())
    details = {row['sample_id']: row for row in report['sample_results']}
    assert list(details) == selected
    assert details[f'{T1}:S01']['score'] == 1.0
    assert details[f'{T2}:S01']['score'] == -1.0
    assert details[f'{T3}:S01']['exact'] == 1
    assert isinstance(details[f'{T3}:S01']['exact'], float)
    assert details[f'{T3}:S01']['parse_mode'] is None
    assert details[f'{T4}:S01']['correct'] is False
    assert details[f'{T1}:S01']['status'] == 'completed'
    assert details[f'{T1}:S01']['failure_kind'] is None
    assert details[f'{T1}:S01']['cost_usd'] == 0.1
    assert 'latency_s' not in details[f'{T1}:S01']
    assert details[f'{T1}:S01']['diagnostics']['latency_s'] == 0.1

    metrics = report['metrics']
    assert metrics[T1]['candidate']['n'] == 1
    assert metrics[T1]['candidate']['valid_rate'] == 1.0
    assert metrics[T1]['candidate']['tau'] == 1.0
    assert metrics[T1]['candidate']['band_hit'] == 1.0
    assert metrics[T1]['candidate']['agree_with_gold'] == 1.0
    assert 'struct_hit_decidable' not in metrics[T1]['candidate']
    assert metrics[T1]['candidate']['cost_usd'] == 0.1
    assert 'med_latency_s' not in metrics[T1]['candidate']
    assert metrics[T1]['[baseline] identity']['tau'] == 1.0
    assert 'med_latency_s' not in metrics[T1]['[baseline] identity']
    assert metrics[T1]['[baseline] reverse']['tau'] == -1.0
    assert all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        for model_metrics in metrics.values()
        for values in model_metrics.values()
        for value in values.values()
    )
    assert 'band_hit' not in metrics[T2]['candidate']
    assert 'struct_hit_decidable' not in metrics[T2]['candidate']
    assert metrics[T2]['candidate']['tau'] == -1.0
    assert metrics[T3]['candidate']['exact_rate'] == 1.0
    assert metrics[T3]['candidate']['tau_rec'] == 1.0
    assert metrics[T4]['candidate']['accuracy'] == 0.0
    assert metrics[T4]['candidate']['macro_f1'] == 0.0
    assert metrics[T4]['candidate']['cost_usd'] == 0.4

    assert report['sample_ids'] == selected
    assert report['evidence']['sample_count'] == 4
    assert report['evidence']['prediction_count'] == 4
    samples = json.loads(sample_path.read_text())['items']
    assert [row['sample_id'] for row in samples] == selected
    assert samples[0]['prediction'] == IDENTITY
    assert 'latency_s' not in samples[0]
    assert samples[0]['diagnostics']['latency_s'] == 0.1
    assert result['T1_transpose_cued.tau'] == 1.0
    assert result['T1_transpose_cued.med_latency_s'] == 0.1
    assert 'T1_transpose_cued' not in result


def test_native_aggregates_preserve_undefined_metrics(corpus, tmp_path,
                                                      monkeypatch):
    selected = [f'{T1}:S01', f'{T2}:S01', f'{T3}:S01', f'{T4}:S01']
    _set_subset(monkeypatch, tmp_path, selected)
    evaluator = NonlinearNarrativeEvaluator(model_id='candidate')
    dataset = NonlinearNarrativeDataset.load(str(corpus))

    result = evaluator.score(['not an answer'] * len(selected),
                             test_set=dataset)
    for key in (
            f'{T1}.tau',
            f'{T1}.lis',
            f'{T1}.identity_rate',
            f'{T1}.near_chrono_rate',
            f'{T1}.scene_contiguity',
            f'{T1}.agree_with_gold',
            f'{T1}.tau_err_vs_gold',
            f'{T1}.band_hit',
            f'{T1}.struct_hit_decidable',
            f'{T1}.med_latency_s',
            f'{T2}.tau',
            f'{T2}.lis',
            f'{T2}.identity_rate',
            f'{T2}.near_chrono_rate',
            f'{T2}.scene_contiguity',
            f'{T2}.agree_with_gold',
            f'{T2}.tau_err_vs_gold',
            f'{T2}.med_latency_s',
            f'{T3}.tau_rec',
            f'{T3}.spearman_rec',
            f'{T3}.exact_rate',
            f'{T3}.adjacent_acc',
            f'{T3}.med_latency_s',
    ):
        assert key in result
        assert math.isnan(result[key])
    assert result[f'{T4}.accuracy'] == 0.0
    assert result[f'{T4}.macro_f1'] == 0.0

    _set_subset(monkeypatch, tmp_path, [f'{T1}:S63'])
    undecidable = NonlinearNarrativeDataset.load(str(corpus))
    result = evaluator.score([IDENTITY], test_set=undecidable)
    assert math.isnan(result[f'{T1}.struct_hit_decidable'])


def test_judge_pipeline(corpus, tmp_path, monkeypatch):
    selected = [f'{T5}:S01', f'{T5B}:S01']
    _set_subset(monkeypatch, tmp_path, selected)
    dataset = NonlinearNarrativeDataset.load(str(corpus))
    report_path = tmp_path / 'judge_report.json'
    monkeypatch.setenv('COMPASSISTANT_ALIGNMENT_OUTPUT', str(report_path))

    judge = _FakeJudge()
    evaluator = NonlinearNarrativeEvaluator(
        judge_model=judge,
        model_id='candidate',
        corpus_path=str(corpus),
    )
    result = evaluator.score([PROSE, PROSE_FREE], test_set=dataset)

    cued = PROSE.strip()
    free = PROSE_FREE.strip()
    aligned = judge.templates[0]
    assert len(aligned) == 2
    assert aligned[0][0]['content'] == SOLVE_SYS
    assert aligned[0][1]['content'] == prompt_align(
        split_events(FABULA), cued)
    assert aligned[1][1]['content'] == prompt_align(
        split_events(FABULA), free)

    pds_call = [call for call in judge.calls if call[0] == 1000]
    assert pds_call and pds_call[0][2] == 2
    pds_messages = judge.templates[1]
    assert pds_messages[0][0]['content'] == PDS_SYS
    assert pds_messages[0][1]['content'] == f'STORY:\n{cued}'
    assert pds_messages[1][1]['content'] == f'STORY:\n{free}'

    pair_call = [call for call in judge.calls if call[0] == 800]
    assert [call[2] for call in pair_call] == [1, 1]
    first_pair = judge.templates[2][0]
    second_pair = judge.templates[3][0]
    assert first_pair[0]['content'] == PAIR_SYS
    assert first_pair[1]['content'] == (
        f'{PAIR_QUESTION}\n\nSTORY A:\n{cued}\n\nSTORY B:\n{free}')
    assert second_pair[1]['content'] == (
        f'{PAIR_QUESTION}\n\nSTORY A:\n{free}\n\nSTORY B:\n{cued}')
    assert judge.calls[0][0] == 4000

    report = json.loads(report_path.read_text())
    prose = report['metrics']['T5_prose']['candidate']
    assert prose['cued_tau'] == 1.0
    assert prose['free_tau'] == 1.0
    assert prose['cued_band_hit'] == 1.0
    assert prose['cued_word_count'] == len(PROSE.split())
    assert prose['free_word_count'] == len(PROSE_FREE.split())
    assert prose['tau_shift_cued_minus_free'] == 0.0
    pds = report['metrics']['T5_pds']['candidate']
    assert pds['cued_pds'] == 3.0
    assert pds['free_pds'] == 3.0
    assert pds['authenticity'] == 5.0
    pairwise = report['metrics']['T5_pairwise']['candidate']
    assert pairwise == {'cued': 1.0, 'n': 1}
    assert result['T5_prose.cued_tau'] == 1.0
    assert result['T5_pairwise.cued'] == 1.0

    details = {row['sample_id']: row for row in result['details']}
    assert details[f'{T5}:S01']['judge_status'] == 'ok'
    assert details[f'{T5}:S01']['score'] == 1.0
    assert details[f'{T5}:S01']['pds']['authenticity'] == 5
    assert details[f'{T5}:S01']['pairwise_winner'] == 'cued'
    assert report['metrics']['T5_prose']['candidate']['cued_tau'] == 1.0

    row = {
        'sample_id': f'{T5}:S01',
        'task': T5,
        'story_id': 'S01',
        'category': 'ACHRONY',
    }
    failed = evaluator._sample_result(
        row, 'story', None,
        {'status': 'failed', 'error': 'RuntimeError: judge unavailable'},
        {'status': 'failed', 'error': 'RuntimeError: pds unavailable'},
        None,
    )
    assert failed['status'] == 'failed'
    assert failed['pds_status'] == 'failed'
    assert 'pds unavailable' in failed['error']

    deterministic = evaluator._sample_result(
        {
            'sample_id': f'{T1}:S01',
            'task': T1,
            'story_id': 'S01',
            'category': 'ACHRONY',
        },
        IDENTITY,
        None,
        pairwise={'status': 'failed', 'error': 'RuntimeError: pairwise unavailable'},
    )
    assert deterministic['status'] == 'completed'
    assert 'pairwise_status' not in deterministic


def test_pds_metrics_skip_nan_like_pandas():
    def pds_row(story_id, task, authenticity, empathy, engagement,
                emotion_provocation, narrative_complexity,
                model='candidate'):
        return {
            'status': 'ok',
            '_model': model,
            'task': task,
            'story_id': story_id,
            'sample_id': f'{task}:{story_id}',
            'category': 'ACHRONY',
            'pds_authenticity': authenticity,
            'pds_empathy': empathy,
            'pds_engagement': engagement,
            'pds_emotion_provocation': emotion_provocation,
            'pds_narrative_complexity': narrative_complexity,
        }

    rows = [
        pds_row('S01', T5, float('nan'), 2, 3, 4, 5),
        pds_row('S02', T5, 4, float('nan'), 4, 4, 4),
        pds_row('S03', T5, 5, 5, 5, 5, 5),
        pds_row('S01', T5B, *([float('nan')] * 5)),
        pds_row('S01', T5, float('nan'), 2, 3, 4, 5,
                model='component_only'),
        pds_row('S02', T5, 4, float('nan'), 4, 4, 4,
                model='component_only'),
    ]
    scored = NonlinearNarrativeEvaluator._pds_table(rows)
    metrics = NonlinearNarrativeEvaluator._pds_metrics(scored)

    assert math.isnan(scored[0]['pds_mean'])
    assert metrics['candidate']['cued_pds'] == 5.0
    assert 'free_pds' not in metrics['candidate']
    assert metrics['candidate']['authenticity'] == 4.5
    assert metrics['candidate']['empathy'] == 3.5
    assert metrics['candidate']['engagement'] == 4.0
    assert 'component_only' not in metrics


def test_pds_metrics_drop_model_when_infinite_task_means_are_nan():
    def pds_row(story_id, task, authenticity, model):
        return {
            'status': 'ok',
            '_model': model,
            'task': task,
            'story_id': story_id,
            'sample_id': f'{task}:{story_id}',
            'category': 'ACHRONY',
            'pds_authenticity': authenticity,
            'pds_empathy': authenticity,
            'pds_engagement': authenticity,
            'pds_emotion_provocation': authenticity,
            'pds_narrative_complexity': authenticity,
        }

    rows = [
        pds_row('S01', T5, float('inf'), 'infinite_only'),
        pds_row('S02', T5, float('-inf'), 'infinite_only'),
        pds_row('S01', T5B, float('inf'), 'infinite_only'),
        pds_row('S02', T5B, float('-inf'), 'infinite_only'),
        pds_row('S03', T5, 4, 'candidate'),
    ]
    scored = NonlinearNarrativeEvaluator._pds_table(rows)
    metrics = NonlinearNarrativeEvaluator._pds_metrics(scored)

    assert math.isinf(scored[0]['pds_mean'])
    assert math.isinf(scored[1]['pds_mean'])
    assert set(metrics) == {'candidate'}
    assert metrics['candidate']['cued_pds'] == 4.0


def test_config_and_provider_settings(corpus, tmp_path, monkeypatch):
    import tiktoken

    from opencompass.datasets.nonlinear_narrative import (
        NonlinearNarrativeDataset as DatasetClass,
    )
    from opencompass.datasets.nonlinear_narrative import (
        NonlinearNarrativeEvaluator as EvaluatorClass,
    )
    from opencompass.datasets.nonlinear_narrative import (
        NonlinearNarrativeInferencer as InferencerClass,
    )

    import opencompass.datasets.nonlinear_narrative as module

    target_root = Path(module.__file__).resolve().parents[2]
    from mmengine import Config
    monkeypatch.setenv('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '2')
    cfg = Config.fromfile(str(
        target_root / 'opencompass/configs/datasets/nonlinear_narrative/'
        'nonlinear_narrative_gen.py'))

    assert '_timeout' not in cfg
    assert cfg['models'][0]['type'] is NonlinearNarrativeOpenAISDK
    assert cfg['models'][0]['batch_size'] == 128
    assert cfg['models'][0]['max_workers'] == 128
    assert cfg['models'][0]['retry'] == 99
    assert cfg['models'][0]['extra_body'] == {
        'reasoning': {'effort': 'low'}}
    assert cfg['models'][0]['openai_extra_kwargs'] == {'temperature': 0.0}
    assert cfg['nonlinear_narrative_datasets'] == cfg['datasets']
    dataset_cfg = cfg['datasets'][0]
    assert dataset_cfg['type'] is DatasetClass
    assert dataset_cfg['reader_cfg']['input_columns'] == ['system', 'prompt']
    assert dataset_cfg['reader_cfg']['test_range'] == '[0:2]'
    inferencer = dataset_cfg['infer_cfg']['inferencer']
    assert inferencer['type'] is InferencerClass
    assert inferencer['batch_size'] == 128
    evaluator = dataset_cfg['eval_cfg']['evaluator']
    assert evaluator['type'] is EvaluatorClass
    assert 'pred_postprocessor' not in dataset_cfg['eval_cfg']
    judge = evaluator['judge_cfg']
    assert judge['batch_size'] == 128
    assert judge['max_workers'] == 128
    assert judge['retry'] == 99
    assert judge['extra_body'] == {'reasoning': {'effort': 'low'}}
    assert judge['openai_extra_kwargs'] == {'temperature': 0.0}

    reload_path = tmp_path / 'effective_config.py'
    cfg.dump(reload_path)
    reloaded = Config.fromfile(str(reload_path))
    assert reloaded['datasets'][0]['reader_cfg']['test_range'] == '[0:2]'

    monkeypatch.delenv('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
    full_cfg = Config.fromfile(str(
        target_root / 'opencompass/configs/datasets/nonlinear_narrative/'
        'nonlinear_narrative_gen.py'))
    assert 'test_range' not in full_cfg['datasets'][0]['reader_cfg']

    class _Encoding:

        def encode(self, text, disallowed_special=()):
            return list(text)

    monkeypatch.setattr(
        tiktoken, 'encoding_for_model', lambda name: _Encoding())
    judge_cfg = dict(judge)
    judge_cfg['path'] = 'judge-model'
    judge_cfg['key'] = 'judge-key'
    judge_cfg['openai_api_base'] = 'http://127.0.0.1:9/v1'
    judge_cfg['timeout'] = 3
    judge_cfg['tokenizer_path'] = 'gpt-4'
    judge_model = build_model_from_cfg(judge_cfg)
    assert isinstance(judge_model, OpenAISDK)
    assert judge_model.retry == 99
    assert judge_model.max_workers == 128
    assert judge_model.query_per_second == 128
    assert judge_model.temperature == 0.0
    assert judge_model.timeout == 3
    assert judge_model.extra_body == {'reasoning': {'effort': 'low'}}
    assert judge_model.openai_extra_kwargs == {'temperature': 0.0}
