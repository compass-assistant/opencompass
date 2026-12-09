import hashlib
import json
import math
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from opencompass.datasets.minteval import (MintevalDataset, MintevalEvaluator,
                                          MintEvalOpenAISDK,
                                          closed_prompt_step1,
                                          decode_model_output, extract_code,
                                          extract_json, open_prompt)
from opencompass.datasets.minteval import dataset as minteval_dataset
from opencompass.datasets.minteval import evaluator as minteval_evaluator
from opencompass.datasets.minteval.dataset import resolve_artifact
from opencompass.datasets.minteval.runtime.metrics import spec_match
from opencompass.datasets.minteval.runtime.sandbox import ensure_npz


Q = 'Buy when the 20-bar high is broken and exit after 8 bars.'


class TestMinteval(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)

    def test_prompts_are_pinned(self):
        assert hashlib.sha256(open_prompt(Q).encode()).hexdigest() == (
            'b87fab0375ccdd8238085fcad9a6abead1b044d7036e58afba4fd4d1d8203520')
        assert hashlib.sha256(closed_prompt_step1(Q).encode()).hexdigest() == (
            '71b959ce67d63d175dd3dd1712ccfffd86a56c45babc0fa53c272a14abf37791')

    def test_extract_code_and_json_are_literal(self):
        body_a = '```python\ndef strategy(a, b, c, d):\n    return {}\n```'
        body_b = '```py\ndef strategy(a, b, c, d):\n    return {"target": 0.0}\n```'
        assert extract_code(body_a + '\n' + body_b).endswith(
            '{"target": 0.0}\n')
        assert extract_code(
            'prefix def strategy(a, b, c, d):\n    return {}\n') == (
                'def strategy(a, b, c, d):\n    return {}\n')
        assert extract_code(
            'import math\ndef strategy(a, b, c, d):\n    return {}\n'
        ).startswith('import math')
        assert extract_code('no code here') is None
        assert extract_json('```json\n{"signal": {"id": "x"}}\n```') == {
            'signal': {'id': 'x'}}
        assert extract_json('text {"a": {"b": 1}} tail') == {'a': {'b': 1}}
        assert extract_json('not json') is None

    def test_loader_preserves_ordered_subset_and_spec_shape(self):
        tasks_path, prompts_path, subset_path, price_path = (
            _write_loader_fixture(self.root))
        dataset = MintevalDataset.load(
            path=str(tasks_path),
            prompts_path=str(prompts_path),
            price_file=str(price_path),
            settings=('open', 'closed'),
            subset_path=str(subset_path),
        )
        assert [row['sample_id'] for row in dataset] == [
            'S0001:open', 'S0000:closed'
        ]
        first = dataset[0]
        assert [message['role'] for message in first['messages']] == [
            'user', 'assistant'
        ]
        assert first['messages'][0]['content'] == open_prompt(Q + ' Two')
        assert first['messages'][0]['_minteval_call_id'] == 'S0001:open:1'
        assert first['attempts'] == [{'attempt': 0, 'text': 'second'}]
        assert first['cand_id'] == 22
        assert first['n_fills'] == 9
        assert first['spans_by_key'] == {'bar0': 4, 'side': 2}
        assert json.loads(first['task_json'])['always_flat'] is True
        assert json.loads(dataset[1]['prompt_json'])['recovery'] == 1.0
        closed_messages = dataset[1]['messages']
        assert closed_messages[0]['_minteval_call_id'] == 'S0000:closed:1'
        assert closed_messages[2]['_minteval_call_id'] == 'S0000:closed:2'
        assert 'spec' not in first
        spec_zero = json.loads(dataset[1]['spec_json'])
        assert spec_zero['risk'] == [{'id': 'r', 'params': {'n': 3}}]
        assert spec_match(spec_zero, spec_zero) == 1.0

    def test_cached_artifact_override(self):
        cache = self.root / 'cache'
        price = cache / 'minteval-v0' / 'BTCUSDT_15m_2022_2023.csv'
        price.parent.mkdir(parents=True)
        price.write_text('open_time,open,high,low,close,volume\n')
        with mock.patch.dict(os.environ,
                             {'COMPASS_DATA_CACHE': str(cache)}):
            assert resolve_artifact(
                'minteval-v0/BTCUSDT_15m_2022_2023.csv',
                'btcusdt-15m-2022-2023') == str(price.resolve())

    def test_reproduction_config_carries_frozen_model_extras(self):
        from mmengine.config import Config

        config_path = (Path(__file__).resolve().parents[2] /
                       'opencompass/configs/minteval/'
                       'minteval_reproduction.py')
        env = {
            'REPRODUCTION_MODEL': 'qwen/qwen3.8-max-0902',
            'REPRODUCTION_API_BASE': 'http://127.0.0.1:1/v1',
            'REPRODUCTION_API_KEY': 'test',
        }
        with mock.patch.dict(os.environ, env):
            cfg = Config.fromfile(str(config_path))
        assert dict(cfg.models[0].extra_body) == {
            'reasoning': {'effort': 'low'}
        }
        assert cfg.models[0].max_out_len == 32768
        with mock.patch.dict(
                os.environ,
                {'REPRODUCTION_MODEL': 'unlisted/model'}):
            cfg = Config.fromfile(str(config_path))
        assert cfg.models[0].extra_body is None

    def test_default_artifact_download_uses_framework_cache(self):
        payload = b'{"strategy_id": "S0000"}\n'
        digest = hashlib.sha256(payload).hexdigest()
        cache = self.root / 'download-cache'

        def fake_download(url, destination, hash_prefix, progress):
            assert url.endswith('/results/tasks/tasks.jsonl')
            assert hash_prefix == digest
            assert progress is False
            Path(destination).write_bytes(payload)

        with mock.patch.dict(os.environ,
                             {'COMPASS_DATA_CACHE': str(cache)}), \
                mock.patch.dict(
                    minteval_dataset._ARTIFACTS['minteval-v0-tasks'],
                    {'sha256': digest}), \
                mock.patch.object(minteval_dataset, 'download_url_to_file',
                                  side_effect=fake_download):
            resolved = resolve_artifact(None, 'minteval-v0-tasks')
        assert Path(resolved) == (
            cache / 'minteval-v0' / 'tasks.jsonl').resolve()

    def test_openai_model_preserves_text_and_metadata(self):
        model = MintEvalOpenAISDK(
            path='mock-model',
            openai_api_base='http://127.0.0.1:1/v1',
            key='test',
            tokenizer_path='gpt-4',
            max_seq_len=4096,
            max_workers=1,
            retry=1,
            temperature=0.0,
            seed=0,
            extra_body={'reasoning': {'effort': 'low'}},
        )
        calls = []

        class _Completions:

            def create(self, **kwargs):
                calls.append(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='answer', reasoning_content='why'),
                            finish_reason='stop')
                    ],
                    usage=SimpleNamespace(prompt_tokens=1,
                                          completion_tokens=2),
                    model='mock-model',
                    provider='mock-provider',
                )

        model.openai_client = SimpleNamespace(
            chat=SimpleNamespace(completions=_Completions()))
        raw = model._generate([{
            'role': 'user',
            'content': 'hello',
            '_minteval_call_id': 'S0000:open:1',
        }], 128, 0.0)
        payload = decode_model_output(raw)
        assert payload['text'] == 'answer'
        assert payload['reasoning'] == 'why'
        assert payload['finish_reason'] == 'stop'
        assert calls[0]['temperature'] == 0.0
        assert calls[0]['seed'] == 0
        assert calls[0]['max_tokens'] == 128
        assert calls[0]['extra_body'] == {'reasoning': {'effort': 'low'}}
        assert calls[0]['extra_headers'] == {
            'x-compassistant-judge-call-id': 'S0000:open:1'
        }
        assert all('_minteval_call_id' not in message
                   for message in calls[0]['messages'])
        assert decode_model_output('plain')['text'] == 'plain'
        assert decode_model_output('{"text": "envelope"}')['text'] == (
            'envelope')

    def test_local_workers_respect_cpu_capacity(self):
        def read_external_text(path, encoding=None):
            if str(path) == '/sys/fs/cgroup/cpu.max':
                return '300000 100000\n'
            if str(path) == '/proc/self/cgroup':
                return '0::/\n'
            raise OSError

        with mock.patch.object(minteval_evaluator.os,
                               'sched_getaffinity',
                               return_value=set(range(4))), \
                mock.patch.object(minteval_evaluator.Path, 'read_text',
                                  autospec=True,
                                  side_effect=read_external_text):
            assert minteval_evaluator._cpu_capacity() == 3
            with mock.patch.dict(
                    os.environ,
                    {'COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS': ''}):
                assert minteval_evaluator._local_workers() == 2
            with mock.patch.dict(
                    os.environ,
                    {'COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS': '8'}):
                assert minteval_evaluator._local_workers() == 2
            with mock.patch.dict(
                    os.environ,
                    {'COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS': '2'}):
                assert minteval_evaluator._local_workers() == 2

        with mock.patch.object(minteval_evaluator.os,
                               'sched_getaffinity',
                               return_value={0}), \
                mock.patch.object(minteval_evaluator.Path, 'read_text',
                                  autospec=True,
                                  side_effect=OSError), \
                mock.patch.dict(
                    os.environ,
                    {'COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS': '8'}):
            assert minteval_evaluator._cpu_capacity() == 1
            assert minteval_evaluator._local_workers() == 1

    def test_default_npz_cache_is_outside_input_directory(self):
        _, _, price_path, _, _ = _write_backtest_fixture(self.root)
        temp_root = self.root / 'tmp'
        with mock.patch.dict(os.environ,
                             {'MINTEVAL_NPZ_DIR': ''}), \
                mock.patch(
                    'opencompass.datasets.minteval.runtime.sandbox.'
                    'tempfile.gettempdir',
                    return_value=str(temp_root)):
            cached = Path(ensure_npz(str(price_path)))
        assert cached.is_file()
        assert cached.parent == temp_root / (
            f'opencompass-minteval-{getattr(os, "getuid", lambda: "user")()}')
        assert not price_path.with_suffix('.npz').exists()
        assert not list(cached.parent.glob(f'.{cached.name}.*.npz'))

    def test_evaluator_self_match_and_failures(self):
        tasks_path, prompts_path, price_path, source, spec = (
            _write_backtest_fixture(self.root))
        env = {
            'MINTEVAL_NPZ_DIR': str(self.root / 'npz'),
            'MINTEVAL_NUMBA_CACHE_DIR': str(self.root / 'numba'),
            'COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS': '1',
        }
        with mock.patch.dict(os.environ, env):
            dataset = MintevalDataset.load(
                path=str(tasks_path),
                prompts_path=str(prompts_path),
                price_file=str(price_path),
                settings=('open', 'closed'),
            )
            evaluator = MintevalEvaluator(price_file=str(price_path),
                                          timeout_s=10.0,
                                          workers=1)
            code = '```python\n' + source + '\n```'
            predictions = [
                [_prediction(json.dumps(spec)), _prediction(code)],
                [_prediction(code)],
            ]
            result = evaluator.score(
                predictions, [row['sample_id'] for row in dataset],
                list(dataset))
            assert result['compile_ok'] == 1.0
            assert result['action_match'] == 1.0
            assert result['trade_f1'] == 1.0
            assert result['abs_es_median'] == 0.0
            assert result['spec_match_closed'] == 1.0
            assert math.isnan(result['spec_match_open'])
            rows = {row['sample_id']: row for row in result['details']}
            assert rows['S0000:closed']['score'] == 1.0
            assert rows['S0000:open']['score'] == 1.0

            failed = [
                [_prediction(json.dumps(spec)),
                 _prediction('')],
                [_prediction('', finish='length')],
            ]
            failures = evaluator.score(
                failed, [row['sample_id'] for row in dataset], list(dataset))
            assert failures['compile_ok'] == 0.0
            assert failures['n_compiled'] == 0
            assert math.isnan(failures['action_match'])
            assert math.isnan(failures['trade_f1'])
            assert math.isnan(failures['abs_es_median'])
            failed_rows = {
                row['sample_id']: row
                for row in failures['details']
            }
            assert failed_rows['S0000:closed']['error_type'] == 'NoCode'
            assert failed_rows['S0000:open']['error_type'] == 'Truncated'
            assert failed_rows['S0000:closed']['spec_match'] == 1.0
            assert math.isnan(failed_rows['S0000:closed']['action_match'])

            api_failures = [
                [_prediction(None, error='HTTP 500'),
                 _prediction(None, error='HTTP 500')],
                [_prediction(None, error='HTTP 500')],
            ]
            api = evaluator.score(
                api_failures, [row['sample_id'] for row in dataset],
                list(dataset))
            api_rows = {row['sample_id']: row for row in api['details']}
            assert api_rows['S0000:closed']['error_type'] == 'APIError'
            assert api_rows['S0000:open']['error_type'] == 'APIError'
            assert api['compile_ok'] == 0.0
            assert math.isnan(api['action_match'])

            first_turn_failures = [
                [_prediction(json.dumps(spec), error='HTTP 500'),
                 _prediction(code)],
                [_prediction(code)],
            ]
            recovered = evaluator.score(
                first_turn_failures, [row['sample_id'] for row in dataset],
                list(dataset))
            recovered_rows = {
                row['sample_id']: row for row in recovered['details']
            }
            closed = recovered_rows['S0000:closed']
            assert closed['score'] == 1.0
            assert closed['status'] == 'error'
            assert closed['error'] == 'HTTP 500'
            assert closed['step1_error'] == 'HTTP 500'
            assert closed['turn_errors'] == [{
                'step': 1,
                'error': 'HTTP 500'
            }]
            assert closed['finish_reason'] == 'stop'
            assert closed['step1_finish_reason'] == 'stop'
            assert recovered_rows['S0000:open']['status'] is None
            assert '```python' in code


def _write_loader_fixture(root):
    tasks = [
        {
            'strategy_id': 'S0000',
            'source': 'def strategy(hist, state, pos, ind):\n    return {"target": 0.0, "stop": None, "take": None}\n',
            'cand_id': 11,
            'n_fills': 4,
            'frac_bars_in_pos': 0.25,
            'always_flat': False,
            'bust_early': False,
            'spans_by_key': {'side': 1, 'bar0': 3},
            'spec': {
                'signal': {'id': 'a', 'params': {'n': 5}},
                'direction': 'long_only',
                'filter': {'id': 'no_filter', 'params': {}},
                'sizing': {'id': 'fixed', 'params': {'q': 1.0}},
                'risk': [{'id': 'r', 'params': {'n': 3}}],
            },
        },
        {
            'strategy_id': 'S0001',
            'source': 'def strategy(hist, state, pos, ind):\n    return {"target": 0.0, "stop": None, "take": None}\n',
            'cand_id': 22,
            'n_fills': 9,
            'frac_bars_in_pos': 0.5,
            'always_flat': True,
            'bust_early': True,
            'spans_by_key': {'side': 2, 'bar0': 4},
            'spec': {
                'signal': {'id': 'a', 'params': {'n': 5}},
                'direction': 'long_only',
                'filter': {'id': 'no_filter', 'params': {}},
                'sizing': {'id': 'fixed', 'params': {'q': 1.0}},
                'risk': [{'id': 'r', 'params': {'b': 2.0, 'after_be': True}}],
            },
        },
    ]
    prompts = [
        {'strategy_id': 'S0000', 'q': Q, 'valid': True, 'n_jargon': 1,
         'prompt_len': 8, 'n_attempts': 1,
         'attempts': [{'attempt': 0, 'text': 'first'}],
         'spec_desc': 'a', 'recovery': 1.0},
        {'strategy_id': 'S0001', 'q': Q + ' Two', 'valid': False,
         'n_jargon': 2, 'prompt_len': 10, 'n_attempts': 2,
         'attempts': [{'attempt': 0, 'text': 'second'}],
         'spec_desc': 'b',
         'recovery': None},
    ]
    tasks_path = root / 'tasks.jsonl'
    prompts_path = root / 'prompts.jsonl'
    subset_path = root / 'subset.json'
    price_path = root / 'prices.csv'
    tasks_path.write_text('\n'.join(json.dumps(row) for row in tasks) + '\n')
    prompts_path.write_text('\n'.join(json.dumps(row) for row in prompts) + '\n')
    subset_path.write_text(json.dumps({
        'sample_ids': ['S0001:open', 'S0000:closed']
    }))
    price_path.write_text('open_time,open,high,low,close,volume\n')
    return tasks_path, prompts_path, subset_path, price_path


def _write_backtest_fixture(root):
    source = ('def strategy(hist, state, pos, ind):\n'
              '    if len(hist) % 2 == 1:\n'
              '        return {"target": 0.1, "stop": None, "take": None}\n'
              '    return {"target": 0.0, "stop": None, "take": None}\n')
    spec = {
        'signal': {'id': 'a', 'params': {'n': 5}},
        'direction': 'long_only',
        'filter': {'id': 'no_filter', 'params': {}},
        'sizing': {'id': 'fixed', 'params': {'q': 1.0}},
        'risk': [],
    }
    task = {'strategy_id': 'S0000', 'source': source, 'spec': spec}
    prompt = {'strategy_id': 'S0000', 'q': Q, 'valid': True, 'n_jargon': 1,
              'prompt_len': 8, 'n_attempts': 1, 'spec_desc': '',
              'recovery': 1.0}
    tasks_path = root / 'tasks.jsonl'
    prompts_path = root / 'prompts.jsonl'
    price_path = root / 'prices.csv'
    tasks_path.write_text(json.dumps(task) + '\n')
    prompts_path.write_text(json.dumps(prompt) + '\n')
    rows = ['open_time,open,high,low,close,volume']
    for index in range(1001):
        close = 100.0 + index * 0.01
        rows.append(
            f'{index * 900000},{close},{close + 0.05},{close - 0.05},'
            f'{close},1.0')
    price_path.write_text('\n'.join(rows) + '\n')
    return tasks_path, prompts_path, price_path, source, spec


def _prediction(text, finish='stop', error=None):
    return {'text': text, 'finish_reason': finish, 'error': error}
