"""Deterministic behavioural-equivalence scorer for MintEval."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS

from .dataset import resolve_artifact
from .model import decode_turn_predictions
from .prompts import extract_code, extract_json
from .runtime.data import load_prices
from .runtime.engine import EngineConfig, run_backtest
from .runtime.metrics import compare, spec_match
from .runtime.sandbox import ensure_npz, run_sandboxed, soft_violations


ENGINE_CFG = {
    'initial_equity': 10000.0,
    'fee_bp': 5.0,
    'slippage_bp': 1.0,
    'quant_delta': 0.05,
    'bars_per_year': 35040,
    'warmup_bars': 960,
}
SANDBOX_TIMEOUT_S = 10.0

_REF_PRICES = None
_REF_ENGINE_CFG = None


def _affinity_cpu_limit() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _cgroup_cpu_limit() -> int | None:
    candidates = [Path('/sys/fs/cgroup/cpu.max')]
    try:
        for line in Path('/proc/self/cgroup').read_text(
                encoding='utf-8').splitlines():
            if line.startswith('0::'):
                relative = line[3:].strip().lstrip('/')
                candidates.append(
                    Path('/sys/fs/cgroup') / relative / 'cpu.max')
    except OSError:
        pass
    for path in candidates:
        try:
            fields = path.read_text(encoding='utf-8').split()
            if len(fields) >= 2 and fields[0] != 'max':
                quota = float(fields[0])
                period = float(fields[1])
                if quota > 0 and period > 0:
                    return max(1, int(quota // period))
        except (OSError, ValueError):
            continue
    try:
        quota = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text(
            encoding='utf-8').strip())
        period = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text(
            encoding='utf-8').strip())
        if quota > 0 and period > 0:
            return max(1, quota // period)
    except (OSError, ValueError):
        pass
    return None


def _cpu_capacity() -> int:
    limits = [_affinity_cpu_limit()]
    cgroup_limit = _cgroup_cpu_limit()
    if cgroup_limit is not None:
        limits.append(cgroup_limit)
    return max(1, min(limits))


def _local_workers() -> int:
    capacity = max(1, _cpu_capacity() - 1)
    configured = os.environ.get('COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS')
    if configured:
        return max(1, min(int(configured), capacity))
    return capacity


def _init_reference_worker(price_file: str):
    global _REF_PRICES, _REF_ENGINE_CFG
    _REF_ENGINE_CFG = EngineConfig(**ENGINE_CFG)
    _REF_PRICES = load_prices(price_file)


def _reference_job(item):
    strategy_id, source = item
    try:
        namespace = {'__name__': 'ref'}
        exec(compile(source, '<reference>', 'exec'), namespace)
        result = run_backtest(namespace['strategy'], _REF_PRICES,
                              _REF_ENGINE_CFG)
        return strategy_id, {
            'equity': result.equity,
            'target_q': result.target_q,
            'pos_q': result.pos_q,
            'trades': result.trades,
            'error': result.error,
        }
    except BaseException as exc:  # noqa: BLE001
        return strategy_id, {'error': f'{type(exc).__name__}: {exc}'}


def _generated_job(args):
    sample_id, code, price_file, timeout_s = args
    if code is None:
        return sample_id, {'error': 'NoCode: no code block in model output',
                           'error_bar': -1}
    if code.startswith('# TRUNCATED'):
        return sample_id, {'error': 'Truncated: output hit max_tokens before any code',
                           'error_bar': -1}
    if code.startswith('# API_ERROR'):
        return sample_id, {'error': 'APIError: request failed after retries',
                           'error_bar': -1}
    return sample_id, run_sandboxed(code, price_file, ENGINE_CFG,
                                    timeout_s=timeout_s)


def _error_type(error: str | None) -> str:
    if not error:
        return ''
    return error.split(':', 1)[0]


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return float('nan')


def _mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or np.isnan(array).all():
        return float('nan')
    return float(np.nanmean(array))


def _median(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0 or np.isnan(array).all():
        return float('nan')
    return float(np.nanmedian(array))


def _summarize(rows: List[dict]) -> Dict[str, float | int]:
    n = len(rows)
    compiled = [row for row in rows if row['compile_fail'] == 0]
    action_values = [row['action_match'] for row in compiled
                     if math.isfinite(row['action_match'])]
    trade_values = [row['trade_f1'] for row in compiled
                    if math.isfinite(row['trade_f1'])]
    es_values = [row['abs_es'] for row in compiled
                 if math.isfinite(row['abs_es'])]
    exact = sum(1 for row in compiled if row['action_match'] == 1.0)
    silent = sum(1 for row in rows
                 if row['compile_fail'] == 0 and row['action_match'] < 0.9)
    return {
        'n': n,
        'n_compiled': len(compiled),
        'compile_ok': (1.0 - sum(row['compile_fail'] for row in rows) / n
                       if n else float('nan')),
        'spec_match': _mean(row['spec_match'] for row in rows),
        'action_match': _mean(action_values),
        'action_match_all0': _mean(
            row['action_match'] if math.isfinite(row['action_match']) else 0.0
            for row in rows),
        'trade_f1': _mean(trade_values),
        'abs_es_median': _median(es_values),
        'delta_sharpe': _mean(row['delta_sharpe'] for row in compiled),
        'delta_maxdd': _mean(row['delta_maxdd'] for row in compiled),
        'exact': exact / n if n else float('nan'),
        'silent': silent / n if n else float('nan'),
        'score_mean': _mean(row['score'] for row in rows),
    }


@ICL_EVALUATORS.register_module()
class MintevalEvaluator(BaseEvaluator):
    """Score generated strategies against the executable references."""

    def __init__(self,
                 price_file: str | None = None,
                 timeout_s: float = SANDBOX_TIMEOUT_S,
                 workers: int | None = None,
                 model_name: str | None = None,
                 **kwargs):
        self.price_file = resolve_artifact(price_file,
                                           'btcusdt-15m-2022-2023')
        self.timeout_s = float(timeout_s)
        self.workers = workers or _local_workers()
        self.model_name = model_name or 'minteval-reproduction'
        super().__init__()

    def _reference_runs(self, tasks: Dict[str, dict]) -> Dict[str, dict]:
        items = sorted((sid, task['source']) for sid, task in tasks.items())
        workers = max(1, min(self.workers, len(items) or 1))
        references = {}
        with mp.get_context('fork').Pool(
                workers, initializer=_init_reference_worker,
                initargs=(self.price_file,)) as pool:
            for strategy_id, result in pool.imap_unordered(
                    _reference_job, items, chunksize=1):
                references[strategy_id] = result
        return references

    def score(self, predictions: List, references: List,
              test_set) -> Dict[str, Any]:
        rows_meta = [dict(row) for row in test_set]
        if len(predictions) != len(rows_meta):
            return {'error': 'predictions and test_set have different length'}

        tasks = {}
        for row in rows_meta:
            tasks[row['strategy_id']] = row
        refs = self._reference_runs(tasks)

        prices = load_prices(self.price_file)
        close = prices['close']
        log_returns = np.diff(np.log(close), prepend=np.log(close[0]))

        parsed = []
        generation_jobs = []
        for row, prediction in zip(rows_meta, predictions):
            row['spec'] = json.loads(row['spec_json'])
            turns = decode_turn_predictions(prediction)
            final_turn = turns[-1] if turns else {
                'text': None, 'finish_reason': None, 'error': 'missing response'}
            first_turn = turns[0] if turns else {}
            all_turns = turns or [final_turn]
            turn_errors = [
                {'step': index, 'error': turn.get('error')}
                for index, turn in enumerate(all_turns, 1)
                if turn.get('error')
            ]
            final_text = final_turn.get('text')
            code = extract_code(final_text)
            if final_turn.get('error') and code is None:
                code = '# API_ERROR\n'
            elif code is None and final_turn.get('finish_reason') == 'length':
                code = '# TRUNCATED\n'
            spec = (extract_json(first_turn.get('text'))
                    if row['setting'] == 'closed' else None)
            parsed.append({
                'row': row,
                'turns': turns,
                'final_text': final_text or '',
                'final_turn': final_turn,
                'first_text': first_turn.get('text') or '',
                'turn_errors': turn_errors,
                'code': code,
                'spec': spec,
            })
            generation_jobs.append((row['sample_id'], code,
                                    self.price_file, self.timeout_s))

        generated = {}
        if generation_jobs:
            ensure_npz(self.price_file)
        workers = max(1, min(self.workers, len(generation_jobs) or 1))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for sample_id, result in executor.map(_generated_job,
                                                   generation_jobs):
                generated[sample_id] = result

        engine_cfg = EngineConfig(**ENGINE_CFG)
        row_results = []
        for item in parsed:
            row = item['row']
            strategy_id = row['strategy_id']
            sample_id = row['sample_id']
            reference = refs[strategy_id]
            generated_result = generated[sample_id]
            setting = row['setting']
            spec_score = (spec_match(row['spec'], item['spec'])
                          if setting == 'closed' else float('nan'))
            metrics = compare(reference, generated_result, engine_cfg,
                              spec_match=spec_score)
            action_value = _safe_float(metrics.get('action_match'))
            compiled = int(metrics.get('compile_fail', 1)) == 0
            canonical_score = (action_value
                               if compiled and math.isfinite(action_value)
                               else 0.0)
            error = generated_result.get('error')
            call_error = (item['turn_errors'][0]['error']
                          if item['turn_errors'] else None)

            pos_q = reference.get('pos_q')
            realized_vol = float('nan')
            if pos_q is not None:
                held = pos_q != 0
                if held.sum() > 1:
                    realized_vol = float(
                        log_returns[held].std()
                        * np.sqrt(engine_cfg.bars_per_year))

            result_row = {
                'sample_id': sample_id,
                'strategy_id': strategy_id,
                'model': self.model_name,
                'setting': setting,
                'K_bits': row.get('K_bits'),
                'tau_max': row.get('tau_max'),
                'tau_p90': row.get('tau_p90'),
                'n_registers': row.get('n_registers'),
                'nesting_depth': row.get('nesting_depth'),
                'mccabe': row.get('mccabe'),
                'halstead': row.get('halstead'),
                'n_jargon': row.get('n_jargon'),
                'prompt_len': row.get('prompt_len'),
                'realized_vol': realized_vol,
                'R_bench': row.get('R_bench'),
                'sharpe_bench': row.get('sharpe_bench'),
                'maxdd_bench': row.get('maxdd_bench'),
                'n_trades_bench': row.get('n_trades_bench'),
                'R_llm': _safe_float(metrics.get('R_llm')),
                'sharpe_llm': _safe_float(metrics.get('sharpe_llm')),
                'maxdd_llm': _safe_float(metrics.get('maxdd_llm')),
                'compile_fail': int(metrics.get('compile_fail', 1)),
                'spec_match': _safe_float(metrics.get('spec_match')),
                'action_match': action_value,
                'trade_f1': _safe_float(metrics.get('trade_f1')),
                'abs_es': _safe_float(metrics.get('abs_es')),
                'delta_sharpe': _safe_float(metrics.get('delta_sharpe')),
                'delta_maxdd': _safe_float(metrics.get('delta_maxdd')),
                'error_type': _error_type(error),
                'tau_bin': row.get('tau_bin'),
                'signal_id': (row.get('spec') or {}).get('signal', {}).get('id'),
                'n_risk': len((row.get('spec') or {}).get('risk') or []),
                'prompt_valid': int(bool(row.get('valid'))),
                'roundtrip': row.get('recovery'),
                'strict_violation': int(bool(
                    item['code'] and soft_violations(item['code']))),
                'score': canonical_score,
                'correct': bool(compiled and action_value == 1.0),
                'prediction': item['final_text'],
                'step1_prediction': (item['first_text']
                                     if setting == 'closed' else None),
                'finish_reason': item['final_turn'].get('finish_reason'),
                'step1_finish_reason': (item['turns'][0].get('finish_reason')
                                        if setting == 'closed' and item['turns']
                                        else None),
                'finish_reasons': [turn.get('finish_reason')
                                   for turn in item['turns']],
                'code': item['code'],
                'status': 'error' if call_error else None,
                'error': call_error or None,
                'step1_error': (item['turns'][0].get('error')
                                if setting == 'closed' and item['turns']
                                else None),
                'turn_errors': item['turn_errors'],
            }
            row_results.append(result_row)

        open_rows = [row for row in row_results if row['setting'] == 'open']
        closed_rows = [row for row in row_results if row['setting'] == 'closed']
        results = {}
        for prefix, subset in (('open', open_rows), ('closed', closed_rows)):
            summary = _summarize(subset)
            for key, value in summary.items():
                results[f'{key}_{prefix}'] = value
        results.update(_summarize(row_results))
        results['details'] = row_results
        return results
