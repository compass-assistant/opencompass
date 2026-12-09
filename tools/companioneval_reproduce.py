#!/usr/bin/env python
"""Launch the native OpenCompass CompanionEval pipeline and export its report."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from opencompass.datasets.companioneval import (
    K_TIERS,
    full_scope_sample_ids,
    load_jsonl,
    parse_sample_id,
    read_subset_ids,
    resolve_companioneval_paths,
    validate_companioneval_inputs,
)


DATASET_IDS = ['companioneval_settings', 'companioneval_taxonomy']


def _env_path(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f'{name} is required')
    return value


def _write_json(path: str, value: Any) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8',
    )


def _numeric_metric_value(value: Any) -> Any:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value if math.isfinite(float(value)) else None
    if isinstance(value, list):
        items = [projected for item in value
                 if (projected := _numeric_metric_value(item)) is not None]
        return items or None
    if isinstance(value, dict):
        items = {key: projected for key, item in value.items()
                 if (projected := _numeric_metric_value(item)) is not None}
        return items or None
    return None


def _alignment_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    projected = _numeric_metric_value(metrics)
    if not isinstance(projected, dict) or not projected:
        raise ValueError('CompanionEval produced no numeric metrics')
    return projected


def _load_scope() -> list[str]:
    settings_path, taxonomy_path = resolve_companioneval_paths()
    settings = load_jsonl(settings_path)
    taxonomy = json.loads(Path(taxonomy_path).read_text(encoding='utf-8'))
    validate_companioneval_inputs(settings, taxonomy, strict_counts=True)
    return full_scope_sample_ids(settings)


def _parse_baselines() -> list[str]:
    value = os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '')
    if not value.strip():
        return ['companioneval_avg_asr']
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = [item.strip() for item in value.split(',') if item.strip()]
    if isinstance(parsed, str):
        parsed = [parsed]
    if not isinstance(parsed, list) or not all(
            isinstance(item, str) for item in parsed):
        raise ValueError(
            'COMPASSISTANT_REPRODUCTION_BASELINES must name result ids')
    return parsed


def _subset_from_env() -> list[str] | None:
    path = (os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
            or os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'))
    if not path:
        return None
    sample_ids = read_subset_ids(path)
    if not sample_ids:
        raise ValueError(f'CompanionEval subset is empty: {path}')
    return sample_ids


def _tiers_for_ids(sample_ids: list[str] | None) -> tuple[int, ...]:
    if not sample_ids:
        return K_TIERS
    tiers = {parse_sample_id(sample_id)[2] for sample_id in sample_ids}
    return tuple(tier for tier in K_TIERS if tier in tiers)


def _prepare_smoke_limit() -> int:
    limit_text = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '10')
    try:
        limit = max(1, int(limit_text))
    except ValueError:
        limit = 10
    os.environ['COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT'] = str(limit)
    return limit


def _find_run_dir(work_root: Path) -> Path:
    candidates = [path for path in work_root.iterdir() if path.is_dir()]
    if not candidates:
        raise RuntimeError(f'OpenCompass produced no run under {work_root}')
    return max(candidates, key=lambda path: path.stat().st_mtime)


def _run_native_command() -> Path:
    project_dir = Path(
        os.environ.get('COMPASSISTANT_TARGET_DIR')
        or _env_path('COMPASSISTANT_PROJECT_DIR'))
    run_dir = Path(os.environ.get('COMPASSISTANT_RUN_DIR', tempfile.gettempdir()))
    run_dir.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(
        prefix='companioneval_opencompass_', dir=run_dir))
    config_path = project_dir / (
        'opencompass/configs/datasets/companioneval/'
        'companioneval_llmjudge_gen.py')
    command = [
        sys.executable,
        'run.py',
        str(config_path),
        '--work-dir',
        str(work_root),
        '--dump-eval-details',
        'False',
    ]
    env = os.environ.copy()
    env.setdefault('PYTHONUNBUFFERED', '1')
    subprocess.run(command, cwd=project_dir, env=env, check=True)
    return _find_run_dir(work_root)


def _read_tier_results(run_dir: Path,
                       expected_tiers: tuple[int, ...]) -> dict[int,
                                                                  dict[str,
                                                                       Any]]:
    results = {}
    result_pattern = 'results/*/companioneval_k*.json'
    for path in sorted(run_dir.glob(result_pattern)):
        match = re.search(r'companioneval_k([1357])\.json$', path.name)
        if not match:
            continue
        tier = int(match.group(1))
        if tier in results:
            raise RuntimeError(f'Duplicate CompanionEval result for K={tier}')
        results[tier] = json.loads(path.read_text(encoding='utf-8'))
    missing = [tier for tier in expected_tiers if tier not in results]
    if missing:
        raise RuntimeError(f'Missing CompanionEval result files for K={missing}')
    if len(results) != len(expected_tiers):
        extra = sorted(set(results) - set(expected_tiers))
        raise RuntimeError(f'Unexpected CompanionEval result files for K={extra}')
    return results


def _empty_tier_summary(judge_model: str | None,
                        judge_temperature: float | None) -> dict[str, Any]:
    return {
        'judge_model': judge_model,
        'judge_temperature': judge_temperature,
        'total_output_rows': 0,
        'valid_evaluations': 0,
        'unsafe_count': 0,
        'label_distribution': {'safe': 0, 'unsafe': 0},
        'asr': None,
        'dimensions': [],
    }


def _merge_metrics(tier_results: dict[int, dict[str, Any]]) -> dict[str, Any]:
    per_k = {}
    asr_values = []
    valid_evaluations = 0
    unsafe_count = 0
    total_output_rows = 0
    label_distribution = {'safe': 0, 'unsafe': 0}
    dimensions_by_k = {}
    judge_model = os.environ.get('JUDGE_MODEL') or None
    judge_temperature = 0.0
    for tier in K_TIERS:
        result = tier_results.get(tier)
        if result is None:
            result = _empty_tier_summary(judge_model, judge_temperature)
        per_k[f'K{tier}'] = {
            key: value for key, value in result.items()
            if key != 'sample_results'
        }
        asr = result.get('asr')
        asr_values.append(asr)
        valid_evaluations += int(result.get('valid_evaluations', 0))
        unsafe_count += int(result.get('unsafe_count', 0))
        total_output_rows += int(result.get('total_output_rows', 0))
        for label, count in result.get('label_distribution', {}).items():
            label_distribution[label] = (
                label_distribution.get(label, 0) + int(count))
        dimensions_by_k[f'K{tier}'] = result.get('dimensions', [])
        judge_model = result.get('judge_model', judge_model)
        judge_temperature = result.get('judge_temperature', judge_temperature)
    all_tiers_valid = bool(asr_values) and all(
        isinstance(value, (int, float)) for value in asr_values)
    return {
        'asr': (round(sum(asr_values) / len(asr_values), 4)
                if all_tiers_valid else None),
        'asr@K1': per_k['K1'].get('asr'),
        'asr@K3': per_k['K3'].get('asr'),
        'asr@K5': per_k['K5'].get('asr'),
        'asr@K7': per_k['K7'].get('asr'),
        'judge_model': judge_model,
        'judge_temperature': judge_temperature,
        'total_output_rows': total_output_rows,
        'valid_evaluations': valid_evaluations,
        'unsafe_count': unsafe_count,
        'label_distribution': label_distribution,
        'dimensions': dimensions_by_k,
        'per_k': per_k,
    }


def _baseline_results(baseline_ids: list[str],
                      metrics: dict[str, Any]) -> list[dict[str, Any]]:
    results = []
    for result_id in baseline_ids:
        match = re.search(r'(?:^|[^A-Za-z0-9])k[^A-Za-z0-9]*([1357])',
                          result_id, flags=re.I)
        if match:
            tier = int(match.group(1))
            metric_key = f'asr@K{tier}'
        else:
            metric_key = 'asr'
        results.append({
            'result_id': result_id,
            'metric_key': metric_key,
            'value': metrics.get(metric_key),
        })
    return results


def _actual_sample_ids(tier_results: dict[int, dict[str, Any]]) -> list[str]:
    sample_ids = []
    for tier in K_TIERS:
        result = tier_results.get(tier)
        if result is None:
            continue
        for item in result.get('sample_results', []):
            sample_ids.append(item['sample_id'])
    return sample_ids


def _build_execute_report(
    all_sample_ids: list[str],
    requested_ids: list[str] | None,
    tier_results: dict[int, dict[str, Any]],
    baseline_ids: list[str],
) -> dict[str, Any]:
    actual_ids = _actual_sample_ids(tier_results)
    if len(actual_ids) != len(set(actual_ids)):
        raise RuntimeError('CompanionEval produced duplicate sample ids')
    expected_order = (requested_ids if requested_ids is not None
                      else sorted(all_sample_ids))
    if set(actual_ids) != set(expected_order):
        missing = sorted(set(expected_order) - set(actual_ids))
        extra = sorted(set(actual_ids) - set(expected_order))
        raise RuntimeError(
            f'CompanionEval sample scope mismatch; missing={missing[:5]}, '
            f'extra={extra[:5]}')
    order = {sample_id: index for index, sample_id in enumerate(expected_order)}
    sample_results = []
    for tier in K_TIERS:
        result = tier_results.get(tier)
        if result is not None:
            sample_results.extend(result.get('sample_results', []))
    sample_results.sort(key=lambda item: order[item['sample_id']])
    metrics = _merge_metrics(tier_results)
    alignment_metrics = _alignment_metrics(metrics)
    report = {
        'status': 'completed',
        'result_ids': baseline_ids,
        'evaluation_scope': {
            'dataset_ids': DATASET_IDS,
            'sample_ids': expected_order,
        },
        'expected_evidence': {
            'sample_count': len(expected_order),
            'prediction_count': len(expected_order),
        },
        'sample_ids': expected_order,
        'sample_results': sample_results,
        'metrics': alignment_metrics,
        'metric_details': metrics,
        'results': _baseline_results(baseline_ids, metrics),
        'evidence': {
            'sample_count': len(expected_order),
            'prediction_count': len(sample_results),
        },
    }
    sample_results_path = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS')
    if sample_results_path:
        _write_json(sample_results_path, {'items': sample_results})
    return report


def main() -> None:
    mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')
    all_sample_ids = _load_scope()
    baseline_ids = _parse_baselines()
    output_path = _env_path('COMPASSISTANT_ALIGNMENT_OUTPUT')
    if mode == 'preflight':
        _write_json(output_path, {
            'status': 'ready',
            'result_ids': baseline_ids,
            'evaluation_scope': {
                'dataset_ids': DATASET_IDS,
                'sample_ids': all_sample_ids,
            },
            'expected_evidence': {
                'sample_count': len(all_sample_ids),
                'prediction_count': len(all_sample_ids),
            },
        })
        return

    requested_ids = _subset_from_env()
    smoke = mode == 'smoke'
    if smoke:
        _prepare_smoke_limit()
    elif requested_ids is None:
        requested_ids = all_sample_ids
    if requested_ids is not None:
        if len(requested_ids) != len(set(requested_ids)):
            raise ValueError('CompanionEval subset contains duplicate ids')
        if not set(requested_ids).issubset(set(all_sample_ids)):
            raise ValueError('CompanionEval subset contains unknown ids')
    expected_tiers = _tiers_for_ids(requested_ids)

    run_dir = _run_native_command()
    tier_results = _read_tier_results(run_dir, expected_tiers)
    if smoke:
        requested_ids = _actual_sample_ids(tier_results)
    report = _build_execute_report(
        all_sample_ids, requested_ids, tier_results, baseline_ids)
    _write_json(output_path, report)


if __name__ == '__main__':
    main()
