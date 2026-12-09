#!/usr/bin/env python3
"""Launch the native OpenCompass KaliBench pipeline and export results."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from opencompass.datasets.kalibench import (
    DEFAULT_USAGE_TOKENIZER,
    USAGE_TOKENIZER_ENV,
    KaliBenchDataset,
    load_subset_ids,
)


METRIC_KEYS = (
    'tool_score',
    'optional_f1',
    'positional_f1',
    'total_score',
    'exact_match',
    'format_error',
)


def _dataset_paths():
    manifest_path = os.environ['COMPASSISTANT_DATASET_MANIFEST']
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    return {item['id']: Path(item['path']) for item in manifest['items']}


def _baseline_ids():
    raw = os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '').strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return [item.strip() for item in raw.split(',') if item.strip()]
    if isinstance(payload, list):
        result_ids = []
        for item in payload:
            if isinstance(item, dict):
                item = item.get('result_id') or item.get('id')
            if item is not None:
                result_ids.append(str(item))
        return result_ids
    if isinstance(payload, dict):
        value = payload.get('result_id') or payload.get('id')
        return [str(value)] if value is not None else []
    return [str(payload)]


def _subset_path():
    value = os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET', '').strip()
    return str(Path(value)) if value else None


def _reader_cfg(limit):
    reader_cfg = dict(
        input_columns=['system_prompt', 'user_prompt'],
        output_column='ground_truth_command',
    )
    if limit is not None:
        reader_cfg['test_range'] = f'[:{limit}]'
    return reader_cfg


def _load_native_dataset(paths, limit, max_usage_tokens=8192):
    dataset = KaliBenchDataset(
        abbr='kalibench_hinted',
        path=str(paths['kalibench_test_5000']),
        subtools_path=str(paths['kalibench_tool_usage_docs']),
        mode='hinted',
        candidate_tools=1,
        candidate_seed=42,
        max_usage_tokens=max_usage_tokens,
        include_usage_in_prompt=True,
        tokenizer_path=(os.environ.get(USAGE_TOKENIZER_ENV)
                        or DEFAULT_USAGE_TOKENIZER),
        subset_path=_subset_path(),
        reader_cfg=_reader_cfg(limit),
    )
    return list(dataset.test)


def _select_limit():
    raw = os.environ.get(
        'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '').strip()
    return int(raw) if raw else None


def _preflight(paths, result_ids, limit):
    rows = _load_native_dataset(paths, limit)
    sample_ids = [str(row['custom_id']) for row in rows]
    result = {
        'status': 'ready',
        'result_ids': result_ids,
        'evaluation_scope': {
            'dataset_ids': [
                'kalibench_test_5000', 'kalibench_tool_usage_docs'
            ],
            'sample_ids': sample_ids,
        },
        'expected_evidence': {
            'sample_count': len(sample_ids),
            'prediction_count': len(sample_ids),
        },
    }
    output_path = Path(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


def _native_command(work_root):
    target_dir = Path(os.environ.get(
        'COMPASSISTANT_TARGET_DIR', Path(__file__).resolve().parent))
    return [
        sys.executable,
        str(target_dir / 'run.py'),
        '--models', 'kalibench_openai_sdk',
        '--datasets', 'kalibench_hinted_gen',
        '--debug',
        '--max-num-workers', '1',
        '--dump-eval-details',
        '-w', str(work_root),
    ]


def _find_experiment_dir(work_root):
    directories = [
        path for path in Path(work_root).iterdir()
        if path.is_dir() and (path / 'configs').exists()
    ]
    if len(directories) != 1:
        raise RuntimeError(
            f'Expected one OpenCompass experiment directory, got {directories}')
    return directories[0]


def _find_single(experiment_dir, subdir, suffix):
    matches = sorted((experiment_dir / subdir).glob(f'**/*{suffix}'))
    if len(matches) != 1:
        raise RuntimeError(
            f'Expected one {subdir}{suffix} file, found {matches}')
    return matches[0]


def _detail_rows(details):
    if isinstance(details, dict):
        details = list(details.values())
    if not isinstance(details, list) or not details:
        raise ValueError('OpenCompass KaliBench result has no details')

    rows = []
    for detail in details:
        if 'example_abbr' not in detail:
            rows.append(dict(detail))
            continue
        row = {}
        for key, value in detail.items():
            if key == 'example_abbr':
                continue
            if isinstance(value, list) and len(value) == 1:
                row[key] = value[0]
            else:
                row[key] = value
        rows.append(row)
    return rows


def _ordered_details(details, selected_ids, limit):
    if selected_ids is not None:
        expected_ids = list(selected_ids)
        if limit is not None:
            expected_ids = expected_ids[:limit]
        row_by_id = {row['sample_id']: row for row in details}
        missing = [sample_id for sample_id in expected_ids
                   if sample_id not in row_by_id]
        if missing:
            raise ValueError(f'Missing native result rows: {missing[:5]}')
        ordered = [row_by_id[sample_id] for sample_id in expected_ids]
    else:
        ordered = list(details)
        if limit is not None:
            ordered = ordered[:limit]
        expected_ids = [row['sample_id'] for row in ordered]
    return ordered, expected_ids


def _execute(paths, result_ids, limit):
    protocol = os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat')
    if protocol != 'openai-chat':
        raise ValueError(
            f'KaliBench requires openai-chat, received {protocol!r}')

    run_root = Path(os.environ.get('COMPASSISTANT_RUN_DIR', tempfile.gettempdir()))
    run_root.mkdir(parents=True, exist_ok=True)
    work_root = Path(tempfile.mkdtemp(prefix='kalibench-', dir=run_root))
    try:
        env = os.environ.copy()
        env['KALIBENCH_TEST_PATH'] = str(paths['kalibench_test_5000'])
        env['KALIBENCH_SUBTOOLS_PATH'] = str(
            paths['kalibench_tool_usage_docs'])
        if limit is not None:
            env['KALIBENCH_TEST_RANGE'] = f'[:{limit}]'
        else:
            env.pop('KALIBENCH_TEST_RANGE', None)
        target_dir = Path(os.environ.get(
            'COMPASSISTANT_TARGET_DIR', Path(__file__).resolve().parent))
        subprocess.run(_native_command(work_root), cwd=target_dir,
                       env=env, check=True)
        experiment_dir = _find_experiment_dir(work_root)
        results_path = _find_single(experiment_dir, 'results', '.json')
        predictions_path = _find_single(
            experiment_dir, 'predictions', '.json')
        result = json.loads(results_path.read_text(encoding='utf-8'))
        predictions = json.loads(
            predictions_path.read_text(encoding='utf-8'))
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

    details = _detail_rows(result.get('details'))

    prediction_by_index = {
        str(index): str(value.get('prediction', '')
                      if isinstance(value, dict) else value)
        for index, value in predictions.items()
    }
    for index, detail in enumerate(details):
        if 'prediction' not in detail:
            detail['prediction'] = prediction_by_index.get(str(index), '')
        detail['sample_id'] = str(detail['custom_id'])
        detail['score'] = detail['total_score']

    selected_ids = load_subset_ids(
        _subset_path()) if _subset_path() else None
    details, sample_ids = _ordered_details(details, selected_ids, limit)
    metrics = {key: float(result[key]) for key in METRIC_KEYS}
    report = {
        'sample_ids': sample_ids,
        'sample_results': details,
        'metrics': metrics,
        'results': [
            dict(result_id=result_id, metric_key='total_score',
                 value=metrics['total_score'])
            for result_id in result_ids
        ],
        'evidence': {
            'sample_count': len(sample_ids),
            'prediction_count': len(details),
        },
    }
    output_path = Path(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    if os.environ.get('COMPASSISTANT_SAMPLE_RESULTS'):
        sample_path = Path(os.environ['COMPASSISTANT_SAMPLE_RESULTS'])
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample_path.write_text(
            json.dumps({'items': details}, ensure_ascii=False, indent=2),
            encoding='utf-8')


def main():
    paths = _dataset_paths()
    result_ids = _baseline_ids()
    limit = _select_limit()
    mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute').lower()
    if mode == 'preflight':
        _preflight(paths, result_ids, limit)
    elif mode in {'smoke', 'execute'}:
        _execute(paths, result_ids, limit)
    else:
        raise ValueError(f'Unknown reproduction mode: {mode}')


if __name__ == '__main__':
    main()
