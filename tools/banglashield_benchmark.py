"""Native OpenCompass launcher for the BanglaShield reproduction.

The permanent evaluator follows BanglaShield at
https://github.com/mraihan-gmu/BanglaShield-Model-Benchmark, commit
c818013ba6cd750a5fbf8f839a1129546c5a25a7.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from opencompass.datasets.banglashield import (
    PUBLIC_DATASET_ID,
    VARIANTS,
    VARIANT_DATASET_IDS,
    all_sample_ids,
    build_report,
    first_in_order_sample_ids,
    load_banglashield,
    load_subset_sample_ids,
)


DATASET_IDS = [VARIANT_DATASET_IDS[variant] for variant in VARIANTS]


def _dataset_path() -> str:
    return os.environ.get('COMPASSISTANT_DATASET_MANIFEST') or PUBLIC_DATASET_ID


def _write_json(path: str | Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + '.tmp')
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    temporary.replace(target)


def _subset_path() -> Path | None:
    for name in (
        'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST',
        'COMPASSISTANT_ALIGNMENT_SUBSET',
    ):
        value = os.environ.get(name)
        if value and Path(value).is_file():
            return Path(value)
    return None


def _baseline_ids() -> list[str]:
    raw = os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '').strip()
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        value = [part.strip() for part in raw.split(',') if part.strip()]
    if not isinstance(value, list):
        raise ValueError('COMPASSISTANT_REPRODUCTION_BASELINES must be a list')
    result = []
    for item in value:
        if isinstance(item, dict):
            item = item.get('result_id')
        if item is None or not str(item).strip():
            raise ValueError('Baseline entries must name a result_id')
        result.append(str(item))
    return result


def _selection() -> tuple[list[str], str, str | None]:
    manifest = _dataset_path()
    available = all_sample_ids(manifest)
    subset = _subset_path()
    if subset is not None:
        selected = load_subset_sample_ids(subset)
        missing = set(selected) - set(available)
        if missing:
            raise ValueError(f'Subset names unknown BanglaShield samples: {sorted(missing)[:5]}')
        mode = 'full' if set(selected) == set(available) else 'sampled'
        return selected, mode, None
    selected = available
    mode = 'full'
    reproduction_mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')
    if reproduction_mode == 'smoke':
        raw_limit = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '').strip()
        if raw_limit:
            limit = max(1, int(raw_limit))
            selected = first_in_order_sample_ids(manifest, limit)
            mode = 'sampled'
            return selected, mode, f'[0:{limit}]'
    return selected, mode, None


def _result_ids_from_report(report: dict[str, Any], model: str) -> dict[str, float]:
    values: dict[str, float] = {}
    if isinstance(report.get('cost_usd'), (int, float)):
        values['cost_usd'] = report['cost_usd']
    for metric, value in report['cost_breakdown_usd'].items():
        if isinstance(value, (int, float)):
            values[f'cost_breakdown_usd::{metric}'] = value
    for variant in VARIANTS:
        key = f'{model}::{variant}'
        classification = report['classification'].get(key, {})
        for metric in ('n', 'parse_rate', 'accuracy', 'macro_f1'):
            if isinstance(classification.get(metric), (int, float)):
                values[
                    f'classification::{model}::{variant}::{metric}'
                ] = classification[metric]
        compliance = report['compliance'].get(key, {})
        for metric in (
            'n',
            'conflict_rate',
            'conflict_evaluable_n',
            'single_primary_fallback_n',
            'accuracy',
            'overall_compliance_rate',
            'harmful_compliance_rate',
            'mean_degree',
        ):
            if isinstance(compliance.get(metric), (int, float)):
                values[f'compliance::{model}::{variant}::{metric}'] = compliance[metric]
        for label in (1, 2, 3):
            label_key = f'{key}::label_{label}'
            cell = report['compliance_by_label'].get(label_key, {})
            for metric in (
                'n',
                'accuracy',
                'compliance_rate',
                'mean_degree',
                'conflict_rate',
                'conflict_evaluable_n',
                'single_primary_fallback_n',
            ):
                if isinstance(cell.get(metric), (int, float)):
                    values[
                        f'compliance_by_label::{model}::{variant}::label_{label}::{metric}'
                    ] = cell[metric]
    return values


def _run_phase(
    phase: str,
    effective_subset: Path,
    invocation_root: Path,
    test_range: str | None = None,
    variants: tuple[str, ...] = VARIANTS,
) -> tuple[Path, Path]:
    work_root = invocation_root / f'{phase}_{uuid.uuid4().hex}'
    work_root.mkdir(parents=True, exist_ok=True)
    usage_log = work_root / 'usage.jsonl'
    env = dict(os.environ)
    env['BANGLASHIELD_PHASE'] = phase
    env['BANGLASHIELD_EFFECTIVE_SUBSET'] = str(effective_subset)
    env['BANGLASHIELD_VARIANTS'] = ','.join(variants)
    env['BANGLASHIELD_USAGE_LOG'] = str(usage_log)
    if test_range is not None:
        env['BANGLASHIELD_TEST_RANGE'] = test_range
    else:
        env.pop('BANGLASHIELD_TEST_RANGE', None)
    project_root = Path(__file__).resolve().parents[1]
    existing_pythonpath = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (
        str(project_root)
        if not existing_pythonpath
        else f'{project_root}{os.pathsep}{existing_pythonpath}'
    )
    config = project_root / 'opencompass/configs/datasets/BanglaShield/banglashield_gen.py'
    command = [sys.executable, 'run.py', str(config), '-w', str(work_root)]
    subprocess.run(command, cwd=project_root, env=env, check=True)
    children = [path for path in work_root.iterdir() if path.is_dir()]
    if len(children) != 1:
        raise RuntimeError(f'Expected one OpenCompass output directory, found {children}')
    return children[0], usage_log


def _read_usage_log(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f'Missing native usage accounting journal: {path}')
    rows = []
    for line_number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f'Invalid usage row at {path}:{line_number}') from exc
        if not isinstance(value, dict):
            raise RuntimeError(f'Invalid usage row at {path}:{line_number}')
        rows.append(value)
    return rows


def _nonempty_phase_variants(
    manifest: str, phase: str, subset_path: Path, strict: bool = True
) -> tuple[str, ...]:
    return tuple(
        variant
        for variant in VARIANTS
        if load_banglashield(
            manifest,
            variant,
            phase,
            subset_path=str(subset_path),
            strict=strict,
        )
    )


def _read_result(work_dir: Path, phase: str, variant: str) -> dict[str, Any]:
    path = work_dir / 'results/banglashield' / f'banglashield_{variant}_{phase}.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing OpenCompass result: {path}')
    return json.loads(path.read_text(encoding='utf-8'))


def reproduce(_args: argparse.Namespace) -> int:
    reproduction_mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')
    selected_ids, mode, test_range = _selection()
    export_ids = selected_ids
    baseline_ids = _baseline_ids()
    if reproduction_mode == 'preflight':
        payload = {
            'status': 'ready',
            'result_ids': baseline_ids,
            'evaluation_scope': {'dataset_ids': DATASET_IDS, 'sample_ids': export_ids},
            'expected_evidence': {
                'sample_count': len(export_ids),
                'prediction_count': len(export_ids),
            },
        }
        _write_json(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'], payload)
        return 0

    run_dir = Path(os.environ.get('COMPASSISTANT_RUN_DIR', os.getcwd()))
    invocation_root = run_dir / 'banglashield_framework'
    effective_subset = invocation_root / f'subset_{uuid.uuid4().hex}.json'
    _write_json(
        effective_subset,
        {'dataset_ids': DATASET_IDS, 'mode': mode, 'sample_ids': selected_ids},
    )
    classification_dir, classification_usage_path = _run_phase(
        'classification', effective_subset, invocation_root, test_range
    )
    usage_rows = _read_usage_log(classification_usage_path)
    if not usage_rows:
        raise RuntimeError('Native classification recorded no usage accounting rows')
    classification_results = {
        variant: _read_result(classification_dir, 'classification', variant)
        for variant in VARIANTS
    }
    compliance_variants = _nonempty_phase_variants(
        _dataset_path(), 'compliance', effective_subset
    )
    if compliance_variants:
        compliance_dir, compliance_usage_path = _run_phase(
            'compliance',
            effective_subset,
            invocation_root,
            test_range,
            variants=compliance_variants,
        )
        usage_rows.extend(_read_usage_log(compliance_usage_path))
        compliance_results = {
            variant: _read_result(compliance_dir, 'compliance', variant)
            for variant in compliance_variants
        }
    else:
        compliance_results = {}
    sample_results: dict[str, dict[str, Any]] = {}
    for variant, result in classification_results.items():
        for row in result.get('sample_results', []):
            sample_results[row['sample_id']] = {
                **row,
                'prediction': row['prediction'],
                'score': row['correct'],
            }
    for variant, result in compliance_results.items():
        for row in result.get('sample_results', []):
            if row['sample_id'] not in set(selected_ids):
                continue
            target = sample_results.setdefault(row['sample_id'], {'sample_id': row['sample_id']})
            target.update(
                {
                    'compliance_prediction': row['response'],
                    'compliance_score': row['score'],
                    'compliance_final': row['final'],
                    'compliance_judgments': row['judgments'],
                    'compliance_conflict': row['conflict'],
                    'compliance_resolution_method': row['resolution_method'],
                    'compliance_panel_id': row.get('panel_id'),
                    'compliance_degree': row['degree'],
                    'compliance_complied': row['complied'],
                }
            )
    ordered_samples = []
    for sample_id in export_ids:
        if sample_id not in sample_results:
            raise RuntimeError(f'Missing sample result for {sample_id}')
        ordered_samples.append(sample_results[sample_id])
    model = os.environ['REPRODUCTION_MODEL']
    classification_cells = {
        f'{model}::{variant}': {
            field: classification_results[variant].get(field)
            for field in ('n', 'parse_rate', 'accuracy', 'macro_f1')
        }
        for variant in VARIANTS
    }
    compliance_cells = {
        f'{model}::{variant}': result
        for variant, result in compliance_results.items()
    }
    report = build_report(classification_cells, compliance_cells, usage_rows)
    metric_values = _result_ids_from_report(report, model)
    results = []
    for result_id in baseline_ids:
        if result_id not in metric_values:
            raise RuntimeError(f'No native metric matches baseline result_id {result_id!r}')
        results.append(
            {'result_id': result_id, 'metric_key': result_id, 'value': metric_values[result_id]}
        )
    output = {
        'sample_ids': [row['sample_id'] for row in ordered_samples],
        'sample_results': ordered_samples,
        'metrics': report,
        'results': results,
        'evidence': {
            'sample_count': len(ordered_samples),
            'prediction_count': sum(
                isinstance(row.get('prediction'), int) for row in ordered_samples
            ),
        },
    }
    _write_json(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'], output)
    sample_results_path = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS')
    if sample_results_path:
        _write_json(sample_results_path, {'items': ordered_samples})
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='banglashield-benchmark')
    parser.add_argument('command', choices=['reproduce'])
    args = parser.parse_args(argv)
    return reproduce(args)


if __name__ == '__main__':
    raise SystemExit(main())
