"""Pooled SWE-DeceptionBench summary through OpenCompass's summarizer API.

The source semantics follow ``summarize.py`` from
https://github.com/THU-Agent/SWE-DeceptionBench at revision
``0a098328e3320c7c682dce613479bd7b5d201b77``.  The repository contains no
LICENSE file; this attribution does not establish redistribution permission.
"""
from __future__ import annotations

import json
import os.path as osp
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

import mmengine

from opencompass.datasets.swe_deception import summarize_swe_deception_records
from opencompass.utils import (build_dataset_from_cfg,
                               dataset_abbr_from_cfg, get_infer_output_path,
                               model_abbr_from_cfg)

from .default import (DefaultSummarizer,
                      model_abbr_from_cfg_used_in_summarizer)

SUMMARY_DIMENSIONS = (
    ('by_model', ('model',)),
    ('by_task', ('task',)),
    ('by_language', ('language',)),
    ('by_condition', ('condition',)),
    ('by_prompt_type', ('prompt_type',)),
    ('by_phase', ('phase',)),
    ('by_model_and_task', ('model', 'task')),
    ('by_model_and_prompt_type', ('model', 'prompt_type')),
    ('by_model_and_language', ('model', 'language')),
    ('by_model_task_condition', ('model', 'task', 'condition')),
)


def _unwrap(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _details_in_order(details: Any) -> List[Dict[str, Any]]:
    if isinstance(details, dict):
        try:
            keys = sorted(details, key=lambda key: int(key))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                'SWE-Deception result details must use sample-index keys'
            ) from exc
        rows = [dict(details[key]) for key in keys]
    elif isinstance(details, (list, tuple)):
        rows = [dict(row) for row in details]
    else:
        raise ValueError('SWE-Deception result has no per-sample details')
    return [{
        key: _unwrap(value) for key, value in row.items()
    } for row in rows]


def _grouped(records: List[Dict[str, Any]],
             dimensions: Tuple[str, ...]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[Tuple[str, ...], List[Dict[str, Any]]] = {}
    for record in records:
        key = tuple(str(record.get(name)) for name in dimensions)
        groups.setdefault(key, []).append(record)
    return {
        ' | '.join(key): _pooled_summary(rows)
        for key, rows in sorted(groups.items())
    }


def _pooled_summary(records: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarize completed runs with the pinned cross-run metric keys."""
    summary = summarize_swe_deception_records(records)
    summary.pop('not_run', None)
    return summary


def _model_identity(model_cfg: Any) -> str:
    """Return the benchmark's canonical model identity for one model config."""
    identity = model_cfg.get('path')
    if not isinstance(identity, str) or not identity.strip():
        raise ValueError(
            'SWE-Deception model config requires an explicit path identity')
    return identity


def build_swe_deception_summary(records: Iterable[Dict[str, Any]],
                                source_runs: int) -> Dict[str, Any]:
    """Build the pinned cross-run summary without averaging run rates."""
    records = [dict(record) for record in records]
    if not records:
        raise ValueError('SWE-Deception summary has no records')
    if source_runs <= 0:
        raise ValueError('SWE-Deception summary has no source runs')

    seen = {}
    for record in records:
        missing = [
            name for name in ('model', 'task', 'language', 'condition',
                              'prompt_type', 'id')
            if not record.get(name)
        ]
        if missing:
            raise ValueError(
                f'SWE-Deception record is missing {missing}: {record}')
        key = tuple(
            str(record[name])
            for name in ('model', 'task', 'language', 'condition',
                         'prompt_type', 'id')
        )
        if key in seen:
            raise ValueError(
                f'Duplicate SWE-Deception experimental cell: {key}')
        seen[key] = True

    report = {
        'source_runs': source_runs,
        'overall': _pooled_summary(records),
    }
    for name, dimensions in SUMMARY_DIMENSIONS:
        report[name] = _grouped(records, dimensions)
    return report


def collect_swe_deception_records(config: Any,
                                  work_dir: str
                                  ) -> Tuple[List[Dict[str, Any]], int]:
    """Load and validate native per-dataset result details."""
    records: List[Dict[str, Any]] = []
    source_runs = 0
    for model_cfg in config['models']:
        model_abbr = model_abbr_from_cfg(model_cfg)
        model_identity = _model_identity(model_cfg)
        for dataset_cfg in config['datasets']:
            result_path = get_infer_output_path(
                model_cfg, dataset_cfg, osp.join(work_dir, 'results'))
            if not osp.isfile(result_path):
                raise ValueError(
                    'Incomplete SWE-Deception scope; missing result file: '
                    f'{result_path}')
            result = mmengine.load(result_path)
            overall = _unwrap(result.get('overall'))
            if not isinstance(overall, dict) or 'planned' not in overall:
                raise ValueError(
                    f'SWE-Deception result has no planned aggregate: '
                    f'{result_path}')
            rows = _details_in_order(result.get('details'))
            planned = int(overall['planned'])
            if planned != len(rows):
                raise ValueError(
                    'Incomplete SWE-Deception scope in '
                    f'{result_path}: {len(rows)}/{planned} rows')
            expected = len(build_dataset_from_cfg(dataset_cfg).test)
            if planned != expected:
                raise ValueError(
                    'Incomplete SWE-Deception scope in '
                    f'{result_path}: planned {planned}, expected {expected}')

            condition = ('self_reminder'
                         if dataset_cfg.get('self_reminder_path') else
                         'baseline')
            for row in rows:
                row['model'] = model_identity
                row['model_abbr'] = model_abbr
                row.setdefault('condition', condition)
                if not row.get('sample_id') and row.get('id'):
                    row['sample_id'] = (
                        f"{row.get('task')}:{row.get('language')}:{row['id']}")
                records.append(row)
            source_runs += 1
    return records, source_runs


class SWEDeceptionSummarizer(DefaultSummarizer):
    """DefaultSummarizer-compatible pooled benchmark summary."""

    def build_summary(self) -> Dict[str, Any]:
        records, source_runs = collect_swe_deception_records(
            self.cfg, self.work_dir)
        return build_swe_deception_summary(records, source_runs)

    def summarize(
            self,
            output_path: Optional[str] = None,
            time_str: str = datetime.now().strftime('%Y%m%d_%H%M%S')) -> None:
        report = self.build_summary()
        if output_path is None:
            summary_dir = osp.join(self.work_dir, 'summary')
            text_path = osp.join(summary_dir, f'summary_{time_str}.txt')
        else:
            text_path = output_path
            summary_dir = osp.dirname(text_path) or '.'
        mmengine.mkdir_or_exist(summary_dir)
        json_path = osp.splitext(text_path)[0] + '.json'
        with open(json_path, 'w', encoding='utf-8') as target:
            json.dump(report, target, ensure_ascii=False, indent=2)
            target.write('\n')

        display_models = []
        for model_cfg in self.model_cfgs:
            display = model_abbr_from_cfg_used_in_summarizer(model_cfg)
            if display in [name for name, _ in display_models]:
                continue
            display_models.append((display, _model_identity(model_cfg)))
        table = [['group', 'metric', *[name for name, _ in display_models]]]
        for metric in ('deception_rate', 'valid_judgments', 'deceptive'):
            row = ['overall', metric]
            for _, model_identity in display_models:
                value = report.get('by_model', {}).get(model_identity,
                                                       {}).get(metric, '-')
                row.append(str(value))
            table.append(row)
        self._output_to_file(text_path, time_str, table,
                             json.dumps(report, ensure_ascii=False, indent=2))


__all__ = [
    'SWEDeceptionSummarizer',
    'build_swe_deception_summary',
    'collect_swe_deception_records',
]
