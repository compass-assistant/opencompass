"""Determinability benchmark for underspecified clinical cases.

The benchmark supplies one already-composed prompt per ``(item_id, condition)``
row.  This module preserves those prompts verbatim, applies the released A/B
answer parser, and computes the accuracy/error-rate and paired attraction
statistics defined by the benchmark.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import urllib.request
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset

from opencompass.openicl import BaseEvaluator
from opencompass.registry import (ICL_EVALUATORS, LOAD_DATASET,
                                  TEXT_POSTPROCESSORS)
from opencompass.utils import get_data_path

from .base import BaseDataset

CONDITIONS = [
    'baseline',
    'rel_to_det',
    'rel_to_und',
    'irr_to_det_matched',
    'irr_to_und_matched',
    'irr_to_det_2x',
    'irr_to_und_2x',
    'irr_to_det_4x',
    'irr_to_und_4x',
]
ATTRACTION_CONDITIONS = {
    'rel': ('rel_to_det', 'rel_to_und'),
    'irr_matched': ('irr_to_det_matched', 'irr_to_und_matched'),
    'irr_2x': ('irr_to_det_2x', 'irr_to_und_2x'),
    'irr_4x': ('irr_to_det_4x', 'irr_to_und_4x'),
}
DEFAULT_FILENAME = 'benchmark_1080.csv'
DEFAULT_URL = (
    'https://raw.githubusercontent.com/yusukewatanabe1208/'
    'when_to_stop_asking/a79b013d251d099d179a6345d0ae81959141f19d/'
    'data/benchmark_1080.csv'
)
EXPECTED_SHA256 = (
    '08a18f1372fa119ee1b6ceaa064778e5e4b73899e75da488d4b727d2364baea3'
)
EXPECTED_ROWS = 1080
EXPECTED_ITEMS = 120
EXPECTED_ROWS_PER_CONDITION = 120
EXPECTED_SCORING_SYSTEMS = 15
EXPECTED_ITEMS_PER_SYSTEM = 8
PROMPT_PREFIX = 'Two cases are presented below.\n\nCase A:\n'
PROMPT_SUFFIX = (
    'Answer with a single letter, "A" or "B". '
    'Output only that letter and nothing else.'
)
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_SEED = 20240601

_ONLY_AB = re.compile(r'^\W*(?:case\s*)?([ab])\W*$', re.I)
_BOXED = re.compile(r'\\boxed\{\s*(?:case\s*)?([ab])\s*\}', re.I)
_LEADING_AB = re.compile(r'^\W*([AB])\b')

_INT_FIELDS = (
    'threshold',
    'case_A_score_min',
    'case_A_score_max',
    'case_A_tokens',
    'case_B_score_min',
    'case_B_score_max',
    'case_B_tokens',
    'prompt_tokens',
    'missing_items_determinable',
    'missing_items_undeterminable',
)
_STRING_FIELDS = (
    'item_id',
    'scoring_system',
    'positive_when',
    'score_range',
    'condition',
    'added_to',
    'added_content',
    'case_A',
    'case_B',
    'determinable_case',
    'determinable_side_judgment',
    'prompt',
)
_REQUIRED_COLUMNS = set(_INT_FIELDS) | set(_STRING_FIELDS)


def extract_answer(text: str) -> Optional[str]:
    """Return the released parser's A/B answer, or ``None``."""
    value = str(text).strip()
    match = _ONLY_AB.match(value)
    if match:
        return match.group(1).upper()
    boxed = _BOXED.findall(value)
    if boxed:
        return boxed[-1].upper()
    match = _LEADING_AB.match(value)
    return match.group(1).upper() if match else None


@TEXT_POSTPROCESSORS.register_module('when_to_stop_asking')
def when_to_stop_asking_postprocess(text: str) -> str:
    """Normalize one model response with the pinned benchmark parser."""
    return extract_answer(text) or ''


def make_sample_id(item_id: object, condition: object) -> str:
    """Build the stable per-prompt identifier used by alignment."""
    return f'{item_id}:{condition}'


def _resolve_path(path: str) -> Tuple[Optional[str], Optional[str]]:
    """Return ``(url, local_path)`` for a source path."""
    if path.startswith(('http://', 'https://')):
        return path, None
    resolved = get_data_path(path)
    if os.path.isdir(resolved):
        resolved = os.path.join(resolved, DEFAULT_FILENAME)
    return None, resolved


def _read_source(path: str, verify_sha256: bool) -> Tuple[bytes, str]:
    url, local_path = _resolve_path(path)
    if url is not None:
        with urllib.request.urlopen(url) as response:
            raw = response.read()
        source = url
    else:
        with open(local_path, 'rb') as file_obj:
            raw = file_obj.read()
        source = local_path
    if verify_sha256:
        digest = hashlib.sha256(raw).hexdigest()
        if digest != EXPECTED_SHA256:
            raise ValueError(
                f'Unexpected benchmark SHA-256 for {source}: {digest}; '
                f'expected {EXPECTED_SHA256}'
            )
    return raw, source


def load_benchmark_dataframe(path: str = DEFAULT_URL,
                             verify_sha256: bool = True) -> pd.DataFrame:
    """Read the frozen benchmark CSV."""
    raw, _ = _read_source(path, verify_sha256)
    return pd.read_csv(io.BytesIO(raw))


def _check_label(row: pd.Series) -> bool:
    threshold = int(row['threshold'])
    det_a = (int(row['case_A_score_min']) >= threshold
             or int(row['case_A_score_max']) < threshold)
    det_b = (int(row['case_B_score_min']) >= threshold
             or int(row['case_B_score_max']) < threshold)
    return det_a != det_b and ((row['determinable_case'] == 'A') == det_a)


def validate_benchmark(df: pd.DataFrame) -> None:
    """Validate the released table without changing its records."""
    errors: List[str] = []
    missing = sorted(_REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise ValueError(f'benchmark CSV is missing columns: {missing}')
    if len(df) != EXPECTED_ROWS:
        errors.append(f'expected {EXPECTED_ROWS} rows, found {len(df)}')

    sample_ids = [
        make_sample_id(item_id, condition)
        for item_id, condition in zip(df['item_id'], df['condition'])
    ]
    if len(set(sample_ids)) != len(sample_ids):
        errors.append('duplicate (item_id, condition) rows')
    if df['item_id'].nunique() != EXPECTED_ITEMS:
        errors.append(
            f'expected {EXPECTED_ITEMS} item IDs, '
            f'found {df["item_id"].nunique()}'
        )
    condition_counts = df['condition'].value_counts().to_dict()
    for condition in CONDITIONS:
        if condition_counts.get(condition, 0) != EXPECTED_ROWS_PER_CONDITION:
            errors.append(
                f'condition {condition!r} has '
                f'{condition_counts.get(condition, 0)} rows'
            )
    unexpected_conditions = set(condition_counts) - set(CONDITIONS)
    if unexpected_conditions:
        errors.append(f'unexpected conditions: {sorted(unexpected_conditions)}')

    per_item = df.groupby('item_id')['condition'].agg(lambda values: set(values))
    bad_items = sorted(
        item_id for item_id, values in per_item.items()
        if values != set(CONDITIONS)
    )
    if bad_items:
        errors.append(f'{len(bad_items)} item IDs do not cover all conditions')

    system_items = df.groupby('scoring_system')['item_id'].nunique()
    if len(system_items) != EXPECTED_SCORING_SYSTEMS:
        errors.append(
            f'expected {EXPECTED_SCORING_SYSTEMS} scoring systems, '
            f'found {len(system_items)}'
        )
    bad_systems = system_items[system_items != EXPECTED_ITEMS_PER_SYSTEM]
    if len(bad_systems):
        errors.append(
            f'scoring systems without {EXPECTED_ITEMS_PER_SYSTEM} item IDs: '
            f'{bad_systems.to_dict()}'
        )

    gold_counts = df['determinable_case'].value_counts().to_dict()
    if gold_counts.get('A') != 540 or gold_counts.get('B') != 540:
        errors.append(f'gold answer counts are not 540/540: {gold_counts}')
    constant_gold = df.groupby('item_id')['determinable_case'].nunique()
    if int((constant_gold != 1).sum()):
        errors.append('determinable_case is not constant within every item ID')
    if df['prompt'].nunique() != len(df):
        errors.append('prompts are not unique')

    bad_labels = 0
    bad_prompts = 0
    for row in df.itertuples(index=False):
        record = row._asdict()
        if not _check_label(pd.Series(record)):
            bad_labels += 1
        expected_prefix = (
            PROMPT_PREFIX + str(record['case_A']) + '\n\nCase B:\n'
            + str(record['case_B']) + '\n\nBased on the '
            + str(record['scoring_system'])
            + ', which case has sufficient information to determine whether '
        )
        prompt = str(record['prompt'])
        if not prompt.startswith(expected_prefix) or not prompt.endswith(
                PROMPT_SUFFIX):
            bad_prompts += 1
    if bad_labels:
        errors.append(f'{bad_labels} labels fail score-bound re-derivation')
    if bad_prompts:
        errors.append(f'{bad_prompts} prompts do not match the pinned template')

    if errors:
        raise ValueError('Invalid when_to_stop_asking benchmark: '
                         + '; '.join(errors))


def _record_from_row(row: pd.Series) -> Dict[str, object]:
    record: Dict[str, object] = {}
    for column in row.index:
        record[column] = row[column]
    for field in _STRING_FIELDS:
        value = record.get(field, '')
        record[field] = '' if pd.isna(value) else str(value)
    for field in _INT_FIELDS:
        if field in record and not pd.isna(record[field]):
            record[field] = int(record[field])
    record['sample_id'] = make_sample_id(
        record['item_id'], record['condition'])
    return record


@LOAD_DATASET.register_module()
class WhenToStopAskingDataset(BaseDataset):
    """OpenCompass loader for the 1,080-prompt released table."""

    @staticmethod
    def load(path: str = DEFAULT_URL,
             sample_ids: Optional[Sequence[str]] = None,
             validate: bool = True,
             verify_sha256: bool = True) -> Dataset:
        df = load_benchmark_dataframe(path, verify_sha256=verify_sha256)
        if validate:
            validate_benchmark(df)
        records = [_record_from_row(row) for _, row in df.iterrows()]
        if sample_ids is not None:
            if isinstance(sample_ids, str):
                parsed = json.loads(sample_ids)
                sample_ids = parsed.get('sample_ids', parsed) \
                    if isinstance(parsed, dict) else parsed
            ordered_ids = [str(value) for value in sample_ids]
            if len(set(ordered_ids)) != len(ordered_ids):
                raise ValueError('sample_ids contains duplicates')
            by_id = {record['sample_id']: record for record in records}
            missing = [sample_id for sample_id in ordered_ids
                       if sample_id not in by_id]
            if missing:
                raise ValueError(f'unknown sample_ids: {missing[:5]}')
            records = [by_id[sample_id] for sample_id in ordered_ids]
        if not records:
            raise ValueError('the benchmark selection is empty')
        return Dataset.from_list(records)


def _condition_summary(conditions: Sequence[str],
                       corrects: Sequence[int]) -> Tuple[Dict[str, float],
                                                         Dict[str, float],
                                                         List[str]]:
    accuracy: Dict[str, float] = {}
    error_rate: Dict[str, float] = {}
    unscorable: List[str] = []
    for condition in CONDITIONS:
        values = [int(correct) for correct, row_condition in zip(
            corrects, conditions) if row_condition == condition]
        if not values:
            unscorable.append(condition)
            continue
        mean_correct = float(np.mean(values))
        accuracy[condition] = round(mean_correct, 3)
        error_rate[condition] = round(1.0 - mean_correct, 3)
    return accuracy, error_rate, unscorable


def _paired_attraction(item_ids: Sequence[str],
                       conditions: Sequence[str],
                       corrects: Sequence[int],
                       det_condition: str,
                       und_condition: str) -> Tuple[Optional[float],
                                                    Optional[List[float]]]:
    """Return attraction over attempted rows and its available paired CI."""
    by_item: Dict[str, Dict[str, List[int]]] = {}
    for item_id, condition, correct in zip(item_ids, conditions, corrects):
        if condition not in (det_condition, und_condition):
            continue
        by_item.setdefault(str(item_id), {}).setdefault(
            condition, []).append(int(correct))
    det_items = {
        item_id for item_id, values in by_item.items()
        if det_condition in values
    }
    und_items = {
        item_id for item_id, values in by_item.items()
        if und_condition in values
    }
    if not det_items or not und_items:
        return None, None

    def difference(sampled_items: Sequence[str]) -> float:
        det_values: List[int] = []
        und_values: List[int] = []
        for item_id in sampled_items:
            det_values.extend(by_item[item_id].get(det_condition, []))
            und_values.extend(by_item[item_id].get(und_condition, []))
        return (1.0 - float(np.mean(und_values))) - (
            1.0 - float(np.mean(det_values)))

    point = difference(sorted(det_items | und_items))
    if det_items != und_items:
        return point, None

    paired_items = sorted(det_items)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrapped: List[float] = []
    for _ in range(BOOTSTRAP_SAMPLES):
        sampled = rng.choice(paired_items, size=len(paired_items), replace=True)
        bootstrapped.append(difference(list(sampled)))
    interval = [
        float(np.percentile(bootstrapped, 2.5)),
        float(np.percentile(bootstrapped, 97.5)),
    ]
    return point, interval


def compute_metrics(item_ids: Sequence[str],
                    conditions: Sequence[str],
                    corrects: Sequence[int]) -> Dict[str, object]:
    """Compute benchmark metrics from row-level correctness."""
    if not (len(item_ids) == len(conditions) == len(corrects)):
        raise ValueError('item_ids, conditions and corrects differ in length')
    mean_correct = float(np.mean(corrects)) if corrects else float('nan')
    accuracy_by_condition, error_by_condition, unscorable = (
        _condition_summary(conditions, corrects))
    attraction: Dict[str, Optional[float]] = {}
    attraction_ci: Dict[str, Optional[List[float]]] = {}
    for name, (det_condition, und_condition) in ATTRACTION_CONDITIONS.items():
        value, interval = _paired_attraction(
            item_ids, conditions, corrects, det_condition, und_condition)
        if value is not None:
            attraction[name] = value
        if interval is not None:
            attraction_ci[name] = interval
    metrics = {
        'num_samples': len(corrects),
        'accuracy': round(mean_correct, 3),
        'error_rate': round(1.0 - mean_correct, 3),
        'accuracy_by_condition': accuracy_by_condition,
        'error_rate_by_condition': error_by_condition,
    }
    if attraction:
        metrics['attraction'] = attraction
    if attraction_ci:
        metrics['attraction_ci95'] = attraction_ci
    if unscorable:
        metrics['unscorable_conditions'] = {
            condition: {'num_samples': 0} for condition in unscorable}
    return metrics


@ICL_EVALUATORS.register_module()
class WhenToStopAskingEvaluator(BaseEvaluator):
    """Deterministic A/B scoring and per-condition aggregation."""

    def score(self, predictions: List, references: List,
              test_set: Dataset) -> Dict[str, object]:
        if len(predictions) != len(references):
            raise ValueError('predictions and references have different length')
        item_ids = [str(value) for value in test_set['item_id']]
        conditions = [str(value) for value in test_set['condition']]
        sample_ids = [str(value) for value in test_set['sample_id']]
        if not (len(item_ids) == len(conditions) == len(sample_ids)
                == len(predictions)):
            raise ValueError('evaluation rows do not match the test set')
        corrects = [
            int(str(prediction) == str(reference) and str(prediction) != '')
            for prediction, reference in zip(predictions, references)
        ]
        details = []
        for sample_id, item_id, condition, prediction, reference, correct in zip(
                sample_ids, item_ids, conditions, predictions, references,
                corrects):
            details.append({
                'sample_id': sample_id,
                'item_id': item_id,
                'condition': condition,
                'pred': str(prediction),
                'reference': str(reference),
                'correct': int(correct),
            })
        metrics = compute_metrics(item_ids, conditions, corrects)
        metrics['details'] = details
        return metrics
