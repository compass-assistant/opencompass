"""DescribeEvent next-event forecasting benchmark.

Ported from the official BorealisAI/DescribeEvent implementation at revision
6245bc40c3692e034931bf2eb5f5c670bd353054. The dataset's four prompt
conditions, teacher-forced teacher history, response parser, and metric
definitions are kept equivalent to the pinned ``prompts.py``,
``parse_output.py`` and ``evaluate.py`` sources. The parser applies the
published finite-time source erratum.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset
from sklearn.metrics import accuracy_score, f1_score

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET

from .base import BaseDataset


DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    'amazon_review_events_test': {
        'hf_repo': 'DescribeEvents/amazon_review_events',
        'hf_revision': '8d59919677f64a6f17dc7dff5c83db8194d24d7f',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_weeks',
        'time_unit': 'weeks',
        'time_suffix': 'w',
        'time_phrase': 'weeks',
        'rho': 0.9,
        'max_output_tokens': 4096,
        'category_key': 'type_category',
        'vocab_mode': 'category',
        'event_types': None,
        'expected_sequences': 229,
        'expected_events': 13299,
    },
    'earthquake_region_events_test': {
        'hf_repo': 'DescribeEvents/earthquake_region_events',
        'hf_revision': '40495e36a738ecfa423df32ba479e8c2f8e563b0',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_days',
        'time_unit': 'days',
        'time_suffix': 'd',
        'time_phrase': 'days',
        'rho': 0.8,
        'max_output_tokens': 4096,
        'category_key': None,
        'vocab_mode': 'static',
        'event_types': [
            'Atlantic-Africa',
            'Central-South-America',
            'Central-South-Asia',
            'Mediterranean-Middle-East',
            'NW-Pacific',
            'North-America',
            'SE-Asia-Oceania',
            'SW-Pacific',
        ],
        'expected_sequences': 215,
        'expected_events': 10510,
    },
    'gdelt_news_events_test': {
        'hf_repo': 'DescribeEvents/gdelt_news_events',
        'hf_revision': '5eed52327c9cd6f5ca2eb3fa10ee9aa64a124c17',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_days',
        'time_unit': 'days',
        'time_suffix': 'd',
        'time_phrase': 'time days',
        'rho': 0.9,
        'max_output_tokens': 4096,
        'category_key': None,
        'vocab_mode': 'observed',
        'event_types': None,
        'expected_sequences': 179,
        'expected_events': 13779,
    },
    'github_repo_events_test': {
        'hf_repo': 'DescribeEvents/github_repo_events',
        'hf_revision': '6b7ec62eaf0d8081292bf91114c9b932188cf3a7',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_hours',
        'time_unit': 'hours',
        'time_suffix': 'h',
        'time_phrase': 'hours',
        'rho': 0.9,
        'max_output_tokens': 4096,
        'category_key': None,
        'vocab_mode': 'static',
        'event_types': [
            'push',
            'comment',
            'pr_merged',
            'pr_reviewed',
            'pr_opened',
            'issue_closed',
            'issue_opened',
            'release',
        ],
        'expected_sequences': 373,
        'expected_events': 25576,
    },
    'github_user_events_test': {
        'hf_repo': 'DescribeEvents/github_user_events',
        'hf_revision': 'eb8b1015a2fa7205d1f049f7c055f4772dffa4d9',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_hours',
        'time_unit': 'hours',
        'time_suffix': 'h',
        'time_phrase': 'hours',
        'rho': 0.9,
        'max_output_tokens': 4096,
        'category_key': None,
        'vocab_mode': 'static',
        'event_types': [
            'push',
            'comment',
            'pr_merged',
            'pr_reviewed',
            'pr_opened',
            'issue_closed',
            'issue_opened',
            'release',
        ],
        'expected_sequences': 382,
        'expected_events': 33856,
    },
    'nba_quarter_events_test': {
        'hf_repo': 'DescribeEvents/nba_quarter_events',
        'hf_revision': '607eafa96daeab4703fb6e119be77dc6468226e6',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_minutes',
        'time_unit': 'minutes',
        'time_suffix': 'm',
        'time_phrase': 'minutes',
        'rho': 0.9,
        'max_output_tokens': 8192,
        'category_key': None,
        'vocab_mode': 'static',
        'event_types': [
            'made_2pt',
            'made_3pt',
            'missed_fg',
            'rebound',
            'foul',
            'free_throw',
            'turnover',
            'steal_or_block',
            'timeout',
        ],
        'expected_sequences': 286,
        'expected_events': 29102,
    },
    'wikipedia_edit_events_test': {
        'hf_repo': 'DescribeEvents/wikipedia_edit_events',
        'hf_revision': '77e810f29584d2a5d4f95d63c45d25d1935fa3ac',
        'hf_filename': 'data/test-00000-of-00001.parquet',
        'time_key': 'time_hours',
        'time_unit': 'hours',
        'time_suffix': 'h',
        'time_phrase': 'hours',
        'rho': 0.9,
        'max_output_tokens': 4094,
        'category_key': None,
        'vocab_mode': 'static',
        'event_types': [
            'revert',
            'reference',
            'content_addition',
            'content_removal',
            'copy_edit',
            'minor_edit',
        ],
        'expected_sequences': 276,
        'expected_events': 22063,
    },
}

CONDITIONS: Tuple[str, ...] = (
    'with_text',
    'no_text',
    'anon',
    'anon_with_text',
)

CONDITION_FLAGS: Dict[str, Tuple[bool, bool]] = {
    'with_text': (True, False),
    'no_text': (False, False),
    'anon': (False, True),
    'anon_with_text': (True, True),
}

DATASET_IDS: Tuple[str, ...] = tuple(DATASET_SPECS)
SUBSET_SENTINEL = '__COMPASSISTANT_ALIGNMENT_SUBSET__'


def group_id(dataset_id: str, condition: str) -> str:
    return f'{dataset_id}::{condition}'


def dataset_abbr(dataset_id: str, condition: str) -> str:
    return f'DescribeEvent_{dataset_id}__{condition}'


def make_sample_id(dataset_id: str, condition: str, seq_idx: int,
                   target_pos: int) -> str:
    return f'{dataset_id}::{condition}::{seq_idx:05d}::{target_pos:05d}'


def parse_sample_id(sample_id: str) -> Tuple[str, str, int, int]:
    parts = sample_id.split('::')
    if len(parts) != 4:
        raise ValueError(f'Invalid DescribeEvent sample id: {sample_id!r}')
    dataset_id, condition, seq_idx, target_pos = parts
    if dataset_id not in DATASET_SPECS:
        raise ValueError(f'Unknown dataset id in sample id: {sample_id!r}')
    if condition not in CONDITIONS:
        raise ValueError(f'Unknown condition in sample id: {sample_id!r}')
    return dataset_id, condition, int(seq_idx), int(target_pos)


def resolve_dataset_path(dataset_id: str) -> Optional[str]:
    """Resolve the frozen parquet through the invocation manifest or cache.

    Returns ``None`` when no local file is configured so the loader can use
    the pinned public Hugging Face repository revision.
    """
    manifest_path = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if manifest_path and os.path.isfile(manifest_path):
        with open(manifest_path, encoding='utf-8') as handle:
            manifest = json.load(handle)
        for item in manifest.get('items', []):
            if item.get('id') == dataset_id:
                path = item.get('path')
                if path and os.path.exists(path):
                    return path
    for env_name in ('COMPASS_DATA_CACHE', 'DESCRIBEEVENT_DATA_DIR'):
        root = os.environ.get(env_name)
        if not root:
            continue
        candidate = os.path.join(root, f'{dataset_id}.parquet')
        if os.path.exists(candidate):
            return candidate
    return None


def read_alignment_subset_ids() -> Optional[List[str]]:
    """Read an invocation-provided position subset, when one is active."""
    for env_name in ('COMPASSISTANT_ALIGNMENT_SUBSET',
                     'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'):
        subset_path = os.environ.get(env_name)
        if not subset_path or not os.path.isfile(subset_path):
            continue
        with open(subset_path, encoding='utf-8') as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return [str(item) for item in payload]
        if isinstance(payload, dict):
            selected = payload.get('selected_ids')
            if selected is None:
                selected = payload.get('sample_ids')
            if selected is not None:
                return [str(item) for item in selected]
            items = payload.get('items')
            if isinstance(items, list):
                return [str(item['sample_id']) for item in items]
    return None


def load_records(path: Optional[str], hf_repo: str, hf_revision: str,
                 hf_filename: str = 'data/test-00000-of-00001.parquet'
                 ) -> List[Dict[str, Any]]:
    if path:
        if os.path.isdir(path):
            files = sorted(glob.glob(os.path.join(path, '*.parquet')))
            if len(files) != 1:
                raise ValueError(
                    'DescribeEvent requires exactly one test parquet in a '
                    f'directory; found {len(files)} in {path}')
            path = files[0]
            if not os.path.basename(path).startswith('test'):
                raise ValueError(
                    'DescribeEvent directory artifact is not a test split: '
                    f'{path}')
        return pq.read_table(path).to_pylist()
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(repo_id=hf_repo,
                           filename=hf_filename,
                           repo_type='dataset',
                           revision=hf_revision)
    return pq.read_table(path).to_pylist()


def build_event_list(record: Dict[str, Any]) -> List[Dict[str, Any]]:
    events = []
    type_texts = record.get('type_text') or []
    for idx in range(len(record['type_event'])):
        events.append({
            'type_event': record['type_event'][idx],
            'time_since_last_event': record['time_since_last_event'][idx],
            'type_text': type_texts[idx] if type_texts else '',
        })
    return events


def build_vocab(
    dataset_id: str, records: Sequence[Dict[str, Any]]
) -> Tuple[Any, Dict[str, List[str]], List[float]]:
    """Return (global vocab, category vocab, all observed times)."""
    spec = DATASET_SPECS[dataset_id]
    category_vocab: Dict[str, List[str]] = {}
    all_times: List[float] = []
    if spec['vocab_mode'] == 'category':
        category_sets: Dict[str, set] = defaultdict(set)
        for record in records:
            category = record[spec['category_key']]
            category_sets[category].update(record['type_event'])
            all_times.extend(record['time_since_last_event'])
        category_vocab = {
            category: sorted(values)
            for category, values in category_sets.items()
        }
        global_vocab = category_vocab[sorted(category_vocab)[0]]
    elif spec['vocab_mode'] == 'observed':
        observed = set()
        for record in records:
            observed.update(record['type_event'])
            all_times.extend(record['time_since_last_event'])
        global_vocab = sorted(observed)
    else:
        global_vocab = list(spec['event_types'])
        for record in records:
            all_times.extend(record['time_since_last_event'])
    return global_vocab, category_vocab, all_times


def fallback_time_from_times(all_times: Sequence[float]) -> float:
    return float(sorted(all_times)[len(all_times) // 2])


def build_system_prompt(dataset_id: str, condition: str,
                        event_types: Sequence[str]) -> str:
    spec = DATASET_SPECS[dataset_id]
    include_type_text, anonymize_types = CONDITION_FLAGS[condition]
    if anonymize_types:
        type_list = ', '.join(
            f'type_{idx}' for idx in range(len(event_types)))
    else:
        type_list = ', '.join(event_types)
    suffix = spec['time_suffix']
    phrase = spec['time_phrase']
    time_key = spec['time_key']
    if include_type_text:
        event_line = (
            f'Each event shows: [type] +X{suffix} ({phrase} since previous '
            'event) | description, where description provides details about '
            'the event (may be truncated). Use the event types, their '
            f'descriptions, and the +X{suffix} time gaps to predict what '
            'happens next and when.')
    else:
        event_line = (
            f'Each event shows: [type] +X{suffix} ({phrase} since previous '
            'event). Use both the event types and the '
            f'+X{suffix} time gaps to predict what happens next and when.')
    return (
        'You predict the next event in a sequence. Given the event history, '
        'predict the next event type and time.\n\n'
        f'Valid event types: {type_list}.\n\n'
        f'{event_line}\n\n'
        'Response format (follow exactly):\n'
        'Brief reasoning here (2-3 sentences max).\n'
        f'{{"event_type": "<type>", "{time_key}": <positive_number>}}')


def build_user_message(dataset_id: str, condition: str,
                       history_events: Sequence[Dict[str, Any]],
                       type_to_id: Dict[str, str]) -> str:
    spec = DATASET_SPECS[dataset_id]
    include_type_text, anonymize_types = CONDITION_FLAGS[condition]
    lines = ['Event history (chronological):']
    for idx, event in enumerate(history_events, 1):
        event_type = event['type_event']
        if anonymize_types:
            event_type = type_to_id[event_type]
        delta = event['time_since_last_event']
        if include_type_text and event.get('type_text'):
            text = event['type_text']
            if len(text) > 500:
                text = text[:500] + '...'
            lines.append(
                f'{idx}. [{event_type}] +{delta:.3f}{spec["time_suffix"]}'
                f' | {text}')
        else:
            lines.append(
                f'{idx}. [{event_type}] +{delta:.3f}{spec["time_suffix"]}')
    lines.append('')
    lines.append(f'Predict the next event type and {spec["time_key"]}.')
    return '\n'.join(lines)


def iter_sample_ids(dataset_id: str, condition: str,
                    records: Sequence[Dict[str, Any]]) -> Iterable[str]:
    rho = DATASET_SPECS[dataset_id]['rho']
    for seq_idx, record in enumerate(records):
        num_events = len(record['type_event'])
        init_size = int(num_events * rho)
        for target_pos in range(init_size, num_events):
            yield make_sample_id(dataset_id, condition, seq_idx, target_pos)


def enumerate_sample_ids(
        dataset_id: str, records: Sequence[Dict[str, Any]]) -> List[str]:
    ids: List[str] = []
    for condition in CONDITIONS:
        ids.extend(iter_sample_ids(dataset_id, condition, records))
    return ids


def build_position_row(dataset_id: str, condition: str, seq_idx: int,
                       target_pos: int, record: Dict[str, Any],
                       events: Sequence[Dict[str, Any]],
                       global_vocab: Sequence[str],
                       category_vocab: Dict[str, List[str]],
                       fallback_time: float) -> Dict[str, Any]:
    spec = DATASET_SPECS[dataset_id]
    category = (record.get(spec['category_key'])
                if spec['category_key'] else None)
    if spec['vocab_mode'] == 'category':
        event_types = list(category_vocab[category])
    else:
        event_types = list(global_vocab)
    type_to_id = {
        event_type: f'type_{idx}'
        for idx, event_type in enumerate(event_types)
    }
    anon_to_type = {
        anon_id: event_type
        for event_type, anon_id in type_to_id.items()
    }
    _, anonymize_types = CONDITION_FLAGS[condition]
    system_prompt = build_system_prompt(dataset_id, condition, event_types)
    user_prompt = build_user_message(
        dataset_id=dataset_id,
        condition=condition,
        history_events=events[:target_pos],
        type_to_id=type_to_id,
    )
    true_event = events[target_pos]
    num_events = len(events)
    init_size = int(num_events * spec['rho'])
    return {
        'sample_id': make_sample_id(dataset_id, condition, seq_idx,
                                    target_pos),
        'dataset_id': dataset_id,
        'condition': condition,
        'seq_idx': seq_idx,
        'step': target_pos - init_size,
        'target_pos': target_pos,
        'true_type': true_event['type_event'],
        'true_time': float(true_event['time_since_last_event']),
        'event_types': event_types,
        'anon_to_type_json': (
            json.dumps(anon_to_type, sort_keys=True)
            if anonymize_types else ''),
        'time_key': spec['time_key'],
        'time_unit': spec['time_unit'],
        'fallback_time': fallback_time,
        'system_prompt': system_prompt,
        'user_prompt': user_prompt,
    }


def build_position_rows(
    dataset_id: str,
    condition: str,
    records: Sequence[Dict[str, Any]],
    sample_ids: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    spec = DATASET_SPECS[dataset_id]
    global_vocab, category_vocab, all_times = build_vocab(dataset_id,
                                                          records)
    fallback_time = fallback_time_from_times(all_times)
    if sample_ids is None:
        sample_ids = sorted(iter_sample_ids(dataset_id, condition, records))
    rows = []
    for sample_id in sample_ids:
        sample_dataset, sample_condition, seq_idx, target_pos = (
            parse_sample_id(sample_id))
        if sample_dataset != dataset_id or sample_condition != condition:
            raise ValueError(
                f'Sample {sample_id} does not belong to '
                f'{dataset_id}/{condition}')
        record = records[seq_idx]
        events = build_event_list(record)
        num_events = len(events)
        init_size = int(num_events * spec['rho'])
        if target_pos < init_size or target_pos >= num_events:
            raise ValueError(
                f'Sample {sample_id} target position outside rollout')
        rows.append(
            build_position_row(
                dataset_id=dataset_id,
                condition=condition,
                seq_idx=seq_idx,
                target_pos=target_pos,
                record=record,
                events=events,
                global_vocab=global_vocab,
                category_vocab=category_vocab,
                fallback_time=fallback_time,
            ))
    return rows


def parse_prediction(text: str,
                     event_types: Sequence[str],
                     fallback_time: Optional[float] = None,
                     anon_to_type: Optional[Dict[str, str]] = None,
                     time_key: str = 'time_hours') -> Tuple[str, float, bool]:
    """Official DescribeEvent parser with the finite-time erratum."""
    if fallback_time is None:
        fallback_time = 4.0
    valid_types = list(event_types) + list((anon_to_type or {}).keys())
    json_matches = re.findall(r'\{[^{}]*\}', text or '')
    for match in reversed(json_matches):
        try:
            obj = json.loads(match)
        except json.JSONDecodeError:
            continue
        event_type = obj.get('event_type')
        time_value = obj.get(time_key)
        if event_type is None or time_value is None:
            continue
        if anon_to_type and event_type in anon_to_type:
            event_type = anon_to_type[event_type]
        if event_type not in event_types:
            lower_map = {
                candidate.lower(): candidate
                for candidate in event_types
            }
            event_type = lower_map.get(event_type.lower())
            if event_type is None:
                continue
        try:
            time_value = float(time_value)
            if not math.isfinite(time_value):
                continue
            if time_value < 0:
                time_value = abs(time_value)
        except (ValueError, TypeError):
            continue
        return event_type, time_value, True
    return event_types[0], float(fallback_time), False


def compute_metrics(prediction_records: Sequence[Dict[str, Any]],
                    time_unit: str) -> Dict[str, Any]:
    if not prediction_records:
        raise ValueError('Cannot compute DescribeEvent metrics without '
                         'predictions')
    true_types = [record['true_type'] for record in prediction_records]
    pred_types = [record['pred_type'] for record in prediction_records]
    true_times = np.array(
        [record['true_time'] for record in prediction_records])
    pred_times = np.array(
        [record['pred_time'] for record in prediction_records])
    accuracy = accuracy_score(true_types, pred_types)
    macro_f1 = f1_score(
        true_types, pred_types, average='macro', zero_division=0)
    weighted_f1 = f1_score(
        true_types, pred_types, average='weighted', zero_division=0)
    abs_errors = np.abs(pred_times - true_times)
    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean((pred_times - true_times)**2)))
    median_ae = float(np.median(abs_errors))
    type_counts = Counter(true_types)
    most_common_type = type_counts.most_common(1)[0][0]
    baseline_accuracy = type_counts[most_common_type] / len(true_types)
    baseline_mae = float(np.mean(np.abs(true_times - np.mean(true_times))))
    n_failures = sum(
        1 for record in prediction_records
        if not record.get('parse_success', True))
    return {
        'n_predictions': len(prediction_records),
        'type_accuracy': accuracy,
        'type_macro_f1': macro_f1,
        'type_weighted_f1': weighted_f1,
        f'time_mae_{time_unit}': mae,
        f'time_rmse_{time_unit}': rmse,
        f'time_median_ae_{time_unit}': median_ae,
        'baseline_most_common_type': most_common_type,
        'baseline_accuracy': baseline_accuracy,
        f'baseline_mean_mae_{time_unit}': baseline_mae,
        'parse_failure_rate': n_failures / len(prediction_records),
    }


def compute_per_step(prediction_records: Sequence[Dict[str, Any]]
                     ) -> Dict[str, Dict[str, Any]]:
    step_metrics: Dict[int, Dict[str, List[Any]]] = defaultdict(
        lambda: {
            'true_types': [],
            'pred_types': [],
            'true_times': [],
            'pred_times': [],
        })
    for record in prediction_records:
        step = record['step']
        step_metrics[step]['true_types'].append(record['true_type'])
        step_metrics[step]['pred_types'].append(record['pred_type'])
        step_metrics[step]['true_times'].append(record['true_time'])
        step_metrics[step]['pred_times'].append(record['pred_time'])
    per_step = {}
    for step in sorted(step_metrics):
        metrics = step_metrics[step]
        true_times = np.array(metrics['true_times'])
        pred_times = np.array(metrics['pred_times'])
        per_step[str(step)] = {
            'n': len(metrics['true_types']),
            'accuracy': accuracy_score(metrics['true_types'],
                                       metrics['pred_types']),
            'mae': float(np.mean(np.abs(pred_times - true_times))),
        }
    return per_step


@LOAD_DATASET.register_module()
class DescribeEventDataset(BaseDataset):

    @staticmethod
    def load(path: Optional[str] = None,
             dataset_id: str = 'github_repo_events_test',
             condition: str = 'with_text',
             sample_ids: Optional[Sequence[str]] = None,
             **kwargs) -> Dataset:
        spec = DATASET_SPECS[dataset_id]
        if condition not in CONDITIONS:
            raise ValueError(f'Unknown condition: {condition}')
        if path is None:
            path = resolve_dataset_path(dataset_id)
        if sample_ids == SUBSET_SENTINEL:
            selected_ids = read_alignment_subset_ids()
            if selected_ids is None:
                sample_ids = None
            else:
                sample_ids = [
                    sample_id for sample_id in selected_ids
                    if parse_sample_id(sample_id)[:2] ==
                    (dataset_id, condition)
                ]
        records = load_records(path, spec['hf_repo'], spec['hf_revision'],
                               spec['hf_filename'])
        rows = build_position_rows(dataset_id, condition, records,
                                   sample_ids)
        return Dataset.from_list(rows)


@ICL_EVALUATORS.register_module()
class DescribeEventEvaluator(BaseEvaluator):

    def score(self,
              predictions: Sequence[Any],
              references: Optional[Sequence[Any]] = None,
              test_set: Optional[Dataset] = None) -> Dict[str, Any]:
        if test_set is None:
            raise ValueError('DescribeEventEvaluator requires test_set')
        if len(predictions) != len(test_set):
            raise ValueError('Predictions and test_set must have equal '
                             'length')
        prediction_records = []
        details = []
        for idx, raw_prediction in enumerate(predictions):
            row = {column: test_set[column][idx]
                   for column in test_set.column_names}
            anon_to_type = None
            if row['anon_to_type_json']:
                anon_to_type = json.loads(row['anon_to_type_json'])
            pred_type, pred_time, parse_success = parse_prediction(
                raw_prediction or '',
                event_types=row['event_types'],
                fallback_time=row['fallback_time'],
                anon_to_type=anon_to_type,
                time_key=row['time_key'],
            )
            record = {
                'sample_id': row['sample_id'],
                'dataset_id': row['dataset_id'],
                'condition': row['condition'],
                'seq_idx': row['seq_idx'],
                'step': row['step'],
                'target_pos': row['target_pos'],
                'pred_type': pred_type,
                'true_type': row['true_type'],
                'pred_time': pred_time,
                'true_time': row['true_time'],
                'parse_success': parse_success,
            }
            prediction_records.append(record)
            details.append({
                **record,
                'prediction': str(raw_prediction or ''),
                'pred': pred_type,
                'answer': row['true_type'],
                'score': float(pred_type == row['true_type']),
                'correct': pred_type == row['true_type'],
            })
        metrics = compute_metrics(prediction_records,
                                  time_unit=test_set['time_unit'][0])
        metrics['per_step'] = compute_per_step(prediction_records)
        metrics['details'] = details
        return metrics
