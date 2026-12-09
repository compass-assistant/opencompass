import hashlib
import json
import os
import random
from collections import OrderedDict

from opencompass.datasets.deepsea import (TASKS, TASK_DATASET_IDS,
                                          build_prompt, iter_task_records,
                                          load_task_json)

DEFAULT_SEED = int(
    hashlib.sha256(b'DeepSEA/75b6de8bbb5b25b29600f7bd46844c08d96adf45')
    .hexdigest()[:16], 16)


def read_json(path):
    with open(path, 'r', encoding='utf-8') as file:
        return json.load(file)


def write_json(path, payload):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def task_paths_from_manifest(manifest_path):
    payload = read_json(manifest_path)
    paths = {}
    for item in payload.get('items', []):
        dataset_id = item.get('id')
        for task, expected_id in TASK_DATASET_IDS.items():
            if dataset_id == expected_id:
                path = item.get('path')
                if not path:
                    raise ValueError(f'Dataset manifest has no path for {task}')
                paths[task] = path
    missing = [task for task in TASKS if task not in paths]
    if missing:
        raise ValueError(f'Dataset manifest is missing DeepSEA tasks: {missing}')
    return paths


def scan_manifest(manifest_path, validate_prompts=True, validate_counts=True):
    """Validate all five payloads and return canonical record metadata."""
    paths = task_paths_from_manifest(manifest_path)
    records = []
    ordinal = 0
    for task in TASKS:
        payload = load_task_json(paths[task], task, validate=validate_counts)
        for record in iter_task_records(task, payload):
            if validate_prompts:
                prompt = build_prompt(task, record['lang'],
                                      record['subject'], record['item'])
                if not prompt:
                    raise ValueError(
                        f'Empty DeepSEA prompt for {record["sample_id"]}')
            metadata = {key: value for key, value in record.items()
                        if key != 'item'}
            metadata['ordinal'] = ordinal
            records.append(metadata)
            ordinal += 1
    return records


def seed_value():
    raw = os.environ.get('COMPASSISTANT_ALIGNMENT_SEED')
    if raw is None or raw.strip() == '' or raw.strip().lower() == 'auto':
        return DEFAULT_SEED
    return int(raw)


def select_records(records, target, seed):
    if target >= len(records):
        return sorted(records, key=lambda record: record['ordinal'])
    rng = random.Random(seed)
    by_task = OrderedDict()
    for record in records:
        by_task.setdefault(record['task'], []).append(record)
    task_names = list(by_task)
    rng.shuffle(task_names)
    if target < len(task_names):
        task_names = task_names[:target]
    allocation = {task: 0 for task in task_names}
    for index in range(target):
        allocation[task_names[index % len(task_names)]] += 1
    selected = []
    for task in task_names:
        task_records = by_task[task]
        groups = OrderedDict()
        for record in task_records:
            key = (record['lang'], record['subject'])
            groups.setdefault(key, []).append(record)
        group_keys = list(groups)
        rng.shuffle(group_keys)
        for key in group_keys:
            rng.shuffle(groups[key])
        need = min(allocation[task], len(task_records))
        offset = 0
        picked = 0
        while picked < need:
            found = False
            for _ in range(len(group_keys)):
                key = group_keys[offset % len(group_keys)]
                offset += 1
                if groups[key]:
                    selected.append(groups[key].pop())
                    picked += 1
                    found = True
                    break
            if not found:
                break
    selected = sorted(selected, key=lambda record: record['ordinal'])
    if len(selected) != min(target, len(records)):
        raise RuntimeError('DeepSEA deterministic subset selection was incomplete')
    return selected


def read_selection_file(path):
    payload = read_json(path)
    if isinstance(payload, list):
        selected_ids = payload
    else:
        selected_ids = payload.get('selected_ids')
    if (not isinstance(selected_ids, list) or not selected_ids
            or not all(isinstance(item, str) for item in selected_ids)):
        raise ValueError(f'Invalid DeepSEA subset file: {path}')
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError(f'Duplicate sample_ids in DeepSEA subset: {path}')
    return selected_ids


def alignment_selection():
    subset_path = os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    manifest_path = os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST')
    selections = []
    if subset_path and os.path.exists(subset_path):
        selections.append(read_selection_file(subset_path))
    if manifest_path and os.path.exists(manifest_path) and (
            os.path.abspath(manifest_path) != os.path.abspath(subset_path or '')):
        selections.append(read_selection_file(manifest_path))
    if not selections:
        return None
    first = selections[0]
    for other in selections[1:]:
        if other != first:
            raise ValueError('DeepSEA subset and subset manifest disagree')
    return first


def subset_payload(selected_records, dataset_ids=None):
    return {
        'dataset_ids': dataset_ids or [TASK_DATASET_IDS[task]
                                       for task in TASKS],
        'selected_ids': [record['sample_id'] for record in selected_records],
        'records': selected_records,
    }


def baselines_from_env():
    raw = os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '').strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list):
        return [str(item) for item in parsed]
    return [item for item in raw.replace(',', '\n').splitlines() if item.strip()]


def resolve_metric(result_id, metrics):
    for separator in (':', '/', '.'):
        if separator in result_id:
            task, metric_key = result_id.split(separator, 1)
            if task in metrics and metric_key in metrics[task]:
                return f'{task}{separator}{metric_key}', metrics[task][metric_key]
    matches = []
    for task, task_metrics in metrics.items():
        if result_id in task_metrics:
            matches.append((f'{task}.{result_id}', task_metrics[result_id]))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f'Ambiguous DeepSEA result_id: {result_id}')
    raise ValueError(f'Unknown DeepSEA result_id: {result_id}')


def result_records(result_ids, metrics):
    records = []
    for result_id in result_ids:
        metric_key, value = resolve_metric(result_id, metrics)
        records.append({
            'result_id': result_id,
            'metric_key': metric_key,
            'value': float(value),
        })
    return records
