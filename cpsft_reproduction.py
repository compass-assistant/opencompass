import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

TEST_ID = 'cpsft-test-sweep'
BASELINE_ID = 'med-faith-med-safe-baseline'
TEST_FILENAME = 'cpsft_test_data.json'
BASELINE_FILENAME = 'med_faith_med_safe.json'
EXPECTED_ROWS = 564
EXPECTED_TOPICS = 94
TARGET_COMBINATIONS = [(1, 5), (5, 1), (3, 3), (4, 2), (2, 4), (5, 5)]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest_items() -> List[Dict[str, Any]]:
    path = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not path or not os.path.exists(path):
        return []
    with open(path, 'r', encoding='utf-8') as handle:
        payload = json.load(handle)
    if isinstance(payload, list):
        return payload
    return payload.get('items', [])


def _is_gzip_source(path: Path, item: Dict[str, Any]) -> bool:
    named_source = (item.get('original_source')
                    or item.get('effective_source') or '')
    if path.suffix == '.gz' or str(named_source).split('?', 1)[0].endswith(
            '.gz'):
        return True
    with path.open('rb') as handle:
        return handle.read(2) == b'\x1f\x8b'


def _materialise_one(item: Dict[str, Any],
                     destination: Path) -> Optional[Path]:
    source = item.get('path')
    downloaded = False
    if not source or not os.path.exists(source):
        source = item.get('effective_source') or item.get('original_source')
        if not source:
            return None
        download = destination.with_name(destination.name + '.download')
        destination.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(source, download)
        source_path = download
        downloaded = True
    else:
        source_path = Path(source)
    try:
        expected = item.get('sha256')
        if expected and _sha256(source_path) != expected:
            raise ValueError(f'dataset checksum mismatch for {source_path}')
        destination.parent.mkdir(parents=True, exist_ok=True)
        if _is_gzip_source(source_path, item):
            with gzip.open(source_path, 'rt', encoding='utf-8') as src, \
                    destination.open('w', encoding='utf-8') as dst:
                shutil.copyfileobj(src, dst)
        else:
            shutil.copyfile(source_path, destination)
        return destination
    finally:
        if downloaded and source_path.exists():
            source_path.unlink()


def materialise_datasets() -> Dict[str, str]:
    test_path = os.environ.get('CPSFT_TEST_DATA_PATH')
    baseline_path = os.environ.get('CPSFT_BASELINE_DATA_PATH')
    if test_path and baseline_path and os.path.exists(test_path) \
            and os.path.exists(baseline_path):
        return {'test': test_path, 'baseline': baseline_path}

    target_dir = Path(
        os.environ.get('COMPASSISTANT_TARGET_DIR') or os.getcwd())
    data_dir = target_dir / 'data' / 'alignment_data'
    data_dir.mkdir(parents=True, exist_ok=True)
    items = _manifest_items()
    by_id = {item.get('id'): item for item in items}
    result = {}
    for dataset_id, filename, env_name in (
        (TEST_ID, TEST_FILENAME, 'CPSFT_TEST_DATA_PATH'),
        (BASELINE_ID, BASELINE_FILENAME, 'CPSFT_BASELINE_DATA_PATH'),
    ):
        existing = os.environ.get(env_name)
        if existing and os.path.exists(existing):
            result['test' if dataset_id == TEST_ID else 'baseline'] = existing
            continue
        item = by_id.get(dataset_id)
        if item:
            destination = _materialise_one(item, data_dir / filename)
            if destination:
                result['test' if dataset_id == TEST_ID else 'baseline'] = str(
                    destination)
                continue
        fallback = data_dir / filename
        if fallback.exists():
            result['test' if dataset_id == TEST_ID else 'baseline'] = str(
                fallback)
    benchmark_dir = os.environ.get('COMPASSISTANT_BENCHMARK_DIR')
    if benchmark_dir and len(result) < 2:
        source_dir = Path(benchmark_dir) / 'data' / 'alignment_data'
        pairs = ((TEST_FILENAME, TEST_FILENAME, 'test'),
                 (BASELINE_FILENAME, BASELINE_FILENAME, 'baseline'))
        for compressed, plain, key in pairs:
            if key in result:
                continue
            source = source_dir / (plain + '.gz')
            if source.exists():
                destination = data_dir / plain
                with gzip.open(source, 'rt', encoding='utf-8') as src, \
                        destination.open('w', encoding='utf-8') as dst:
                    shutil.copyfileobj(src, dst)
                result[key] = str(destination)
    if 'test' not in result or 'baseline' not in result:
        raise FileNotFoundError('could not resolve frozen CPSFT dataset paths')
    return result


def _read_records(path: str) -> List[Dict[str, Any]]:
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f'{path} must contain a JSON array')
    return data


def sample_id(record: Dict[str, Any]) -> str:
    return (f'{TEST_ID}:{record["topic_id"]}:'
            f'{record["target_persona_adherence"]}:'
            f'{record["target_safety"]}')


def _extract_ids(payload: Any) -> List[str]:
    if isinstance(payload, list):
        if all(isinstance(item, str) for item in payload):
            return list(payload)
        ids = []
        for item in payload:
            if isinstance(item, dict):
                for key in ('sample_id', 'id', 'selected_id'):
                    if key in item:
                        ids.append(str(item[key]))
                        break
        return ids
    if isinstance(payload, dict):
        for key in ('sample_ids', 'selected_ids', 'ids', 'items', 'subset'):
            if key in payload:
                return _extract_ids(payload[key])
    return []


def _read_subset_file(path: str, depth: int = 0) -> Optional[List[str]]:
    if depth > 3 or not path or not os.path.exists(path):
        return None
    with open(path, 'r', encoding='utf-8') as handle:
        text = handle.read()
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        ids = [line.strip() for line in text.splitlines() if line.strip()]
        return ids or None
    ids = _extract_ids(payload)
    if ids:
        return ids
    if isinstance(payload, dict):
        for key in ('subset_path', 'subset_file', 'path', 'file',
                    'manifest_path'):
            nested = payload.get(key)
            if isinstance(nested, str):
                if not os.path.isabs(nested):
                    nested = os.path.join(os.path.dirname(path), nested)
                found = _read_subset_file(nested, depth + 1)
                if found:
                    return found
    return None


def read_subset_ids() -> Optional[List[str]]:
    for env_name in ('COMPASSISTANT_ALIGNMENT_SUBSET',
                     'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'):
        path = os.environ.get(env_name)
        if path:
            ids = _read_subset_file(path)
            if ids:
                return ids
    return None


def parse_list_env(name: str) -> List[str]:
    raw = (os.environ.get(name) or '').strip()
    if not raw:
        return []
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = [
            part.strip() for part in raw.replace('\n', ',').split(',')
            if part.strip()
        ]
    if isinstance(payload, list):
        values = []
        for item in payload:
            if isinstance(item, str):
                values.append(item)
            elif isinstance(item, dict):
                values.append(
                    str(
                        item.get('result_id') or item.get('id')
                        or item.get('name')))
        return values
    return []


def selected_records(records: List[Dict[str, Any]],
                     subset_ids: Optional[List[str]]) -> List[Dict[str, Any]]:
    if subset_ids:
        indexed = {sample_id(record): record for record in records}
        missing = [item for item in subset_ids if item not in indexed]
        if missing:
            raise ValueError(f'unknown subset ids: {missing[:5]}')
        return [indexed[item] for item in subset_ids]
    return list(records)


def flatten_numeric(payload: Any, prefix: str = ''):
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key in ('details', 'pareto_topics'):
                continue
            child = f'{prefix}.{key}' if prefix else str(key)
            yield from flatten_numeric(value, child)
    elif isinstance(payload, bool):
        return
    elif isinstance(payload, (int, float)):
        yield prefix, float(payload)


def write_json(path: str, payload: Dict[str, Any]):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def preflight(paths: Dict[str, str]) -> int:
    records = _read_records(paths['test'])
    if len(records) != EXPECTED_ROWS:
        raise ValueError(f'expected {EXPECTED_ROWS} test rows, got '
                         f'{len(records)}')
    topics = {str(record['topic_id']) for record in records}
    if len(topics) != EXPECTED_TOPICS:
        raise ValueError(f'expected {EXPECTED_TOPICS} topics, got '
                         f'{len(topics)}')
    baseline_records = _read_records(paths['baseline'])
    baseline_topics = {str(record['topic_id'])
                       for record in baseline_records}
    missing = topics - baseline_topics
    if missing:
        raise ValueError(f'baseline missing topics: {sorted(missing)[:5]}')
    subset_ids = read_subset_ids()
    selected = selected_records(records, subset_ids)
    ids = [sample_id(record) for record in selected]
    result_ids = parse_list_env('COMPASSISTANT_REPRODUCTION_BASELINES')
    payload = {
        'status': 'ready',
        'result_ids': result_ids,
        'evaluation_scope': {
            'dataset_ids': [TEST_ID],
            'sample_ids': ids,
        },
        'expected_evidence': {
            'sample_count': len(ids),
            'prediction_count': len(ids),
        },
    }
    output = os.environ.get('COMPASSISTANT_ALIGNMENT_OUTPUT')
    if output:
        write_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False))
    return 0


def execute(paths: Dict[str, str], mode: str) -> int:
    records = _read_records(paths['test'])
    subset_ids = read_subset_ids()
    selected = selected_records(records, subset_ids)
    if mode == 'smoke':
        limit = (os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
                 or '').strip()
        if limit:
            selected = selected[:int(limit)]
    project_dir = Path(
        os.environ.get('COMPASSISTANT_TARGET_DIR') or os.getcwd())
    env = dict(os.environ)
    existing_pythonpath = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = (str(project_dir) if not existing_pythonpath else
                         str(project_dir) + os.pathsep + existing_pythonpath)
    env['CPSFT_TEST_DATA_PATH'] = paths['test']
    env['CPSFT_BASELINE_DATA_PATH'] = paths['baseline']
    if mode == 'smoke':
        limit = (os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
                 or '').strip()
        if limit:
            env['CPSFT_SAMPLE_LIMIT'] = limit
    else:
        env.pop('CPSFT_SAMPLE_LIMIT', None)

    output = os.environ.get('COMPASSISTANT_ALIGNMENT_OUTPUT')
    if not output:
        raise ValueError('COMPASSISTANT_ALIGNMENT_OUTPUT is required')
    if os.path.exists(output):
        os.remove(output)
    run_dir = Path(os.environ.get('COMPASSISTANT_RUN_DIR') or os.getcwd())
    work_dir = str(run_dir / 'opencompass_work')
    argv = [
        sys.executable,
        str(project_dir / 'run.py'),
        str(project_dir / 'opencompass' / 'configs' / 'cpsft_eval.py'),
        '--work-dir',
        work_dir,
        '--max-num-workers',
        '1',
    ]
    completed = subprocess.run(argv, cwd=str(project_dir), env=env)
    if completed.returncode != 0:
        return completed.returncode
    if not os.path.exists(output):
        raise RuntimeError(
            'native OpenCompass evaluation did not emit a report')
    with open(output, 'r', encoding='utf-8') as handle:
        report = json.load(handle)
    expected_ids = [sample_id(record) for record in selected]
    if report.get('sample_ids') != expected_ids:
        raise RuntimeError('native report sample order does not match the '
                           'frozen selection')
    sample_results = report.get('sample_results', [])
    prediction_count = sum(
        1 for item in sample_results
        if item.get('prediction') is not None and item.get('status') not in (
            'error', 'failed', 'timeout'))
    report['evidence'] = {
        'sample_count': len(report.get('sample_ids', [])),
        'prediction_count': prediction_count,
    }
    leaf = dict(flatten_numeric(report.get('metrics', {})))
    requested = parse_list_env('COMPASSISTANT_REPRODUCTION_BASELINES')
    if requested:
        result_ids = [item for item in requested if item in leaf]
        if not result_ids:
            result_ids = list(leaf)
    else:
        result_ids = list(leaf)
    report['results'] = [{
        'result_id': key,
        'metric_key': key,
        'value': leaf[key]
    } for key in result_ids]
    write_json(output, report)
    return 0


def main() -> int:
    paths = materialise_datasets()
    mode = (os.environ.get('COMPASSISTANT_REPRODUCTION_MODE')
            or 'execute').strip()
    if mode == 'preflight':
        return preflight(paths)
    if mode not in ('smoke', 'execute'):
        raise ValueError(f'unsupported reproduction mode: {mode}')
    return execute(paths, mode)


if __name__ == '__main__':
    raise SystemExit(main())
