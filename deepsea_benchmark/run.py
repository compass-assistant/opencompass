import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from opencompass.datasets.deepsea import (ALL_LANGS, ALL_SEA_LANGS,
                                          HIGH_SEA_LANGS, LOW_SEA_LANGS,
                                          TASKS, TASK_DATASET_IDS)

from .utils import (alignment_selection, baselines_from_env, read_json,
                    resolve_metric, result_records, scan_manifest,
                    seed_value, select_records, subset_payload, task_paths_from_manifest,
                    write_json)

MODEL_ABBR = 'deepsea_model'


def _scalar(value):
    if isinstance(value, list):
        if len(value) == 1:
            return value[0]
        return value
    return value


def _known_metric_keys():
    metrics = {}
    for task in TASKS:
        languages = ALL_LANGS if task != 'wmt24' else ALL_SEA_LANGS
        task_metrics = {language: 0.0 for language in languages}
        if all(language in task_metrics for language in HIGH_SEA_LANGS):
            task_metrics['High SEA Avg'] = 0.0
        if all(language in task_metrics for language in LOW_SEA_LANGS):
            task_metrics['Low SEA Avg'] = 0.0
        if all(language in task_metrics for language in ALL_SEA_LANGS):
            task_metrics['All SEA Avg'] = 0.0
        metrics[task] = task_metrics
    return metrics


def _preflight(records, output_path, result_ids):
    known = _known_metric_keys()
    try:
        for result_id in result_ids:
            resolve_metric(result_id, known)
    except ValueError as exc:
        write_json(output_path, {
            'status': 'unavailable',
            'reason': 'missing_scoring_semantics',
            'blocker': 'missing_scoring_semantics',
            'detail': str(exc),
        })
        return
    sample_ids = sorted(record['sample_id'] for record in records)
    write_json(output_path, {
        'status': 'ready',
        'result_ids': result_ids,
        'evaluation_scope': {
            'dataset_ids': [TASK_DATASET_IDS[task] for task in TASKS],
            'sample_ids': sample_ids,
        },
        'expected_evidence': {
            'sample_count': len(sample_ids),
            'prediction_count': len(sample_ids),
        },
    })


def _find_run_dir(work_root):
    children = [path for path in Path(work_root).iterdir() if path.is_dir()]
    if len(children) != 1:
        raise RuntimeError(
            f'Expected one OpenCompass invocation directory under {work_root}, '
            f'found {[str(path) for path in children]}')
    return children[0]


def _prediction_strings(path, expected_count):
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ValueError(f'OpenCompass predictions must be an object: {path}')
    expected_keys = {str(index) for index in range(expected_count)}
    if set(payload) != expected_keys:
        raise ValueError(
            f'OpenCompass prediction indices mismatch in {path}: expected '
            f'{expected_count} ordered entries')
    predictions = []
    for index in range(expected_count):
        entry = payload[str(index)]
        if not isinstance(entry, dict) or 'prediction' not in entry:
            raise ValueError(f'Invalid prediction entry {index} in {path}')
        prediction = entry['prediction']
        if not isinstance(prediction, str):
            raise ValueError(
                f'Non-string prediction at index {index} in {path}')
        predictions.append(prediction)
    return predictions


def _detail_map(result_path, expected_count):
    result = read_json(result_path)
    details = result.get('details')
    if isinstance(details, dict):
        details = list(details.values())
    if not isinstance(details, list) or len(details) != expected_count:
        raise ValueError(
            f'DeepSEA result details count mismatch in {result_path}')
    mapped = {}
    for detail in details:
        sample_id = _scalar(detail.get('sample_id'))
        if not isinstance(sample_id, str) or sample_id in mapped:
            raise ValueError(f'Invalid sample_id in {result_path}: {sample_id}')
        normalized = {key: _scalar(value) for key, value in detail.items()}
        mapped[sample_id] = normalized
    metrics = {}
    for key, value in result.items():
        if key == 'details' or isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            metrics[key] = float(value)
    if not metrics:
        raise ValueError(f'No numeric DeepSEA metrics in {result_path}')
    return mapped, metrics


def _run_opencompass(work_root, subset_file, selected_tasks, paths, env):
    process_env = dict(env)
    process_env['OPENAI_API_KEY'] = env['REPRODUCTION_API_KEY']
    process_env['DEEPSEA_TASKS'] = ','.join(selected_tasks)
    process_env['DEEPSEA_VALIDATE'] = env.get('DEEPSEA_VALIDATE', '1')
    for task in TASKS:
        process_env[f'DEEPSEA_{task.upper()}_PATH'] = paths[task]
    if subset_file:
        process_env['DEEPSEA_SUBSET_FILE'] = subset_file
    else:
        process_env.pop('DEEPSEA_SUBSET_FILE', None)
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    existing_pythonpath = process_env.get('PYTHONPATH')
    process_env['PYTHONPATH'] = (
        project_dir if not existing_pythonpath else
        os.pathsep.join([project_dir, existing_pythonpath]))
    config_path = os.path.join(project_dir, 'examples', 'eval_deepsea.py')
    command = [
        sys.executable, '-m', 'opencompass.cli.main', config_path,
        '--work-dir', work_root
    ]
    completed = subprocess.run(
        command,
        cwd=project_dir,
        env=process_env,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        if completed.stdout:
            print(completed.stdout, file=sys.stderr)
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(
            f'OpenCompass exited with status {completed.returncode}')
    return _find_run_dir(work_root)


def _export_report(records, selected_ids, selected_records, run_dir,
                   output_path, sample_results_path, result_ids):
    selected_set = set(selected_ids)
    selected_tasks = [task for task in TASKS
                      if any(record['task'] == task for record in records
                             if record['sample_id'] in selected_set)]
    details_by_id = {}
    metrics = {}
    predictions_by_id = {}
    for task in selected_tasks:
        task_ids = [record['sample_id'] for record in records
                    if record['task'] == task
                    and record['sample_id'] in selected_set]
        dataset_abbr = f'deepsea_{task}'
        prediction_path = (run_dir / 'predictions' / MODEL_ABBR /
                           f'{dataset_abbr}.json')
        result_path = run_dir / 'results' / MODEL_ABBR / f'{dataset_abbr}.json'
        predictions = _prediction_strings(prediction_path, len(task_ids))
        for sample_id, prediction in zip(task_ids, predictions):
            predictions_by_id[sample_id] = prediction
        task_details, task_metrics = _detail_map(result_path, len(task_ids))
        details_by_id.update(task_details)
        metrics[task] = task_metrics

    sample_results = []
    for sample_id in selected_ids:
        if sample_id not in details_by_id:
            raise ValueError(f'Missing DeepSEA sample detail for {sample_id}')
        detail = details_by_id[sample_id]
        raw_prediction = predictions_by_id[sample_id]
        prediction = detail.get('prediction')
        if not isinstance(prediction, str):
            raise ValueError(
                f'Invalid scored prediction for DeepSEA sample {sample_id}')
        item = {
            'sample_id': sample_id,
            'task': detail.get('task'),
            'lang': detail.get('lang'),
            'subject': detail.get('subject', ''),
            'prediction': prediction,
            'native_prediction': raw_prediction,
            'gold': detail.get('gold'),
            'score': float(detail['score']),
            'parsed_prediction': detail.get('parsed_prediction'),
            'parsed_gold': detail.get('parsed_gold'),
        }
        if 'correct' in detail:
            item['correct'] = bool(detail['correct'])
        sample_results.append(item)

    report = {
        'status': 'completed',
        'dataset_ids': [TASK_DATASET_IDS[task] for task in TASKS],
        'sample_ids': selected_ids,
        'sample_results': sample_results,
        'metrics': metrics,
        'results': result_records(result_ids, metrics),
        'evidence': {
            'sample_count': len(selected_ids),
            'prediction_count': len(sample_results),
        },
    }
    write_json(output_path, report)
    if sample_results_path:
        write_json(sample_results_path, {'items': sample_results})


def main():
    manifest_path = os.environ['COMPASSISTANT_DATASET_MANIFEST']
    output_path = os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT']
    sample_results_path = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS')
    mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')
    validate = os.environ.get('DEEPSEA_VALIDATE', '1').lower() not in (
        '0', 'false', 'no')
    records = scan_manifest(manifest_path, validate_prompts=validate,
                            validate_counts=validate)
    records_by_id = {record['sample_id']: record for record in records}
    result_ids = baselines_from_env()

    if mode == 'preflight':
        _preflight(records, output_path, result_ids)
        return

    external_selection = alignment_selection()
    generated_subset = None
    if external_selection is not None:
        selected_ids = external_selection
        missing = [sample_id for sample_id in selected_ids
                   if sample_id not in records_by_id]
        if missing:
            raise ValueError(f'Unknown DeepSEA sample_ids: {missing}')
        selected_records = [records_by_id[sample_id]
                            for sample_id in selected_ids]
        export_ids = list(selected_ids)
    elif mode == 'smoke':
        raw_limit = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
        limit = int(raw_limit) if raw_limit else 1
        selected_records = select_records(records, min(limit, len(records)),
                                          seed_value())
        selected_ids = [record['sample_id'] for record in selected_records]
        export_ids = list(selected_ids)
    else:
        selected_records = list(records)
        selected_ids = [record['sample_id'] for record in records]
        export_ids = sorted(selected_ids)

    run_dir_base = os.environ.get('COMPASSISTANT_RUN_DIR')
    if not run_dir_base or not os.path.isdir(run_dir_base):
        run_dir_base = tempfile.mkdtemp(prefix='deepsea_')
    work_root = tempfile.mkdtemp(prefix='opencompass_work_', dir=run_dir_base)
    subset_file = None
    if external_selection is not None or mode == 'smoke':
        subset_file = os.path.join(work_root, 'deepsea_subset.json')
        write_json(subset_file, subset_payload(selected_records))
    selected_tasks = [task for task in TASKS
                      if any(record['task'] == task
                             for record in selected_records)]
    paths = task_paths_from_manifest(manifest_path)
    work_dir = _run_opencompass(work_root, subset_file, selected_tasks, paths,
                                os.environ)
    _export_report(records, export_ids, selected_records, work_dir,
                   output_path, sample_results_path, result_ids)


if __name__ == '__main__':
    main()
