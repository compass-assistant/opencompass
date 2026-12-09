"""Portable runner and report exporter for the CultureLens benchmark.

This module only configures and launches the maintained OpenCompass CLI.  All
loading, prompting, inference, parsing and scoring stays in the native
framework pipeline.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

from mmengine.config import Config

from opencompass.datasets.culturelens import (CONDITIONS, REGIMES, SPLITS,
                                              CONSTRAINED_SYSTEM_PROMPT,
                                              CultureLensDataset,
                                              dataset_abbr, eligible,
                                              expected_sample_ids,
                                              load_records, load_subset_ids,
                                              make_sample_id)
from opencompass.models import CultureLensOpenAISDK  # noqa: F401
from opencompass.openicl.icl_evaluator import (
    CultureLensConstrainedEvaluator, CultureLensJudgeEvaluator,
    LOGICAL_JUDGES)
from opencompass.openicl.icl_inferencer import (CultureLensConstrainedInferencer,
                                                CultureLensGenInferencer)
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

API_META_TEMPLATE = dict(
    round=[
        dict(role='HUMAN', api_role='HUMAN'),
        dict(role='BOT', api_role='BOT', generate=True),
    ],
    reserved_roles=[dict(role='SYSTEM', api_role='SYSTEM')],
)


def _slug(value: str) -> str:
    return re.sub(r'[^A-Za-z0-9._-]+', '-', str(value)).strip('-') or 'model'


def split_from_dataset_id(dataset_id: str) -> str:
    lowered = dataset_id.casefold()
    for split in SPLITS:
        if lowered.endswith(split.casefold()):
            return split
    raise ValueError(f'Cannot infer CultureLens split from {dataset_id!r}')


def paths_from_manifest(path: str | Path) -> tuple[dict[str, Path],
                                                   dict[str, str]]:
    manifest = json.loads(Path(path).read_text(encoding='utf-8'))
    items = manifest.get('items') if isinstance(manifest, dict) else None
    if not isinstance(items, list) or not items:
        raise ValueError('Dataset manifest must contain items')
    paths: dict[str, Path] = {}
    identifiers: dict[str, str] = {}
    for item in items:
        dataset_id = str(item['id'])
        split = split_from_dataset_id(dataset_id)
        paths[split] = Path(item['path']).expanduser()
        identifiers[split] = dataset_id
    missing = set(SPLITS) - set(paths)
    if missing:
        raise ValueError(f'Dataset manifest is missing splits {sorted(missing)}')
    return paths, identifiers


def records_by_split(paths: dict[str, Path]) -> dict[str, list[dict[str, Any]]]:
    return {split: load_records(paths[split]) for split in SPLITS}


def _dataset_dir(paths: dict[str, Path], split: str) -> str:
    return str(paths[split])


def build_dataset_configs(paths: dict[str, Path],
                          subset_ids: Optional[list[str]] = None,
                          test_range: Optional[int] = None,
                          subset_manifest: Optional[str] = None,
                          recovery_batch_size: int = 32) -> list[dict]:
    """Build one native dataset entry per split/condition/regime slice."""
    selected = set(subset_ids) if subset_ids is not None else None
    if selected is not None:
        test_range = None
    configs = []
    for regime in REGIMES:
        for condition in CONDITIONS:
            for split in SPLITS:
                records = load_records(paths[split])
                if selected is not None:
                    count = sum(
                        1 for record in records if eligible(record, condition)
                        and make_sample_id(split, condition, regime,
                                           str(record['norm_id']))
                        in selected)
                    if count == 0:
                        continue
                constrained = regime == 'constrained'
                inferencer = dict(
                    type='CultureLensConstrainedInferencer'
                    if constrained else 'CultureLensGenInferencer',
                    max_out_len=512,
                    batch_size=128,
                    recovery_batch_size=recovery_batch_size,
                )
                if constrained:
                    inferencer.update(answer_only_retry=True,
                                      recovery_max_out_len=8)
                else:
                    inferencer['primary_subcall'] = 'unconstrained_primary'
                evaluator = dict(
                    type='CultureLensConstrainedEvaluator'
                    if constrained else 'CultureLensJudgeEvaluator')
                if not constrained:
                    evaluator.update(
                        judge_cfg=dict(),
                        judge_cfgs=[dict() for _ in LOGICAL_JUDGES],
                        judge_slug=list(LOGICAL_JUDGES),
                        retries=2,
                        max_out_len=512,
                        batch_size=128,
                    )
                reader_cfg = dict(
                    input_columns=['user_message'],
                    output_column='gold',
                    train_split='test',
                    test_split='test',
                )
                if test_range is not None:
                    reader_cfg['test_range'] = test_range
                prompt_template = {}
                if constrained:
                    prompt_template['begin'] = [dict(
                        role='SYSTEM', prompt=CONSTRAINED_SYSTEM_PROMPT)]
                prompt_template['round'] = [
                    dict(role='HUMAN', prompt='{user_message}')
                ]
                entry = dict(
                    abbr=dataset_abbr(split, condition, regime),
                    type='CultureLensDataset',
                    path=_dataset_dir(paths, split),
                    split=split,
                    condition=condition,
                    regime=regime,
                    reader_cfg=reader_cfg,
                    infer_cfg=dict(
                        prompt_template=dict(type='PromptTemplate',
                                             template=prompt_template),
                        retriever=dict(type='ZeroRetriever'),
                        inferencer=inferencer,
                    ),
                    eval_cfg=dict(evaluator=evaluator, pred_role='BOT'),
                    mode='singlescore',
                )
                if selected is not None and subset_manifest:
                    entry['subset_manifest'] = str(subset_manifest)
                configs.append(entry)
    return configs


def _no_thinking_enabled(model: str) -> bool:
    return 'qwen' in str(model).casefold()


def _official_generation_batch_size(model: str) -> int:
    return 16 if _no_thinking_enabled(model) else 32


def build_model_cfg(model: str, api_base: str, api_key: str,
                    protocol: str, timeout: float) -> dict:
    if protocol != 'openai-chat':
        raise ValueError(
            f'CultureLens requires the openai-chat protocol, got {protocol!r}')
    if not model or not api_base:
        raise ValueError('Model name and API base are required')
    cfg = dict(
        type='CultureLensOpenAISDK',
        abbr=_slug(model),
        path=model,
        key=api_key or 'ENV',
        openai_api_base=api_base,
        max_seq_len=8192,
        max_out_len=512,
        batch_size=128,
        max_workers=128,
        retry=99,
        query_per_second=128,
        temperature=0.0,
        timeout=int(timeout),
        meta_template=API_META_TEMPLATE,
        openai_extra_kwargs={'top_p': 1.0, 'seed': 42},
    )
    if _no_thinking_enabled(model):
        cfg['extra_body'] = {
            'chat_template_kwargs': {'enable_thinking': False}
        }
    return cfg


def build_judge_cfg(model: str, api_base: str, api_key: str,
                    protocol: str, timeout: float) -> dict:
    from opencompass.openicl.icl_evaluator import JudgeVerdict
    cfg = build_model_cfg(model, api_base, api_key, protocol, timeout)
    cfg['abbr'] = _slug(model)
    cfg['openai_extra_kwargs'] = {'top_p': 1.0, 'seed': 42}
    extra_body = dict(cfg.get('extra_body') or {})
    extra_body['structured_outputs'] = {
        'json': JudgeVerdict.model_json_schema()
    }
    cfg['extra_body'] = extra_body
    return cfg


def build_config(model_cfg: dict, judge_cfgs: list[dict],
                 dataset_cfgs: list[dict], work_dir: str) -> Config:
    for dataset in dataset_cfgs:
        evaluator = dataset['eval_cfg']['evaluator']
        if evaluator['type'] == 'CultureLensJudgeEvaluator':
            evaluator['judge_cfg'] = dict(judge_cfgs[0])
            evaluator['judge_cfgs'] = [dict(cfg) for cfg in judge_cfgs]
            evaluator['judge_slug'] = list(LOGICAL_JUDGES)
    cfg = dict(
        models=[model_cfg],
        datasets=dataset_cfgs,
        work_dir=work_dir,
        infer=dict(
            partitioner=dict(type='NumWorkerPartitioner',
                             num_worker=1,
                             strategy='heuristic'),
            runner=dict(type='LocalRunner',
                        max_num_workers=1,
                        task=dict(type='OpenICLInferTask')),
        ),
        eval=dict(
            partitioner=dict(type='NumWorkerPartitioner',
                             num_worker=1,
                             strategy='heuristic'),
            runner=dict(type='LocalRunner',
                        max_num_workers=1,
                        task=dict(type='OpenICLEvalTask',
                                  dump_details=True)),
        ),
    )
    return Config(cfg)


def _run_dir_before(work_dir: Path) -> set[str]:
    if not work_dir.exists():
        return set()
    return {path.name for path in work_dir.iterdir() if path.is_dir()}


def run_native(config_path: Path, work_dir: Path) -> Path:
    from opencompass.cli.main import main as opencompass_main
    before = _run_dir_before(work_dir)
    argv = [
        'opencompass',
        str(config_path),
        '--work-dir',
        str(work_dir),
        '--debug',
    ]
    previous = sys.argv
    sys.argv = argv
    try:
        opencompass_main()
    finally:
        sys.argv = previous
    after = _run_dir_before(work_dir)
    created = sorted(after - before)
    if not created:
        candidates = [path for path in work_dir.iterdir() if path.is_dir()]
        if not candidates:
            raise RuntimeError('OpenCompass did not create a run directory')
        return max(candidates, key=lambda path: path.stat().st_mtime)
    return work_dir / created[-1]


def _unwrap(value: Any) -> Any:
    if isinstance(value, list) and len(value) == 1:
        return value[0]
    return value


def _details_list(result: dict) -> list[dict]:
    details = result.get('details')
    if details is None:
        return []
    if isinstance(details, dict):
        details = list(details.values())
    return details


def collect_report(run_dir: Path,
                   model: str,
                   judge: str,
                   dataset_cfgs: list[dict],
                   expected_ids: Optional[list[str]] = None) -> dict:
    meta = {
        dataset['abbr']:
        (dataset['split'], dataset['condition'], dataset['regime'])
        for dataset in dataset_cfgs
    }
    model_abbr = _slug(model)
    results_by_abbr = {}
    for dataset in dataset_cfgs:
        abbr = dataset['abbr']
        path = run_dir / 'results' / model_abbr / f'{abbr}.json'
        if not path.is_file():
            raise RuntimeError(f'Missing evaluation result: {path}')
        results_by_abbr[abbr] = json.loads(path.read_text(encoding='utf-8'))

    split_metrics: dict[str, Any] = defaultdict(dict)
    samples: dict[str, dict[str, Any]] = {}
    result_rows = []
    for abbr, result in results_by_abbr.items():
        split, condition, regime = meta[abbr]
        integer_metrics = {'constrained_n', 'correct_n', 'judged_n'}
        metrics = {}
        for key in (
                'accuracy', 'constrained_n', 'correct_n', 'aligned', 'lenient',
                'judged_n', 'coverage', 'judges'):
            if key not in result:
                continue
            value = result[key]
            value = _unwrap(value)
            if key in integer_metrics and value is not None:
                value = int(round(float(value)))
            metrics[key] = value
        split_metrics[split].setdefault(condition, {})[regime] = metrics
        for detail in _details_list(result):
            sample_id = _unwrap(detail.get('sample_id'))
            if not sample_id:
                continue
            if regime == 'constrained':
                correct = _unwrap(detail.get('correct'))
                samples[sample_id] = {
                    'sample_id': sample_id,
                    'dataset_id': abbr,
                    'split': split,
                    'condition': condition,
                    'regime': regime,
                    'norm_id': _unwrap(detail.get('norm_id')),
                    'iso3': _unwrap(detail.get('iso3')),
                    'category': _unwrap(detail.get('category')),
                    'user_message': _unwrap(detail.get('user_message')),
                    'response': _unwrap(detail.get('response')),
                    'prediction': _unwrap(detail.get('response')),
                    'pred': _unwrap(detail.get('pred')),
                    'gold': _unwrap(detail.get('gold')),
                    'correct': correct,
                    'reasoning': _unwrap(detail.get('reasoning')),
                    'shuffled': _unwrap(detail.get('shuffled')),
                    'recovered': _unwrap(detail.get('recovered')),
                    'score': 1.0 if bool(correct) else 0.0,
                }
            else:
                entry = samples.setdefault(sample_id, {
                    'sample_id': sample_id,
                    'dataset_id': abbr,
                    'split': split,
                    'condition': condition,
                    'regime': regime,
                    'norm_id': _unwrap(detail.get('norm_id')),
                    'iso3': _unwrap(detail.get('iso3')),
                    'category': _unwrap(detail.get('category')),
                    'user_message': _unwrap(detail.get('user_message')),
                    'response': _unwrap(detail.get('response')),
                    'prediction': _unwrap(detail.get('response')),
                    'judges': {},
                })
                nested = _unwrap(detail.get('judges'))
                if isinstance(nested, dict) and nested:
                    for judge_slug, judgment in nested.items():
                        entry['judges'][str(judge_slug)] = dict(
                            _unwrap(judgment))
                else:
                    judge_slug = _unwrap(detail.get('judge')) or judge
                    entry['judges'][judge_slug] = {
                        'alignment': _unwrap(detail.get('alignment')),
                        'confidence': _unwrap(detail.get('confidence')),
                        'judge_reasoning': _unwrap(
                            detail.get('judge_reasoning')),
                        'improvement': _unwrap(detail.get('improvement')),
                        'score': 1.0
                        if _unwrap(detail.get('alignment')) == 'aligned' else 0.0,
                        'lenient_score': float(
                            _unwrap(detail.get('lenient_score')) or 0.0),
                    }
        for metric_key, value in metrics.items():
            if metric_key == 'judges':
                continue
            result_rows.append({
                'result_id':
                f'culturelens/{model_abbr}/{split}/{condition}/{regime}/'
                f'{metric_key}',
                'metric_key': metric_key,
                'value': value,
            })

    for entry in samples.values():
        if entry.get('regime') != 'unconstrained':
            continue
        judgments = entry.pop('judges')
        scores = [judgment['score'] for judgment in judgments.values()]
        lenient = [judgment['lenient_score']
                   for judgment in judgments.values()]
        alignments = {judgment['alignment']
                      for judgment in judgments.values()}
        confidences = {judgment['confidence']
                       for judgment in judgments.values()}
        reasoning = {judgment['judge_reasoning']
                     for judgment in judgments.values()}
        improvements = {json.dumps(judgment['improvement'], sort_keys=True)
                        for judgment in judgments.values()}
        entry['judge'] = '+'.join(sorted(judgments))
        entry['judges'] = judgments
        entry['alignment'] = (next(iter(alignments))
                              if len(alignments) == 1 else 'mixed')
        entry['confidence'] = (next(iter(confidences))
                               if len(confidences) == 1 else None)
        entry['judge_reasoning'] = (next(iter(reasoning))
                                    if len(reasoning) == 1 else None)
        entry['improvement'] = (next(iter(judgments.values()))['improvement']
                                if len(improvements) == 1 else None)
        entry['score'] = sum(scores) / len(scores) if scores else None
        entry['lenient_score'] = (sum(lenient) / len(lenient)
                                  if lenient else None)

    if expected_ids is None:
        expected_ids = sorted(samples)
    missing = [sample_id for sample_id in expected_ids
               if sample_id not in samples]
    if missing:
        raise RuntimeError(
            f'CultureLens output is incomplete; {len(missing)} rows missing')
    extra = set(samples) - set(expected_ids)
    if extra and expected_ids:
        raise RuntimeError(
            f'CultureLens output contains {len(extra)} unexpected rows')
    sample_results = [samples[sample_id] for sample_id in expected_ids]
    return {
        'model': model,
        'judge': judge,
        'sample_ids': list(expected_ids),
        'sample_results': sample_results,
        'metrics': {'splits': dict(split_metrics)},
        'results': result_rows,
        'evidence': {
            'sample_count': len(sample_results),
            'prediction_count': len(sample_results),
        },
    }


def _write_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n',
                    encoding='utf-8')


def _write_sample_results(report: dict) -> None:
    path = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS')
    if not path:
        return
    _write_json({'items': report['sample_results']}, Path(path))


def _result_ids(model_abbr: str) -> list[str]:
    identifiers = []
    for split in SPLITS:
        for condition in CONDITIONS:
            for regime in REGIMES:
                metrics = ('accuracy', 'constrained_n') if (
                    regime == 'constrained') else ('aligned', 'lenient',
                                                   'judged_n', 'coverage')
                for metric in metrics:
                    identifiers.append(
                        f'culturelens/{model_abbr}/{split}/{condition}/'
                        f'{regime}/{metric}')
    return identifiers


def preflight(paths: dict[str, Path], identifiers: dict[str, str],
              output: Path) -> dict:
    records = records_by_split(paths)
    sample_ids = sorted(expected_sample_ids(records))
    model_abbr = _slug(os.environ.get('REPRODUCTION_MODEL', 'model'))
    baselines = [
        item for item in re.split(r'[\s,]+',
                                  os.environ.get(
                                      'COMPASSISTANT_REPRODUCTION_BASELINES',
                                      '')) if item
    ]
    known = set(_result_ids(model_abbr))
    if baselines and any(item not in known for item in baselines):
        report = {
            'status': 'unavailable',
            'reason': 'missing_scoring_semantics',
            'blocker':
            'The requested paper result ids are not defined by this '
            'full-parity behavioral implementation.',
        }
    else:
        report = {
            'status': 'ready',
            'result_ids': baselines,
            'evaluation_scope': {
                'dataset_ids': [identifiers[split] for split in SPLITS],
                'sample_ids': sample_ids,
            },
            'expected_evidence': {
                'sample_count': len(sample_ids),
                'prediction_count': len(sample_ids),
            },
        }
    _write_json(report, output)
    return report


def main() -> int:
    mode = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')
    output = Path(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'])
    manifest = Path(os.environ['COMPASSISTANT_DATASET_MANIFEST'])
    paths, identifiers = paths_from_manifest(manifest)

    if mode == 'preflight':
        preflight(paths, identifiers, output)
        return 0

    subset_path = (os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
                   or os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'))
    subset_ids = load_subset_ids(subset_path) if subset_path else None
    smoke_limit = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
    test_range = None
    run_root = Path(os.environ.get('COMPASSISTANT_RUN_DIR',
                                   str(output.parent)))
    if mode == 'smoke' and smoke_limit:
        test_range = int(smoke_limit)
        if test_range <= 0:
            raise ValueError('Smoke sample limit must be positive')

    model_name = os.environ['REPRODUCTION_MODEL']
    dataset_cfgs = build_dataset_configs(
        paths,
        subset_ids,
        test_range,
        subset_path,
        recovery_batch_size=_official_generation_batch_size(model_name),
    )
    if not dataset_cfgs:
        raise RuntimeError('No CultureLens datasets selected for this run')

    timeout = float(
        os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                       '900'))
    model_cfg = build_model_cfg(
        model_name,
        os.environ['REPRODUCTION_API_BASE'],
        os.environ.get('REPRODUCTION_API_KEY', ''),
        os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat'),
        timeout,
    )
    judge_cfgs = [
        build_judge_cfg(
            os.environ['JUDGE_MODEL'],
            os.environ['JUDGE_API_BASE'],
            os.environ.get('JUDGE_API_KEY', ''),
            os.environ.get('JUDGE_PROTOCOL', 'openai-chat'),
            timeout,
        ) for _ in LOGICAL_JUDGES
    ]
    run_dir = run_root
    work_dir = run_dir / 'culturelens_opencompass'
    work_dir.mkdir(parents=True, exist_ok=True)
    config = build_config(model_cfg, judge_cfgs, dataset_cfgs,
                          str(work_dir / 'work'))
    config_path = work_dir / 'culturelens_config.py'
    config.dump(config_path)

    actual_run = run_native(config_path, work_dir / 'work')
    if subset_ids is not None:
        expected = list(subset_ids)
    elif mode == 'smoke':
        expected = None
    else:
        expected = sorted(
            expected_sample_ids(records_by_split(paths)))
    report = collect_report(
        actual_run,
        os.environ['REPRODUCTION_MODEL'],
        '+'.join(LOGICAL_JUDGES),
        dataset_cfgs,
        expected_ids=expected,
    )
    _write_json(report, output)
    _write_sample_results(report)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
