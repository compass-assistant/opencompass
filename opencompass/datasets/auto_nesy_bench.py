"""Auto-Formalizing Neuro-Symbolic Predictors benchmark integration.

The benchmark is the formula-level 18-task ``auto-nesy-bench`` suite from
``unitn-sml/auto-nesy-bench-code`` at commit
``518b0d4f80dfd7690f17a6bd59df476f59f0e3c5``.  The loader preserves the
official prompt construction and ordered variable mapping; the inferencer
performs the official initial generation plus at most five batched
self-correction rounds; the evaluator consumes the final verification snapshot
and aggregates the official model-counting metrics.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from datasets import Dataset

from opencompass.auto_nesy_bench_core.correction import (
    CorrectionRequest,
    _extract_cnf,
    run_correction_rounds,
)
from opencompass.auto_nesy_bench_core.formula import normalize_variable_names
from opencompass.auto_nesy_bench_core.metrics import Metrics
from opencompass.auto_nesy_bench_core.prompts import (
    CNF_FORMATS,
    MODE_CHOICES,
    format_variable_list,
    load_file,
    load_prompt_template,
    load_variable_descriptions,
    load_variable_spec,
    render_prompt,
)
from opencompass.auto_nesy_bench_core.statistics import CorrectionStatus, Statistics
from opencompass.auto_nesy_bench_core.text_cleaning import strip_thinking
from opencompass.auto_nesy_bench_core.utils import auto_nesy_call_id
from opencompass.auto_nesy_bench_core.verification import (
    bind_sample_verifier,
    cached_verification,
    deserialize_verification,
    resolve_format_handlers,
    serialize_verification,
)
from opencompass.openicl import BaseEvaluator
from opencompass.openicl.icl_inferencer.icl_gen_inferencer import GenInferencer
from opencompass.registry import ICL_EVALUATORS, ICL_INFERENCERS, LOAD_DATASET
from opencompass.utils import get_data_path

from .base import BaseDataset


def resolve_benchmark_root(path) -> Path:
    """Resolve the operator-supplied auto-nesy-bench data root."""
    return Path(get_data_path(str(path)))


def list_task_ids(path, detailed: bool = True):
    """Return task ids in the official sorted ``*.txt`` order."""
    root = resolve_benchmark_root(path)
    inputs_dir = root / ('inputs_detailed' if detailed else 'inputs_non_detailed')
    if not inputs_dir.is_dir():
        raise FileNotFoundError(f'auto-nesy-bench inputs directory not found: {inputs_dir}')
    task_ids = [p.stem for p in sorted(inputs_dir.glob('*.txt'))]
    if not task_ids:
        raise ValueError(f'auto-nesy-bench inputs directory is empty: {inputs_dir}')
    return task_ids


def build_auto_nesy_bench_records(
    path,
    detailed: bool = True,
    cnf_format: str = 'dimacs',
    mode: str = 'zero-shot',
    task_ids=None,
):
    """Load the 18-task records with the exact official prompt bytes."""
    root = resolve_benchmark_root(path)
    if mode not in MODE_CHOICES:
        raise ValueError(f'Unknown mode {mode!r}; choose from {MODE_CHOICES}')
    if cnf_format not in CNF_FORMATS:
        raise ValueError(f'Unknown cnf_format {cnf_format!r}; choose from {CNF_FORMATS}')

    all_ids = list_task_ids(root, detailed=detailed)
    if isinstance(task_ids, str):
        task_ids = json.loads(task_ids)
    if task_ids is None:
        selected = all_ids
    else:
        if not isinstance(task_ids, (list, tuple)) or not all(
                isinstance(task_id, str) and task_id for task_id in task_ids):
            raise ValueError('task_ids must be a list of non-empty strings')
        requested = [str(task_id) for task_id in task_ids]
        missing = [task_id for task_id in requested if task_id not in set(all_ids)]
        if missing:
            raise ValueError(f'Unknown auto-nesy-bench task ids: {missing}')
        selected = requested

    template = load_prompt_template('auto_nesy_bench', cnf_format, mode)
    inputs_dir = root / ('inputs_detailed' if detailed else 'inputs_non_detailed')
    targets_dir = root / 'targets'
    records = []
    for task_id in selected:
        problem_file = inputs_dir / f'{task_id}.txt'
        oracle_file = targets_dir / f'{task_id}.py'
        target_file = targets_dir / f'{task_id}.dimacs'
        if not oracle_file.is_file():
            raise FileNotFoundError(f'Missing oracle for {task_id}: {oracle_file}')
        if not target_file.is_file():
            raise FileNotFoundError(f'Missing target for {task_id}: {target_file}')

        problem_text = load_file(problem_file)
        target_text = target_file.read_text(encoding='utf-8')
        spec = load_variable_spec(oracle_file, task_id, target_text)
        descriptions = load_variable_descriptions(
            oracle_file, spec.variable_names, task_id
        )
        variables_text = format_variable_list(spec.variable_names, descriptions)
        prompt = render_prompt(template, problem_text, variables_text)
        records.append({
            'task_id': task_id,
            'subdivision': 'auto-nesy-bench',
            'idx': task_id,
            'prompt': prompt,
            'problem': problem_text,
            'oracle_path': str(oracle_file),
            'target_dimacs': target_text,
            'variable_names': list(spec.variable_names),
            'source_variable_names': list(spec.source_names),
            'primary_num_vars': int(spec.primary_num_vars),
            'allow_auxiliary_variables': True,
            'cnf_format': cnf_format,
            'mode': mode,
            'detailed': bool(detailed),
        })
    return records


@LOAD_DATASET.register_module()
class AutoNesyBenchDataset(BaseDataset):
    """One unshuffled sample per official auto-nesy-bench task."""

    @staticmethod
    def load(path,
             detailed: bool = True,
             cnf_format: str = 'dimacs',
             mode: str = 'zero-shot',
             task_ids=None,
             **_kwargs):
        records = build_auto_nesy_bench_records(
            path,
            detailed=detailed,
            cnf_format=cnf_format,
            mode=mode,
            task_ids=task_ids,
        )
        return Dataset.from_list(records)


@ICL_INFERENCERS.register_module()
class AutoNesyBenchInferencer(GenInferencer):
    """Generation plus the benchmark's batched five-round correction loop."""

    def __init__(self, model, max_out_len: int, budget: int = 5,
                 cnf_format: str = 'dimacs', **kwargs) -> None:
        super().__init__(model=model, max_out_len=max_out_len, **kwargs)
        if cnf_format not in CNF_FORMATS:
            raise ValueError(f'Unknown cnf_format {cnf_format!r}; choose from {CNF_FORMATS}')
        self.budget = int(budget)
        self.cnf_format = cnf_format

    def _generate(self, prompts, call_ids=None):
        if call_ids is None:
            raise ValueError('auto-nesy-bench generation requires logical call ids')
        normalized_prompts = [str(prompt).strip() for prompt in prompts]
        if len(normalized_prompts) != len(call_ids):
            raise ValueError('call id count does not match prompt count')
        outputs = self.model.generate_from_template(
            normalized_prompts,
            max_out_len=self.max_out_len,
            call_ids=call_ids,
        )
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f'Model returned {len(outputs)} outputs for {len(prompts)} prompts'
            )
        return [strip_thinking(str(output)) for output in outputs]

    def inference(self,
                  retriever,
                  ice_template=None,
                  prompt_template=None,
                  output_json_filepath=None,
                  output_json_filename=None):
        output_json_filepath = (
            self.output_json_filepath
            if output_json_filepath is None else output_json_filepath
        )
        output_json_filename = (
            self.output_json_filename
            if output_json_filename is None else output_json_filename
        )
        samples = [dict(sample) for sample in retriever.dataset_reader.dataset['test']]
        ice_idx_list = retriever.retrieve()
        prompt_list = self.get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            self.gen_field_replace_token,
            max_seq_len=self.max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template,
        )
        if len(prompt_list) != len(samples):
            raise ValueError(
                f'Prompt construction produced {len(prompt_list)} prompts '
                f'for {len(samples)} samples'
            )
        handlers = resolve_format_handlers(self.cnf_format)
        results = {}
        batch_size = self.batch_size if self.batch_size else 1

        for start in range(0, len(samples), batch_size):
            batch = samples[start:start + batch_size]
            batch_prompts = prompt_list[start:start + batch_size]
            inputs = [str(prompt).strip() for prompt in batch_prompts]
            initial_call_ids = [
                auto_nesy_call_id(
                    prompt, sample['task_id'], 'generation', 0,
                )
                for sample, prompt in zip(batch, inputs)
            ]
            initial_predictions = self._generate(inputs, initial_call_ids)

            sample_verifiers = []
            variable_names_list = []
            primary_counts = []
            for sample in batch:
                names = normalize_variable_names(sample['variable_names'])
                primary = int(sample['primary_num_vars'])
                if primary > len(names):
                    raise ValueError(
                        f"primary_num_vars ({primary}) exceeds variable count "
                        f"({len(names)}) for task {sample['task_id']}"
                    )
                names = names[:primary]
                variable_names_list.append(names)
                primary_counts.append(primary)
                sample_verifiers.append(bind_sample_verifier(
                    handlers['verify_fn'], self.cnf_format, names, primary
                ))

            verifications = [
                verify_fn(prediction, True)
                for prediction, verify_fn in zip(initial_predictions, sample_verifiers)
            ]
            statuses_before = [verification[2] for verification in verifications]
            errors_before = [verification[1] for verification in verifications]

            requests = []
            for index, (sample, prediction) in enumerate(zip(batch, initial_predictions)):
                requests.append(CorrectionRequest(
                    problem=sample['problem'],
                    pred=prediction,
                    verify_cnf_fn=sample_verifiers[index],
                    sample_id=sample['task_id'],
                    max_attempts=self.budget,
                    status_before=statuses_before[index],
                    classify_errors_fn=handlers['classify_fn'],
                    correct_prompt_path=handlers['correct_path'],
                    fix_fns=handlers['fix_fns'],
                    code_guidance=handlers['code_guid'],
                    code_explanations=handlers['code_expl'],
                    variable_names=variable_names_list[index],
                    cnf_format=self.cnf_format,
                    allow_auxiliary_variables=bool(
                        sample.get('allow_auxiliary_variables', True)
                    ),
                ))

            states = run_correction_rounds(requests, self._generate)
            for index, (sample, state) in enumerate(zip(batch, states)):
                prediction, before, after, used, status_response, attempts = state.result()
                verification = cached_verification(
                    sample_verifiers[index], prediction, True
                )
                results[str(start + index)] = {
                    'origin_prompt': str(batch_prompts[index]),
                    'prediction': prediction,
                    'task_id': sample['task_id'],
                    'cnf_format': self.cnf_format,
                    'correction_status_before': before.name,
                    'correction_status_after': after.name,
                    'correction_used': used.name,
                    'status_response': status_response.name,
                    'initial_error': errors_before[index] or None,
                    'attempts': attempts,
                    'verification': serialize_verification(verification),
                }

        Path(output_json_filepath).mkdir(parents=True, exist_ok=True)
        with open(Path(output_json_filepath) / output_json_filename, 'w',
                  encoding='utf-8') as handle:
            json.dump(results, handle, indent=4, ensure_ascii=False)
        return [results[str(index)]['prediction'] for index in range(len(results))]


def _status_from_name(value, default=CorrectionStatus.INVALID):
    if value is None:
        return default
    if isinstance(value, CorrectionStatus):
        return value
    try:
        return CorrectionStatus[str(value)]
    except KeyError:
        return default


@ICL_EVALUATORS.register_module()
class AutoNesyBenchEvaluator(BaseEvaluator):
    """Score saved verifier snapshots with the official benchmark metrics."""

    def __init__(self,
                 cnf_format: str = 'dimacs',
                 mc_workers: int = 0,
                 mc_harvest_timeout: int = 600,
                 **kwargs) -> None:
        super().__init__(**kwargs)
        self.cnf_format = cnf_format
        self.mc_workers = int(mc_workers or 0)
        self.mc_harvest_timeout = int(mc_harvest_timeout)

    def score(self,
              predictions,
              test_set,
              cnf_format=None,
              correction_status_before=None,
              correction_status_after=None,
              correction_used=None,
              status_response=None,
              initial_error=None,
              verification=None):
        task_ids = [sample['task_id'] for sample in test_set]
        if len(predictions) != len(test_set):
            raise ValueError(
                f'predictions ({len(predictions)}) and test_set '
                f'({len(test_set)}) must have the same length'
            )
        if verification is None:
            raise ValueError('verification snapshots are required for scoring')
        if len(verification) != len(test_set):
            raise ValueError(
                f'verification ({len(verification)}) and test_set '
                f'({len(test_set)}) must have the same length'
            )

        sample_format = self.cnf_format
        if isinstance(cnf_format, list) and cnf_format:
            sample_format = cnf_format[0] or sample_format
        elif isinstance(cnf_format, str):
            sample_format = cnf_format
        handlers = resolve_format_handlers(sample_format)

        metrics = Metrics(
            error_type_codes=handlers['error_codes'],
            classify_errors_fn=handlers['classify_fn'],
            mc_workers=self.mc_workers,
        )
        statistics = Statistics()
        outcomes = {}
        try:
            for index, sample in enumerate(test_set):
                names = normalize_variable_names(sample['variable_names'])
                primary = int(sample['primary_num_vars'])
                if primary > len(names):
                    raise ValueError(
                        f'primary_num_vars ({primary}) exceeds variable count '
                        f"({len(names)}) for task {sample['task_id']}"
                    )
                final_cnf, final_error, final_status = deserialize_verification(
                    verification[index]
                )
                if final_status == CorrectionStatus.INVALID:
                    final_cnf = None

                before = _status_from_name(
                    correction_status_before[index]
                    if correction_status_before is not None else None,
                    default=(CorrectionStatus.OK
                             if final_status == CorrectionStatus.OK
                             else CorrectionStatus.INVALID),
                )
                after = _status_from_name(
                    correction_status_after[index]
                    if correction_status_after is not None else None,
                    default=final_status,
                )
                used = _status_from_name(
                    correction_used[index] if correction_used is not None else None,
                    default=CorrectionStatus.INVALID,
                )
                response = _status_from_name(
                    status_response[index] if status_response is not None else None,
                    default=CorrectionStatus.INVALID,
                )
                original_error = (
                    initial_error[index] if initial_error is not None else None
                )

                preamble_error = None
                repaired_initial_error = None
                if used == CorrectionStatus.AUTO_FIXED:
                    preamble_error = original_error
                elif before == CorrectionStatus.INVALID and after == CorrectionStatus.OK:
                    repaired_initial_error = original_error

                statistics.update(before, after, used, response)
                outcome = metrics.submit_verified(
                    final_cnf,
                    sample['target_dimacs'],
                    error_message=final_error,
                    preamble_fix_error=preamble_error,
                    initial_error=repaired_initial_error,
                    problem_id=task_ids[index],
                    sample_key=index,
                    primary_num_vars=primary,
                )
                if outcome is not None:
                    outcomes[index] = outcome

            resolved = metrics.harvest(timeout=self.mc_harvest_timeout)
            for sample_key, outcome in resolved:
                outcomes[sample_key] = outcome
        finally:
            metrics.shutdown()

        result = metrics.compute()
        result['statistics'] = statistics.summary()
        result['task_ids'] = list(task_ids)
        result['cnf_format'] = sample_format

        sample_results = []
        for index, sample in enumerate(test_set):
            outcome = outcomes.get(index)
            equal = outcome.equal if outcome is not None else None
            sample_results.append({
                'sample_id': task_ids[index],
                'prediction': predictions[index],
                'correct': bool(equal is True),
                'score': 1.0 if equal is True else 0.0,
                'equal': equal,
                'is_valid': outcome.is_valid if outcome is not None else None,
                'precision': outcome.precision if outcome is not None else None,
                'recall': outcome.recall if outcome is not None else None,
                'f1': outcome.f1 if outcome is not None else None,
                'accuracy': outcome.accuracy if outcome is not None else None,
                'tp': outcome.tp if outcome is not None else None,
                'fp': outcome.fp if outcome is not None else None,
                'fn': outcome.fn if outcome is not None else None,
                'tn': outcome.tn if outcome is not None else None,
                'correction_status_before': (
                    correction_status_before[index]
                    if correction_status_before is not None else None
                ),
                'correction_status_after': (
                    correction_status_after[index]
                    if correction_status_after is not None else None
                ),
                'correction_used': (
                    correction_used[index] if correction_used is not None else None
                ),
                'status_response': (
                    status_response[index] if status_response is not None else None
                ),
                'initial_error': (
                    initial_error[index] if initial_error is not None else None
                ),
            })
        result['sample_results'] = sample_results
        result['details'] = sample_results
        return result
