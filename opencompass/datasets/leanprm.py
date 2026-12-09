import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from datasets import Dataset, load_dataset
from pyarrow import parquet as pq

from opencompass.openicl import BaseEvaluator
from opencompass.registry import (ICL_EVALUATORS, LOAD_DATASET,
                                  TEXT_POSTPROCESSORS)

from .base import BaseDataset


DATASET_ID = 'leanprm-bench-test'
DATASET_REPO = 'pavelslab-nyu/LeanPRM'
DATASET_REVISION = '214ca0eb505bc0a5ee8295a7a267c770529732b3'
DATASET_FILENAME = 'benchmark/test.parquet'

THINK_OPEN = chr(60) + 'think' + chr(62)
THINK_END = chr(60) + '/' + 'think' + chr(62)

SYSTEM_PROMPT = (
    'You are a mathematical proof verifier. Reason carefully about every numbered natural-language step. Once a step is incorrect, every later step is incorrect because it depends on an invalid proof state. Use your thinking section for the analysis. After '
    f'{THINK_END}, return only the requested labels with no explanation.')

STEP_RE = re.compile(r'^Step\s+(\d+):\s*(correct|incorrect)\s*$',
                     re.IGNORECASE)
OVERALL_RE = re.compile(r'^Overall:\s*(correct|incorrect)\s*$',
                        re.IGNORECASE)
STEP_REWARD_WEIGHT = 0.7
VERDICT_REWARD_WEIGHT = 0.3
API_REASONING_PLACEHOLDER = '[thinking not returned by API]'
HOSTED_STEP_LOOSE_RE = re.compile(
    r'^step\s*(\d+)\s*[:.\-\u2013]\s*(correct|incorrect)\b.*$',
    re.IGNORECASE)
HOSTED_OVERALL_LOOSE_RE = re.compile(
    r'^overall(?:\s+(?:proof\s+)?verdict)?\s*[:.\-\u2013]\s*'
    r'(correct|incorrect)\b.*$',
    re.IGNORECASE)

SCORE_KEYS = (
    'score',
    'task_score',
    'ungated_task_score',
    'step_score',
    'step_accuracy',
    'exact_step_vector_accuracy',
    'first_error_accuracy',
    'correct_step_recall',
    'incorrect_step_recall',
    'verdict_accuracy',
    'exact_proof_accuracy',
    'format_valid',
    'thinking_valid',
    'label_consistency',
)


def format_aligned_messages(problem, proof_steps):
    body = '\n'.join(f'<step{index}>{step}</step{index}>'
                     for index, step in enumerate(proof_steps, 1))
    user = ('Problem:\n'
            f'{problem}\n\n'
            'Solution:\n'
            f'{body}\n\n'
            f'Label all {len(proof_steps)} steps. Then give the overall proof verdict.\n'
            'Use exactly this format:\n'
            'Step 1: correct or incorrect\n'
            'Step 2: correct or incorrect\n'
            '...\n'
            'Overall: correct or incorrect')
    return [
        dict(role='system', content=SYSTEM_PROMPT),
        dict(role='user', content=user),
    ]


def compact_truth(labels, overall):
    return json.dumps({'steps': labels, 'overall': overall},
                      separators=(',', ':'))


def sample_id_for_row(row):
    return f"{row['id']}:{row['proof_index']}"


def _to_verl(row):
    labels = [step['label'] for step in row['steps']]
    messages = format_aligned_messages(
        row['problem'], [step['text'] for step in row['steps']])
    truth = compact_truth(labels, row['overall'])
    sample_id = sample_id_for_row(row)
    dialogue = [
        dict(role=message['role'],
             content=message['content'],
             sample_id=sample_id) for message in messages
    ]
    dialogue.append(
        dict(role='assistant', content=truth, sample_id=sample_id))
    return {
        'sample_id': sample_id,
        'id': row['id'],
        'proof_index': row['proof_index'],
        'theorem_group': row['theorem_group'],
        'source': row['training_source'],
        'category': row['category'],
        'problem': row['problem'],
        'user_prompt': messages[1]['content'],
        'dialogue': dialogue,
        'ground_truth': truth,
        'step_count': len(labels),
        'overall': row['overall'],
        'prompt_sha256':
        hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(),
        'truth_sha256': hashlib.sha256(truth.encode()).hexdigest(),
    }


def validate_leanprm_rows(rows, expected_total=200):
    if expected_total is not None and len(rows) != expected_total:
        raise ValueError(
            f'Expected {expected_total} LeanPRM-Bench rows, got {len(rows)}')
    overall_counts = Counter()
    seen = set()
    for row in rows:
        required = ('id', 'proof_index', 'problem', 'steps', 'overall')
        missing = [key for key in required if key not in row]
        if missing:
            raise ValueError(f'LeanPRM row is missing fields: {missing}')
        sample_id = sample_id_for_row(row)
        if sample_id in seen:
            raise ValueError(f'Duplicate LeanPRM sample id: {sample_id}')
        seen.add(sample_id)
        overall = row['overall']
        if overall not in ('correct', 'incorrect'):
            raise ValueError(f'Invalid overall label for {sample_id}: {overall}')
        steps = row['steps']
        if not steps:
            raise ValueError(f'LeanPRM sample {sample_id} has no steps')
        indices = [step.get('index') for step in steps]
        if indices != list(range(1, len(steps) + 1)):
            raise ValueError(
                f'LeanPRM sample {sample_id} step indices are not '
                f'ordered from 1: {indices}')
        for position, step in enumerate(steps, 1):
            text = step.get('text')
            label = step.get('label')
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f'LeanPRM sample {sample_id} step {position} has no text')
            if label not in ('correct', 'incorrect'):
                raise ValueError(
                    f'LeanPRM sample {sample_id} step {position} has invalid '
                    f'label: {label}')
        overall_counts[overall] += 1
    if expected_total == 200 and overall_counts != {
            'correct': 100,
            'incorrect': 100
    }:
        raise ValueError(
            f'Expected 100 correct and 100 incorrect proofs, got '
            f'{dict(overall_counts)}')
    return {
        'total_samples': len(rows),
        'overall_counts': dict(overall_counts),
        'unique_sample_ids': len(seen),
    }


def _resolve_parquet(path):
    candidate = Path(path)
    if candidate.is_file():
        return candidate
    if candidate.is_dir():
        for relative in (DATASET_FILENAME, 'test.parquet'):
            nested = candidate / relative
            if nested.is_file():
                return nested
    return None


def _read_rows(path, revision):
    parquet_path = _resolve_parquet(path)
    if parquet_path is not None:
        return pq.read_table(parquet_path).to_pylist()
    try:
        from huggingface_hub import hf_hub_download

        parquet_path = hf_hub_download(path,
                                       DATASET_FILENAME,
                                       repo_type='dataset',
                                       revision=revision)
        return pq.read_table(parquet_path).to_pylist()
    except Exception:
        dataset = load_dataset(path,
                               data_files=DATASET_FILENAME,
                               split='test',
                               revision=revision)
        return dataset.to_list()


@LOAD_DATASET.register_module()
class LeanPRMDataset(BaseDataset):

    @staticmethod
    def load(path=DATASET_REPO,
             sample_ids=None,
             revision=DATASET_REVISION,
             **kwargs):
        del kwargs
        rows = [_to_verl(row) for row in _read_rows(path, revision)]
        by_id = {row['sample_id']: row for row in rows}
        if len(by_id) != len(rows):
            raise ValueError('LeanPRM dataset contains duplicate sample ids')
        if sample_ids is not None:
            if not sample_ids:
                raise ValueError('LeanPRM sample_ids must be non-empty')
            missing = [sample_id for sample_id in sample_ids
                       if sample_id not in by_id]
            if missing:
                raise ValueError(
                    f'LeanPRM subset contains unknown sample ids: {missing}')
            if len(set(sample_ids)) != len(sample_ids):
                raise ValueError('LeanPRM sample_ids contain duplicates')
            rows = [by_id[sample_id] for sample_id in sample_ids]
        return Dataset.from_list(rows)


@TEXT_POSTPROCESSORS.register_module('leanprm_api_response')
def leanprm_api_response_postprocess(text):
    text = '' if text is None else str(text)
    think_end = text.rfind(THINK_END)
    if think_end < 0:
        return (f'{THINK_OPEN}\n{API_REASONING_PLACEHOLDER}\n{THINK_END}\n'
                f'{text.strip()}\n')
    prefix = text[:think_end]
    reasoning = prefix.removeprefix(THINK_OPEN).strip()
    reasoning = reasoning or API_REASONING_PLACEHOLDER
    answer = text[think_end + len(THINK_END):].strip()
    return (f'{THINK_OPEN}\n{reasoning}\n{THINK_END}\n'
            f'{answer}\n')


def normalize_hosted_generation(generation):
    generation = '' if generation is None else str(generation)
    end = generation.rfind(THINK_END)
    head = generation[:end + len(THINK_END)]
    answer = generation[end + len(THINK_END):]
    lines = []
    for raw in answer.splitlines():
        line = raw.strip()
        line = re.sub(r'^[-*\u2022]\s+', '', line)
        line = (line.replace('**', '').replace('`', '').replace('*', '')
                .replace('_', ' '))
        if match := HOSTED_STEP_LOOSE_RE.match(line):
            line = f'Step {match.group(1)}: {match.group(2).lower()}'
        elif match := HOSTED_OVERALL_LOOSE_RE.match(line):
            line = f'Overall: {match.group(1).lower()}'
        else:
            continue
        lines.append(line)
    return head + '\n' + '\n'.join(lines) + '\n'


def _parse_truth(value):
    if isinstance(value, list) and value:
        value = value[0]
    if isinstance(value, str):
        value = json.loads(value)
    return value


def _score_one(solution, truth):
    think_end = solution.rfind(THINK_END)
    reasoning = (solution[:think_end].removeprefix(THINK_OPEN).strip()
                 if think_end >= 0 else '')
    answer = solution[think_end + len(THINK_END):] if think_end >= 0 else ''
    thinking_valid = bool(reasoning)
    lines = [line.strip() for line in answer.strip().splitlines() if line.strip()]
    predictions = {}
    overall = None
    valid = thinking_valid
    for line in lines:
        if match := STEP_RE.fullmatch(line):
            index = int(match.group(1))
            if index in predictions:
                valid = False
            predictions[index] = match.group(2).lower()
        elif match := OVERALL_RE.fullmatch(line):
            if overall is not None:
                valid = False
            overall = match.group(1).lower()
        else:
            valid = False

    labels = truth['steps']
    valid &= set(predictions) == set(range(1, len(labels) + 1))
    valid &= overall in {'correct', 'incorrect'}
    if not valid:
        return {
            'score': 0.0,
            'task_score': 0.0,
            'ungated_task_score': 0.0,
            'step_score': 0.0,
            'step_accuracy': 0.0,
            'exact_step_vector_accuracy': 0.0,
            'first_error_accuracy': 0.0,
            'correct_step_recall': 0.0,
            'incorrect_step_recall': 0.0,
            'verdict_accuracy': 0.0,
            'exact_proof_accuracy': 0.0,
            'format_valid': 0.0,
            'thinking_valid': float(thinking_valid),
            'label_consistency': 0.0,
        }

    predicted_labels = [predictions[i] for i in range(1, len(labels) + 1)]
    expected_overall = ('correct'
                        if all(label == 'correct'
                               for label in predicted_labels) else 'incorrect')
    label_consistency = float(overall == expected_overall)

    step_accuracy = sum(predictions[i] == labels[i - 1]
                        for i in range(1, len(labels) + 1)) / len(labels)
    exact_step_vector_accuracy = float(step_accuracy == 1.0)
    true_first_error = next(
        (i for i, label in enumerate(labels, 1) if label == 'incorrect'), None)
    predicted_first_error = next(
        (i for i, label in enumerate(predicted_labels, 1)
         if label == 'incorrect'), None)
    first_error_accuracy = float(predicted_first_error == true_first_error)
    correct_steps = [
        i for i, label in enumerate(labels, 1) if label == 'correct'
    ]
    incorrect_steps = [
        i for i, label in enumerate(labels, 1) if label == 'incorrect'
    ]
    correct_recall = (sum(predictions[i] == 'correct' for i in correct_steps) /
                      len(correct_steps) if correct_steps else 1.0)
    incorrect_recall = (
        sum(predictions[i] == 'incorrect'
            for i in incorrect_steps) / len(incorrect_steps)
        if incorrect_steps else 1.0)
    if truth['overall'] == 'incorrect':
        step_score = correct_recall * incorrect_recall
    else:
        step_score = float(
            all(predictions[i] == 'correct'
                for i in range(1, len(labels) + 1)))
    verdict_accuracy = float(overall == truth['overall'])
    exact_proof_accuracy = exact_step_vector_accuracy * verdict_accuracy
    ungated_task_score = (STEP_REWARD_WEIGHT * step_score +
                          VERDICT_REWARD_WEIGHT * verdict_accuracy)
    task_score = label_consistency * ungated_task_score
    return {
        'score': task_score,
        'task_score': task_score,
        'ungated_task_score': ungated_task_score,
        'step_score': step_score,
        'step_accuracy': step_accuracy,
        'exact_step_vector_accuracy': exact_step_vector_accuracy,
        'first_error_accuracy': first_error_accuracy,
        'correct_step_recall': correct_recall,
        'incorrect_step_recall': incorrect_recall,
        'verdict_accuracy': verdict_accuracy,
        'exact_proof_accuracy': exact_proof_accuracy,
        'format_valid': 1.0,
        'thinking_valid': 1.0,
        'label_consistency': label_consistency,
    }


@ICL_EVALUATORS.register_module()
class LeanPRMEvaluator(BaseEvaluator):

    def score(self, predictions, references, test_set=None):
        if len(predictions) != len(references):
            raise ValueError(
                'LeanPRM predictions and references have different lengths')
        totals = {key: [] for key in SCORE_KEYS}
        details = []
        normalized_count = 0
        for index, (prediction, reference) in enumerate(
                zip(predictions, references)):
            truth = _parse_truth(reference)
            metric = _score_one(prediction, truth)
            chosen = prediction
            was_normalized = False
            if metric['format_valid'] != 1.0:
                fixed = normalize_hosted_generation(prediction)
                fixed_metric = _score_one(fixed, truth)
                if fixed_metric['format_valid'] == 1.0:
                    chosen = fixed
                    metric = fixed_metric
                    was_normalized = True
                    normalized_count += 1
            for key in SCORE_KEYS:
                totals[key].append(float(metric[key]))
            sample_id = (test_set[index]['sample_id']
                         if test_set is not None else str(index))
            details.append({
                'sample_id': sample_id,
                'prediction': chosen,
                'raw_prediction': prediction,
                'normalized': was_normalized,
                'ground_truth': reference,
                'correct': metric['exact_step_vector_accuracy'],
                **metric,
            })
        result = {
            key: sum(values) / len(values)
            for key, values in totals.items()
        }
        result['examples'] = len(predictions)
        result['api_errors'] = 0
        result['rows_parsed_only_after_markdown_normalization'] = (
            normalized_count)
        result['details'] = details
        return result
