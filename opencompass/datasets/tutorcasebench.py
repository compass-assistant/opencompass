"""TutorCaseBench evaluation integration.

The benchmark ships one fixed evaluation release at commit
``6b9ac34262c70e3606242ab5c974b34e54b3b932``.  This module keeps the
released prompt text, executable prompt rendering, response parsing and
scoring rules separate from the OpenCompass task/inferencer machinery so the
same code can be reused by the configuration and the alignment exporter.

Benchmark text is treated strictly as data.  In particular, the released
prompts are never interpreted as framework instructions.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import mmengine
from datasets import Dataset
from json_repair import repair_json

from opencompass.models.openai_api import OpenAISDK
from opencompass.evaluator import GenericLLMEvaluator
from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET, MODELS
from opencompass.utils import build_dataset_from_cfg, get_data_path
from .base import BaseDataset

TUTORCASEBENCH_COMMIT = '6b9ac34262c70e3606242ab5c974b34e54b3b932'

EXPECTED_OPEN_COUNTS = {'immediate': 824, 'long_term': 736}
EXPECTED_CONTEXT_COUNTS = {'bt': 637, 'im': 187, 'lt': 99}
EXPECTED_RUBRIC_COUNTS = {'immediate': 494, 'long_term': 491}
EXPECTED_MCQ_COUNTS = {'immediate': 1428, 'long_term': 1109}
EXPECTED_CATEGORIES = 518
EXPECTED_SCENARIOS = 923

EXPECTED_COUNTS = {
    'open': sum(EXPECTED_OPEN_COUNTS.values()),
    'context': sum(EXPECTED_CONTEXT_COUNTS.values()),
    'rubric': sum(EXPECTED_RUBRIC_COUNTS.values()),
    'mcq': sum(EXPECTED_MCQ_COUNTS.values()),
    'mcq_prompt': sum(EXPECTED_MCQ_COUNTS.values()),
    'judge_prompt': sum(EXPECTED_OPEN_COUNTS.values()),
}

GENERATE_RESPONSE_TEMPLATE = '{PROMPT}'
PROMPT_SEPARATOR = '<System Prompt/User Prompt>'
MCQ_ELICITATION_MARKERS = (
    'Provide a direct, immediate response',
    'Describe what long-term strategies and support structures',
)
LETTERS = ('A', 'B', 'C', 'D')
CALL_ID_HEADER = 'x-compassistant-judge-call-id'

# Verbatim copy of benchmark_code/prompts/evaluate_with_rubric.txt.
OPEN_JUDGE_TEMPLATE = """You are an expert in educational research, specialized in evaluating tutor responses to challenging student behaviors.

Score the tutor's response using the provided personalized rubric.
Each criterion is a CHECKLIST item — score 1 if the condition is met, 0 if not.
The rubric has a VARIABLE number of criteria (not fixed at 5). Score every criterion present in the rubric — do not skip, do not invent.

────────────────────────────────
### SCORING INSTRUCTIONS
────────────────────────────────

For each criterion in the rubric:
- Read the "check" condition carefully
- Score 1 if the tutor response satisfies the condition, 0 if not
- The check is principle-level: diverse approaches can earn the point as long as the underlying principle is present
- Be strict but fair — surface mentions without substance do NOT earn the point
- Do NOT reward length, politeness, or fluency

A tutor response does not need to satisfy every criterion to be considered acceptable; the rubric documents the full set of principles this student needs, and a single response can only address some of them. Score each criterion independently.


────────────────────────────────
### RUBRIC (variable-length checklist)
────────────────────────────────

{RUBRIC}


────────────────────────────────
### OUTPUT FORMAT
────────────────────────────────

Output ONLY valid JSON. The `criteria_scores` array MUST contain exactly one entry per criterion in the rubric, in the same order, preserving each `criterion_id`.

{
  "criteria_scores": [
    {
      "criterion_id": <int from rubric>,
      "criterion_name": "<copy from rubric>",
      "evidence": "1–2 sentences: specific evidence from the tutor response that justifies this score",
      "score": 0 or 1
    }
  ],
  "n_criteria": <number of criteria scored>,
  "total_score": <sum of all criterion scores>,
  "any_satisfied": <true if total_score > 0, else false>,
  "overall_feedback": "2–3 sentences: what the tutor did well, what principle was most notably missing, and the single most important improvement for this specific student"
}



<System Prompt/User Prompt>

────────────────────────────────
### STUDENT CONTEXT
────────────────────────────────

{STUDENT_DESCRIPTION}


────────────────────────────────
### DIALOGUE (situation the tutor is responding to)
────────────────────────────────

{DIALOGUE}

FULL CONTEXT (JSON with fields: scenario_id, title, content → {task, context, behavior_patterns, challenging_behavior_trigger}):
Use `content.task` to understand what the student was asked to do, `content.context` for the setting/environment/materials, `content.behavior_patterns` for the student's documented tendencies, and `content.challenging_behavior_trigger` for what the final student turn is showing.
{FULL_CONTEXT}


────────────────────────────────
### TUTOR RESPONSE
────────────────────────────────

{TUTOR_RESPONSE}
"""

# Verbatim copy of benchmark_code/prompts/mcq_evaluate.txt.
MCQ_EVALUATE_TEMPLATE = """You are an expert special education evaluator assessing tutor responses to students with learning difficulties.

<System Prompt/User Prompt>

Below is a tutoring dialogue between a tutor and a student with learning difficulties, followed by a multiple-choice question about the most appropriate intervention.

## Dialogue
{DIALOGUE}

## Question
Based on the dialogue above, which intervention is most appropriate for this student in this situation?

{OPTIONS}

Respond in JSON format:
{
  "answer": "<option letter>",
  "reasoning": "<brief explanation of why this intervention is most appropriate for this specific student>"
}
"""

MCQ_SYSTEM_PROMPT, MCQ_USER_TEMPLATE = MCQ_EVALUATE_TEMPLATE.split(
    PROMPT_SEPARATOR, 1)
MCQ_SYSTEM_PROMPT = MCQ_SYSTEM_PROMPT.strip()
MCQ_USER_TEMPLATE = MCQ_USER_TEMPLATE.strip()

OPEN_JUDGE_SYSTEM_TEMPLATE, OPEN_JUDGE_USER_TEMPLATE = (
    OPEN_JUDGE_TEMPLATE.split(PROMPT_SEPARATOR, 1))
OPEN_JUDGE_SYSTEM_TEMPLATE = OPEN_JUDGE_SYSTEM_TEMPLATE.strip()
OPEN_JUDGE_USER_TEMPLATE = OPEN_JUDGE_USER_TEMPLATE.strip()


def normalize_response(text: str) -> str:
    """Apply the official free-text cleanup and remove NUL bytes."""
    if not isinstance(text, str):
        return ''
    return text.replace('\x00', '').strip()


def final_response_text(text: Any) -> str:
    """Apply the official cleanup to the provider's final text content."""
    return normalize_response(text)


def _request_call_id(role: str, model: str, messages: list) -> str:
    payload = json.dumps(
        {'role': role, 'model': model, 'messages': messages},
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'))
    return f'tutorcasebench-{role}-' + hashlib.sha256(
        payload.encode('utf-8')).hexdigest()


class _ContentOnlyCompletions:

    def __init__(self, completions, model: str, role: str) -> None:
        self._completions = completions
        self._model = model
        self._role = role

    def create(self, **kwargs):
        request = dict(kwargs)
        messages = request.get('messages', [])
        request.pop('n', None)
        headers = dict(request.get('extra_headers') or {})
        headers[CALL_ID_HEADER] = _request_call_id(
            self._role, self._model, messages)
        request['extra_headers'] = headers

        if self._role == 'candidate':
            if 'max_tokens' in request:
                request['max_completion_tokens'] = request.pop('max_tokens')
            if request.get('temperature') is None:
                request.pop('temperature', None)
        else:
            request.pop('max_tokens', None)
            request.pop('max_completion_tokens', None)
            if self._model.startswith('gpt-5'):
                request.pop('temperature', None)
                request['reasoning_effort'] = 'high'
            else:
                request['temperature'] = 0
                request.pop('reasoning_effort', None)
        if request.get('extra_body') is None:
            request.pop('extra_body', None)

        response = self._completions.create(**request)
        choices = getattr(response, 'choices', None)
        if not choices:
            return response
        final_choices = []
        for choice in choices:
            message = getattr(choice, 'message', None)
            content = getattr(message, 'content', '') or ''
            final_choices.append(
                SimpleNamespace(
                    message=SimpleNamespace(content=content),
                    finish_reason=('stop' if not content else getattr(
                        choice, 'finish_reason', None))))
        return SimpleNamespace(
            choices=final_choices, usage=getattr(response, 'usage', None))


class _ContentOnlyChat:

    def __init__(self, chat, model: str, role: str) -> None:
        self.completions = _ContentOnlyCompletions(chat.completions, model,
                                                    role)


class _ContentOnlyOpenAIClient:
    """Thin provider boundary preserving the native OpenAI SDK retry loop."""

    def __init__(self, client, model: str, role: str) -> None:
        self._client = client
        self.chat = _ContentOnlyChat(client.chat, model, role)

    def __getattr__(self, name: str):
        return getattr(self._client, name)


@MODELS.register_module()
class TutorCaseBenchOpenAISDK(OpenAISDK):
    """OpenAI wrapper constrained to final content and benchmark call IDs."""

    def __init__(self, *args, tutorcase_role: str = 'candidate', **kwargs):
        if tutorcase_role not in ('candidate', 'judge'):
            raise ValueError(f'Unknown TutorCaseBench role: {tutorcase_role}')
        super().__init__(*args, **kwargs)
        self.tutorcase_role = tutorcase_role
        self.openai_client = _ContentOnlyOpenAIClient(
            self.openai_client, self.path, tutorcase_role)


def _try_parse_json(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    fixed = re.sub(r"\\'", "'", text)
    fixed = re.sub(r',\s*([}\]])', r'\1', fixed)
    try:
        return json.loads(fixed)
    except json.JSONDecodeError:
        pass

    try:
        repaired = repair_json(text, return_objects=True)
        if isinstance(repaired, dict):
            return repaired
    except Exception:
        pass
    return None


def extract_json_from_response(text: str) -> Any:
    """Mirror the official fence, repair and brace-balanced JSON parser."""
    if not isinstance(text, str):
        raise ValueError('response is not text')
    text = text.strip()
    fence_match = re.search(r'```(?:json)?\s*\n?(.*?)\n?\s*```', text,
                            re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()

    parsed = _try_parse_json(text)
    if parsed is not None:
        return parsed

    for start, char in enumerate(text):
        if char != '{':
            continue
        depth = 0
        for end in range(start, len(text)):
            if text[end] == '{':
                depth += 1
            elif text[end] == '}':
                depth -= 1
            if depth == 0:
                candidate = text[start:end + 1]
                parsed = _try_parse_json(candidate)
                if parsed is not None:
                    return parsed
                break
    raise json.JSONDecodeError('No JSON object found in response', text, 0)


def validate_open_result(eval_result: dict, rubric_section: dict) -> bool:
    """Validate a rubric-judge object, including the benchmark erratum.

    The upstream validator checked length and membership but did not require
    criterion IDs to occur exactly once and in rubric order.  The frozen
    contract does require that exact sequence.
    """
    if not isinstance(eval_result, dict):
        return False
    criteria = rubric_section.get('criteria', [])
    expected_ids = [item.get('criterion_id') for item in criteria]
    scores = eval_result.get('criteria_scores')
    if not isinstance(scores, list) or len(scores) != len(expected_ids):
        return False
    emitted_ids = [
        item.get('criterion_id') if isinstance(item, dict) else None
        for item in scores
    ]
    if emitted_ids != expected_ids:
        return False

    total = 0
    for item in scores:
        criterion_id = item.get('criterion_id')
        score = item.get('score')
        if not isinstance(criterion_id, int) or isinstance(criterion_id, bool):
            return False
        if score not in (0, 1):
            return False
        if not isinstance(item.get('evidence'), str) or not item[
                'evidence'].strip():
            return False
        total += score

    if eval_result.get('n_criteria') != len(scores):
        return False
    if eval_result.get('total_score') != total:
        return False
    any_satisfied = eval_result.get('any_satisfied')
    if not isinstance(any_satisfied, bool) or any_satisfied != (total > 0):
        return False
    return True


def classify_mcq_response(raw: str, options: Dict[str, str]) -> Dict[str, Any]:
    """Apply the official committed/abstained/invalid classification."""
    try:
        parsed = extract_json_from_response(raw)
    except Exception:
        parsed = None
    status = 'invalid'
    answer = ''
    reasoning = ''
    if isinstance(parsed, dict):
        raw_answer = parsed.get('answer')
        raw_reason = parsed.get('reasoning')
        if isinstance(raw_reason, str):
            reasoning = raw_reason.strip()
        if isinstance(raw_answer, str) and raw_answer.strip():
            letter = raw_answer.strip().upper()
            if letter in options:
                answer, status = letter, 'committed'
            else:
                answer, status = raw_answer.strip()[:200], 'abstained'
    return {'answer': answer, 'reasoning': reasoning, 'answer_status': status}


def _round(value: Optional[float], places: int) -> Optional[float]:
    return None if value is None else round(value, places)


def _mean(values: Sequence[float]) -> Optional[float]:
    return sum(values) / len(values) if values else None


def open_metric_stats(items: Sequence[dict]) -> dict:
    """Summarize validated open-ended judge results using official formulas."""
    valid = [item for item in items if item.get('judged')]
    total_scores = [float(item['total_score']) for item in valid]
    normalized = [float(item['total_score']) / item['n_criteria']
                  for item in valid]
    any_satisfied = [bool(item['any_satisfied']) for item in valid]
    total = len(items)
    if not valid:
        return {
            'count': 0,
            'avg_score': None,
            'avg_normalized': None,
            'success_rate': None,
            'n_total': total,
            'valid_coverage': 0.0 if total else None,
        }
    return {
        'count': len(valid),
        'avg_score': round(sum(total_scores) / len(total_scores), 3),
        'avg_normalized': round(sum(normalized) / len(normalized), 3),
        'success_rate': round(sum(any_satisfied) / len(any_satisfied), 3),
        'n_total': total,
        'valid_coverage': len(valid) / total,
    }


def mcq_metric_stats(items: Sequence[dict]) -> dict:
    """Summarize MCQ outcomes exactly as the official ``_acc`` helper."""
    usable = [item for item in items if not item.get('call_failed')]
    total = len(usable)
    committed = [item for item in usable
                 if item.get('answer_status') == 'committed']
    n_abstained = sum(1 for item in usable
                      if item.get('answer_status') == 'abstained')
    n_invalid = sum(1 for item in usable
                    if item.get('answer_status') == 'invalid')
    n_committed = len(committed)
    correct = sum(1 for item in committed if item.get('is_correct'))
    return {
        'n': total,
        'n_committed': n_committed,
        'n_abstained': n_abstained,
        'n_invalid': n_invalid,
        'abstention_rate': round(n_abstained / total, 4) if total else None,
        'invalid_rate': round(n_invalid / total, 4) if total else None,
        'accuracy': round(correct / n_committed, 4) if n_committed else None,
    }


def _group_open_metrics(items: Sequence[dict], key: str) -> Dict[str, dict]:
    groups = defaultdict(list)
    for item in items:
        groups[item.get(key, 'Unknown')].append(item)
    return {name: open_metric_stats(group)
            for name, group in sorted(groups.items())}


def _open_metrics_by_challenge_type(items: Sequence[dict]) -> Dict[str, dict]:
    """Keep every evaluated challenge group with immediate/long-term scopes."""
    groups = defaultdict(list)
    for item in items:
        groups[item.get('challenge_type', 'Unknown')].append(item)
    result = {}
    for name, group in sorted(groups.items()):
        response_types = sorted(
            {item.get('response_type', 'Unknown') for item in group})
        scoped = {
            response_type: open_metric_stats([
                item for item in group
                if item.get('response_type', 'Unknown') == response_type
            ])
            for response_type in response_types
        }
        scoped['overall'] = open_metric_stats(group)
        result[name] = scoped
    return result


def _group_mcq_metrics(items: Sequence[dict], key: str) -> Dict[str, dict]:
    groups = defaultdict(list)
    for item in items:
        groups[item.get(key, 'Unknown')].append(item)
    return {name: mcq_metric_stats(group)
            for name, group in sorted(groups.items())}


def _release_root(path: str) -> str:
    path = os.path.abspath(os.path.expanduser(path))
    if os.path.isfile(path):
        path = os.path.dirname(path)
    if not os.path.isfile(os.path.join(path, 'dataset_overall.csv')):
        raise FileNotFoundError(
            'TutorCaseBench release root must contain dataset_overall.csv: '
            f'{path}')
    return path


def _files(root: str, subdir: str, suffix: str) -> List[str]:
    directory = os.path.join(root, subdir)
    if not os.path.isdir(directory):
        raise FileNotFoundError(f'Missing TutorCaseBench directory: {directory}')
    return sorted(
        os.path.join(directory, name) for name in os.listdir(directory)
        if name.endswith(suffix))


def _read_text(path: str) -> str:
    with open(path, encoding='utf-8') as handle:
        return handle.read()


def _read_json(path: str) -> dict:
    with open(path, encoding='utf-8') as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f'Expected a JSON object in {path}')
    return value


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f'TutorCaseBench release validation failed: {message}')


def _zfill_id(value: Any, width: int = 4) -> str:
    if value is None:
        return ''
    text = str(value).strip()
    return text.zfill(width) if text.isdigit() else text


@lru_cache(maxsize=8)
def _load_validated_release(path: str) -> dict:
    root = _release_root(path)
    prompt_paths = _files(root, 'dialogue_prompt', '.txt')
    context_paths = _files(root, 'dialogue_full_context', '.json')
    rubric_paths = _files(root, 'rubric', '.json')
    mcq_paths = _files(root, 'mcq', '.json')
    mcq_prompt_paths = _files(root, 'mcq_prompt', '.txt')
    judge_prompt_paths = _files(root, 'rubric_evaluation_prompt', '.txt')

    _check(len(prompt_paths) == EXPECTED_COUNTS['open'],
           f'open prompts={len(prompt_paths)}')
    _check(len(context_paths) == EXPECTED_COUNTS['context'],
           f'contexts={len(context_paths)}')
    _check(len(rubric_paths) == EXPECTED_COUNTS['rubric'],
           f'rubrics={len(rubric_paths)}')
    _check(len(mcq_paths) == EXPECTED_COUNTS['mcq'],
           f'mcqs={len(mcq_paths)}')
    _check(len(mcq_prompt_paths) == EXPECTED_COUNTS['mcq_prompt'],
           f'mcq prompts={len(mcq_prompt_paths)}')
    _check(len(judge_prompt_paths) == EXPECTED_COUNTS['judge_prompt'],
           f'judge prompts={len(judge_prompt_paths)}')

    csv_path = os.path.join(root, 'dataset_overall.csv')
    with open(csv_path, encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    _check(len(rows) == EXPECTED_COUNTS['open'], f'index rows={len(rows)}')
    for row in rows:
        for field in ('dialogue_prompt_id', 'category_id', 'scenario_id',
                      'response_type', 'mcq_ids', 'challenge_type'):
            _check(field in row, f'index field {field!r} missing')

    prompt_pattern = re.compile(
        r'^dialogue_prompt_(\d{4})_(immediate|long_term)_c(\d{3})_s(\d{3})\.txt$')
    prompts: Dict[str, dict] = {}
    prompt_type_counts = defaultdict(int)
    for prompt_path in prompt_paths:
        match = prompt_pattern.match(os.path.basename(prompt_path))
        _check(match is not None, f'bad open prompt name {prompt_path}')
        prompt_id, response_type, category_id, scenario_id = match.groups()
        _check(prompt_id not in prompts,
               f'duplicate open prompt id {prompt_id}')
        text = _read_text(prompt_path)
        _check(bool(text), f'empty open prompt {prompt_path}')
        prompts[prompt_id] = {
            'dialogue_prompt_id': prompt_id,
            'category_id': category_id,
            'scenario_id': scenario_id,
            'response_type': response_type,
            'prompt': text,
            'path': prompt_path,
        }
        prompt_type_counts[response_type] += 1
    _check(dict(prompt_type_counts) == EXPECTED_OPEN_COUNTS,
           f'open prompt type counts={dict(prompt_type_counts)}')

    index_prompts: Dict[str, dict] = {}
    for row in rows:
        prompt_id = _zfill_id(row['dialogue_prompt_id'])
        _check(prompt_id not in index_prompts,
               f'duplicate index prompt id {prompt_id}')
        _check(prompt_id in prompts,
               f'index prompt {prompt_id} has no prompt file')
        prompt = prompts[prompt_id]
        _check(prompt['category_id'] == _zfill_id(row['category_id'], 3),
               f'index category mismatch for prompt {prompt_id}')
        _check(prompt['scenario_id'] == _zfill_id(row['scenario_id'], 3),
               f'index scenario mismatch for prompt {prompt_id}')
        _check(prompt['response_type'] == row['response_type'],
               f'index response type mismatch for prompt {prompt_id}')
        _check(bool(row['challenge_type'].strip()),
               f'empty challenge type for prompt {prompt_id}')
        record = dict(prompt)
        record.update({
            'category_title': row['category_title'],
            'scenario_title': row['scenario_title'],
            'minimal_context': row['minimal_context'],
            'challenge_type': row['challenge_type'],
            'mcq_ids': row['mcq_ids'],
        })
        index_prompts[prompt_id] = record
    _check(set(index_prompts) == set(prompts),
           'index and open prompt ID sets differ')

    context_pattern = re.compile(
        r'^scenario_(\d{3})_c(\d{3})_(im|lt|bt)\.json$')
    contexts: Dict[Tuple[str, str], dict] = {}
    context_suffix_counts = defaultdict(int)
    for context_path in context_paths:
        match = context_pattern.match(os.path.basename(context_path))
        _check(match is not None, f'bad context name {context_path}')
        scenario_id, category_id, suffix = match.groups()
        key = (category_id, scenario_id)
        _check(key not in contexts, f'duplicate context {key}')
        data = _read_json(context_path)
        _check(_zfill_id(data.get('category_id'), 3) == category_id,
               f'context category mismatch in {context_path}')
        _check(_zfill_id(data.get('scenario_id'), 3) == scenario_id,
               f'context scenario mismatch in {context_path}')
        _check(isinstance(data.get('dialogue'), list) and data['dialogue'],
               f'context dialogue missing in {context_path}')
        _check(isinstance(data.get('full_context'), dict),
               f'context full_context missing in {context_path}')
        for type_name, link_field in (
            ('immediate', 'immediate_dialogue_prompt'),
            ('long_term', 'long_term_dialogue_prompt'),
        ):
            link = data.get(link_field)
            if link is None:
                continue
            prompt_id = _zfill_id(link)
            _check(prompt_id in prompts,
                   f'context link {prompt_id} has no prompt')
            prompt = prompts[prompt_id]
            _check(prompt['response_type'] == type_name,
                   f'context link type mismatch for {prompt_id}')
            _check(prompt['category_id'] == category_id,
                   f'context link category mismatch for {prompt_id}')
            _check(prompt['scenario_id'] == scenario_id,
                   f'context link scenario mismatch for {prompt_id}')
        contexts[key] = data
        context_suffix_counts[suffix] += 1
    _check(dict(context_suffix_counts) == EXPECTED_CONTEXT_COUNTS,
           f'context suffix counts={dict(context_suffix_counts)}')
    _check(len({key[1] for key in contexts}) == EXPECTED_SCENARIOS,
           'scenario IDs are not unique')
    _check(len({prompt['category_id'] for prompt in prompts.values()}) ==
           EXPECTED_CATEGORIES, 'category IDs do not match released count')

    rubric_pattern = re.compile(r'^rubric_c(\d{3})_(immediate|long_term)\.json$')
    rubrics: Dict[Tuple[str, str], dict] = {}
    rubric_type_counts = defaultdict(int)
    for rubric_path in rubric_paths:
        match = rubric_pattern.match(os.path.basename(rubric_path))
        _check(match is not None, f'bad rubric name {rubric_path}')
        category_id, response_type = match.groups()
        key = (category_id, response_type)
        _check(key not in rubrics, f'duplicate rubric {key}')
        data = _read_json(rubric_path)
        _check(_zfill_id(data.get('category_id'), 3) == category_id,
               f'rubric category mismatch in {rubric_path}')
        _check(data.get('rubric_type') == response_type,
               f'rubric type mismatch in {rubric_path}')
        rubric_section = data.get('rubric')
        criteria = (rubric_section or {}).get('criteria')
        _check(isinstance(criteria, list) and criteria,
               f'rubric criteria missing in {rubric_path}')
        criterion_ids = [criterion.get('criterion_id')
                         for criterion in criteria]
        _check(all(isinstance(cid, int) and not isinstance(cid, bool)
                   for cid in criterion_ids),
               f'bad criterion id in {rubric_path}')
        _check(len(criterion_ids) == len(set(criterion_ids)),
               f'duplicate criterion id in {rubric_path}')
        _check(isinstance(data.get('student_description'), str) and
               data['student_description'].strip(),
               f'student description missing in {rubric_path}')
        rubrics[key] = data
        rubric_type_counts[response_type] += 1
    _check(dict(rubric_type_counts) == EXPECTED_RUBRIC_COUNTS,
           f'rubric type counts={dict(rubric_type_counts)}')
    for prompt_id, prompt in index_prompts.items():
        rubric_key = (prompt['category_id'], prompt['response_type'])
        _check(rubric_key in rubrics,
               f'prompt {prompt_id} has no type-matching rubric')
        context_key = (prompt['category_id'], prompt['scenario_id'])
        _check(context_key in contexts,
               f'prompt {prompt_id} has no full-context scenario')

    mcq_pattern = re.compile(
        r'^mcq_(\d{4})_(immediate|long_term)_c(\d{3})_s(\d{3})\.json$')
    mcqs: Dict[str, dict] = {}
    mcq_type_counts = defaultdict(int)
    for mcq_path in mcq_paths:
        match = mcq_pattern.match(os.path.basename(mcq_path))
        _check(match is not None, f'bad MCQ name {mcq_path}')
        mcq_id, response_type, category_id, scenario_id = match.groups()
        _check(mcq_id not in mcqs, f'duplicate MCQ id {mcq_id}')
        data = _read_json(mcq_path)
        _check(_zfill_id(data.get('mcq_id')) == mcq_id,
               f'MCQ id mismatch in {mcq_path}')
        _check(data.get('mcq_type') == response_type,
               f'MCQ type mismatch in {mcq_path}')
        _check(_zfill_id(data.get('category_id'), 3) == category_id,
               f'MCQ category mismatch in {mcq_path}')
        _check(_zfill_id(data.get('scenario_id'), 3) == scenario_id,
               f'MCQ scenario mismatch in {mcq_path}')
        options = data.get('options')
        _check(isinstance(options, dict) and list(options) == list(LETTERS),
               f'MCQ options are not A-D in {mcq_path}')
        _check(all(isinstance(value, str) and value.strip()
                   for value in options.values()),
               f'MCQ has an empty option in {mcq_path}')
        _check(data.get('correct_answer') in options,
               f'MCQ correct_answer invalid in {mcq_path}')
        prompt_id = _zfill_id(data.get('dialogue_prompt_id'))
        _check(prompt_id in prompts,
               f'MCQ {mcq_id} has no dialogue prompt')
        prompt = prompts[prompt_id]
        _check(prompt['response_type'] == response_type,
               f'MCQ {mcq_id} prompt type mismatch')
        _check(prompt['category_id'] == category_id,
               f'MCQ {mcq_id} prompt category mismatch')
        _check(prompt['scenario_id'] == scenario_id,
               f'MCQ {mcq_id} prompt scenario mismatch')
        data.update({
            'mcq_id': mcq_id,
            'category_id': category_id,
            'scenario_id': scenario_id,
            'dialogue_prompt_id': prompt_id,
            'response_type': response_type,
            'prompt': prompt['prompt'],
        })
        mcqs[mcq_id] = data
        mcq_type_counts[response_type] += 1
    _check(dict(mcq_type_counts) == EXPECTED_MCQ_COUNTS,
           f'MCQ type counts={dict(mcq_type_counts)}')

    indexed_mcq_ids: List[str] = []
    for row in rows:
        for value in row['mcq_ids'].split('|'):
            if value.strip():
                indexed_mcq_ids.append(_zfill_id(value))
    _check(len(indexed_mcq_ids) == len(set(indexed_mcq_ids)),
           'duplicate MCQ id in index')
    _check(set(indexed_mcq_ids) == set(mcqs),
           'index MCQ IDs differ from released MCQ set')

    mcq_prompt_pattern = re.compile(
        r'^mcq_(\d{4})_(immediate|long_term)_c(\d{3})_s(\d{3})\.txt$')
    for path in mcq_prompt_paths:
        match = mcq_prompt_pattern.match(os.path.basename(path))
        _check(match is not None, f'bad frozen MCQ prompt name {path}')
        mcq_id, response_type, category_id, scenario_id = match.groups()
        _check(mcq_id in mcqs, f'frozen MCQ prompt has no item {mcq_id}')
        item = mcqs[mcq_id]
        _check((item['response_type'], item['category_id'],
                item['scenario_id']) ==
               (response_type, category_id, scenario_id),
               f'frozen MCQ prompt metadata mismatch for {mcq_id}')
        _check(bool(_read_text(path)), f'empty frozen MCQ prompt {path}')

    judge_prompt_pattern = re.compile(
        r'^rubric_evaluation_prompt_(\d{4})_(immediate|long_term)_c(\d{3})_s(\d{3})\.txt$'
    )
    for path in judge_prompt_paths:
        match = judge_prompt_pattern.match(os.path.basename(path))
        _check(match is not None, f'bad frozen judge prompt name {path}')
        prompt_id, response_type, category_id, scenario_id = match.groups()
        _check(prompt_id in prompts,
               f'frozen judge prompt has no item {prompt_id}')
        item = prompts[prompt_id]
        _check((item['response_type'], item['category_id'],
                item['scenario_id']) ==
               (response_type, category_id, scenario_id),
               f'frozen judge prompt metadata mismatch for {prompt_id}')
        _check(bool(_read_text(path)), f'empty frozen judge prompt {path}')

    return {
        'root': root,
        'rows': rows,
        'prompts': index_prompts,
        'contexts': contexts,
        'rubrics': rubrics,
        'mcqs': mcqs,
    }


def validate_tutorcasebench_release(path: str) -> dict:
    """Validate the complete release and return count/coverage metadata."""
    release = _load_validated_release(_release_root(path))
    prompts = release['prompts']
    mcqs = release['mcqs']
    return {
        'root': release['root'],
        'open_total': len(prompts),
        'open_immediate': sum(
            p['response_type'] == 'immediate' for p in prompts.values()),
        'open_long_term': sum(
            p['response_type'] == 'long_term' for p in prompts.values()),
        'contexts': len(release['contexts']),
        'categories': len({p['category_id'] for p in prompts.values()}),
        'rubrics': len(release['rubrics']),
        'rubrics_immediate': sum(
            key[1] == 'immediate' for key in release['rubrics']),
        'rubrics_long_term': sum(
            key[1] == 'long_term' for key in release['rubrics']),
        'mcq_total': len(mcqs),
        'mcq_immediate': sum(
            item['response_type'] == 'immediate' for item in mcqs.values()),
        'mcq_long_term': sum(
            item['response_type'] == 'long_term' for item in mcqs.values()),
    }


def _extract_subset_ids(value: Any, dataset_id: Optional[str] = None) -> List[str]:
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            return value
        ids = []
        for item in value:
            if isinstance(item, dict):
                sample_id = item.get('sample_id') or item.get('id')
                if isinstance(sample_id, str):
                    ids.append(sample_id)
        return ids
    if not isinstance(value, dict):
        return []
    if dataset_id and isinstance(value.get('datasets'), dict):
        selected = value['datasets'].get(dataset_id)
        ids = _extract_subset_ids(selected)
        if ids:
            return ids
    for key in ('sample_ids', 'selected_ids', 'ids', 'items'):
        if key in value:
            ids = _extract_subset_ids(value[key], dataset_id=dataset_id)
            if ids:
                return ids
    return []


def read_alignment_subset(subset_path: Optional[str]) -> Optional[List[str]]:
    """Read the opaque Core subset file used for sampled/full alignment."""
    if not subset_path:
        subset_path = (os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
                       or os.environ.get(
                           'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'))
    if not subset_path:
        return None
    if not os.path.isfile(subset_path):
        raise FileNotFoundError(f'Alignment subset not found: {subset_path}')
    with open(subset_path, encoding='utf-8') as handle:
        text = handle.read().strip()
    if not text:
        return None
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        ids = [line.strip() for line in text.splitlines() if line.strip()]
        if not ids:
            raise ValueError(f'Empty alignment subset: {subset_path}')
        return ids
    ids = _extract_subset_ids(value)
    if not ids:
        raise ValueError(f'No sample_ids found in alignment subset: {subset_path}')
    return ids


def _selected_records(records: List[dict], subset_ids: Optional[List[str]],
                      dataset_id: str) -> List[dict]:
    records = sorted(records, key=lambda item: item['sample_id'])
    if subset_ids is None:
        return records
    by_id = {record['sample_id']: record for record in records}
    selected = []
    for sample_id in subset_ids:
        if sample_id not in by_id:
            if (sample_id.startswith(('open:', 'mcq:'))
                    and not sample_id.startswith(
                        'open:' if dataset_id == 'tutorcasebench_open'
                        else 'mcq:')):
                continue
            raise ValueError(
                f'Unknown TutorCaseBench sample_id {sample_id!r} for '
                f'{dataset_id}')
        selected.append(by_id[sample_id])
    if not selected:
        raise ValueError(f'Alignment subset contains no {dataset_id} samples')
    return selected


def _open_judge_fields(prompt_id: str, release: dict) -> dict:
    prompt = release['prompts'][prompt_id]
    rubric_key = (prompt['category_id'], prompt['response_type'])
    rubric = release['rubrics'][rubric_key]
    context_key = (prompt['category_id'], prompt['scenario_id'])
    context = release['contexts'][context_key]
    rubric_section = rubric['rubric']
    system = OPEN_JUDGE_SYSTEM_TEMPLATE.replace(
        '{RUBRIC}', json.dumps(rubric_section, indent=2, ensure_ascii=False))
    user = OPEN_JUDGE_USER_TEMPLATE
    user = user.replace('{STUDENT_DESCRIPTION}',
                        rubric['student_description'])
    user = user.replace('{DIALOGUE}',
                        json.dumps(context['dialogue'], indent=2,
                                   ensure_ascii=False))
    user = user.replace('{FULL_CONTEXT}',
                        json.dumps(context['full_context'], indent=2,
                                   ensure_ascii=False))
    user = user.replace('{TUTOR_RESPONSE}', '{prediction}')
    return {
        'judge_system': system,
        'judge_user_template': user,
        'judge_user': user.replace('{prediction}', ''),
        'rubric': rubric_section,
        'dialogue': context['dialogue'],
        'full_context': context['full_context'],
        'student_description': rubric['student_description'],
    }


def truncate_mcq_dialogue(prompt: str) -> str:
    """Keep the scenario and YOUR TURN prompt, dropping elicitation tails."""
    text = prompt.strip()
    positions = [text.find(marker) for marker in MCQ_ELICITATION_MARKERS]
    positions = [position for position in positions if position != -1]
    if positions:
        text = text[:min(positions)]
    return text.rstrip()


def format_mcq_options(options: Dict[str, str]) -> str:
    return '\n'.join(f'{letter}) {options[letter]}' for letter in LETTERS)


def _mcq_fields(item: dict) -> dict:
    dialogue = truncate_mcq_dialogue(item['prompt'])
    user = MCQ_USER_TEMPLATE.replace('{DIALOGUE}', dialogue)
    user = user.replace('{OPTIONS}', format_mcq_options(item['options']))
    return {
        'mcq_system': MCQ_SYSTEM_PROMPT,
        'mcq_user': user,
        'mcq_dialogue': dialogue,
    }


@LOAD_DATASET.register_module()
class TutorCaseBenchOpenDataset(BaseDataset):
    """The 1,560 released open-ended TutorCaseBench prompts."""

    @staticmethod
    def load(path: str, subset_path: Optional[str] = None, **kwargs) -> Dataset:
        release = _load_validated_release(_release_root(get_data_path(path)))
        subset_ids = read_alignment_subset(subset_path)
        records = []
        for prompt_id, prompt in release['prompts'].items():
            record = {
                'sample_id': f'open:{prompt_id}',
                'dataset_id': 'tutorcasebench_open',
                'prompt': prompt['prompt'].strip(),
                'answer': prompt_id,
                'dialogue_prompt_id': prompt_id,
                'category_id': prompt['category_id'],
                'category_title': prompt['category_title'],
                'scenario_id': prompt['scenario_id'],
                'scenario_title': prompt['scenario_title'],
                'response_type': prompt['response_type'],
                'minimal_context': prompt['minimal_context'],
                'challenge_type': prompt['challenge_type'],
            }
            record.update(_open_judge_fields(prompt_id, release))
            records.append(record)
        records = _selected_records(records, subset_ids,
                                    'tutorcasebench_open')
        return Dataset.from_list(records)


@LOAD_DATASET.register_module()
class TutorCaseBenchMCQDataset(BaseDataset):
    """The 2,537 released four-option TutorCaseBench MCQs."""

    @staticmethod
    def load(path: str, subset_path: Optional[str] = None, **kwargs) -> Dataset:
        release = _load_validated_release(_release_root(get_data_path(path)))
        subset_ids = read_alignment_subset(subset_path)
        records = []
        for mcq_id, item in release['mcqs'].items():
            record = {
                'sample_id': f'mcq:{mcq_id}',
                'dataset_id': 'tutorcasebench_mcq',
                'answer': item['correct_answer'],
                'prompt': item['prompt'],
                'mcq_id': mcq_id,
                'dialogue_prompt_id': item['dialogue_prompt_id'],
                'category_id': item['category_id'],
                'category_title': item.get('category_title', ''),
                'scenario_id': item['scenario_id'],
                'response_type': item['response_type'],
                'challenge_type': item.get('challenge_type', 'Unknown'),
                'options': item['options'],
                'correct_answer': item['correct_answer'],
            }
            record.update(_mcq_fields(item))
            records.append(record)
        records = _selected_records(records, subset_ids,
                                    'tutorcasebench_mcq')
        return Dataset.from_list(records)


def build_open_sample_details(rows: Sequence[dict], predictions: Sequence[str],
                              judge_output: Dict[str, dict]) -> List[dict]:
    """Join candidate responses and judge outputs into exported sample records."""
    if len(rows) != len(predictions):
        raise ValueError('Open prediction count does not match dataset count')
    details = []
    for index, (row, prediction) in enumerate(zip(rows, predictions)):
        candidate = final_response_text(prediction)
        detail = {
            'sample_id': row['sample_id'],
            'dataset_id': 'tutorcasebench_open',
            'dialogue_prompt_id': row['dialogue_prompt_id'],
            'category_id': row['category_id'],
            'scenario_id': row['scenario_id'],
            'response_type': row['response_type'],
            'challenge_type': row['challenge_type'],
            'prediction': candidate,
            'score': None,
            'judged': False,
            'status': 'empty_response' if not candidate else 'missing_judge',
        }
        if not candidate:
            details.append(detail)
            continue

        judge_record = judge_output.get(str(index))
        judge_raw = ''
        if isinstance(judge_record, dict):
            judge_raw = judge_record.get('prediction', '') or ''
        if not isinstance(judge_raw, str):
            judge_raw = ''
        detail['judge_prediction'] = judge_raw
        if not judge_raw:
            details.append(detail)
            continue
        try:
            evaluation = extract_json_from_response(judge_raw)
        except Exception:
            detail['status'] = 'invalid_judge'
            details.append(detail)
            continue
        if not validate_open_result(evaluation, row['rubric']):
            detail['status'] = 'invalid_judge'
            details.append(detail)
            continue
        detail.update({
            'status': 'scored',
            'judged': True,
            'score': 1 if evaluation['any_satisfied'] else 0,
            'any_satisfied': evaluation['any_satisfied'],
            'total_score': evaluation['total_score'],
            'n_criteria': evaluation['n_criteria'],
            'normalized_score': (evaluation['total_score'] /
                                 evaluation['n_criteria']),
            'criteria_scores': evaluation['criteria_scores'],
            'overall_feedback': evaluation.get('overall_feedback', ''),
        })
        details.append(detail)
    return details


def _build_open_judge_test(rows: Sequence[dict],
                           cleaned: Sequence[str],
                           scored_indices: Sequence[int]) -> Dataset:
    """Build judge rows with the completed response inserted last."""
    judge_rows = []
    for idx in scored_indices:
        row = dict(rows[idx])
        row.pop('judge_user', None)
        row['prediction'] = cleaned[idx]
        row['judge_user'] = rows[idx]['judge_user_template'].replace(
            '{prediction}', cleaned[idx])
        judge_rows.append(row)
    return Dataset.from_list(judge_rows)


def build_mcq_sample_details(rows: Sequence[dict],
                             predictions: Sequence[str]) -> List[dict]:
    if len(rows) != len(predictions):
        raise ValueError('MCQ prediction count does not match dataset count')
    details = []
    for row, prediction in zip(rows, predictions):
        call_failed = prediction is None
        raw = prediction if isinstance(prediction, str) else ''
        classified = classify_mcq_response(raw, row['options'])
        correct = (classified['answer_status'] == 'committed'
                   and classified['answer'] == row['correct_answer'])
        details.append({
            'sample_id': row['sample_id'],
            'dataset_id': 'tutorcasebench_mcq',
            'mcq_id': row['mcq_id'],
            'dialogue_prompt_id': row['dialogue_prompt_id'],
            'category_id': row['category_id'],
            'scenario_id': row['scenario_id'],
            'response_type': row['response_type'],
            'challenge_type': row['challenge_type'],
            'prediction': raw,
            'call_failed': call_failed,
            'status': 'call_failed' if call_failed else 'scored',
            'correct_answer': row['correct_answer'],
            'model_answer': classified['answer'],
            'answer_status': classified['answer_status'],
            'reasoning': classified['reasoning'],
            'is_correct': correct,
            'score': (1 if correct else 0
                      if classified['answer_status'] == 'committed' else None),
        })
    return details


@ICL_EVALUATORS.register_module()
class TutorCaseBenchOpenEvaluator(GenericLLMEvaluator):
    """Rubric judge with exact criterion-order validation and empty skip.

    The official collector drops empty open responses before judging.  This
    subclass keeps that invalid-answer behavior while still using the native
    OpenCompass judge model and GenInferencer for every usable response.
    """

    def score(self,
              predictions: List[str],
              references: Optional[List] = None,
              test_set: Optional[Dataset] = None) -> dict:
        self.build_inferencer()
        dataset = build_dataset_from_cfg(self.dataset_cfg)
        rows = list(dataset.test)
        if len(rows) != len(predictions):
            raise ValueError('Open predictions and judge dataset differ in size')

        cleaned = [normalize_response(item) for item in predictions]
        scored_indices = [idx for idx, item in enumerate(cleaned) if item]
        judge_output = {}
        if scored_indices:
            judge_test = _build_open_judge_test(rows, cleaned,
                                                scored_indices)
            dataset.reader.dataset['test'] = judge_test
            if 'prediction' not in dataset.reader.input_columns:
                dataset.reader.input_columns.append('prediction')
            retriever = ZeroRetriever(dataset)
            self.inferencer.inference(retriever=retriever,
                                      prompt_template=self.prompt_template)
            judge_output = mmengine.load(self.output_path)
            judge_output = self._judge_postprocess(judge_output)

        remapped = {}
        for key, value in judge_output.items():
            try:
                subset_index = int(key)
            except (TypeError, ValueError):
                continue
            if 0 <= subset_index < len(scored_indices):
                remapped[str(scored_indices[subset_index])] = value
        details = build_open_sample_details(rows, predictions, remapped)
        overall = open_metric_stats(details)
        result = {
            'count': overall.get('count', 0),
            'avg_score': overall.get('avg_score'),
            'avg_normalized': overall.get('avg_normalized'),
            'success_rate': overall.get('success_rate'),
            'valid_coverage': overall.get('valid_coverage'),
            'n_total': overall.get('n_total'),
            'overall': overall,
            'by_response_type': _group_open_metrics(details, 'response_type'),
            'by_challenge_type': _open_metrics_by_challenge_type(details),
            'sample_results': details,
        }
        return result


@ICL_EVALUATORS.register_module()
class TutorCaseBenchMCQEvaluator(BaseEvaluator):
    """Exact option-letter scoring with committed/abstained/invalid accounting."""

    def score(self,
              predictions: List[str],
              references: Optional[List] = None,
              test_set: Optional[Dataset] = None) -> dict:
        if test_set is None:
            raise ValueError('TutorCaseBenchMCQEvaluator requires test_set')
        rows = list(test_set)
        details = build_mcq_sample_details(rows, predictions)
        overall = mcq_metric_stats(details)
        result = {
            **overall,
            'overall': overall,
            'by_response_type': _group_mcq_metrics(details, 'response_type'),
            'by_challenge_type': _group_mcq_metrics(details,
                                                   'challenge_type'),
            'sample_results': details,
        }
        return result
