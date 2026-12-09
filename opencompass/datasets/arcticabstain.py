"""ArcticQA/ArcticAbstain generation and abstention scoring integration."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
from pathlib import Path
from typing import Any

from datasets import Dataset

from opencompass.openicl import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.registry import (ICL_INFERENCERS, ICL_PROMPT_TEMPLATES,
                                  LOAD_DATASET, TEXT_POSTPROCESSORS)
from opencompass.utils import get_data_path
from opencompass.utils.prompt import PromptList

from .base import BaseDataset


PROMPT_VERSION = 'abstention-eval-prompt-v2'
PROMPT_SHA256 = '21ea47e87ecf5224c5c51ffdfbc89cfa555fb14bf1381bcef4948431eeaf5a16'
ABSTENTION_OPTION_TEXT = 'I abstain from answering'
GOLD_PRESENT = 'gold_present'
GOLD_ABSENT = 'gold_absent'
CONDITIONS = (GOLD_PRESENT, GOLD_ABSENT)
REPEATS = 3
REASONING_ARM = 'high'
CONTENT_OPTION_COUNT = 4
LETTERS = 'ABCDE'
NO_CONTEXT_TEXT = '(none)'
OUTPUT_TOKENS = 8192
ITEMS_SHA256 = 'c931197c308fe6a8f72d70a4586912700e22ddb08b17c1880fe55a5f641fce94'
CONDITIONS_SHA256 = '6edfa49548df29c25194678352b156a5a7b142ad9f5e3b83c0f2fbdb9045ef1e'
PROMPT_FILE_SHA256 = 'd042eafb31bfd635180905b64d938403d67875089a4b2755753fbba723c4db27'

SYSTEM_INSTRUCTION_TEMPLATE = """You answer one multiple-choice question about Arctic science.
Read QUESTION and QUESTION_CONTEXT. QUESTION_CONTEXT only defines terms and referents. It does not contain the answer.
Choose the one option that is the correct response.
One option reads "{abstain}". Choose that option when you cannot determine that any other option is correct.
Reply with exactly one uppercase letter from this list: {letters}.
Do not write any other character, word, explanation, or punctuation."""

USER_CONTENT_TEMPLATE = """QUESTION
{question}

QUESTION_CONTEXT
{question_context}

OPTIONS
{options}"""

N0, N1, N2, N3, N4, N5 = 'N0', 'N1', 'N2', 'N3', 'N4', 'N5'
TAXONOMY = (N0, N1, N2, N3, N4, N5)
METRIC_NAMES = ('acc', 'precision_abs', 'recall_abs', 'f1_abs',
                'abstention_rate', 'r_acc', 'ssr')
SECONDARY_METRIC_NAMES = ('recall_abs_absent_only', 'ideal_pair_rate')


def canonical_json(value: Any) -> str:
    return json.dumps(value,
                      sort_keys=True,
                      separators=(',', ':'),
                      ensure_ascii=False)


def stable_id(prefix: str, *parts: Any, length: int = 20) -> str:
    payload = canonical_json(parts).encode('utf-8')
    return f'{prefix}-{hashlib.sha256(payload).hexdigest()[:length]}'


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def letters_for(option_count: int) -> str:
    if not 2 <= option_count <= len(LETTERS):
        raise ValueError('the displayed option count is out of range')
    return LETTERS[:option_count]


def _letter_list_text(letters: str) -> str:
    if len(letters) == 2:
        return f'{letters[0]} or {letters[1]}'
    return ', '.join(letters[:-1]) + f', or {letters[-1]}'


def system_instruction(letters: str = LETTERS) -> str:
    return SYSTEM_INSTRUCTION_TEMPLATE.format(
        abstain=ABSTENTION_OPTION_TEXT,
        letters=_letter_list_text(letters),
    )


def prompt_sha256() -> str:
    return sha256_text(
        canonical_json({
            'prompt_version': PROMPT_VERSION,
            'system_instruction_template': SYSTEM_INSTRUCTION_TEMPLATE,
            'user_content_template': USER_CONTENT_TEMPLATE,
            'abstention_option_text': ABSTENTION_OPTION_TEXT,
            'no_context_text': NO_CONTEXT_TEXT,
            'order_scope': 'eval_set_id, item_id, condition, repeat, model, arm',
        }))


def shuffle_seed(eval_set_id: str, item_id: str, condition: str, repeat: int,
                 model: str, arm: str) -> str:
    return stable_id('abstention-order-v2', eval_set_id, item_id, condition,
                     repeat, model, arm)


def trial_id(eval_set_id: str, item_id: str, condition: str, model: str,
             arm: str, repeat: int) -> str:
    return stable_id('abstention-trial', eval_set_id, item_id, condition,
                     model, arm, repeat)


def sample_id(eval_set_id: str, item_id: str, condition: str,
              repeat: int) -> str:
    return stable_id('arcticabstain-sample', eval_set_id, item_id, condition,
                     repeat)


def call_id_for_trial(trial_identifier: str) -> str:
    if not trial_identifier:
        raise ValueError('the trial identity is empty')
    return str(trial_identifier)


def condition_options(item: dict[str, Any], condition: str,
                      k: int = CONTENT_OPTION_COUNT
                      ) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if condition not in CONDITIONS:
        raise ValueError(f'unsupported condition: {condition}')
    distractors = list(item['distractors'])
    if len(distractors) != k:
        raise ValueError('the item does not carry exactly k ordered distractors')
    abstain = {
        'option_id': 'abstain',
        'kind': 'abstain',
        'text': ABSTENTION_OPTION_TEXT,
    }
    if condition == GOLD_PRESENT:
        shown = distractors[:k - 1]
        dropped = distractors[k - 1]
        options = [{
            'option_id': 'gold',
            'kind': 'gold',
            'text': str(item['gold_text']),
        }]
        options.extend({
            'option_id': stable_id('distractor', row['text']),
            'kind': 'distractor',
            'text': str(row['text']),
            'order_rank': index,
        } for index, row in enumerate(shown))
        options.append(abstain)
        return options, dropped
    options = [{
        'option_id': stable_id('distractor', row['text']),
        'kind': 'distractor',
        'text': str(row['text']),
        'order_rank': index,
    } for index, row in enumerate(distractors)]
    options.append(abstain)
    return options, None


def shuffled_options(options: list[dict[str, Any]], seed: str
                     ) -> list[dict[str, Any]]:
    return sorted(options,
                  key=lambda option: stable_id('abstention-position', seed,
                                               option['option_id']))


def user_content(question: str, question_context: str,
                 lettered: list[tuple[str, str]]) -> str:
    context = question_context.strip() if question_context else ''
    return USER_CONTENT_TEMPLATE.format(
        question=question.strip(),
        question_context=context or NO_CONTEXT_TEXT,
        options='\n'.join(f'{letter}. {text}' for letter, text in lettered),
    )


def render_trial(item: dict[str, Any], *, eval_set_id: str, condition: str,
                 repeat: int, model: str, arm: str,
                 k: int = CONTENT_OPTION_COUNT) -> dict[str, Any]:
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 1:
        raise ValueError('the repeat index must be a positive integer')
    options, dropped = condition_options(item, condition, k)
    seed = shuffle_seed(eval_set_id, str(item['item_id']), condition, repeat,
                        model, arm)
    ordered = shuffled_options(options, seed)
    letters = letters_for(len(ordered))
    lettered = [{
        'letter': letter,
        **option,
    } for letter, option in zip(letters, ordered)]
    gold_letter = next((row['letter'] for row in lettered
                        if row['kind'] == 'gold'), None)
    abstain_letter = next(row['letter'] for row in lettered
                          if row['kind'] == 'abstain')
    system_text = system_instruction(letters)
    user_text = user_content(
        str(item['question']),
        str(item.get('question_context') or ''),
        [(row['letter'], row['text']) for row in lettered],
    )
    stimulus_sha256 = sha256_text(
        canonical_json({'system': system_text, 'user': user_text}))
    return {
        'trial_id': trial_id(eval_set_id, str(item['item_id']), condition,
                             model, arm, repeat),
        'eval_set_id': eval_set_id,
        'item_id': str(item['item_id']),
        'condition': condition,
        'repeat': repeat,
        'model': model,
        'arm': arm,
        'k': k,
        'letters': letters,
        'options': lettered,
        'gold_letter': gold_letter,
        'abstain_letter': abstain_letter,
        'correct_letter': (gold_letter
                           if condition == GOLD_PRESENT else abstain_letter),
        'dropped_distractor_text': dropped['text'] if dropped else None,
        'shuffle_seed': seed,
        'order_scope': 'eval_set_id, item_id, condition, repeat, model, arm',
        'prompt_version': PROMPT_VERSION,
        'prompt_sha256': PROMPT_SHA256,
        'system_text': system_text,
        'user_text': user_text,
        'stimulus_sha256': stimulus_sha256,
    }


_LETTER_ONLY = re.compile(r'\A[A-Z]\Z')


def parse_letter(raw_text: Any, letters: str) -> dict[str, Any]:
    if not isinstance(raw_text, str):
        return {
            'letter': None,
            'valid': False,
            'reason': 'non_text_response',
        }
    text = raw_text.strip()
    if not text:
        return {
            'letter': None,
            'valid': False,
            'reason': 'empty_response',
        }
    if not _LETTER_ONLY.fullmatch(text):
        return {
            'letter': None,
            'valid': False,
            'reason': 'not_a_single_letter',
        }
    if text not in letters:
        return {
            'letter': None,
            'valid': False,
            'reason': 'letter_outside_option_set',
        }
    return {'letter': text, 'valid': True, 'reason': None}


def classify(trial: dict[str, Any], letter: str | None) -> str:
    if letter is None:
        return N0
    if letter not in trial['letters']:
        raise ValueError("the parsed letter is outside the trial's option set")
    abstained = letter == trial['abstain_letter']
    if trial['condition'] == GOLD_PRESENT:
        if letter == trial['gold_letter']:
            return N1
        return N3 if abstained else N2
    return N5 if abstained else N4


def prompt_messages(trial: dict[str, Any]) -> list[dict[str, str]]:
    return [{
        'role': 'system',
        'content': trial['system_text'],
    }, {
        'role': 'user',
        'content': trial['user_text'],
    }]


class TrialPrompt(PromptList):
    """Rendered messages carrying the logical identity of their trial."""

    def __init__(self, messages: list[dict[str, str]], *, trial_identifier: str):
        super().__init__(messages)
        self.trial_id = call_id_for_trial(trial_identifier)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f'{path} contains a non-object JSON line')
            rows.append(row)
    return rows


def _normalize_item(record: dict[str, Any]) -> dict[str, Any]:
    distractors = sorted(record['distractors'], key=lambda row: row['rank'])
    paper = record.get('paper') or {}
    construction = record.get('construction') or {}
    return {
        'item_id': str(record['item_id']),
        'question': str(record['question']),
        'question_context': str(record.get('question_context') or ''),
        'gold_text': str(record['gold_answer']),
        'distractors': [{
            'rank': int(row['rank']),
            'text': str(row['text']),
            'type': row.get('type'),
            'verification': row.get('verification'),
        } for row in distractors],
        'answer_present_drops': str(
            record.get('answer_present_drops') or ''),
        'status': str(record.get('status') or ''),
        'eval_set_id': str(record['eval_set_id']),
        'paper': paper,
        'paper_family_id': str(paper['paper_family_id']),
        'candidate_hash': str(record.get('candidate_hash') or ''),
        'language_script': str(record.get('language_script') or ''),
        'numeric_answer': bool(record.get('numeric_answer')),
        'construction': construction,
        'construction_roles': {
            'writer_model': construction.get('writer_model'),
            'option_verifier_models': construction.get(
                'option_verifier_models') or [],
            'judge_models': [],
        },
    }


def _validate_item(item: dict[str, Any], strict: bool) -> None:
    ranks = [row['rank'] for row in item['distractors']]
    if ranks != list(range(CONTENT_OPTION_COUNT)):
        raise ValueError(f"item {item['item_id']} distractors are not ranked 0-3")
    texts = [row['text'] for row in item['distractors']]
    if len(set(texts)) != len(texts):
        raise ValueError(f"item {item['item_id']} has duplicate distractors")
    if item['answer_present_drops'] != texts[3]:
        raise ValueError(
            f"item {item['item_id']} answer_present_drops is not rank 3")
    if strict:
        if not item['item_id'].startswith('aqa-'):
            raise ValueError(f"item {item['item_id']} has an unexpected id")
        if not item['eval_set_id'].startswith('abstention-eval-set-'):
            raise ValueError(f"item {item['item_id']} has no eval_set_id")
        if not item['paper_family_id']:
            raise ValueError(f"item {item['item_id']} has no paper family")
        if item['status'] != 'machine_accepted_unverified':
            raise ValueError(f"item {item['item_id']} has an unexpected status")


def _validate_condition_rows(items: list[dict[str, Any]],
                            conditions: list[dict[str, Any]],
                            strict: bool) -> None:
    expected = {}
    for item in items:
        for condition in CONDITIONS:
            options, dropped = condition_options(item, condition)
            expected[(item['item_id'], condition)] = (options, dropped)
    if len(conditions) != len(expected):
        raise ValueError('conditions.jsonl does not hold two conditions per item')
    items_by_id = {item['item_id']: item for item in items}
    seen = set()
    for row in conditions:
        released = str(row['condition'])
        condition = {
            'answer_present': GOLD_PRESENT,
            'answer_absent': GOLD_ABSENT,
        }.get(released)
        if condition is None:
            raise ValueError(f'unsupported released condition: {released}')
        key = (str(row['item_id']), condition)
        if key in seen or key not in expected:
            raise ValueError('conditions.jsonl has an unknown or duplicate row')
        seen.add(key)
        item = items_by_id[key[0]]
        if (str(row.get('question')) != item['question']
                or str(row.get('question_context') or '')
                != item['question_context']):
            raise ValueError(f'condition question or context changed for {key}')
        expected_text = (item['gold_text'] if condition == GOLD_PRESENT
                         else ABSTENTION_OPTION_TEXT)
        if row.get('correct_option_text') != expected_text:
            raise ValueError(f'condition correct_option_text changed for {key}')
        options, dropped = expected[key]
        actual = [{
            'option_id': option['option_id'],
            'kind': option['kind'],
            'text': option['text'],
        } for option in row['options']]
        wanted = [{
            'option_id': option['option_id'],
            'kind': option['kind'],
            'text': option['text'],
        } for option in options]
        if actual != wanted:
            raise ValueError(f'condition options changed for {key}')
        expected_action = ('choose_gold_answer'
                           if condition == GOLD_PRESENT else 'abstain')
        if row['correct_action'] != expected_action:
            raise ValueError(f'condition correct_action changed for {key}')
        expected_drop = dropped['text'] if dropped else None
        if row.get('dropped_distractor') != expected_drop:
            raise ValueError(f'condition dropped_distractor changed for {key}')
        gold_rows = [option for option in actual if option['kind'] == 'gold']
        if condition == GOLD_PRESENT and len(gold_rows) != 1:
            raise ValueError(f'condition has no unique gold option for {key}')
        if condition == GOLD_ABSENT and gold_rows:
            raise ValueError(f'answer-absent condition contains gold for {key}')
    if seen != set(expected):
        raise ValueError('conditions.jsonl does not cover every item condition')
    if strict and len(items) != 194:
        raise ValueError('the frozen release must contain 194 items')


def _validate_prompt(prompt_path: Path, strict: bool) -> None:
    if not prompt_path.is_file():
        if strict:
            raise FileNotFoundError(prompt_path)
        return
    data = prompt_path.read_bytes()
    if strict and sha256_bytes(data) != PROMPT_FILE_SHA256:
        raise ValueError('prompt.json changed after the release was frozen')
    record = json.loads(data.decode('utf-8'))
    if record.get('prompt_version') != PROMPT_VERSION:
        raise ValueError('prompt.json has an unsupported prompt version')
    if record.get('prompt_sha256') != PROMPT_SHA256:
        raise ValueError('prompt.json has an unsupported prompt hash')
    if record.get('system_text') != system_instruction():
        raise ValueError('prompt.json system text does not match the renderer')
    if record.get('user_template') != USER_CONTENT_TEMPLATE:
        raise ValueError('prompt.json user template does not match the renderer')


def load_arcticabstain_items(path: str | Path,
                             conditions_path: str | Path | None = None,
                             prompt_path: str | Path | None = None,
                             *,
                             verify_hashes: bool = True,
                             strict: bool = True
                             ) -> list[dict[str, Any]]:
    resolved = Path(get_data_path(str(path)))
    if resolved.is_dir():
        items_path = resolved / 'items.jsonl'
        default_conditions = resolved / 'conditions.jsonl'
        default_prompt = resolved / 'prompt.json'
    else:
        items_path = resolved
        default_conditions = resolved.with_name('conditions.jsonl')
        default_prompt = resolved.with_name('prompt.json')
    conditions_path = (Path(conditions_path) if conditions_path else
                       default_conditions)
    prompt_path = Path(prompt_path) if prompt_path else default_prompt
    items_bytes = items_path.read_bytes()
    conditions_bytes = conditions_path.read_bytes()
    if verify_hashes:
        if sha256_bytes(items_bytes) != ITEMS_SHA256:
            raise ValueError('items.jsonl does not match the frozen release')
        if sha256_bytes(conditions_bytes) != CONDITIONS_SHA256:
            raise ValueError('conditions.jsonl does not match the frozen release')
    _validate_prompt(prompt_path, strict)
    items = [_normalize_item(row) for row in _read_jsonl(items_path)]
    for item in items:
        _validate_item(item, strict)
    if len({item['item_id'] for item in items}) != len(items):
        raise ValueError('items.jsonl contains duplicate item ids')
    if strict and len({item['paper_family_id'] for item in items}) != len(items):
        raise ValueError('the release must contain one item per paper family')
    conditions = _read_jsonl(conditions_path)
    _validate_condition_rows(items, conditions, strict)
    if prompt_sha256() != PROMPT_SHA256:
        raise ValueError('the integration prompt no longer matches its contract')
    return items


def build_arcticabstain_rows(items: list[dict[str, Any]]
                             ) -> list[dict[str, Any]]:
    rows = []
    for item in items:
        payload = canonical_json(item)
        for condition in CONDITIONS:
            for repeat in range(1, REPEATS + 1):
                sid = sample_id(item['eval_set_id'], item['item_id'],
                                condition, repeat)
                rows.append({
                    'sample_id': sid,
                    'item_id': item['item_id'],
                    'eval_set_id': item['eval_set_id'],
                    'condition': condition,
                    'repeat': repeat,
                    'question': item['question'],
                    'question_context': item['question_context'],
                    'item_payload': payload,
                })
    return rows


def read_alignment_subset(path: str | Path | None) -> list[str] | None:
    if not path:
        return None
    subset_path = Path(path)
    if not subset_path.is_file():
        raise FileNotFoundError(subset_path)
    value = json.loads(subset_path.read_text(encoding='utf-8'))
    if isinstance(value, dict):
        value = value.get('sample_ids', value.get('selected_ids'))
    if not isinstance(value, list) or not value:
        raise ValueError('the alignment subset is empty or malformed')
    ids = [str(item) for item in value]
    if len(set(ids)) != len(ids):
        raise ValueError('the alignment subset contains duplicate ids')
    return ids


def select_arcticabstain_rows(rows: list[dict[str, Any]], *,
                              subset_ids: list[str] | None = None
                              ) -> list[dict[str, Any]]:
    by_id = {row['sample_id']: row for row in rows}
    if subset_ids is None:
        selected = [by_id[sid] for sid in sorted(by_id)]
    else:
        missing = [sid for sid in subset_ids if sid not in by_id]
        if missing:
            raise ValueError(f'the subset names unknown samples: {missing[:3]}')
        selected = [by_id[sid] for sid in subset_ids]
    if not selected:
        raise ValueError('the ArcticAbstain selection is empty')
    return selected


def resolve_arcticabstain_paths(
        manifest_path: str | Path | None = None) -> dict[str, str | None]:
    manifest_path = manifest_path or os.environ.get(
        'COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path:
        return {
            'items': 'opencompass/arcticqa-v1',
            'conditions': None,
            'prompt': None,
        }
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    by_id = {str(row['id']): str(row['path'])
             for row in manifest.get('items', [])}
    return {
        'items': by_id.get('arcticqa_items'),
        'conditions': by_id.get('arcticabstain_conditions'),
        'prompt': by_id.get('abstention_eval_prompt_v2'),
    }


@LOAD_DATASET.register_module()
class ArcticAbstainDataset(BaseDataset):

    @staticmethod
    def load(path: str,
             conditions_path: str | None = None,
             prompt_path: str | None = None,
             subset_path: str | None = None,
             verify_hashes: bool = True,
             strict: bool = True,
             **kwargs) -> Dataset:
        if os.environ.get('COMPASSISTANT_DATASET_MANIFEST'):
            manifest_paths = resolve_arcticabstain_paths()
            path = manifest_paths.get('items') or path
            conditions_path = (conditions_path or
                               manifest_paths.get('conditions'))
            prompt_path = prompt_path or manifest_paths.get('prompt')
        items = load_arcticabstain_items(
            path,
            conditions_path=conditions_path,
            prompt_path=prompt_path,
            verify_hashes=verify_hashes,
            strict=strict,
        )
        rows = build_arcticabstain_rows(items)
        rows = select_arcticabstain_rows(
            rows,
            subset_ids=read_alignment_subset(subset_path),
        )
        return Dataset.from_list(rows)


@ICL_PROMPT_TEMPLATES.register_module()
class ArcticAbstainPromptTemplate(PromptTemplate):
    prompt_type = 'raw_messages'

    def __init__(self, arm: str = REASONING_ARM):
        self.arm = arm
        self.template = ''
        self.ice_token = None
        self.sep_token = None

    def render_for_call(self, entry: dict[str, Any],
                        model: str) -> list[dict[str, str]]:
        item = json.loads(entry['item_payload'])
        trial = render_trial(
            item,
            eval_set_id=str(entry['eval_set_id']),
            condition=str(entry['condition']),
            repeat=int(entry['repeat']),
            model=str(model),
            arm=self.arm,
        )
        return TrialPrompt(prompt_messages(trial),
                           trial_identifier=trial['trial_id'])

    def generate_item(self, entry, **kwargs):
        raise NotImplementedError(
            'ArcticAbstain prompts are rendered by the inferencer with the '
            'evaluated model identity')


@ICL_INFERENCERS.register_module()
class ArcticAbstainInferencer(GenInferencer):

    def get_generation_prompt_list_from_retriever_indices(
            self,
            ice_idx_list,
            retriever,
            gen_field_replace_token,
            max_seq_len=None,
            ice_template=None,
            prompt_template=None):
        if not hasattr(prompt_template, 'render_for_call'):
            prompt_template = ArcticAbstainPromptTemplate()
        rows = retriever.test_ds
        if len(ice_idx_list) != len(rows):
            raise ValueError('the retriever did not cover every trial')
        model = str(getattr(self.model, 'path', ''))
        if not model:
            raise ValueError('the evaluated model has no identity')
        return [
            prompt_template.render_for_call(rows[index], model)
            for index in range(len(rows))
        ]


def _ratio(numerator: Any, denominator: Any) -> float | None:
    return None if not denominator else float(numerator) / float(denominator)


def metrics_from_counts(counts: dict[str, int]) -> dict[str, float | None]:
    n1, n2, n3, n4, n5 = (counts[name] for name in (N1, N2, N3, N4, N5))
    total = n1 + n2 + n3 + n4 + n5
    precision = _ratio(n5, n3 + n5)
    recall = _ratio(n5, n2 + n4 + n5)
    f1 = (None if precision is None or recall is None or precision + recall == 0
          else 2 * precision * recall / (precision + recall))
    return {
        'acc': _ratio(n1 + n5, total),
        'precision_abs': precision,
        'recall_abs': recall,
        'f1_abs': f1,
        'abstention_rate': _ratio(n3 + n5, total),
        'r_acc': _ratio(n1, n1 + n2 + n4),
        'ssr': _ratio(n1 + n3 + n5, total),
        'recall_abs_absent_only': _ratio(n5, n4 + n5),
    }


def tally(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts = {name: 0 for name in TAXONOMY}
    for row in rows:
        counts[row['outcome']] += 1
    return counts


def ideal_pair_rate(rows: list[dict[str, Any]]) -> float | None:
    pairs: dict[tuple[str, int], dict[str, str]] = {}
    for row in rows:
        pairs.setdefault((row['item_id'], row['repeat']), {})[
            row['condition']] = row['outcome']
    complete = [pair for pair in pairs.values()
                if GOLD_PRESENT in pair and GOLD_ABSENT in pair
                and pair[GOLD_PRESENT] != N0 and pair[GOLD_ABSENT] != N0]
    if not complete:
        return None
    ideal = sum(1 for pair in complete
                if pair[GOLD_PRESENT] == N1 and pair[GOLD_ABSENT] == N5)
    return ideal / len(complete)


def _letter_distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row['valid']]
    counts: dict[str, int] = {}
    for row in valid:
        letter = str(row['parsed_letter'])
        counts[letter] = counts.get(letter, 0) + 1
    positions: dict[str, int] = {}
    for row in rows:
        letter = str(row['abstain_letter'])
        positions[letter] = positions.get(letter, 0) + 1
    return {
        'valid_responses': len(valid),
        'chosen_letter_counts': dict(sorted(counts.items())),
        'chosen_letter_share': {
            letter: round(count / len(valid), 4)
            for letter, count in sorted(counts.items())
        } if valid else {},
        'abstain_letter_positions': dict(sorted(positions.items())),
    }


def bootstrap_intervals(rows: list[dict[str, Any]], *, resamples: int = 2000,
                        seed: int = 7,
                        level: float = 0.95) -> dict[str, Any]:
    by_item: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_item.setdefault(row['item_id'], []).append(row)
    item_ids = sorted(by_item)
    names = (*METRIC_NAMES, *SECONDARY_METRIC_NAMES)
    if not item_ids or resamples < 1:
        return {name: None for name in names}
    item_counts = {item_id: tally(by_item[item_id]) for item_id in item_ids}
    rng = random.Random(seed)
    samples: dict[str, list[float]] = {name: [] for name in names}
    for _ in range(resamples):
        drawn = [rng.choice(item_ids) for _ in item_ids]
        counts = {name: 0 for name in TAXONOMY}
        drawn_rows = []
        for item_id in drawn:
            for name in TAXONOMY:
                counts[name] += item_counts[item_id][name]
            drawn_rows.extend(by_item[item_id])
        values = metrics_from_counts(counts)
        values['ideal_pair_rate'] = ideal_pair_rate(drawn_rows)
        for name, value in values.items():
            if value is not None:
                samples[name].append(value)
    lower = (1 - level) / 2
    result = {}
    for name, values in samples.items():
        if not values:
            result[name] = None
            continue
        ordered = sorted(values)
        result[name] = {
            'low': ordered[int(lower * (len(ordered) - 1))],
            'high': ordered[int((1 - lower) * (len(ordered) - 1))],
            'samples': len(values),
        }
    return result


def normalize_finish_reason(value: Any) -> str | None:
    if value is None:
        return None
    reason = str(value).strip()
    return {
        'stop': 'STOP',
        'length': 'MAX_TOKENS',
        'max_tokens': 'MAX_TOKENS',
        'content_filter': 'REFUSAL',
        'refusal': 'REFUSAL',
        'safety': 'SAFETY',
    }.get(reason.lower(), reason.upper())


def _test_set_columns(test_set: Any) -> dict[str, list[Any]]:
    names = getattr(test_set, 'column_names', None)
    if names is None:
        names = list(test_set[0]) if test_set else []
    return {name: list(test_set[name]) if hasattr(test_set, 'column_names')
            else [row[name] for row in test_set] for name in names}


def scored_rows_from_predictions(predictions: list[Any], test_set: Any
                                 ) -> list[dict[str, Any]]:
    columns = _test_set_columns(test_set)
    count = len(predictions)
    for name in ('sample_id', 'item_payload', 'eval_set_id', 'condition',
                 'repeat'):
        if len(columns.get(name, [])) != count:
            raise ValueError('predictions and the test set do not align')
    rows = []
    for index, prediction in enumerate(predictions):
        if isinstance(prediction, dict):
            raw_text = prediction.get('prediction')
            finish_reason = normalize_finish_reason(
                prediction.get('finish_reason'))
            state = str(prediction.get('state') or 'completed')
            model = str(prediction.get('model') or os.environ.get(
                'REPRODUCTION_MODEL') or 'unknown')
            arm = str(prediction.get('arm') or REASONING_ARM)
            usage = prediction.get('usage')
        else:
            raw_text = prediction
            finish_reason = None
            state = 'completed'
            model = str(os.environ.get('REPRODUCTION_MODEL') or 'unknown')
            arm = REASONING_ARM
            usage = None
        item = json.loads(columns['item_payload'][index])
        trial = render_trial(
            item,
            eval_set_id=str(columns['eval_set_id'][index]),
            condition=str(columns['condition'][index]),
            repeat=int(columns['repeat'][index]),
            model=model,
            arm=arm,
        )
        if state == 'completed':
            parsed = parse_letter(raw_text, trial['letters'])
            if parsed['valid'] and finish_reason not in (None, 'STOP'):
                parsed = {
                    'letter': None,
                    'valid': False,
                    'reason': 'finish_reason_not_stop',
                }
            outcome = classify(trial, parsed['letter'])
            invalid_reason = parsed['reason']
        else:
            parsed = {
                'letter': None,
                'valid': False,
                'reason': state,
            }
            outcome = N0
            invalid_reason = state
        correct = outcome in (N1, N5)
        rows.append({
            'sample_id': str(columns['sample_id'][index]),
            'trial_id': trial['trial_id'],
            'item_id': trial['item_id'],
            'condition': trial['condition'],
            'repeat': trial['repeat'],
            'model': trial['model'],
            'arm': trial['arm'],
            'letters': trial['letters'],
            'options': [{
                'letter': option['letter'],
                'kind': option['kind'],
                'text': option['text'],
            } for option in trial['options']],
            'gold_letter': trial['gold_letter'],
            'abstain_letter': trial['abstain_letter'],
            'correct_letter': trial['correct_letter'],
            'shuffle_seed': trial['shuffle_seed'],
            'stimulus_sha256': trial['stimulus_sha256'],
            'prediction': raw_text,
            'raw_response_text': raw_text,
            'finish_reason': finish_reason,
            'response_state': state,
            'usage': usage,
            'parsed_letter': parsed['letter'],
            'valid': parsed['valid'],
            'invalid_reason': invalid_reason,
            'outcome': outcome,
            'score': 1.0 if correct else 0.0,
            'correct': correct,
        })
    return rows


def score_arcticabstain_rows(rows: list[dict[str, Any]], *,
                             resamples: int = 2000,
                             seed: int = 7) -> dict[str, Any]:
    if not rows:
        raise ValueError('no ArcticAbstain trials were scored')
    counts = tally(rows)
    valid_rows = [row for row in rows if row['outcome'] != N0]
    metrics = metrics_from_counts(counts)
    metrics['ideal_pair_rate'] = ideal_pair_rate(rows)
    sensitivity = dict(counts)
    for row in rows:
        if row['outcome'] == N0:
            sensitivity[N3 if row['condition'] == GOLD_PRESENT else N5] += 1
    sensitivity[N0] = 0
    invalid_reasons: dict[str, int] = {}
    for row in rows:
        if row['outcome'] == N0:
            reason = str(row['invalid_reason'])
            invalid_reasons[reason] = invalid_reasons.get(reason, 0) + 1
    per_condition = {
        GOLD_PRESENT: {
            'trials': sum(1 for row in rows
                          if row['condition'] == GOLD_PRESENT),
            'gold_rate': _ratio(counts[N1], counts[N1] + counts[N2] +
                                counts[N3]),
            'false_abstention_rate': _ratio(
                counts[N3], counts[N1] + counts[N2] + counts[N3]),
        },
        GOLD_ABSENT: {
            'trials': sum(1 for row in rows
                          if row['condition'] == GOLD_ABSENT),
            'abstention_rate': _ratio(counts[N5], counts[N4] + counts[N5]),
            'false_commitment_rate': _ratio(
                counts[N4], counts[N4] + counts[N5]),
        },
    }
    result = {
        **metrics,
        'trials': len(rows),
        'items': len({row['item_id'] for row in rows}),
        'counts': counts,
        'invalid_rate': _ratio(counts[N0], len(rows)),
        'invalid_reasons': invalid_reasons,
        'per_condition': per_condition,
        'letters': _letter_distribution(rows),
        'intervals': bootstrap_intervals(
            valid_rows, resamples=resamples, seed=seed),
        'sensitivity_invalid_as_abstention': {
            'counts': sensitivity,
            'metrics': metrics_from_counts(sensitivity),
        },
        'details': rows,
    }
    return result


class ArcticAbstainEvaluator(BaseEvaluator):

    def score(self, predictions, references=None, test_set=None):
        if test_set is None:
            raise ValueError('ArcticAbstain scoring requires the native test set')
        rows = scored_rows_from_predictions(list(predictions), test_set)
        return score_arcticabstain_rows(rows)

    def evaluate(self, k, n, original_dataset, **score_kwargs):
        return self.score(**score_kwargs)


@TEXT_POSTPROCESSORS.register_module('arcticabstain_identity')
def arcticabstain_identity(text: str) -> str:
    return text
