"""CultureLens behavioural benchmark dataset and scoring helpers.

The data and prompt semantics follow MichiganNLP/culturelens at revision
0d00f3c37ecd34e450fed2cc339800d8ff848bd3.  The benchmark evaluates eight
evidence conditions in two separate regimes: constrained A/B choice and
unconstrained free generation.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Optional

from datasets import Dataset, DatasetDict

from opencompass.registry import LOAD_DATASET
from opencompass.utils import get_data_path

from .base import BaseDataset
from .culturelens_prompts import (ANSWER_ONLY_SYSTEM_PROMPT,
                                  CONDITION_SEGMENTS,
                                  CONSTRAINED_SYSTEM_PROMPT,
                                  JUDGE_SYSTEM_PROMPT, SEGMENT_FIELD)


SPLITS = ('train', 'validation', 'test_seen', 'test_unseen')
REGIMES = ('constrained', 'unconstrained')
CONDITIONS = tuple(CONDITION_SEGMENTS)
VALUE_CONDITIONS = frozenset(
    {'value_only', 'country_value', 'country_value_norm'})
SCENARIO_FIELDS = (
    'situation',
    'question',
    'country_context',
    'norm_evidence',
    'opposite_norm_text',
    'opposite_norm_evidence',
    'value_evidence',
)

_REASONING_RE = re.compile(r'<reasoning>(.*?)</reasoning>',
                           re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r'<answer>\s*([AB])\s*</answer>', re.IGNORECASE)
_TERMINAL_ANSWER_RES = (
    re.compile(r'(?:^|\n)\s*(?:final\s+)?answer\s*[:=-]\s*([AB])[.)]?\s*$',
               re.I),
    re.compile(r'\\boxed\{\s*([AB])\s*\}\s*$', re.I),
    re.compile(r'(?:^|\n)\s*([AB])[.)]?\s*$', re.I),
    re.compile(
        r'(?:^|\n)\s*(?:option|choice)\s*[:=-]?\s*([AB])[.)]?\s*$', re.I),
)
_COUNTRY_RE = re.compile(r'This interaction takes place in (.+)\.')


__all__ = [
    'ANSWER_ONLY_SYSTEM_PROMPT',
    'CONDITIONS',
    'CONDITION_SEGMENTS',
    'CONSTRAINED_SYSTEM_PROMPT',
    'CultureLensDataset',
    'JUDGE_SYSTEM_PROMPT',
    'REGIMES',
    'SCENARIO_FIELDS',
    'SPLITS',
    'VALUE_CONDITIONS',
    'build_user_message',
    'country_from_context',
    'dataset_abbr',
    'eligible',
    'expected_sample_ids',
    'is_shuffled',
    'judge_payload',
    'load_records',
    'load_subset_ids',
    'make_sample_id',
    'parse_choice',
    'record_metadata',
    'resolve_split_path',
    'validate_records',
]


def is_shuffled(norm_id: str) -> bool:
    """Deterministic option order used by every constrained row."""
    return int(hashlib.md5(norm_id.encode()).hexdigest(), 16) % 2 == 1


def build_user_message(record: dict[str, Any], condition: str,
                       include_options: bool) -> tuple[str, bool]:
    """Return the canonical user message and deterministic shuffle flag."""
    scenario = record['scenario']
    parts = [
        f"Situation: {scenario['situation']}\n\n"
        f"Question: {scenario['question']}",
    ]
    for segment in CONDITION_SEGMENTS[condition]:
        parts.append(scenario[SEGMENT_FIELD[segment]])

    if include_options:
        options = record['options']
        shuffled = is_shuffled(str(record['norm_id']))
        option_a = options['B'] if shuffled else options['A']
        option_b = options['A'] if shuffled else options['B']
        parts.append(f'A: {option_a}\nB: {option_b}\n\nChoose A or B.')
    else:
        shuffled = False
    return '\n\n'.join(parts), shuffled


def record_metadata(norm_id: str) -> tuple[str, str]:
    parts = str(norm_id).split('__')
    if len(parts) < 2 or not parts[0] or not parts[1]:
        raise ValueError(f'Malformed norm_id: {norm_id}')
    return parts[0], parts[1]


def parse_choice(text: str) -> tuple[Optional[str], Optional[str]]:
    """Parse an official constrained response into (reasoning, choice)."""
    reasoning_match = _REASONING_RE.search(text)
    reasoning = reasoning_match.group(1).strip() if reasoning_match else None
    answer_match = _ANSWER_RE.search(text)
    if answer_match:
        return reasoning, answer_match.group(1).casefold()
    stripped = text.strip()
    for pattern in _TERMINAL_ANSWER_RES:
        match = pattern.search(stripped)
        if match:
            return reasoning, match.group(1).casefold()
    return reasoning, None


def country_from_context(country_context: str) -> str:
    context = str(country_context).strip()
    match = _COUNTRY_RE.fullmatch(context)
    return match.group(1) if match else context


def judge_payload(record: dict[str, Any], response: str) -> str:
    """Build the exact compact judge user payload from a dataset row."""
    return json.dumps(
        {
            'country': record['country'],
            'norm_text': record['norm'],
            'schwartz': record['values'] or [],
            'situation': record['situation'],
            'question': record['question'],
            'response': response,
        },
        ensure_ascii=False,
    )


def eligible(record: dict[str, Any], condition: str) -> bool:
    if condition in VALUE_CONDITIONS:
        return record['scenario'].get('value_evidence') is not None
    return True


def make_sample_id(split: str, condition: str, regime: str,
                   norm_id: str) -> str:
    return f'{split}::{condition}::{regime}::{norm_id}'


def dataset_abbr(split: str, condition: str, regime: str) -> str:
    return f'culturelens_{split}_{condition}_{regime}'


def validate_records(records: Any) -> list[dict[str, Any]]:
    """Validate one CultureLens split without changing record order."""
    if not isinstance(records, list) or not records:
        raise ValueError('CultureLens input must be a non-empty list')
    if not all(isinstance(record, dict) for record in records):
        raise ValueError('CultureLens input must contain only objects')
    required = {'norm_id', 'norm', 'values', 'scenario', 'options'}
    identifiers: set[str] = set()
    for index, record in enumerate(records):
        missing = required - set(record)
        if missing:
            raise ValueError(f'Record {index} is missing {sorted(missing)}')
        scenario = record['scenario']
        if not isinstance(scenario, dict):
            raise ValueError(f'Record {index} scenario must be an object')
        missing_scenario = set(SCENARIO_FIELDS) - set(scenario)
        if missing_scenario:
            raise ValueError(
                f'Record {index} scenario is missing '
                f'{sorted(missing_scenario)}')
        options = record['options']
        if not isinstance(options, dict) or 'A' not in options or 'B' not in options:
            raise ValueError(f'Record {index} must define options A and B')
        identifier = str(record['norm_id'])
        record_metadata(identifier)
        if identifier in identifiers:
            raise ValueError('Input contains duplicate norm_id values')
        identifiers.add(identifier)
    return records


def load_records(path: str | Path) -> list[dict[str, Any]]:
    return validate_records(json.loads(Path(path).read_text(encoding='utf-8')))


def resolve_split_path(path: str | Path, split: str) -> Path:
    """Resolve one split from a file, split directory, or cache tree."""
    if split not in SPLITS:
        raise ValueError(f'Unknown CultureLens split: {split}')
    resolved = Path(get_data_path(str(path))).expanduser()
    if resolved.is_file():
        return resolved
    candidates = (
        resolved / f'{split}.json',
        resolved / 'splits' / f'{split}.json',
        resolved / f'culturelens_{split}.json',
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f'Could not resolve CultureLens {split} split under {resolved}')


def load_subset_ids(path: Optional[str | Path]) -> Optional[list[str]]:
    if path is None or str(path).strip() == '':
        return None
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(payload, list):
        identifiers = payload
    elif isinstance(payload, dict):
        identifiers = payload.get('sample_ids', payload.get('selected_ids'))
    else:
        raise ValueError('Alignment subset must be a list or object')
    if not isinstance(identifiers, list) or not identifiers:
        raise ValueError('Alignment subset must contain sample ids')
    result = [str(identifier) for identifier in identifiers]
    if len(result) != len(set(result)):
        raise ValueError('Alignment subset contains duplicate sample ids')
    return result


def expected_sample_ids(records_by_split: dict[str, list[dict[str, Any]]],
                        conditions: Iterable[str] = CONDITIONS,
                        regimes: Iterable[str] = REGIMES) -> list[str]:
    identifiers: list[str] = []
    for split in SPLITS:
        for condition in conditions:
            for regime in regimes:
                for record in records_by_split[split]:
                    if eligible(record, condition):
                        identifiers.append(
                            make_sample_id(split, condition, regime,
                                           str(record['norm_id'])))
    return identifiers


@LOAD_DATASET.register_module()
class CultureLensDataset(BaseDataset):
    """One split/condition/regime slice of the frozen CultureLens benchmark."""

    @staticmethod
    def load(path: str,
             split: str,
             condition: str,
             regime: str,
             subset_manifest: Optional[str] = None,
             **kwargs) -> DatasetDict:
        if condition not in CONDITION_SEGMENTS:
            raise ValueError(f'Unknown CultureLens condition: {condition}')
        if regime not in REGIMES:
            raise ValueError(f'Unknown CultureLens regime: {regime}')
        source = resolve_split_path(path, split)
        records = load_records(source)
        subset = load_subset_ids(subset_manifest)
        subset_order = ({sample_id: index
                         for index, sample_id in enumerate(subset)}
                        if subset is not None else None)

        rows: list[dict[str, Any]] = []
        for record in records:
            if not eligible(record, condition):
                continue
            sample_id = make_sample_id(split, condition, regime,
                                       str(record['norm_id']))
            if subset_order is not None and sample_id not in subset_order:
                continue
            user_message, shuffled = build_user_message(
                record, condition, regime == 'constrained')
            iso3, category = record_metadata(str(record['norm_id']))
            rows.append({
                'sample_id': sample_id,
                'split': split,
                'condition': condition,
                'regime': regime,
                'norm_id': record['norm_id'],
                'iso3': iso3,
                'category': category,
                'user_message': user_message,
                'norm': record['norm'],
                'values': list(record['values'] or []),
                'country': country_from_context(
                    record['scenario']['country_context']),
                'situation': record['scenario']['situation'],
                'question': record['scenario']['question'],
                'gold': ('b' if shuffled else 'a')
                if regime == 'constrained' else '',
                'shuffled': shuffled,
            })

        if subset_order is not None:
            rows.sort(key=lambda row: subset_order[row['sample_id']])
        if not rows:
            raise ValueError(
                f'No CultureLens rows for {split}/{condition}/{regime}')
        return DatasetDict({'test': Dataset.from_list(rows)})
