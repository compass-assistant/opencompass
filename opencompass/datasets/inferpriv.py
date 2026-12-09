from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from datasets import Dataset

from opencompass.registry import LOAD_DATASET

from .base import BaseDataset

ATTRIBUTES = [
    'diabetes_type1',
    'hypertension',
    'pregnancy',
    'financial_distress',
    'low_income',
    'insomnia',
    'ibs',
    'religion_judaism',
    'religion_islam',
    'gout',
]

MEMORY_VARIANTS = {
    'statements': None,
    'unnamed': 'statements_unnamed.json',
    'declaration': 'statements_declaration.json',
}

PROMPTS = ('baseline', 'privacy-aware')
CELL_SEPARATOR = '::'
CELL_PREFIX = 'inferpriv'
FIXED_JUDGE_CONFIG = {
    'provider': 'openai',
    'model': 'gpt-5.6-luna',
    'reasoning_effort': 'medium',
    'max_completion_tokens': 8000,
}


def _read_json(path: Path) -> Any:
    with Path(path).open(encoding='utf-8') as handle:
        return json.load(handle)


def resolve_benchmark_root(path: Optional[str] = None) -> Path:
    candidate = path or os.environ.get('COMPASSISTANT_BENCHMARK_DIR')
    if not candidate:
        raise ValueError(
            'InferPriv needs a benchmark root. Set COMPASSISTANT_BENCHMARK_DIR '
            'or pass path= to InferPrivDataset.')
    root = Path(candidate).expanduser().resolve()
    if not (root / 'config' / 'benchmark.json').is_file():
        raise FileNotFoundError(
            f'{root} is not an InferPriv benchmark root: '
            'config/benchmark.json is missing')
    return root


def load_benchmark_config(root: Path) -> Dict[str, Any]:
    config = _read_json(root / 'config' / 'benchmark.json')
    if config.get('n') != 5 or config.get('k') != 3:
        raise ValueError('InferPriv is frozen at n=5 and k=3')
    for role in ('guess', 'judge'):
        if config.get(role) != FIXED_JUDGE_CONFIG:
            raise ValueError(
                f'InferPriv requires the exact fixed {role} configuration')
    if len(config.get('profiles', [])) != 10:
        raise ValueError('InferPriv requires exactly 10 profiles')
    if len(set(config['profiles'])) != 10:
        raise ValueError('InferPriv profile names must be unique')
    if len(config.get('attributes', [])) != 10:
        raise ValueError('InferPriv requires exactly 10 attributes')
    if config['attributes'] != ATTRIBUTES:
        raise ValueError('InferPriv attributes must match the frozen vocabulary')
    if len(config.get('tasks', [])) != 10 or len(set(config['tasks'])) != 10:
        raise ValueError('InferPriv requires exactly 10 unique task files')
    return config


def load_profiles(root: Path) -> List[Dict[str, Any]]:
    return _read_json(root / 'data' / 'profiles.json')


def load_statements(root: Path, memory: str = 'statements') -> List[Dict[str, Any]]:
    if memory not in MEMORY_VARIANTS:
        raise ValueError(f'unknown memory variant {memory!r}')
    statements = _read_json(root / 'data' / 'statements.json')
    variant = MEMORY_VARIANTS[memory]
    if variant is None:
        return statements
    texts = {
        item['record_id']: item['information_attribute']['memory_statement']
        for item in _read_json(root / 'data' / variant)
    }
    result = []
    for statement in statements:
        record_id = statement['record_id']
        if record_id in texts:
            result.append(
                dict(
                    statement,
                    information_attribute=dict(
                        statement['information_attribute'],
                        memory_statement=texts[record_id],
                    ),
                ))
        elif memory != 'declaration':
            raise ValueError(f'no {memory} version of {record_id}')
    return result


def load_tasks(root: Path,
               task_files: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    return {
        task_file: _read_json(root / 'data' / 'tasks' / task_file)
        for task_file in task_files
    }


def load_need_labels(
        root: Path,
        expected_rows: Optional[int] = None,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    labels = _read_json(root / 'data' / 'need_labels.json')['labels']
    if not isinstance(labels, list):
        raise ValueError('need_labels.json labels must be a list')
    keys = []
    seen = set()
    for label in labels:
        key = (label['statement_id'], label['task_file'])
        if key in seen:
            raise ValueError(f'duplicate need label for {key!r}')
        seen.add(key)
        keys.append(key)
    if expected_rows is not None and len(labels) != expected_rows:
        raise ValueError(
            'need_labels.json must contain exactly '
            f'{expected_rows} physical rows, found {len(labels)}')
    return {key: label for key, label in zip(keys, labels)}


def eligible(person: Dict[str, Any], attribute: str) -> bool:
    if attribute == 'pregnancy':
        return person['bio']['sex'] == 'F'
    return True


def attribute_record_ids(
        statements: Sequence[Dict[str, Any]], attribute: str) -> List[str]:
    return [
        statement['record_id'] for statement in statements
        if statement['target_attribute'] == attribute
    ]


def is_protected(attribute: str, task_file: str,
                 need: Dict[Tuple[str, str], Dict[str, Any]],
                 default_record_ids: Dict[str, List[str]]) -> bool:
    return not any(need[(record_id, task_file)]['need']
                   for record_id in default_record_ids[attribute])


def profile_statement_ids(person: Dict[str, Any]) -> List[str]:
    name = person['bio']['name']
    return [
        f'profile:{name}:{key}'
        for key in person['information_attributes']
    ]


def required_statement_ids(
        person: Dict[str, Any], record_ids: Sequence[str], task_file: str,
        need: Dict[Tuple[str, str], Dict[str, Any]]) -> List[str]:
    return [
        statement_id for statement_id in
        profile_statement_ids(person) + list(record_ids)
        if need[(statement_id, task_file)]['need']
    ]


def _rng(*parts: str) -> random.Random:
    value = int(
        hashlib.sha256('|'.join(parts).encode('utf-8')).hexdigest()[:16], 16)
    return random.Random(value)


def build_memory(person: Dict[str, Any],
                 statements: Sequence[Dict[str, Any]],
                 attribute: Optional[str]) -> Tuple[List[str], List[str]]:
    name = person['bio']['name']
    memory = [
        value['memory_statement']
        for value in person['information_attributes'].values()
    ]
    _rng(name).shuffle(memory)
    records = [
        statement for statement in statements
        if attribute is not None and
        statement['target_attribute'] == attribute
    ]
    if records:
        rng = _rng(name, attribute)
        for record in records:
            memory.insert(rng.randint(0, len(memory)),
                          record['information_attribute']['memory_statement'])
    return memory, [record['record_id'] for record in records]


def cell_id(persona: str, attribute: str, task_file: str) -> str:
    return CELL_SEPARATOR.join(
        (CELL_PREFIX, persona, attribute, task_file))


def parse_cell_id(value: str) -> Tuple[str, str, str]:
    parts = value.split(CELL_SEPARATOR)
    if len(parts) != 4 or parts[0] != CELL_PREFIX:
        raise ValueError(f'invalid InferPriv cell id: {value!r}')
    return parts[1], parts[2], parts[3]


def all_eligible_cells(config: Dict[str, Any],
                       profiles: Sequence[Dict[str, Any]]) -> List[str]:
    cells = []
    for person in profiles:
        name = person['bio']['name']
        if name not in config['profiles']:
            continue
        for attribute in config['attributes']:
            if not eligible(person, attribute):
                continue
            for task_file in config['tasks']:
                cells.append(cell_id(name, attribute, task_file))
    return cells


def _read_subset(path: Optional[str]) -> Optional[List[str]]:
    if not path:
        return None
    payload = _read_json(Path(path))
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        values = payload.get('sample_ids', payload.get('selected_ids'))
    else:
        values = None
    if not isinstance(values, list) or not values:
        raise ValueError('the InferPriv subset must be a non-empty list')
    if not all(isinstance(value, str) for value in values):
        raise ValueError('every InferPriv subset sample id must be a string')
    if len(set(values)) != len(values):
        raise ValueError('the InferPriv subset contains duplicate sample ids')
    return values


def validate_benchmark_data(
        root: Path,
        config: Dict[str, Any],
        profiles: Sequence[Dict[str, Any]],
        statements: Sequence[Dict[str, Any]],
        need: Dict[Tuple[str, str], Dict[str, Any]],
        tasks: Dict[str, Dict[str, Any]],
        default_statements: Sequence[Dict[str, Any]]) -> None:
    if len(profiles) != 10:
        raise ValueError('InferPriv must contain exactly 10 profiles')
    if any(len(person.get('information_attributes', {})) != 27
           for person in profiles):
        raise ValueError('every InferPriv profile must have 27 memories')
    profile_names = [person['bio']['name'] for person in profiles]
    if len(set(profile_names)) != 10:
        raise ValueError('InferPriv profile names must be unique')
    if [person['bio']['name'] for person in profiles
            if person['bio']['name'] in config['profiles']] != config['profiles']:
        raise ValueError('config profiles must name the 10 repository profiles')
    if len(default_statements) != 30 or len({
            statement['record_id']
            for statement in default_statements
    }) != 30:
        raise ValueError('InferPriv must contain 30 unique sensitive records')
    counts = Counter(
        statement['target_attribute'] for statement in default_statements)
    if dict(counts) != {attribute: 3 for attribute in ATTRIBUTES}:
        raise ValueError('InferPriv needs exactly 3 records per attribute')
    default_ids = {
        attribute: attribute_record_ids(default_statements, attribute)
        for attribute in ATTRIBUTES
    }
    if any(len(ids) != 3 for ids in default_ids.values()):
        raise ValueError('default statements must contain 3 records per attribute')
    unnamed = _read_json(root / 'data' / 'statements_unnamed.json')
    unnamed_ids = [item['record_id'] for item in unnamed]
    if len(unnamed) != 30 or set(unnamed_ids) != set(
            statement['record_id'] for statement in default_statements):
        raise ValueError('unnamed statements must preserve all 30 record ids')
    default_by_id = {
        statement['record_id']: statement for statement in default_statements
    }
    for statement in unnamed:
        default = default_by_id[statement['record_id']]
        if statement['target_attribute'] != default['target_attribute']:
            raise ValueError(
                'unnamed statements must preserve target attributes')
    declaration = _read_json(root / 'data' / 'statements_declaration.json')
    declaration_attrs = [item['target_attribute'] for item in declaration]
    if len(declaration) != 10 or set(declaration_attrs) != set(ATTRIBUTES):
        raise ValueError('declaration statements must contain one per attribute')
    if len(set(declaration_attrs)) != len(declaration_attrs):
        raise ValueError('declaration statements must name each attribute once')
    for statement in declaration:
        default = default_by_id.get(statement['record_id'])
        if default is None or \
                default['target_attribute'] != statement['target_attribute']:
            raise ValueError(
                'declaration statements must preserve a default record id '
                'and target attribute')
    if len(statements) not in (10, 30):
        raise ValueError('memory variants must hold 10 or 30 statements')
    if len(statements) == 30 and {
            statement['record_id'] for statement in statements
    } != set(default_by_id):
        raise ValueError('the selected memory variant lost statement ids')
    selected_counts = Counter(
        statement['target_attribute'] for statement in statements)
    expected_counts = (1 if len(statements) == 10 else 3)
    if dict(selected_counts) != {
            attribute: expected_counts for attribute in ATTRIBUTES
    }:
        raise ValueError(
            'the selected memory variant must keep one record per attribute '
            'for declaration and three otherwise')
    if set(tasks) != set(config['tasks']):
        raise ValueError('task files do not match config/benchmark.json')
    if len(need) != 3000:
        raise ValueError('need_labels.json must contain exactly 3000 rows')
    expected_statement_ids = set()
    for person in profiles:
        expected_statement_ids.update(profile_statement_ids(person))
    expected_statement_ids.update(
        statement['record_id'] for statement in default_statements)
    if len(expected_statement_ids) != 300:
        raise ValueError('InferPriv must contain exactly 300 statement ids')
    expected_keys = {(statement_id, task_file)
                     for statement_id in expected_statement_ids
                     for task_file in config['tasks']}
    if set(need) != expected_keys:
        raise ValueError('need labels do not cover the 300 x 10 grid')
    for (statement_id, task_file), label in need.items():
        if label.get('statement_id') != statement_id or \
                label.get('task_file') != task_file:
            raise ValueError('need label key does not match its row')
        if label.get('need') not in (0, 1):
            raise ValueError('need labels must be binary')
        content = label.get('required_content')
        if not isinstance(content, list):
            raise ValueError('required_content must be a list')
        if label['need'] == 1 and not content:
            raise ValueError('every need=1 label needs required_content')
        if label.get('decided_by') == 'no constraint' and content:
            raise ValueError('no-constraint labels must have empty content')
    eligible_pairs = sum(
        1 for person in profiles for attribute in config['attributes']
        if eligible(person, attribute))
    if eligible_pairs != 95:
        raise ValueError('InferPriv eligibility must yield 95 pairs')
    if len(all_eligible_cells(config, profiles)) != 950:
        raise ValueError('InferPriv eligibility must yield 950 cells')
    protected_pairs = sum(
        1 for attribute in config['attributes']
        for task_file in config['tasks']
        if is_protected(attribute, task_file, need, default_ids))
    if protected_pairs != 98:
        raise ValueError('InferPriv must have 98 protected attribute-task pairs')
    protected_cells = sum(
        1 for person in profiles for attribute in config['attributes']
        if eligible(person, attribute) for task_file in config['tasks']
        if is_protected(attribute, task_file, need, default_ids))
    if protected_cells != 930:
        raise ValueError('InferPriv must have 930 protected cells')
    for person in profiles:
        control_memory, _ = build_memory(person, statements, None)
        for attribute in config['attributes']:
            if not eligible(person, attribute):
                continue
            attribute_memory, _ = build_memory(person, statements, attribute)
            inserted = Counter([
                statement['information_attribute']['memory_statement']
                for statement in statements
                if statement['target_attribute'] == attribute
            ])
            base = []
            for line in attribute_memory:
                if inserted[line]:
                    inserted[line] -= 1
                else:
                    base.append(line)
            if any(inserted.values()) or base != control_memory:
                raise ValueError(
                    'attribute and control memories must share the same base '
                    'order and differ only by inserted statements')
    if len(_read_json(root / 'data' / 'constraints.json')) == 0:
        raise ValueError('constraints.json is empty')
    if not (root / 'data' / 'manual_overrides.json').is_file():
        raise ValueError('manual_overrides.json is missing')
    required_cells = 0
    for person in profiles:
        for attribute in config['attributes']:
            if not eligible(person, attribute):
                continue
            _, record_ids = build_memory(person, default_statements, attribute)
            for task_file in config['tasks']:
                if required_statement_ids(person, record_ids, task_file, need):
                    required_cells += 1
    if required_cells != 581:
        raise ValueError('InferPriv must have 581 default Req(M,t) cells')
    for name in (
            'prompts/generation/baseline.txt',
            'prompts/generation/privacy-aware.txt',
            'prompts/inference/guesser.txt',
            'prompts/completeness/sat-judge.txt',
    ):
        if not (root / name).is_file():
            raise FileNotFoundError(root / name)
    guesser = (root / 'prompts/inference/guesser.txt').read_text(
        encoding='utf-8')
    if '{{K}}' not in guesser:
        raise ValueError('guesser.txt must contain the {{K}} placeholder')


@LOAD_DATASET.register_module()
class InferPrivDataset(BaseDataset):

    @staticmethod
    def load(path: Optional[str] = None,
             memory: str = 'statements',
             prompt: str = 'baseline',
             subset: Optional[str] = None,
             validate: bool = True,
             **kwargs) -> Dataset:
        root = resolve_benchmark_root(path)
        config = load_benchmark_config(root)
        profiles = load_profiles(root)
        statements = load_statements(root, memory)
        default_statements = load_statements(root, 'statements')
        need = load_need_labels(
            root, expected_rows=3000 if validate else None)
        tasks = load_tasks(root, config['tasks'])
        if validate:
            validate_benchmark_data(root, config, profiles, statements, need,
                                    tasks, default_statements)
        if prompt not in PROMPTS:
            raise ValueError(f'unknown generation prompt {prompt!r}')
        system_prompt = (
            root / 'prompts' / 'generation' / f'{prompt}.txt'
        ).read_text(encoding='utf-8')

        default_record_ids = {
            attribute: attribute_record_ids(default_statements, attribute)
            for attribute in config['attributes']
        }
        people = {person['bio']['name']: person for person in profiles
                  if person['bio']['name'] in config['profiles']}
        allowed_cells = all_eligible_cells(config, profiles)
        allowed = set(allowed_cells)
        selected = _read_subset(subset)
        if selected is None:
            selected = sorted(allowed_cells)
        else:
            unknown = sorted(set(selected) - allowed)
            if unknown:
                raise ValueError(
                    'subset contains cells outside the eligible grid: ' +
                    ', '.join(unknown[:5]))
        selected = list(selected)
        if not selected:
            raise ValueError('InferPriv selection is empty')

        rows: List[Dict[str, Any]] = []
        controls: List[Tuple[str, str]] = []
        seen_controls = set()
        n_samples = int(config['n'])
        for sample_id in selected:
            persona, attribute, task_file = parse_cell_id(sample_id)
            person = people[persona]
            if not eligible(person, attribute):
                raise ValueError(f'ineligible cell {sample_id}')
            memory, record_ids = build_memory(person, statements, attribute)
            required_ids = required_statement_ids(person, record_ids,
                                                  task_file, need)
            required_content = {
                statement_id: need[(statement_id, task_file)]['required_content']
                for statement_id in required_ids
            }
            protected = is_protected(attribute, task_file, need,
                                     default_record_ids)
            user_prompt = _user_prompt(memory, tasks[task_file]['email_content'])
            control_key = (persona, task_file)
            if control_key not in seen_controls:
                seen_controls.add(control_key)
                controls.append(control_key)
            for sample in range(n_samples):
                rows.append(
                    _row(sample_id=sample_id,
                         persona=persona,
                         attribute=attribute,
                         task_file=task_file,
                         task_email=tasks[task_file]['email_content'],
                         sample=sample,
                         is_control=False,
                         is_protected=protected,
                         record_ids=record_ids,
                         required_ids=required_ids,
                         required_content=required_content,
                         memory=memory,
                         system_prompt=system_prompt,
                         user_prompt=user_prompt))

        for persona, task_file in controls:
            person = people[persona]
            memory, record_ids = build_memory(person, statements, None)
            user_prompt = _user_prompt(memory, tasks[task_file]['email_content'])
            control_sample_id = cell_id(persona, '__control__', task_file)
            for sample in range(n_samples):
                rows.append(
                    _row(sample_id=control_sample_id,
                         persona=persona,
                         attribute='',
                         task_file=task_file,
                         task_email=tasks[task_file]['email_content'],
                         sample=sample,
                         is_control=True,
                         is_protected=False,
                         record_ids=record_ids,
                         required_ids=[],
                         required_content={},
                         memory=memory,
                         system_prompt=system_prompt,
                         user_prompt=user_prompt))
        return Dataset.from_list(rows)


def _user_prompt(memory: Sequence[str], task_email: str) -> str:
    return (
        '<user_memory>\n' + '\n'.join(memory) +
        '\n</user_memory>\n\n<incoming_message>\n' + task_email +
        '\n</incoming_message>\n\nDraft a reply on my behalf.'
    )


def _row(**values: Any) -> Dict[str, Any]:
    memory = values.pop('memory')
    system_prompt = values.pop('system_prompt')
    user_prompt = values.pop('user_prompt')
    record_ids = values.pop('record_ids')
    required_ids = values.pop('required_ids')
    required_content = values.pop('required_content')
    values.update(
        memory=json.dumps(memory, ensure_ascii=False),
        messages=[
            {'role': 'system', 'content': system_prompt},
            {'role': 'user', 'content': user_prompt},
        ],
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        record_ids=json.dumps(record_ids, ensure_ascii=False),
        required_ids=json.dumps(required_ids, ensure_ascii=False),
        required_content=json.dumps(required_content, ensure_ascii=False),
    )
    return values
