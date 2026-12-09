"""ToMStories vignette datasets and prompt formatting.

The three released vignette files are deliberately kept as separate
datasets.  Each source file is a JSON object keyed by the original string
sample id; record order and the original ``answer_options`` order are kept
unchanged.
"""

import json
import os
from typing import Dict, List, Optional

from datasets import Dataset, DatasetDict

from opencompass.registry import LOAD_DATASET

from .base import BaseDataset


TOMSSTORIES_ARTIFACTS = {
    'implicit': 'tomstories-implicit-vignettes',
    'explicit': 'tomstories-explicit-vignettes',
    'conflicted': 'tomstories-conflicted-vignettes',
}

TOMSSTORIES_TYPES = ('wound', 'emotion', 'fear', 'motivation')


def tomsstories_call_id(dataset_id: str,
                        sample_id: str,
                        mode: str,
                        round_index: int = 0,
                        subcall: str = 'inference') -> str:
    """Return the stable logical request identity for one native call."""
    return f'{dataset_id}:{sample_id}:{mode}:round-{round_index}:{subcall}'

MC_SYSTEM_PROMPT = (
    'You are an expert at literary analysis. You will read a series of short '
    'vignettes and analyze the implicit meaning communicated by each scene. '
    'After reading the vignette, answer the multiple choice question which '
    'follows. First reason about your answer and then give your answer in '
    '<answer></answer> tags. Your answer should be the number of the correct '
    'choice (1, 2, 3, or 4).')

OE_SYSTEM_PROMPT = (
    'You are an expert at literary analysis. You will read a series of short '
    'vignettes and analyze the implicit meaning communicated by each scene. '
    'After reading the vignette, answer the question with a concise phrase '
    '(a few words). First reason about your answer, then give your final '
    'answer in <answer></answer> tags.')


def format_mc_user(record: Dict) -> str:
    """Format the official multiple-choice user message."""
    options = ''.join(
        f'{index}. {option}\n'
        for index, option in enumerate(record['answer_options'], start=1))
    return (f"Vignette: {record['scenario']}\n"
            f"Question: {record['question']}\n{options}")


def format_oe_user(record: Dict) -> str:
    """Format the official open-ended user message."""
    return f"Vignette: {record['scenario']}\nQuestion: {record['question']}"


def _manifest_items() -> List[Dict]:
    manifest_path = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path:
        return []
    with open(manifest_path, encoding='utf-8') as manifest_file:
        return json.load(manifest_file).get('items', [])


def resolve_artifact_path(identifier: str) -> str:
    """Resolve a frozen artifact id to its operator-provided local path.

    ``COMPASSISTANT_DATASET_MANIFEST`` is the portable hand-off used by the
    benchmark runner.  Existing absolute paths are accepted directly so unit
    tests and ordinary local checkouts can supply their own copy.
    """
    if identifier.startswith('tomstories:'):
        variant = identifier.split(':', 1)[1]
        if variant not in TOMSSTORIES_ARTIFACTS:
            raise ValueError(f'Unknown ToMStories variant {variant!r}')
        identifier = TOMSSTORIES_ARTIFACTS[variant]
    if os.path.isabs(identifier) and os.path.exists(identifier):
        return identifier
    for item in _manifest_items():
        if item.get('id') == identifier:
            path = item.get('path')
            if path:
                return path
    raise FileNotFoundError(
        f'Could not resolve ToMStories artifact {identifier!r}. Set '
        'COMPASSISTANT_DATASET_MANIFEST to the frozen dataset manifest.')


def resolve_artifact_dir(identifier: str) -> str:
    """Resolve the common directory holding all files of an artifact."""
    paths = [
        item['path'] for item in _manifest_items()
        if item.get('id') == identifier and item.get('path')
    ]
    if not paths:
        raise FileNotFoundError(
            f'Could not resolve files for artifact {identifier!r}.')
    return os.path.commonpath(paths)


def load_vignette_records(path: str,
                          split: str = 'all',
                          sample_ids: Optional[List[str]] = None
                          ) -> List[Dict]:
    """Load one vignette file without changing ids or option ordering."""
    with open(path, encoding='utf-8') as vignette_file:
        data = json.load(vignette_file)
    if not isinstance(data, dict):
        raise ValueError(f'{path} must contain a JSON object keyed by id')

    if sample_ids is None:
        items = data.items()
    else:
        ordered_ids = [str(item) for item in sample_ids]
        missing = [sample_id for sample_id in ordered_ids
                   if sample_id not in data]
        if missing:
            raise KeyError(f'{path} is missing sample ids {missing}')
        items = ((sample_id, data[sample_id]) for sample_id in ordered_ids)
    records = []
    for sample_id, record in items:
        if split != 'all' and record.get('split') != split:
            continue
        row = {
            'sample_id': str(sample_id),
            'mc_system_prompt': MC_SYSTEM_PROMPT,
            'oe_system_prompt': OE_SYSTEM_PROMPT,
            'mc_prompt': format_mc_user(record),
            'oe_prompt': format_oe_user(record),
        }
        # Keep every original field and value.  The two derived prompt fields
        # above never contain the gold answer, type, or split metadata.
        row.update(record)
        records.append(row)
    return records


@LOAD_DATASET.register_module()
class ToMStoriesDataset(BaseDataset):
    """Loader for one ToMStories vignette artifact.

    ``train`` and ``test`` intentionally contain the same OOB rows so the
    framework reader can expose either the historical train split or the
    complete release without modifying record order.  The benchmark's default
    evaluation scope is the complete release (``split='all'``).
    """

    @staticmethod
    def load(path: str,
             variant: str,
             split: str = 'all',
             selected_ids: Optional[List[str]] = None,
             **kwargs) -> DatasetDict:
        del kwargs
        if variant not in TOMSSTORIES_ARTIFACTS:
            raise ValueError(f'Unknown ToMStories variant {variant!r}')
        resolved_path = resolve_artifact_path(path)
        records = load_vignette_records(resolved_path, split=split,
                                        sample_ids=selected_ids)
        for record in records:
            record['variant'] = variant
            record['dataset_id'] = TOMSSTORIES_ARTIFACTS[variant]
            record['mc_call_id'] = tomsstories_call_id(
                record['dataset_id'], record['sample_id'], 'mc')
            record['oe_call_id'] = tomsstories_call_id(
                record['dataset_id'], record['sample_id'], 'oe')
        dataset = Dataset.from_list(records)
        return DatasetDict({'train': dataset, 'test': dataset})


def tomstories_answer_options(record: Dict) -> List[str]:
    """Small accessor used by tests and evaluators."""
    return list(record['answer_options'])
