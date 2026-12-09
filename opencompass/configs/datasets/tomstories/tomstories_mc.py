"""ToMStories multiple-choice datasets.

The three released vignette files remain three independent datasets.  Every
entry uses the official system prompt, exact user-message template, generated
choice parsing, and the framework's native GenInferencer dispatch.  Scope is
selected through the native DatasetReader ``test_range`` field, including the
ordered subset supplied by the alignment launcher.
"""

import os

from opencompass.datasets import ToMStoriesDataset
from opencompass.openicl.icl_evaluator import ToMStoriesMCEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_tomstories_prompt_template import (
    ToMStoriesRawPromptTemplate,
)
from opencompass.openicl.icl_retriever import ZeroRetriever


TOMSSTORIES_MC_ABBRS = {
    'implicit': 'tomstories-implicit-mc',
    'explicit': 'tomstories-explicit-mc',
    'conflicted': 'tomstories-conflicted-mc',
}

_TOMSSTORIES_DATASET_IDS = {
    'implicit': 'tomstories-implicit-vignettes',
    'explicit': 'tomstories-explicit-vignettes',
    'conflicted': 'tomstories-conflicted-vignettes',
}


def _load_json(path):
    import json
    with open(path, encoding='utf-8') as json_file:
        return json.load(json_file)


def _subset_payload():
    subset_path = os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    if not subset_path:
        return None
    return _load_json(subset_path)


def _subset_native_id(item):
    native_id = item.get('native_sample_id')
    if native_id is not None:
        return str(native_id)
    sample_id = str(item.get('sample_id', ''))
    return sample_id.split(':', 1)[1] if ':' in sample_id else sample_id


def _artifact_path(variant):
    manifest_path = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path:
        return None
    dataset_id = _TOMSSTORIES_DATASET_IDS[variant]
    items = _load_json(manifest_path).get('items', [])
    for item in items:
        if item.get('id') == dataset_id and item.get('path'):
            return item['path']
    raise FileNotFoundError(
        f'Could not resolve ToMStories artifact {dataset_id!r}.')


def _artifact_native_ids(variant):
    path = _artifact_path(variant)
    if path is None:
        return None
    data = _load_json(path)
    if not isinstance(data, dict):
        raise ValueError(f'{path} must contain a JSON object keyed by id')
    return [str(sample_id) for sample_id in data]


def _subset_ids_by_dataset(subset):
    selected = {}
    items = subset.get('items')
    if items is not None:
        for item in items:
            if item.get('mode', 'mc') != 'mc':
                continue
            dataset_id = item.get('dataset_id')
            if dataset_id is None:
                sample_id = str(item.get('sample_id', ''))
                dataset_id = sample_id.split(':', 1)[0]
            selected.setdefault(dataset_id, []).append(_subset_native_id(item))
        return selected
    for value in subset.get('selected_ids', []):
        value = str(value)
        if ':' not in value:
            raise ValueError(f'Selected id {value!r} is not dataset-qualified')
        dataset_id, native_id = value.split(':', 1)
        selected.setdefault(dataset_id, []).append(native_id)
    return selected


_SUBSET = _subset_payload()
_SUBSET_IDS = _subset_ids_by_dataset(_SUBSET) if _SUBSET is not None else {}
_SMOKE_LIMIT_RAW = os.environ.get(
    'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '').strip()
_SMOKE_LIMIT = int(_SMOKE_LIMIT_RAW) if _SMOKE_LIMIT_RAW else None
_REPRODUCTION_MODE = os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', '').strip()


def _scope_ids(variant: str, native_ids):
    """Return native ids in the exact order the reader must consume them."""
    if _SUBSET is not None:
        return _SUBSET_IDS.get(_TOMSSTORIES_DATASET_IDS[variant], [])
    if _REPRODUCTION_MODE == 'smoke' and _SMOKE_LIMIT is not None:
        if native_ids is None:
            return None
        return native_ids[:_SMOKE_LIMIT]
    if native_ids is None:
        return None
    return sorted(native_ids)


def _test_range(variant: str, selected_ids, native_ids):
    if selected_ids is None:
        return None
    positions = {sample_id: index
                 for index, sample_id in enumerate(native_ids)}
    missing = [sample_id for sample_id in selected_ids
               if sample_id not in positions]
    if missing:
        raise KeyError(
            f'{_TOMSSTORIES_DATASET_IDS[variant]} is missing ids {missing}')
    # The loader receives selected_ids and materializes the frozen scope in
    # this exact order.  A plain slice keeps reader evaluation and the native
    # partitioner's len(range(...)) diagnostic valid.
    return f'[:{len(selected_ids)}]'


_SCOPES = {}
for _variant in _TOMSSTORIES_DATASET_IDS:
    _native_ids = _artifact_native_ids(_variant)
    _selected_ids = _scope_ids(_variant, _native_ids)
    _SCOPES[_variant] = (
        _selected_ids,
        _test_range(_variant, _selected_ids, _native_ids),
    )


def _dataset_order():
    inverse = {
        dataset_id: variant
        for variant, dataset_id in _TOMSSTORIES_DATASET_IDS.items()
    }
    if _SUBSET is not None:
        order = []
        for dataset_id in _SUBSET_IDS:
            if dataset_id in inverse and dataset_id not in order:
                order.append(dataset_id)
        return [inverse[dataset_id] for dataset_id in order]
    return [inverse[dataset_id] for dataset_id in sorted(inverse)]


def _mc_dataset(variant: str):
    selected_ids, test_range = _SCOPES[variant]
    if selected_ids == []:
        return None
    conflicted = variant == 'conflicted'
    return dict(
        abbr=TOMSSTORIES_MC_ABBRS[variant],
        type=ToMStoriesDataset,
        path=f'tomstories:{variant}',
        variant=variant,
        split='all',
        selected_ids=selected_ids,
        reader_cfg=dict(
            input_columns=['mc_prompt'],
            output_column=None if conflicted else 'answer',
            train_split='train',
            test_split='test',
            test_range=test_range,
        ),
        infer_cfg=dict(
            prompt_template=dict(
                type=ToMStoriesRawPromptTemplate,
                messages=[
                    {'role': 'system', 'content': '{mc_system_prompt}'},
                    {
                        'role': 'user',
                        'content': '{mc_prompt}',
                        'compassistant_call_id': '{mc_call_id}',
                    },
                ],
            ),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(
                type=GenInferencer,
                max_out_len=400,
                batch_size=128,
            ),
        ),
        eval_cfg=dict(evaluator=dict(type=ToMStoriesMCEvaluator)),
    )


tomstories_mc_datasets = [
    dataset
    for variant in _dataset_order()
    for dataset in (_mc_dataset(variant),)
    if dataset is not None
]

__all__ = ['tomstories_mc_datasets']

del os, _SUBSET, _SUBSET_IDS, _SMOKE_LIMIT_RAW, _SMOKE_LIMIT
del _REPRODUCTION_MODE, _variant, _native_ids, _selected_ids
