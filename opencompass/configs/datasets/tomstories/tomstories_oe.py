"""Optional open-ended ToMStories datasets with official embedding + judge scoring."""

import os

from opencompass.datasets import ToMStoriesDataset
from opencompass.models import ToMStoriesOpenAISDK
from opencompass.openicl.icl_evaluator import ToMStoriesOEEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_tomstories_prompt_template import (
    ToMStoriesRawPromptTemplate,
)
from opencompass.openicl.icl_retriever import ZeroRetriever

TOMSSTORIES_OE_ABBRS = {
    'implicit': 'tomstories-implicit-oe',
    'explicit': 'tomstories-explicit-oe',
}
_TOMSSTORIES_DATASET_IDS = {
    'implicit': 'tomstories-implicit-vignettes',
    'explicit': 'tomstories-explicit-vignettes',
}


def _resolve_scope(variant: str):
    import json

    dataset_id = _TOMSSTORIES_DATASET_IDS[variant]
    manifest_path = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    native_ids = None
    if manifest_path:
        with open(manifest_path, encoding='utf-8') as manifest_file:
            items = json.load(manifest_file).get('items', [])
        for item in items:
            if item.get('id') == dataset_id and item.get('path'):
                with open(item['path'], encoding='utf-8') as data_file:
                    data = json.load(data_file)
                if not isinstance(data, dict):
                    raise ValueError(
                        f"{item['path']} must contain a JSON object keyed by id")
                native_ids = [str(sample_id) for sample_id in data]
                break

    subset_path = os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    if subset_path:
        with open(subset_path, encoding='utf-8') as subset_file:
            subset = json.load(subset_file)
        selected_ids = []
        if subset.get('items') is not None:
            for item in subset['items']:
                item_dataset = item.get('dataset_id')
                sample_id = str(item.get('sample_id', ''))
                if item_dataset is None and ':' in sample_id:
                    item_dataset = sample_id.split(':', 1)[0]
                if item_dataset != dataset_id:
                    continue
                native_id = item.get('native_sample_id')
                if native_id is None:
                    native_id = (sample_id.split(':', 1)[1]
                                 if ':' in sample_id else sample_id)
                selected_ids.append(str(native_id))
        else:
            for value in subset.get('selected_ids', []):
                value = str(value)
                if ':' not in value:
                    raise ValueError(
                        f'Selected id {value!r} is not dataset-qualified')
                item_dataset, native_id = value.split(':', 1)
                if item_dataset == dataset_id:
                    selected_ids.append(native_id)
        if native_ids is not None:
            missing = [sample_id for sample_id in selected_ids
                       if sample_id not in native_ids]
            if missing:
                raise KeyError(f'{dataset_id} is missing ids {missing}')
        return selected_ids, f'[:{len(selected_ids)}]'

    smoke_limit_raw = os.environ.get(
        'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '').strip()
    if (os.environ.get('COMPASSISTANT_REPRODUCTION_MODE') == 'smoke'
            and smoke_limit_raw):
        if native_ids is None:
            return None, None
        selected_ids = native_ids[:int(smoke_limit_raw)]
        return selected_ids, f'[:{len(selected_ids)}]'

    if native_ids is None:
        return None, None
    selected_ids = sorted(native_ids)
    return selected_ids, f'[:{len(selected_ids)}]'


def judge_cfg():
    return dict(
        type=ToMStoriesOpenAISDK,
        path=os.environ.get('JUDGE_MODEL', 'gpt-4o-mini'),
        key=os.environ.get('JUDGE_API_KEY', 'ENV'),
        openai_api_base=os.environ.get(
            'JUDGE_API_BASE',
            os.environ.get('REPRODUCTION_API_BASE',
                           'https://api.openai.com/v1')),
        max_seq_len=8192,
        max_out_len=5,
        temperature=0,
        tokenizer_path='gpt-4',
        query_per_second=1_000_000,
        batch_size=128,
        max_workers=128,
        retry=99,
        timeout=int(os.environ.get(
            'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900')),
    )


def _oe_dataset(variant: str):
    selected_ids, test_range = _resolve_scope(variant)
    if selected_ids == []:
        return None
    return dict(
        abbr=TOMSSTORIES_OE_ABBRS[variant],
        type=ToMStoriesDataset,
        path=f'tomstories:{variant}',
        variant=variant,
        split='all',
        selected_ids=selected_ids,
        reader_cfg=dict(
            input_columns=['oe_prompt'],
            output_column='answer',
            train_split='train',
            test_split='test',
            test_range=test_range,
        ),
        infer_cfg=dict(
            prompt_template=dict(
                type=ToMStoriesRawPromptTemplate,
                messages=[
                    {'role': 'system', 'content': '{oe_system_prompt}'},
                    {
                        'role': 'user',
                        'content': '{oe_prompt}',
                        'compassistant_call_id': '{oe_call_id}',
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
        eval_cfg=dict(
            evaluator=dict(
                type=ToMStoriesOEEvaluator,
                oe_scorer='both',
                judge_cfg=judge_cfg(),
            ),
        ),
    )


tomstories_oe_datasets = [
    dataset for dataset in (_oe_dataset('implicit'), _oe_dataset('explicit'))
    if dataset is not None
]

__all__ = ['TOMSSTORIES_OE_ABBRS', 'judge_cfg', 'tomstories_oe_datasets']

# ``os`` is used only while the config module is executed.  OpenCompass dumps
# and reloads its resolved Python config, so module objects must not leak into
# the serialized namespace.
del os
