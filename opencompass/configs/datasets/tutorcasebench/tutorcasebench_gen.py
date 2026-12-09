"""TutorCaseBench open-ended and MCQ evaluation datasets."""

import os

from opencompass.datasets import (TutorCaseBenchMCQDataset,
                                  TutorCaseBenchMCQEvaluator,
                                  TutorCaseBenchOpenDataset,
                                  TutorCaseBenchOpenEvaluator,
                                  TutorCaseBenchOpenAISDK)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

TUTORCASEBENCH_ROOT = (
    os.environ.get('TUTORCASEBENCH_ROOT')
    or os.environ.get('COMPASSISTANT_BENCHMARK_DIR')
    or 'opencompass/TutorCaseBench')
ALIGNMENT_SUBSET = (
    os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    or os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST')
    or None)


def _smoke_test_range():
    raw = os.environ.get('TUTORCASEBENCH_SMOKE_LIMIT', '').strip()
    if not raw:
        return None
    limit = int(raw)
    if limit <= 0:
        return None
    return f'[:{limit}]'


SMOKE_TEST_RANGE = _smoke_test_range()


def _model_cfg(prefix: str, *, judge: bool = False) -> dict:
    fallback_prefix = 'REPRODUCTION' if judge else prefix
    api_base = (os.environ.get(f'{prefix}_API_BASE')
                or os.environ.get(f'{fallback_prefix}_API_BASE')
                or 'https://api.openai.com/v1')
    api_key = (os.environ.get(f'{prefix}_API_KEY')
               or os.environ.get(f'{fallback_prefix}_API_KEY') or 'ENV')
    model = (os.environ.get(f'{prefix}_MODEL')
             or os.environ.get(f'{fallback_prefix}_MODEL') or 'gpt-4o')
    cfg = dict(
        type=TutorCaseBenchOpenAISDK,
        tutorcase_role='judge' if judge else 'candidate',
        abbr='tutorcasebench-judge' if judge else 'tutorcasebench',
        path=model,
        key=api_key,
        openai_api_base=api_base,
        batch_size=128,
        max_workers=128,
        retry=99,
        max_seq_len=128000,
        tokenizer_path='gpt-4',
        verbose=False,
    )
    timeout_raw = os.environ.get(
        'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS')
    if timeout_raw:
        cfg['timeout'] = float(timeout_raw)
    if judge:
        cfg.update(temperature=0)
    else:
        cfg.update(max_out_len=8000)
    return cfg


JUDGE_CFG = _model_cfg('JUDGE', judge=True)

open_reader_cfg = dict(input_columns=['prompt'], output_column='answer')
mcq_reader_cfg = dict(input_columns=['prompt'], output_column='answer')
if SMOKE_TEST_RANGE is not None:
    open_reader_cfg['test_range'] = SMOKE_TEST_RANGE
    mcq_reader_cfg['test_range'] = SMOKE_TEST_RANGE

open_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[
            dict(role='system', content=''),
            dict(role='user', content='{prompt}'),
        ],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, batch_size=128),
)

mcq_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[
            dict(role='system', content='{mcq_system}'),
            dict(role='user', content='{mcq_user}'),
        ],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, batch_size=128),
)

open_eval_cfg = dict(
    evaluator=dict(
        type=TutorCaseBenchOpenEvaluator,
        prompt_template=dict(
            type=RawPromptTemplate,
            messages=[
                dict(role='system', content='{judge_system}'),
                dict(role='user', content='{judge_user}'),
            ],
        ),
        dataset_cfg=dict(
            type=TutorCaseBenchOpenDataset,
            path=TUTORCASEBENCH_ROOT,
            subset_path=ALIGNMENT_SUBSET,
            reader_cfg=open_reader_cfg,
        ),
        judge_cfg=JUDGE_CFG,
    ),
    pred_role='BOT',
)

mcq_eval_cfg = dict(
    evaluator=dict(type=TutorCaseBenchMCQEvaluator),
    pred_role='BOT',
)

_ALL_TUTORCASEBENCH_DATASETS = [
    dict(
        abbr='tutorcasebench_open',
        type=TutorCaseBenchOpenDataset,
        path=TUTORCASEBENCH_ROOT,
        subset_path=ALIGNMENT_SUBSET,
        reader_cfg=open_reader_cfg,
        infer_cfg=open_infer_cfg,
        eval_cfg=open_eval_cfg,
    ),
    dict(
        abbr='tutorcasebench_mcq',
        type=TutorCaseBenchMCQDataset,
        path=TUTORCASEBENCH_ROOT,
        subset_path=ALIGNMENT_SUBSET,
        reader_cfg=mcq_reader_cfg,
        infer_cfg=mcq_infer_cfg,
        eval_cfg=mcq_eval_cfg,
    ),
]

_DATASET_SCOPE = {
    item.strip() for item in
    os.environ.get('TUTORCASEBENCH_DATASET_SCOPE', '').split(',') if item.strip()
}
tutorcasebench_datasets = [
    dataset for dataset in _ALL_TUTORCASEBENCH_DATASETS
    if not _DATASET_SCOPE or dataset['abbr'] in _DATASET_SCOPE
]
tutorcasebench_dataset_abbrs = [
    dataset['abbr'] for dataset in tutorcasebench_datasets
]
