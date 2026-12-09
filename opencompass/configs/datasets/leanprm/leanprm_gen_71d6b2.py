import os as _os

from opencompass.datasets import (LeanPRMDataset, LeanPRMEvaluator,
                                  leanprm_api_response_postprocess)
from opencompass.openicl.icl_inferencer import ChatInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


def _subset_sample_ids():
    subset_path = _os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    if not subset_path:
        return None
    with open(subset_path, encoding='utf-8') as handle:
        payload = __import__('json').load(handle)
    sample_ids = payload.get('sample_ids')
    if not sample_ids:
        raise ValueError('COMPASSISTANT_ALIGNMENT_SUBSET contains no sample_ids')
    return sample_ids


leanprm_reader_cfg = dict(input_columns=['dialogue'],
                          output_column='ground_truth',
                          test_split='test')

leanprm_infer_cfg = dict(
    ice_template=dict(type=PromptTemplate, template=''),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=ChatInferencer, max_out_len=6656),
)

leanprm_eval_cfg = dict(
    evaluator=dict(type=LeanPRMEvaluator),
    pred_postprocessor=dict(type=leanprm_api_response_postprocess),
)

_sample_ids = _subset_sample_ids()
_smoke_limit = _os.environ.get('LEANPRM_SMOKE_LIMIT')
if _smoke_limit:
    leanprm_reader_cfg['test_range'] = f'[:{int(_smoke_limit)}]'

leanprm_datasets = [
    dict(
        abbr='leanprm_bench',
        type=LeanPRMDataset,
        path=_os.environ.get('LEANPRM_DATA_PATH', 'pavelslab-nyu/LeanPRM'),
        revision='214ca0eb505bc0a5ee8295a7a267c770529732b3',
        sample_ids=_sample_ids,
        reader_cfg=leanprm_reader_cfg,
        infer_cfg=leanprm_infer_cfg,
        eval_cfg=leanprm_eval_cfg,
        n=1,
    )
]
