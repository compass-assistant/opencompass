import os

from opencompass.datasets import (ArcticAbstainDataset,
                                  ArcticAbstainEvaluator,
                                  ArcticAbstainInferencer,
                                  ArcticAbstainPromptTemplate)
from opencompass.openicl.icl_retriever import ZeroRetriever


_output_tokens = 8192
_test_range = None
if os.environ.get('COMPASSISTANT_REPRODUCTION_MODE') == 'smoke':
    _raw_limit = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
    if _raw_limit:
        _test_range = f'[0:{int(_raw_limit)}]'

arcticabstain_reader_cfg = dict(
    input_columns=['question'],
    output_column=None,
)
if _test_range is not None:
    arcticabstain_reader_cfg['test_range'] = _test_range

arcticabstain_infer_cfg = dict(
    prompt_template=dict(
        type=ArcticAbstainPromptTemplate,
        arm='high',
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=ArcticAbstainInferencer,
        max_out_len=_output_tokens,
    ),
)

arcticabstain_eval_cfg = dict(
    evaluator=dict(type=ArcticAbstainEvaluator),
)

arcticabstain_datasets = [
    dict(
        abbr='arcticabstain',
        type=ArcticAbstainDataset,
        path='opencompass/arcticqa-v1',
        conditions_path=None,
        prompt_path=None,
        subset_path=os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET'),
        verify_hashes=True,
        strict=True,
        reader_cfg=arcticabstain_reader_cfg,
        infer_cfg=arcticabstain_infer_cfg,
        eval_cfg=arcticabstain_eval_cfg,
    )
]
