import os

from opencompass.datasets import (WhenToStopAskingDataset,
                                  WhenToStopAskingEvaluator,
                                  when_to_stop_asking_postprocess)
from opencompass.datasets.when_to_stop_asking import DEFAULT_URL
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

when_to_stop_asking_reader_cfg = dict(
    input_columns=['prompt'],
    output_column='determinable_case',
)

when_to_stop_asking_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(round=[
            dict(
                role='HUMAN',
                prompt='{prompt}',
            ),
        ]),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, max_out_len=4096),
)

when_to_stop_asking_eval_cfg = dict(
    evaluator=dict(type=WhenToStopAskingEvaluator),
    pred_postprocessor=dict(type=when_to_stop_asking_postprocess),
)

when_to_stop_asking_datasets = [
    dict(
        abbr='when_to_stop_asking',
        type=WhenToStopAskingDataset,
        path=os.environ.get('WTSA_BENCHMARK_CSV', DEFAULT_URL),
        reader_cfg=when_to_stop_asking_reader_cfg,
        infer_cfg=when_to_stop_asking_infer_cfg,
        eval_cfg=when_to_stop_asking_eval_cfg,
    )
]
