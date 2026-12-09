import os

from opencompass.datasets import KaliBenchDataset, KaliBenchEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


kalibench_reader_cfg = dict(
    input_columns=['system_prompt', 'user_prompt'],
    output_column='ground_truth_command',
)

_test_range = os.environ.get('KALIBENCH_TEST_RANGE')
if _test_range:
    kalibench_reader_cfg['test_range'] = _test_range

kalibench_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            round=[
                dict(role='SYSTEM', prompt='{system_prompt}'),
                dict(role='HUMAN', prompt='{user_prompt}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=GenInferencer,
        batch_size=128,
        max_out_len=4096,
        save_every=128,
    ),
)

kalibench_eval_cfg = dict(
    evaluator=dict(type=KaliBenchEvaluator),
    pred_role='BOT',
)

kalibench_hinted_datasets = [
    dict(
        type=KaliBenchDataset,
        abbr='kalibench_hinted',
        path=os.environ.get(
            'KALIBENCH_TEST_PATH',
            'KaliBench_data/kalibench_verified_test_5000.jsonl',
        ),
        subtools_path=os.environ.get(
            'KALIBENCH_SUBTOOLS_PATH',
            'KaliBench_data/Kali_Tool_Subtools_UsageCode.jsonl',
        ),
        mode='hinted',
        candidate_tools=1,
        candidate_seed=42,
        max_usage_tokens=8192,
        include_usage_in_prompt=True,
        subset_path=os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET') or None,
        reader_cfg=kalibench_reader_cfg,
        infer_cfg=kalibench_infer_cfg,
        eval_cfg=kalibench_eval_cfg,
    )
]
