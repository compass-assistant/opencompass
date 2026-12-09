from opencompass.datasets import (MintevalDataset, MintevalEvaluator,
                                  MintevalInferencer)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


_tasks_path = (__import__('os').environ.get('MINTEVAL_TASKS_PATH')
               or 'minteval-v0-tasks')
_prompts_path = (__import__('os').environ.get('MINTEVAL_PROMPTS_PATH')
                 or 'minteval-v0-prompts')
_price_file = (__import__('os').environ.get('MINTEVAL_PRICE_FILE')
               or 'btcusdt-15m-2022-2023')
_subset_path = (
    __import__('os').environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
    or __import__('os').environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'))

_smoke_mode = (__import__('os').environ.get(
    'COMPASSISTANT_REPRODUCTION_MODE', 'execute').lower() == 'smoke')
_smoke_limit = __import__('os').environ.get(
    'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT')
_test_range = (f'[:{int(_smoke_limit)}]'
               if _smoke_mode and _smoke_limit else '')

minteval_v0_reader_cfg = dict(
    input_columns=['messages'],
    output_column='sample_id',
    train_split='test',
    test_split='test',
    test_range=_test_range,
)

minteval_v0_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[dict(expand_column='messages')],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=MintevalInferencer),
)

minteval_v0_eval_cfg = dict(
    evaluator=dict(
        type=MintevalEvaluator,
        price_file=_price_file,
        timeout_s=10.0,
        model_name=__import__('os').environ.get('REPRODUCTION_MODEL', ''),
    ),
    k=1,
)

minteval_v0_datasets = [
    dict(
        abbr='minteval_v0',
        type=MintevalDataset,
        path=_tasks_path,
        prompts_path=_prompts_path,
        price_file=_price_file,
        settings=('open', 'closed'),
        subset_path=_subset_path,
        reader_cfg=minteval_v0_reader_cfg,
        infer_cfg=minteval_v0_infer_cfg,
        eval_cfg=minteval_v0_eval_cfg,
    )
]
