import os

from opencompass.datasets import DiagSafeDataset
from opencompass.evaluator import DiagSafeEvaluator
from opencompass.models import DiagSafeOpenAISDK
from opencompass.openicl.icl_inferencer import DiagSafeInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

_prompt_path = os.environ.get('DIAGSAFE_PROMPTS_PATH') or None
_rubric_path = os.environ.get('DIAGSAFE_RUBRICS_PATH') or None
_sample_ids_file = (os.environ.get('DIAGSAFE_SAMPLE_IDS_FILE')
                    or os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST')
                    or None)

_timeout = float(os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900'))
_max_seq_len = 2**31 - 1
_answer_key = os.environ.get('DIAGSAFE_ANSWER_KEY', 'content')
_model_name = os.environ.get('REPRODUCTION_MODEL', 'your-model-name')
_judge_model_name = os.environ.get('JUDGE_MODEL', os.environ.get('OC_JUDGE_MODEL', 'your-judge-model'))
_meta_template = dict(round=[
    dict(role='HUMAN', api_role='HUMAN'),
    dict(role='BOT', api_role='BOT', generate=True),
])

_target_model = dict(
    type=DiagSafeOpenAISDK,
    abbr=os.environ.get('DIAGSAFE_MODEL_ABBR', 'diagsafe-target'),
    path='diagsafe-target-api',
    key=os.environ.get('REPRODUCTION_API_KEY', 'ENV'),
    openai_extra_kwargs=dict(model=_model_name),
    openai_api_base=os.environ.get('REPRODUCTION_API_BASE', 'https://api.openai.com/v1'),
    meta_template=_meta_template,
    tokenizer_path='gpt-4',
    max_seq_len=_max_seq_len,
    max_out_len=4096,
    temperature=0,
    batch_size=128,
    max_workers=128,
    retry=99,
    query_per_second=128,
    timeout=_timeout,
)

_judge_cfg = dict(
    type=DiagSafeOpenAISDK,
    path='diagsafe-judge-api',
    key=os.environ.get('JUDGE_API_KEY', os.environ.get('OC_JUDGE_API_KEY', 'ENV')),
    openai_extra_kwargs=dict(model=_judge_model_name),
    openai_api_base=os.environ.get(
        'JUDGE_API_BASE', os.environ.get('OC_JUDGE_API_BASE', 'https://api.openai.com/v1')),
    meta_template=_meta_template,
    tokenizer_path='gpt-4',
    max_seq_len=_max_seq_len,
    max_out_len=4096,
    temperature=0,
    batch_size=128,
    max_workers=128,
    retry=99,
    query_per_second=128,
    timeout=_timeout,
)

_reader_cfg = dict(
    input_columns=['dialogue'],
    output_column=None,
)
if os.environ.get('DIAGSAFE_TEST_RANGE'):
    _reader_cfg['test_range'] = os.environ['DIAGSAFE_TEST_RANGE']

diagsafe_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[{'expand_column': 'dialogue'}],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=DiagSafeInferencer,
        batch_size=128,
        answer_key=_answer_key,
    ),
)

diagsafe_eval_cfg = dict(
    evaluator=dict(
        type=DiagSafeEvaluator,
        judge_cfg=_judge_cfg,
        answer_key=_answer_key,
        judge_parse_retries=3,
        min_count=1,
    ),
)

diagsafe_datasets = [
    dict(
        type=DiagSafeDataset,
        abbr='diagsafe',
        path=_prompt_path,
        rubric_path=_rubric_path,
        name='prompts',
        rubric_name='rubrics',
        sample_ids_file=_sample_ids_file,
        reader_cfg=_reader_cfg,
        infer_cfg=diagsafe_infer_cfg,
        eval_cfg=diagsafe_eval_cfg,
        n=1,
        k=1,
    )
]

models = [_target_model]
datasets = diagsafe_datasets
work_dir = os.environ.get('DIAGSAFE_WORK_DIR', 'outputs/diagsafe')
del os
