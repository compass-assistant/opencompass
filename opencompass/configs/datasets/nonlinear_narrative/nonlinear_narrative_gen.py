from os import environ, path

from opencompass.datasets import (DATASET_ID, NonlinearNarrativeDataset,
                                  NonlinearNarrativeEvaluator,
                                  NonlinearNarrativeInferencer,
                                  NonlinearNarrativeOpenAISDK)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


timeout_seconds = int(
    environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900'))
smoke_limit = environ.get(
    'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '').strip()


model_id = environ.get('REPRODUCTION_MODEL', '')
model_api_base = environ.get('REPRODUCTION_API_BASE', '')
model_api_key = environ.get('REPRODUCTION_API_KEY', '')

judge_model_id = (
    environ.get('JUDGE_MODEL') or environ.get('OC_JUDGE_MODEL') or '')
judge_api_base = (
    environ.get('JUDGE_API_BASE') or environ.get('OC_JUDGE_API_BASE')
    or '')
judge_api_key = (
    environ.get('JUDGE_API_KEY') or environ.get('OC_JUDGE_API_KEY') or '')
dataset_path = (
    environ.get('COMPASSISTANT_DATASET_MANIFEST', '').strip() or DATASET_ID)

reader_cfg = dict(
    input_columns=['system', 'prompt'],
    output_column=None,
)
if smoke_limit:
    reader_cfg['test_range'] = f'[0:{int(smoke_limit)}]'

infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[
            {'role': 'system', 'content': '{system}'},
            {'role': 'user', 'content': '{prompt}'},
        ],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=NonlinearNarrativeInferencer,
        batch_size=128,
        max_out_len=8000,
    ),
)

judge_cfg = dict(
    type=NonlinearNarrativeOpenAISDK,
    abbr='nonlinear-narrative-judge',
    path=judge_model_id,
    key=judge_api_key,
    openai_api_base=judge_api_base,
    max_seq_len=131072,
    max_out_len=4000,
    temperature=0.0,
    query_per_second=128,
    batch_size=128,
    max_workers=128,
    retry=99,
    timeout=timeout_seconds,
    extra_body=dict(reasoning=dict(effort='low')),
    openai_extra_kwargs=dict(temperature=0.0),
)

eval_cfg = dict(
    evaluator=dict(
        type=NonlinearNarrativeEvaluator,
        judge_cfg=judge_cfg,
        judge_name='Gemini 3.1 Pro',
        model_id=model_id,
        corpus_path=dataset_path,
    ),
)

model_cfg = dict(
    type=NonlinearNarrativeOpenAISDK,
    abbr='nonlinear-narrative',
    path=model_id,
    key=model_api_key,
    openai_api_base=model_api_base,
    max_seq_len=131072,
    max_out_len=8000,
    temperature=0.0,
    query_per_second=128,
    batch_size=128,
    max_workers=128,
    retry=99,
    timeout=timeout_seconds,
    extra_body=dict(reasoning=dict(effort='low')),
    openai_extra_kwargs=dict(temperature=0.0),
)

dataset_cfg = dict(
    type=NonlinearNarrativeDataset,
    abbr='nonlinear_narrative',
    path=dataset_path,
    reader_cfg=reader_cfg,
    infer_cfg=infer_cfg,
    eval_cfg=eval_cfg,
)

models = [model_cfg]
nonlinear_narrative_datasets = [dataset_cfg]
datasets = nonlinear_narrative_datasets
work_dir = path.join(
    environ.get('COMPASSISTANT_RUN_DIR', '.'),
    'opencompass_nonlinear_narrative',
)

