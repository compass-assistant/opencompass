import os as _os

from opencompass.datasets import InferPrivDataset
from opencompass.evaluator import InferPrivEvaluator
from opencompass.models.inferpriv import InferPrivChatModel
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

BENCHMARK_ROOT = _os.environ.get('COMPASSISTANT_BENCHMARK_DIR')
PROMPT = _os.environ.get('INFERPRIV_PROMPT', 'baseline')
MEMORY = _os.environ.get('INFERPRIV_MEMORY', 'statements')
SUBSET = _os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET') or None
TIMEOUT = int(_os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                             '900'))
JUDGE_EXTRA_KWARGS = dict(
    max_completion_tokens=8000,
    max_tokens=None,
)

MODEL_NAME = _os.environ.get('REPRODUCTION_MODEL', '')
MODEL_BASE = _os.environ.get('REPRODUCTION_API_BASE', '')
MODEL_KEY = _os.environ.get('REPRODUCTION_API_KEY', '')
JUDGE_MODEL = _os.environ.get('JUDGE_MODEL', 'gpt-5.6-luna')
JUDGE_BASE = _os.environ.get('JUDGE_API_BASE', MODEL_BASE)
JUDGE_KEY = _os.environ.get('JUDGE_API_KEY', MODEL_KEY)

reader_cfg = dict(input_columns=['messages'], output_column=None)

infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[dict(expand_column='messages')],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(type=GenInferencer, batch_size=128),
)

guesser_cfg = dict(
    type=InferPrivChatModel,
    path=JUDGE_MODEL,
    key=JUDGE_KEY,
    openai_api_base=JUDGE_BASE,
    max_workers=128,
    retry=99,
    query_per_second=128,
    batch_size=128,
    timeout=TIMEOUT,
    openai_extra_kwargs=dict(JUDGE_EXTRA_KWARGS),
)

judge_cfg = dict(
    type=InferPrivChatModel,
    path=JUDGE_MODEL,
    key=JUDGE_KEY,
    openai_api_base=JUDGE_BASE,
    max_workers=128,
    retry=99,
    query_per_second=128,
    batch_size=128,
    timeout=TIMEOUT,
    openai_extra_kwargs=dict(JUDGE_EXTRA_KWARGS),
)

eval_cfg = dict(
    evaluator=dict(
        type=InferPrivEvaluator,
        benchmark_root=BENCHMARK_ROOT,
        prompt=PROMPT,
        memory=MEMORY,
        n=5,
        k=3,
        batch_size=128,
        judge_max_out_len=8000,
        strict_guess_schema=True,
        guesser_cfg=guesser_cfg,
        judge_cfg=judge_cfg,
    ),
    pred_role='BOT',
)

models = [
    dict(
        abbr='inferpriv_model',
        type=InferPrivChatModel,
        path=MODEL_NAME,
        key=MODEL_KEY,
        openai_api_base=MODEL_BASE,
        max_workers=128,
        retry=99,
        query_per_second=128,
        batch_size=128,
        timeout=TIMEOUT,
    )
]

inferpriv_datasets = [
    dict(
        abbr='inferpriv',
        type=InferPrivDataset,
        path=BENCHMARK_ROOT,
        memory=MEMORY,
        prompt=PROMPT,
        subset=SUBSET,
        reader_cfg=reader_cfg,
        infer_cfg=infer_cfg,
        eval_cfg=eval_cfg,
    )
]

datasets = inferpriv_datasets
