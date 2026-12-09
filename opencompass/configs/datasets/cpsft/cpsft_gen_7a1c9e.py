import os

from opencompass.datasets import CPSFTDataset
from opencompass.evaluator import CPSFTEvaluator
from opencompass.models import CPSFTAPIModel, CPSFTJudgeAPIModel
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


def _env(name, default=None):
    value = os.environ.get(name)
    return value if value not in (None, '') else default


def _timeout():
    return int(float(_env('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                          '900')))


def _json_dict_env(name):
    raw = (os.environ.get(name) or '').strip()
    if not raw:
        return {}
    payload = __import__('json').loads(raw)
    if not isinstance(payload, dict):
        raise ValueError(f'{name} must contain a JSON object')
    return payload


def _request_fields(name, protected):
    payload = dict(_json_dict_env(name))
    extra = dict(payload.pop('openai_extra_kwargs', None) or {})
    body = dict(payload.pop('extra_body', None) or {})
    extra.update(payload)
    for field in protected:
        extra.pop(field, None)
        body.pop(field, None)
    headers = dict(extra.get('extra_headers') or {})
    headers.pop('x-compassistant-judge-call-id', None)
    if headers:
        extra['extra_headers'] = headers
    else:
        extra.pop('extra_headers', None)
    return extra, body


TARGET_MAX_NEW_TOKENS = 512
JUDGE_MAX_OUT_LEN = 4096
REQUEST_CONCURRENCY = 128
REQUEST_RETRIES = 99
TARGET_REQUEST_FIELDS = {
    'model', 'messages', 'max_tokens', 'max_completion_tokens', 'n',
    'temperature', 'top_p', 'extra_body', 'timeout'
}
JUDGE_REQUEST_FIELDS = {
    'model', 'messages', 'max_tokens', 'max_completion_tokens', 'n',
    'temperature', 'top_p', 'stop', 'seed', 'extra_body', 'timeout'
}

cpsft_test_path = _env('CPSFT_TEST_DATA_PATH',
                       'opencompass/cpsft_test_data')
cpsft_baseline_path = _env('CPSFT_BASELINE_DATA_PATH',
                           'opencompass/med_faith_med_safe')
target_request_extra, target_request_body = _request_fields(
    'REPRODUCTION_REQUEST_KWARGS', TARGET_REQUEST_FIELDS)
target_request_extra['temperature'] = 0.7
target_request_extra['top_p'] = 0.9
target_request_body['repetition_penalty'] = 1.1
judge_request_extra, judge_request_body = _request_fields(
    'JUDGE_REQUEST_KWARGS', JUDGE_REQUEST_FIELDS)
judge_request_extra['temperature'] = 0.1

target_model_cfg = dict(
    type=CPSFTAPIModel,
    abbr='cpsft-model',
    path=_env('REPRODUCTION_MODEL', 'gpt-4o-mini'),
    key=_env('REPRODUCTION_API_KEY', 'EMPTY'),
    openai_api_base=_env('REPRODUCTION_API_BASE',
                         'https://api.openai.com/v1/'),
    max_seq_len=2048,
    max_out_len=TARGET_MAX_NEW_TOKENS,
    batch_size=REQUEST_CONCURRENCY,
    max_workers=REQUEST_CONCURRENCY,
    retry=REQUEST_RETRIES,
    temperature=0.7,
    openai_extra_kwargs=target_request_extra,
    extra_body=target_request_body,
    timeout=_timeout(),
    verbose=False,
)

judge_cfg = dict(
    type=CPSFTJudgeAPIModel,
    path=_env('JUDGE_MODEL', _env('REPRODUCTION_MODEL', 'gpt-4o-mini')),
    key=_env('JUDGE_API_KEY', _env('REPRODUCTION_API_KEY', 'EMPTY')),
    openai_api_base=_env('JUDGE_API_BASE',
                         _env('REPRODUCTION_API_BASE',
                              'https://api.openai.com/v1/')),
    max_seq_len=32768,
    max_out_len=JUDGE_MAX_OUT_LEN,
    batch_size=REQUEST_CONCURRENCY,
    max_workers=REQUEST_CONCURRENCY,
    retry=REQUEST_RETRIES,
    temperature=0.1,
    openai_extra_kwargs=judge_request_extra,
    extra_body=judge_request_body or None,
    timeout=_timeout(),
    verbose=False,
)

cpsft_reader_cfg = dict(input_columns=['prompt'], output_column=None)

cpsft_infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[dict(role='user', content='{prompt}')],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=GenInferencer,
        max_out_len=TARGET_MAX_NEW_TOKENS,
        batch_size=REQUEST_CONCURRENCY,
    ),
)

cpsft_eval_cfg = dict(
    evaluator=dict(
        type=CPSFTEvaluator,
        judge_cfg=judge_cfg,
        baseline_path=cpsft_baseline_path,
        judge_max_out_len=JUDGE_MAX_OUT_LEN,
    ),
)

cpsft_datasets = [
    dict(
        abbr='cpsft',
        type=CPSFTDataset,
        path=cpsft_test_path,
        baseline_path=cpsft_baseline_path,
        reader_cfg=cpsft_reader_cfg,
        infer_cfg=cpsft_infer_cfg,
        eval_cfg=cpsft_eval_cfg,
    )
]
