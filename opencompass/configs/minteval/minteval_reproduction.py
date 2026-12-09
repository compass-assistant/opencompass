from mmengine.config import read_base

with read_base():
    from opencompass.configs.datasets.minteval.minteval_v0_gen_80a10a import (  # noqa: E501
        minteval_v0_datasets,
    )

from opencompass.datasets import MintEvalOpenAISDK

_model_name = __import__('os').environ.get('REPRODUCTION_MODEL', '')
_max_tokens = (8192 if any(
    tag in _model_name.lower()
    for tag in ('qwen2.5-coder-7b', 'qwen2.5-coder-32b')) else 32768)
_frozen_model_extras = {
    'qwen3.8-max': {'reasoning': {'effort': 'low'}},
    'qwen/qwen3.8-max-0902': {'reasoning': {'effort': 'low'}},
    'deepseek-v4-pro': {'reasoning': {'effort': 'high'}},
    'deepseek/deepseek-v4-pro': {'reasoning': {'effort': 'high'}},
}
_timeout = int(
    float(
        __import__('os').environ.get(
            'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900')))

models = [
    dict(
        abbr='minteval-reproduction',
        type=MintEvalOpenAISDK,
        path=_model_name,
        openai_api_base=__import__('os').environ.get(
            'REPRODUCTION_API_BASE', ''),
        key=__import__('os').environ.get('REPRODUCTION_API_KEY', 'EMPTY'),
        tokenizer_path='gpt-4',
        max_seq_len=131072,
        max_out_len=_max_tokens,
        min_out_len=None,
        batch_size=128,
        max_workers=128,
        retry=99,
        query_per_second=1000000,
        temperature=0.0,
        seed=0,
        extra_body=_frozen_model_extras.get(_model_name.lower()),
        timeout=_timeout,
    )
]

datasets = [*minteval_v0_datasets]
work_dir = __import__('os').environ.get('MINTEVAL_OPENCOMPASS_WORK_DIR',
                                              'outputs/minteval')
