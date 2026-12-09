"""Portable API model configuration for ETC-Bench.

The native recipe is:

    opencompass --models etc_bench_openai_api --datasets etc_bench_gen

Model identity, endpoint, credentials and timeout come from operator
environment configuration. They can also be edited in this file.
"""

import os

from opencompass.datasets import ETCBenchOpenAISDK


_model_name = (
    os.environ.get('ETC_BENCH_MODEL')
    or os.environ.get('REPRODUCTION_MODEL')
    or '')
_api_base = (
    os.environ.get('ETC_BENCH_API_BASE')
    or os.environ.get('REPRODUCTION_API_BASE')
    or '')
_api_key = (
    os.environ.get('ETC_BENCH_API_KEY')
    or os.environ.get('REPRODUCTION_API_KEY')
    or 'ENV')
_timeout = float(
    os.environ.get('ETC_BENCH_TIMEOUT')
    or os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS')
    or 3600)


models = [
    dict(
        type=ETCBenchOpenAISDK,
        abbr='etc_bench',
        path=_model_name,
        key=_api_key,
        openai_api_base=_api_base,
        tokenizer_path='gpt-4',
        max_seq_len=1000000,
        max_out_len=256,
        temperature=0.0,
        query_per_second=1000,
        batch_size=128,
        max_workers=128,
        retry=99,
        timeout=_timeout,
        extra_body=dict(chat_template_kwargs=dict(enable_thinking=False)),
    )
]
