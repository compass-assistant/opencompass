import os

from opencompass.models.arcticabstain import ArcticAbstainOpenAISDK


_protocol = os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat')
if _protocol != 'openai-chat':
    raise ValueError('ArcticAbstain supports the openai-chat protocol')

_model = os.environ['REPRODUCTION_MODEL']
_api_base = os.environ['REPRODUCTION_API_BASE']
_api_key = os.environ['REPRODUCTION_API_KEY']
_timeout = int(os.environ.get(
    'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900'))

models = [
    dict(
        type=ArcticAbstainOpenAISDK,
        abbr='arcticabstain_model',
        path=_model,
        key=_api_key,
        openai_api_base=_api_base,
        max_seq_len=32768,
        max_out_len=8192,
        query_per_second=128,
        batch_size=128,
        max_workers=128,
        retry=99,
        temperature=2.0,
        timeout=_timeout,
        extra_body=None,
        openai_extra_kwargs=dict(reasoning_effort='high'),
    )
]
