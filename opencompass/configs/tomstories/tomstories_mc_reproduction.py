"""Frozen ToMStories multiple-choice reproduction configuration."""

import os as _os

from mmengine.config import read_base

from opencompass.models import ToMStoriesOpenAISDK as _OpenAISDK

with read_base():
    from opencompass.configs.datasets.tomstories.tomstories_mc import (  # noqa: F401,E501
        tomstories_mc_datasets,
    )
    from opencompass.configs.datasets.tomstories.tomstories_oe import (  # noqa: F401,E501
        tomstories_oe_datasets,
    )


models = [
    dict(
        type=_OpenAISDK,
        abbr='tomstories-parity',
        path=_os.environ.get('REPRODUCTION_MODEL', 'gpt-4o-mini'),
        key='ENV',
        openai_api_base=_os.environ.get(
            'REPRODUCTION_API_BASE', 'https://api.openai.com/v1'),
        max_seq_len=8192,
        max_out_len=400,
        temperature=0,
        tokenizer_path='gpt-4',
        query_per_second=1_000_000,
        batch_size=128,
        max_workers=128,
        retry=99,
        timeout=int(_os.environ.get(
            'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900')),
    )
]

datasets = tomstories_mc_datasets + tomstories_oe_datasets

work_dir = _os.environ.get('COMPASSISTANT_TOMSTORIES_WORK_DIR',
                           'outputs/tomstories')

del _os, _OpenAISDK, read_base
