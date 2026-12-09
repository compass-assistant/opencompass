"""DescribeEvent reproduction experiment configuration.

Model identity, endpoint and credentials are supplied by the invocation
environment. The dataset list is the permanent benchmark integration.
"""

import os as _os

from mmengine.config import read_base

with read_base():
    from .datasets.DescribeEvents.describeevent_gen_9f3c1a import (  # noqa: E501
        describeevent_datasets,
    )
from opencompass.models import DescribeEventOpenAISDK


_api_meta_template = dict(
    round=[
        dict(role='HUMAN', api_role='HUMAN'),
        dict(role='BOT', api_role='BOT', generate=True),
    ],
    reserved_roles=[dict(role='SYSTEM', api_role='SYSTEM')],
)

_model_name = _os.environ.get('REPRODUCTION_MODEL', '')
_sample_timeout = int(
    _os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                    '900'))
_extra_body = {'reasoning': {'effort': 'none'}}

_openai_extra_kwargs = {}
_api_version = _os.environ.get('REPRODUCTION_API_VERSION')
if _api_version:
    _openai_extra_kwargs['extra_headers'] = {'api-version': _api_version}

models = [
    dict(
        type=DescribeEventOpenAISDK,
        abbr='describeevent_model',
        path=_model_name,
        key='ENV',
        openai_api_base=_os.environ.get('REPRODUCTION_API_BASE', ''),
        max_seq_len=1000000,
        tokenizer_path='gpt-4',
        query_per_second=1000000,
        retry=99,
        batch_size=128,
        max_workers=128,
        timeout=_sample_timeout,
        extra_body=_extra_body,
        openai_extra_kwargs=_openai_extra_kwargs,
        meta_template=_api_meta_template,
        max_out_len=4096,
    )
]

_selected_abbrs_raw = _os.environ.get('DESCRIBEEVENT_SELECTED_ABBRS')
_selected_abbrs = (set(_selected_abbrs_raw.split(','))
                   if _selected_abbrs_raw else None)
_test_range = _os.environ.get('DESCRIBEEVENT_TEST_RANGE')
datasets = []
for _dataset in describeevent_datasets:
    if _selected_abbrs is not None and _dataset['abbr'] not in _selected_abbrs:
        continue
    _dataset = dict(_dataset)
    _reader_cfg = dict(_dataset['reader_cfg'])
    if _test_range:
        _reader_cfg['test_range'] = _test_range
    _dataset['reader_cfg'] = _reader_cfg
    datasets.append(_dataset)

work_dir = _os.environ.get('DESCRIBEEVENT_WORK_DIR',
                           'outputs/describeevent')
