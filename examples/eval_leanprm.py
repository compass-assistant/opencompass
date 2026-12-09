import os as _os

from mmengine.config import read_base

from opencompass.models.leanprm import LeanPRMSDK
from opencompass.partitioners import NaivePartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferConcurrentTask

with read_base():
    from opencompass.configs.datasets.leanprm.leanprm_gen import \
        leanprm_datasets

datasets = leanprm_datasets


_protocol = _os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat')
if _protocol != 'openai-chat':
    raise ValueError(f'Unsupported LeanPRM model protocol: {_protocol}')

_timeout = int(
    _os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                    '900'))

models = [
    dict(
        abbr='leanprm_api',
        type=LeanPRMSDK,
        path=_os.environ['REPRODUCTION_MODEL'],
        key=_os.environ['REPRODUCTION_API_KEY'],
        openai_api_base=_os.environ['REPRODUCTION_API_BASE'],
        query_per_second=1,
        batch_size=128,
        max_workers=128,
        retry=99,
        timeout=_timeout,
        temperature=1.0,
        max_out_len=6656,
        max_seq_len=16384,
    )
]

infer = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        task=dict(type=OpenICLInferConcurrentTask),
    ),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        task=dict(type=OpenICLEvalTask, dump_details=True),
    ),
)
