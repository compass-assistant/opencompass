import os
import os.path as osp

from mmengine.config import read_base

from opencompass.models.deepsea_api import DeepSEAOpenAISDK
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask

with read_base():
    from opencompass.configs.datasets.deepsea.deepsea_gen import \
        deepsea_datasets

if os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat') != 'openai-chat':
    raise ValueError('DeepSEA API execution requires REPRODUCTION_PROTOCOL=openai-chat')

_timeout = int(
    float(os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                         '900')))

models = [
    dict(
        abbr='deepsea_model',
        type=DeepSEAOpenAISDK,
        path=os.environ['REPRODUCTION_MODEL'],
        key='ENV',
        openai_api_base=os.environ['REPRODUCTION_API_BASE'],
        temperature=0.0,
        openai_extra_kwargs=dict(temperature=0.0),
        batch_size=128,
        max_workers=128,
        retry=99,
        query_per_second=1000000,
        tokenizer_path='gpt-4',
        max_seq_len=1000000,
        mode='none',
        timeout=_timeout,
    )
]

datasets = deepsea_datasets

infer = dict(
    partitioner=dict(type=NumWorkerPartitioner, num_worker=1),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(type=OpenICLInferTask)),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner, n=1),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(type=OpenICLEvalTask, dump_details=True)),
)

work_dir = osp.join(
    os.environ.get('DEEPSEA_WORK_DIR', 'outputs'), 'deepsea')

del os, osp
