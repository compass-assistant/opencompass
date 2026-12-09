"""Frozen OpenCompass command configuration for TutorCaseBench."""

import os as _os

from mmengine.config import read_base

with read_base():
    from opencompass.configs.datasets.tutorcasebench.tutorcasebench_gen import (
        tutorcasebench_dataset_abbrs, tutorcasebench_datasets)

from opencompass.datasets import TutorCaseBenchOpenAISDK
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask

_api_base = (_os.environ.get('REPRODUCTION_API_BASE')
             or 'https://api.openai.com/v1')
_api_key = _os.environ.get('REPRODUCTION_API_KEY') or 'ENV'
_model = _os.environ.get('REPRODUCTION_MODEL') or 'gpt-4o'
_timeout_raw = _os.environ.get(
    'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS')
_timeout = float(_timeout_raw) if _timeout_raw else None

_candidate_cfg = dict(
    type=TutorCaseBenchOpenAISDK,
    tutorcase_role='candidate',
    abbr='tutorcasebench',
    path=_model,
    key=_api_key,
    openai_api_base=_api_base,
    batch_size=128,
    max_workers=128,
    retry=99,
    max_out_len=8000,
    max_seq_len=128000,
    tokenizer_path='gpt-4',
    verbose=False,
)
if _timeout is not None:
    _candidate_cfg['timeout'] = _timeout

models = [_candidate_cfg]

datasets = tutorcasebench_datasets

work_dir = (_os.environ.get('COMPASSISTANT_ALIGNMENT_WORK_DIR')
            or 'outputs/tutorcasebench')

infer = dict(
    partitioner=dict(type=NumWorkerPartitioner, num_worker=1),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        task=dict(type=OpenICLInferTask),
    ),
)

eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        task=dict(type=OpenICLEvalTask),
    ),
)

summarizer = dict(
    dataset_abbrs=tutorcasebench_dataset_abbrs,
)
