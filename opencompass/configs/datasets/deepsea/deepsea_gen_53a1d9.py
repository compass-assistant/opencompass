import json
import os

from opencompass.datasets import (DeepSEACrossSumDataset,
                                  DeepSEACrossSumEvaluator,
                                  DeepSEAIndoMMLUDataset,
                                  DeepSEAIndoMMLUEvaluator,
                                  DeepSEAMGSMDataset,
                                  DeepSEAMGSMEvaluator,
                                  DeepSEAWMT24Dataset,
                                  DeepSEAWMT24Evaluator,
                                  DeepSEAXQuADDataset,
                                  DeepSEAXQuADEvaluator)
from opencompass.models.deepsea_api import DeepSEACallIdGenInferencer
from opencompass.openicl import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

_TASK_SPECS = {
    'mgsm': (DeepSEAMGSMDataset, DeepSEAMGSMEvaluator, 'answer',
             'deepsea_mgsm'),
    'indommlu': (DeepSEAIndoMMLUDataset, DeepSEAIndoMMLUEvaluator, 'answer',
                 'deepsea_indommlu'),
    'xquad': (DeepSEAXQuADDataset, DeepSEAXQuADEvaluator, 'reference',
              'deepsea_xquad'),
    'crosssum': (DeepSEACrossSumDataset, DeepSEACrossSumEvaluator, 'summary',
                 'deepsea_crosssum'),
    'wmt24': (DeepSEAWMT24Dataset, DeepSEAWMT24Evaluator, 'target',
              'deepsea_wmt24'),
}


def _manifest_paths():
    manifest = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest:
        return {}
    with open(manifest, 'r', encoding='utf-8') as file:
        payload = json.load(file)
    paths = {}
    for item in payload.get('items', []):
        dataset_id = item.get('id', '')
        if dataset_id.startswith('deepsea-'):
            paths[dataset_id[len('deepsea-'):]] = item.get('path')
    return paths


def _task_path(task):
    env_name = f'DEEPSEA_{task.upper()}_PATH'
    path = os.environ.get(env_name) or _manifest_paths().get(task)
    return path or None


_requested = os.environ.get('DEEPSEA_TASKS')
_tasks = [task.strip() for task in _requested.split(',')] if _requested else [
    'mgsm', 'indommlu', 'xquad', 'crosssum', 'wmt24'
]
_subset_file = os.environ.get('DEEPSEA_SUBSET_FILE') or None
_validate = os.environ.get('DEEPSEA_VALIDATE', '1').lower() not in (
    '0', 'false', 'no')

deepsea_datasets = []
for _task in _tasks:
    _dataset_type, _evaluator_type, _output_column, _abbr = _TASK_SPECS[_task]
    deepsea_datasets.append(
        dict(
            abbr=_abbr,
            type=_dataset_type,
            path=_task_path(_task),
            subset_file=_subset_file,
            validate=_validate,
            reader_cfg=dict(
                input_columns=['prompt'],
                output_column=_output_column,
                train_split='test',
                test_split='test'),
            infer_cfg=dict(
                prompt_template=dict(
                    type=PromptTemplate, template='{prompt}'),
                retriever=dict(type=ZeroRetriever),
                inferencer=dict(type=DeepSEACallIdGenInferencer)),
            eval_cfg=dict(evaluator=dict(type=_evaluator_type)),
        ))

del _task, _dataset_type, _evaluator_type, _output_column, _abbr
