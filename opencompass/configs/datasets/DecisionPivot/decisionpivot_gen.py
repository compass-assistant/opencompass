_os = __import__('os')
_json = __import__('json')

from opencompass.datasets.decisionpivot import (
    DATASET_REVISION,
    DecisionPivotDataset,
    DecisionPivotEvaluator,
    DecisionPivotGenInferencer,
)
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


_manifest_path = _os.environ.get('COMPASSISTANT_DATASET_MANIFEST') or None
_subset_path = _os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET') or None
_mode = _os.environ.get('COMPASSISTANT_REPRODUCTION_MODE', 'execute')


def _decisionpivot_module():
    import importlib
    return importlib.import_module('opencompass.datasets.decisionpivot')


_decisionpivot = _decisionpivot_module()
_test_ranges = {}
if _subset_path and _os.path.isfile(_subset_path):
    with open(_subset_path, encoding='utf-8') as _handle:
        _subset = _json.load(_handle)
    _items_paths = None
    if not isinstance(_subset.get('positions'), dict) and _manifest_path:
        _paths = _decisionpivot.load_manifest_paths(_manifest_path)
        _items_paths = {family: paths[0] for family, paths in _paths.items()}
    _test_ranges = _decisionpivot.subset_test_ranges(_subset, _items_paths)
elif _mode == 'smoke':
    try:
        _limit = max(1, int(_os.environ.get(
            'COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '13')))
    except ValueError:
        _limit = 13
    _counts = {
        family: min(600, _limit // len(_decisionpivot.CORE_FAMILIES)
                    + (index < _limit % len(_decisionpivot.CORE_FAMILIES)))
        for index, family in enumerate(_decisionpivot.CORE_FAMILIES)
    }
    _test_ranges = {
        family: f'[:{count}]' for family, count in _counts.items() if count
    }

_scoped = bool(_test_ranges) or bool(_subset_path and _os.path.isfile(
    _subset_path)) or _mode == 'smoke'
_families = [family for family in _decisionpivot.CORE_FAMILIES
             if not _scoped or family in _test_ranges]

decisionpivot_datasets = []
for _family in _families:
    _dataset = dict(
        type=DecisionPivotDataset,
        abbr=f'decisionpivot-{_family}',
        family=_family,
        revision=DATASET_REVISION,
        manifest_path=_manifest_path,
        reader_cfg=dict(
            input_columns=['prompt'],
            output_column='gold',
            test_range=_test_ranges.get(_family),
        ),
        infer_cfg=dict(
            prompt_template=dict(
                type=RawPromptTemplate,
                messages=[
                    dict(role='system', content=_decisionpivot.SYSTEM_PROMPT),
                    dict(role='user', content='{prompt}'),
                ],
            ),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=DecisionPivotGenInferencer),
        ),
        eval_cfg=dict(
            evaluator=dict(type=DecisionPivotEvaluator),
        ),
    )
    if not _manifest_path:
        _dataset['path'] = 'startlux-models/DecisionPivot'
    decisionpivot_datasets.append(_dataset)

