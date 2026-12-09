from mmengine.config import read_base

from opencompass.partitioners import NaivePartitioner
from opencompass.runners import LocalRunner
from opencompass.summarizers.decisionpivot import DecisionPivotSummarizer
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask


with read_base():
    from opencompass.configs.datasets.DecisionPivot.decisionpivot_gen import (  # noqa: F401, E501
        decisionpivot_datasets,
    )
    from opencompass.configs.models.decisionpivot.decisionpivot_chat import (  # noqa: F401, E501
        decisionpivot_model,
    )


models = [decisionpivot_model]
datasets = decisionpivot_datasets

infer = dict(
    partitioner=dict(type=NaivePartitioner),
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
        task=dict(type=OpenICLEvalTask, dump_details=True),
    ),
)

_families = (
    'answerable_facts',
    'clause_change',
    'dep_resolve',
    'filter_match',
    'ledger_reconcile',
    'log_count_check',
    'perm_inherit',
    'policy_case',
    'record_rule',
    'sched_conflict',
    'state_goal',
    'toolcall_valid',
    'triage_order',
)

summarizer = dict(
    type=DecisionPivotSummarizer,
    dataset_abbrs=(
        [f'decisionpivot-{family}' for family in _families]
        + ['decisionpivot-core']
    ),
    summary_groups=[dict(
        name='decisionpivot-core',
        subsets=[
            [f'decisionpivot-{family}', 'pair_accuracy']
            for family in _families
        ],
        metric='pair_accuracy_pct',
        transforms={
            f'decisionpivot-{family}': '100 * x'
            for family in _families
        },
    )],
)

work_dir = 'outputs/decisionpivot'

