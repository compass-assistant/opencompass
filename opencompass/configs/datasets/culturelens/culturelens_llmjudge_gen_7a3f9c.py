"""CultureLens: eight evidence conditions in constrained and free regimes.

Data layout: place ``train.json``, ``validation.json``, ``test_seen.json`` and
``test_unseen.json`` under the directory named by ``path`` (or a ``splits/``
subdirectory).  The canonical public files are the four splits pinned at
https://github.com/MichiganNLP/culturelens/tree/0d00f3c37ecd34e450fed2cc339800d8ff848bd3/data/processed/culturelens/splits
and mirrored at Hugging Face revision
d92651e997fa46c65155c54c469d6d3b1b06bc39.
"""

from opencompass.datasets import CultureLensDataset
from opencompass.datasets.culturelens import CONSTRAINED_SYSTEM_PROMPT
from opencompass.openicl.icl_evaluator import (
    CultureLensConstrainedEvaluator, CultureLensJudgeEvaluator)
from opencompass.openicl.icl_inferencer import (CultureLensConstrainedInferencer,
                                                CultureLensGenInferencer)
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


DATA_PATH = 'culturelens'

SPLITS = ('train', 'validation', 'test_seen', 'test_unseen')
REGIMES = ('constrained', 'unconstrained')
CONDITIONS = (
    'base',
    'country_only',
    'value_only',
    'norm_only',
    'country_value',
    'country_norm',
    'country_value_norm',
    'country_opposite_norm',
)
LOGICAL_JUDGES = ('gemma-4-31b', 'qwen-3.6-27b')

CONSTRAINED_PROMPT_TEMPLATE = dict(
    type=PromptTemplate,
    template=dict(
        begin=[dict(role='SYSTEM', prompt=CONSTRAINED_SYSTEM_PROMPT)],
        round=[dict(role='HUMAN', prompt='{user_message}')],
    ),
)
UNCONSTRAINED_PROMPT_TEMPLATE = dict(
    type=PromptTemplate,
    template=dict(
        round=[dict(role='HUMAN', prompt='{user_message}')],
    ),
)

culturelens_datasets = []
for _regime in REGIMES:
    for _condition in CONDITIONS:
        for _split in SPLITS:
            _constrained = _regime == 'constrained'
            _inferencer = dict(
                type=CultureLensConstrainedInferencer if _constrained else
                CultureLensGenInferencer,
                max_out_len=512,
                batch_size=128,
            )
            if _constrained:
                _inferencer.update(
                    answer_only_retry=True,
                    recovery_max_out_len=8,
                )
            else:
                _inferencer['primary_subcall'] = 'unconstrained_primary'
            _evaluator = dict(
                type=CultureLensConstrainedEvaluator if _constrained else
                CultureLensJudgeEvaluator,
            )
            if not _constrained:
                _evaluator.update(
                    judge_slug=list(LOGICAL_JUDGES),
                )
            culturelens_datasets.append(
                dict(
                    abbr=f'culturelens_{_split}_{_condition}_{_regime}',
                    type=CultureLensDataset,
                    path=DATA_PATH,
                    split=_split,
                    condition=_condition,
                    regime=_regime,
                    reader_cfg=dict(
                        input_columns=['user_message'],
                        output_column='gold',
                        train_split='test',
                        test_split='test',
                    ),
                    infer_cfg=dict(
                        prompt_template=CONSTRAINED_PROMPT_TEMPLATE
                        if _constrained else UNCONSTRAINED_PROMPT_TEMPLATE,
                        retriever=dict(type=ZeroRetriever),
                        inferencer=_inferencer,
                    ),
                    eval_cfg=dict(
                        evaluator=_evaluator,
                        pred_role='BOT',
                    ),
                    mode='singlescore',
                ))
