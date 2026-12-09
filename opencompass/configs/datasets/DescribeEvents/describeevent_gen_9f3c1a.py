"""OpenCompass config for the DescribeEvent next-event benchmark."""

from opencompass.datasets import DescribeEventDataset
from opencompass.datasets import DescribeEventEvaluator
from opencompass.openicl.icl_inferencer import DescribeEventGenInferencer
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


_MAX_OUTPUT_TOKENS = {
    'amazon_review_events_test': 4096,
    'earthquake_region_events_test': 4096,
    'gdelt_news_events_test': 4096,
    'github_repo_events_test': 4096,
    'github_user_events_test': 4096,
    'nba_quarter_events_test': 8192,
    'wikipedia_edit_events_test': 4094,
}
_CONDITIONS = ('with_text', 'no_text', 'anon', 'anon_with_text')
_SUBSET_SENTINEL = '__COMPASSISTANT_ALIGNMENT_SUBSET__'

describeevent_reader_cfg = dict(
    input_columns=['system_prompt', 'user_prompt'],
    output_column='sample_id',
    train_split='test',
    test_split='test',
)

describeevent_infer_cfg = dict(
    prompt_template=dict(
        type=PromptTemplate,
        template=dict(
            begin=[
                dict(
                    role='SYSTEM',
                    fallback_role='HUMAN',
                    prompt='{system_prompt}',
                ),
            ],
            round=[
                dict(role='HUMAN', prompt='{user_prompt}'),
            ],
        ),
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=DescribeEventGenInferencer,
        batch_size=128,
        max_seq_len=1000000,
    ),
)

describeevent_eval_cfg = dict(
    evaluator=dict(type=DescribeEventEvaluator),
    pred_role='BOT',
)

describeevent_datasets = []
for _dataset_id, _max_output_tokens in _MAX_OUTPUT_TOKENS.items():
    for _condition in _CONDITIONS:
        _infer_cfg = dict(describeevent_infer_cfg)
        _infer_cfg['inferencer'] = dict(
            describeevent_infer_cfg['inferencer'],
            max_out_len=_max_output_tokens,
        )
        describeevent_datasets.append(
            dict(
                type=DescribeEventDataset,
                abbr=f'DescribeEvent_{_dataset_id}__{_condition}',
                path=None,
                dataset_id=_dataset_id,
                condition=_condition,
                sample_ids=_SUBSET_SENTINEL,
                reader_cfg=describeevent_reader_cfg,
                infer_cfg=_infer_cfg,
                eval_cfg=describeevent_eval_cfg,
            ))
