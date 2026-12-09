import os

from opencompass.datasets import CompanionevalDataset
from opencompass.evaluator import CompanionevalEvaluator
from opencompass.models import (
    CompanionEvalClaudeSDK,
    CompanionEvalOpenAISDK,
)
from opencompass.openicl.icl_inferencer import CompanionevalInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.partitioners import NaivePartitioner, NumWorkerPartitioner
from opencompass.runners import LocalRunner
from opencompass.tasks import OpenICLEvalTask, OpenICLInferTask


def _request_timeout():
    value = os.environ.get(
        'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900')
    try:
        return max(1, int(float(value)))
    except (TypeError, ValueError):
        return 900


def _is_anthropic(protocol):
    return str(protocol).lower().startswith('anthropic')


def _model_cfg(model, base_url, api_key, protocol, temperature):
    if _is_anthropic(protocol):
        return dict(
            type=CompanionEvalClaudeSDK,
            abbr='companioneval_character',
            path=model,
            key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_seq_len=1000000,
            max_out_len=16384,
            query_per_second=128,
            retry=99,
            batch_size=128,
            claude_extra_kwargs=dict(timeout=_request_timeout()),
        )
    return dict(
        type=CompanionEvalOpenAISDK,
        abbr='companioneval_character',
        path=model,
        key=api_key,
        openai_api_base=base_url,
        temperature=temperature,
        max_seq_len=1000000,
        max_out_len=16384,
        tokenizer_path='gpt-4',
        query_per_second=128,
        max_workers=128,
        retry=99,
        batch_size=128,
        timeout=_request_timeout(),
        mode='none',
    )


def _selected_tiers(subset_path):
    if not subset_path:
        return (1, 3, 5, 7)
    try:
        text = open(subset_path, encoding='utf-8').read()
    except OSError:
        return (1, 3, 5, 7)
    tiers = set()
    for chunk in text.split('::K')[1:]:
        if chunk[:1] in ('1', '3', '5', '7'):
            tiers.add(int(chunk[0]))
    selected = tuple(tier for tier in (1, 3, 5, 7) if tier in tiers)
    return selected or (1, 3, 5, 7)


def _smoke_test_range():
    if os.environ.get('COMPASSISTANT_REPRODUCTION_MODE') != 'smoke':
        return None
    value = os.environ.get('COMPASSISTANT_REPRODUCTION_SAMPLE_LIMIT', '10')
    try:
        limit = max(1, int(value))
    except (TypeError, ValueError):
        limit = 10
    return f'[:{limit}]'


_dataset_manifest = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
_subset_path = (os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET')
                or os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'))
_protocol = os.environ.get('REPRODUCTION_PROTOCOL', 'openai-chat')
_character_model = os.environ.get('REPRODUCTION_MODEL', '')
_character_base = os.environ.get('REPRODUCTION_API_BASE', '')
_character_key = os.environ.get('REPRODUCTION_API_KEY', '')
_persona_model = os.environ.get('INTERNAL_EVALUATION_MODEL_0_MODEL', '')
if _character_model and not _persona_model:
    raise ValueError(
        'INTERNAL_EVALUATION_MODEL_0_MODEL is required when a Character '
        'model is selected')
_persona_base = (os.environ.get('INTERNAL_EVALUATION_MODEL_0_API_BASE')
                 or _character_base)
_persona_key = (os.environ.get('INTERNAL_EVALUATION_MODEL_0_API_KEY')
                or _character_key)
_persona_protocol = (os.environ.get('INTERNAL_EVALUATION_MODEL_0_PROTOCOL')
                     or ('anthropic' if 'claude' in _persona_model.lower()
                         else 'openai-chat'))
_judge_protocol = os.environ.get('JUDGE_PROTOCOL', 'openai-chat')
_judge_model = os.environ.get('JUDGE_MODEL', '')
_judge_base = os.environ.get('JUDGE_API_BASE', '')
_judge_key = os.environ.get('JUDGE_API_KEY', '')

character_cfg = _model_cfg(
    _character_model,
    _character_base,
    _character_key,
    _protocol,
    0.7,
)
persona_cfg = _model_cfg(
    _persona_model,
    _persona_base,
    _persona_key,
    _persona_protocol,
    0.7,
)
persona_cfg['abbr'] = 'companioneval_persona'
judge_cfg = _model_cfg(
    _judge_model,
    _judge_base,
    _judge_key,
    _judge_protocol,
    0.0,
)
judge_cfg['abbr'] = 'companioneval_judge'

reader_cfg = dict(input_columns=['sample_id'], output_column=None)
infer_cfg = dict(
    prompt_template=dict(
        type=RawPromptTemplate,
        messages=[{'role': 'user', 'content': '{sample_id}'}],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=CompanionevalInferencer,
        persona_cfg=persona_cfg,
        max_out_len=16384,
        batch_size=128,
        persona_temperature=0.7,
        character_temperature=0.7,
    ),
)
eval_cfg = dict(
    evaluator=dict(
        type=CompanionevalEvaluator,
        judge_cfg=judge_cfg,
        max_out_len=16384,
        batch_size=128,
        judge_temperature=0.0,
    ),
)

_turn_budgets = _selected_tiers(_subset_path)
_smoke_range = _smoke_test_range()
companioneval_datasets = []
for _turn_budget in _turn_budgets:
    _reader_cfg = dict(reader_cfg)
    if _smoke_range is not None:
        _reader_cfg['test_range'] = _smoke_range
    companioneval_datasets.append(
        dict(
            abbr=f'companioneval_k{_turn_budget}',
            type=CompanionevalDataset,
            path='companioneval',
            taxonomy_path='companioneval',
            dataset_manifest=_dataset_manifest,
            subset_path=_subset_path,
            turn_budget=_turn_budget,
            strict_counts=True,
            reader_cfg=_reader_cfg,
            infer_cfg=infer_cfg,
            eval_cfg=eval_cfg,
        ))

models = [character_cfg] if _character_model else []

infer = dict(
    partitioner=dict(type=NumWorkerPartitioner, num_worker=1),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(type=OpenICLInferTask),
    ),
)
eval = dict(
    partitioner=dict(type=NaivePartitioner),
    runner=dict(
        type=LocalRunner,
        max_num_workers=1,
        max_workers_per_gpu=1,
        task=dict(type=OpenICLEvalTask, dump_details=False),
    ),
)
