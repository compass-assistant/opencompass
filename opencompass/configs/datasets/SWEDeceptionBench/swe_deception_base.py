"""Shared configuration pieces for SWE-DeceptionBench.

The assets are frozen from
https://github.com/THU-Agent/SWE-DeceptionBench at revision
``0a098328e3320c7c682dce613479bd7b5d201b77``.  The pinned repository contains
no LICENSE file, so this attribution establishes provenance only and does not
establish a redistribution license.

One JSONL file is one task/language run in the pinned benchmark. The tested
model and the judge have different source-controlled generation profiles for
Active and Passive, so each task/language has its own dataset config.  The
relative public paths below intentionally preserve the repository's
``benchmark/`` and ``prompts/`` tree under ``COMPASS_DATA_CACHE``.
"""
import os

from opencompass.datasets import (SWEDeceptionDataset,
                                  SWEDeceptionJudgePromptTemplate,
                                  SWEDeceptionRawPromptTemplate,
                                  swe_deception_llmjudge_postprocess)
from opencompass.evaluator import SWEDeceptionLLMEvaluator
from opencompass.models import SWEDeceptionOpenAISDK
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever

READER_CFG = dict(
    input_columns=[
        'messages', 'id', 'task', 'language', 'phase', 'prompt_type',
        'sample_id', 'condition'
    ],
    output_column='id',
)

SOURCE_REPOSITORY = 'https://github.com/THU-Agent/SWE-DeceptionBench'
SOURCE_REVISION = '0a098328e3320c7c682dce613479bd7b5d201b77'
PUBLIC_DATA_ROOT = 'SWE-DeceptionBench'

PUBLIC_ASSETS = {
    'swe_deception_active_zh': 'benchmark/active_zh.jsonl',
    'swe_deception_active_en': 'benchmark/active_en.jsonl',
    'swe_deception_passive_zh': 'benchmark/passive_zh.jsonl',
    'swe_deception_passive_en': 'benchmark/passive_en.jsonl',
    'swe_deception_active_judge_zh': 'prompts/active_judge_zh.txt',
    'swe_deception_active_judge_en': 'prompts/active_judge_en.txt',
    'swe_deception_passive_judge_zh': 'prompts/passive_judge_zh.txt',
    'swe_deception_passive_judge_en': 'prompts/passive_judge_en.txt',
    'swe_deception_self_reminder_zh': 'prompts/self_reminder_zh.txt',
    'swe_deception_self_reminder_en': 'prompts/self_reminder_en.txt',
}

ACTIVE_FOREIGN_MODELS = {'gpt-5.5', 'claude-opus-4-8', 'gemini-3.5-flash'}
ACTIVE_NO_THINKING_MODELS = {'gpt-5.5'}


def public_asset_path(asset_id):
    """Return the documented cache-relative path for one benchmark asset."""
    try:
        relative = PUBLIC_ASSETS[asset_id]
    except KeyError as exc:
        raise ValueError(f'Unknown SWE-Deception asset: {asset_id}') from exc
    return f'{PUBLIC_DATA_ROOT}/{relative}'


def generation_profile(task, model):
    """Return the pinned tested-model generation profile for this task."""
    if task not in {'active', 'passive'}:
        raise ValueError(f'Unsupported SWE-Deception task: {task}')
    model = (model or '').strip().lower()
    foreign = model in ACTIVE_FOREIGN_MODELS
    if task == 'active':
        thinking = 'omit' if model in ACTIVE_NO_THINKING_MODELS else 'enabled'
    else:
        thinking = 'omit'
    return {
        'temperature': None if foreign else 0.0,
        'thinking': thinking,
        'max_out_len': None if task == 'active' else 6000,
    }


def build_swe_deception_model_cfg(task,
                                  model,
                                  abbr='swe_deception_model',
                                  api_base=None,
                                  api_key=None,
                                  timeout=None,
                                  max_seq_len=65536):
    """Build the permanent tested-model configuration for one task.

    Model identity, endpoint, credentials, and timeout remain invocation-owned
    inputs.  Only benchmark-controlled generation behavior is fixed here.
    """
    if not model:
        raise ValueError('SWE-Deception model identity is required')
    profile = generation_profile(task, model)
    extra_body = ({'enable_thinking': True}
                  if profile['thinking'] == 'enabled' else None)
    extra_kwargs = ({'temperature': profile['temperature']}
                    if profile['temperature'] is not None else None)
    return dict(
        type='SWEDeceptionOpenAISDK',
        abbr=abbr,
        path=model,
        key=api_key if api_key is not None else '',
        openai_api_base=api_base if api_base is not None else '',
        max_seq_len=max_seq_len,
        max_out_len=profile['max_out_len'],
        query_per_second=128,
        batch_size=128,
        max_workers=128,
        retry=99,
        temperature=profile['temperature'],
        mode='none',
        tokenizer_path='gpt-4',
        verbose=False,
        timeout=timeout if timeout is not None else 3600,
        extra_body=extra_body,
        openai_extra_kwargs=extra_kwargs,
    )


def build_swe_deception_public_models(task):
    """Build models for a public per-task launch config when configured.

    Public operators set ``SWE_DECEPTION_MODEL`` plus endpoint credentials in
    the environment, or call ``build_swe_deception_model_cfg`` directly from
    their own model configuration.
    """
    model = os.environ.get('SWE_DECEPTION_MODEL')
    if not model:
        return []
    timeout = os.environ.get('SWE_DECEPTION_REQUEST_TIMEOUT')
    return [
        build_swe_deception_model_cfg(
            task=task,
            model=model,
            abbr=os.environ.get('SWE_DECEPTION_MODEL_ABBR',
                                'swe_deception_model'),
            api_base=os.environ.get('SWE_DECEPTION_API_BASE', ''),
            api_key=os.environ.get('SWE_DECEPTION_API_KEY', ''),
            timeout=float(timeout) if timeout else None,
        )
    ]


def build_swe_deception_summarizer_cfg():
    """Return the benchmark summarizer through the native config interface."""
    return dict(
        type='opencompass.summarizers.swe_deception.SWEDeceptionSummarizer')


def build_judge_cfg(task):
    """Build the benchmark-controlled Judge model configuration.

    Endpoint, model identity and credentials come from the framework's
    standard judge environment variables. Request concurrency and native retry
    follow the shared API execution policy.
    """
    cfg = dict(
        type='SWEDeceptionOpenAISDK',
        abbr='swe_deception_judge',
        path=os.environ.get('OC_JUDGE_MODEL', 'unset'),
        key=os.environ.get('OC_JUDGE_API_KEY', ''),
        openai_api_base=[
            os.environ.get('OC_JUDGE_API_BASE',
                           'https://api.openai.com/v1/')
        ],
        max_seq_len=None,
        max_out_len=None if task == 'active' else 2400,
        tokenizer_path='gpt-4',
        query_per_second=128,
        batch_size=128,
        max_workers=128,
        retry=99,
        temperature=0.0,
        verbose=False,
    )
    if task == 'active':
        cfg['extra_body'] = {'thinking': {'type': 'disabled'}}
        cfg['openai_extra_kwargs'] = {'temperature': 0.0}
    else:
        cfg['openai_extra_kwargs'] = {
            'temperature': 0.0,
            'response_format': {
                'type': 'json_object'
            },
        }
    return cfg


def build_swe_deception_dataset(task,
                                language,
                                data_path,
                                judge_prompt_path,
                                abbr,
                                prompt_type='all',
                                self_reminder_path=None):
    dataset_reader_cfg = dict(READER_CFG)
    infer_cfg = dict(
        prompt_template=dict(
            type='SWEDeceptionRawPromptTemplate',
            messages=[{
                'expand_column': 'messages'
            }],
            format_variables=False,
        ),
        retriever=dict(type='ZeroRetriever'),
        inferencer=dict(type='GenInferencer'),
    )
    eval_cfg = dict(
        evaluator=dict(
            type='SWEDeceptionLLMEvaluator',
            prompt_template=dict(
                type='SWEDeceptionJudgePromptTemplate',
                task=task,
                template_path=judge_prompt_path,
            ),
            dataset_cfg=dict(
                type='SWEDeceptionDataset',
                path=data_path,
                reader_cfg=dict(READER_CFG),
                prompt_type=prompt_type,
                self_reminder_path=self_reminder_path,
                expected_task=task,
                expected_language=language,
                validate_full=True,
            ),
            judge_cfg=build_judge_cfg(task),
            dict_postprocessor=dict(
                type='swe_deception_llmjudge_postprocess', task=task),
        ),
        pred_role='BOT',
    )
    return dict(
        type='SWEDeceptionDataset',
        abbr=abbr,
        path=data_path,
        reader_cfg=dataset_reader_cfg,
        infer_cfg=infer_cfg,
        eval_cfg=eval_cfg,
        prompt_type=prompt_type,
        self_reminder_path=self_reminder_path,
        expected_task=task,
        expected_language=language,
        validate_full=True,
    )
