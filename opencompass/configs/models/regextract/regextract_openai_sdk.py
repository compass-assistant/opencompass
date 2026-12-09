"""Portable native model configuration for the RegExtract dataset card.

The benchmark fixes temperature 0 for every generation request.  Native
OpenAISDK includes ``temperature`` in its standard request branch but omits it
from the reasoning-model request branch, so the same value is also placed in
``openai_extra_kwargs`` and merged into both branches.  Model identity,
endpoint, credentials, and timeout remain external inputs.

For CLI use, set ``REGEXTRACT_MODEL`` and, as needed,
``REGEXTRACT_MODEL_ABBR``, ``REGEXTRACT_API_BASE``, ``REGEXTRACT_API_KEY``,
and ``REGEXTRACT_TIMEOUT``, then select ``--models regextract_openai_sdk``.
Custom model configurations can import :func:`build_regextract_model_cfg`
instead.
"""

import os

from opencompass.models import RegExtractOpenAISDK

REGEXTRACT_MAX_NEW_TOKENS = 8192
REGEXTRACT_TEMPERATURE = 0.0


def build_regextract_model_cfg(
        path,
        key='ENV',
        openai_api_base=None,
        timeout=3600,
        abbr='regextract-model',
        model_type=RegExtractOpenAISDK,
        **overrides):
    """Build a native RegExtract model config with frozen decoding."""
    cfg = dict(
        type=model_type,
        abbr=abbr,
        path=path,
        key=key,
        tokenizer_path='gpt-4',
        max_seq_len=65536,
        max_out_len=REGEXTRACT_MAX_NEW_TOKENS,
        temperature=REGEXTRACT_TEMPERATURE,
        openai_extra_kwargs=dict(temperature=REGEXTRACT_TEMPERATURE),
        batch_size=128,
        max_workers=128,
        retry=99,
        query_per_second=128,
        timeout=timeout,
    )
    if openai_api_base is not None:
        cfg['openai_api_base'] = openai_api_base
    cfg.update(overrides)
    cfg['temperature'] = REGEXTRACT_TEMPERATURE
    extra_kwargs = dict(cfg.get('openai_extra_kwargs') or {})
    extra_kwargs['temperature'] = REGEXTRACT_TEMPERATURE
    cfg['openai_extra_kwargs'] = extra_kwargs
    return cfg


def _models_from_environment():
    path = os.environ.get('REGEXTRACT_MODEL')
    if not path:
        return []
    kwargs = {
        'abbr': os.environ.get('REGEXTRACT_MODEL_ABBR', 'regextract-model'),
        'key': os.environ.get('REGEXTRACT_API_KEY', 'ENV'),
    }
    if os.environ.get('REGEXTRACT_API_BASE'):
        kwargs['openai_api_base'] = os.environ['REGEXTRACT_API_BASE']
    if os.environ.get('REGEXTRACT_TIMEOUT'):
        kwargs['timeout'] = int(os.environ['REGEXTRACT_TIMEOUT'])
    return [build_regextract_model_cfg(path, **kwargs)]


models = _models_from_environment()
