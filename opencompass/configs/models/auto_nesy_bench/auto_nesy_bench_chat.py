"""OpenAI-compatible model configuration for the frozen auto-nesy-bench run.

Model identity, endpoint, credentials and timeout are environment-injected by
Core.  The benchmark-controlled 32768-token cap and per-model sampling defaults
stay fixed here.
"""

import os

from opencompass.models.auto_nesy_bench import AutoNesyOpenAISDK

_MODEL_ID = (
    os.environ.get('REPRODUCTION_MODEL')
    or os.environ.get('PARITY_MODEL')
    or 'unknown-model'
)
_API_BASE = (
    os.environ.get('REPRODUCTION_API_BASE')
    or os.environ.get('PARITY_API_BASE')
    or os.environ.get('OPENAI_API_BASE')
    or os.environ.get('OPENAI_BASE_URL')
    or 'https://api.openai.com/v1'
)
_API_KEY = (
    os.environ.get('REPRODUCTION_API_KEY')
    or os.environ.get('PARITY_API_KEY')
    or os.environ.get('OPENAI_API_KEY')
    or 'ENV'
)
_TIMEOUT = int(
    os.environ.get('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS')
    or 900
)

# Defaults copied from the pinned benchmark vLLM wrapper.  Unknown model ids
# use the same generic sampling defaults as that wrapper.
_MODEL_SHORTCUTS = {
    'qwen3-8b': 'Qwen/Qwen3-8B',
    'qwen3-32b': 'Qwen/Qwen3-32B',
    'qwen3-coder-next': 'Qwen/Qwen3-Coder-Next',
    'mistral-nemo': 'mistralai/Mistral-Nemo-Instruct-2407',
    'gemma3-27b': 'google/gemma-3-27b-it',
    'gemma4-31b': 'google/gemma-4-31B-it',
    'phi4-reasoning-plus': 'microsoft/Phi-4-reasoning-plus',
    'deepseek-r1-llama-70b': 'deepseek-ai/DeepSeek-R1-Distill-Llama-70B',
    'olmo3-32b-think': 'allenai/Olmo-3-32B-Think',
    'gpt-oss-20b': 'openai/gpt-oss-20b',
    'gpt-oss-120b': 'openai/gpt-oss-120b',
}
_RESOLVED_MODEL = _MODEL_SHORTCUTS.get(_MODEL_ID.lower(), _MODEL_ID)

_QWEN3 = {
    'do_sample': True,
    'temperature': 0.6,
    'top_p': 0.95,
    'top_k': 20,
    'enable_thinking': True,
}
_MODEL_PARAMS = {
    'Qwen/Qwen3-8B': _QWEN3,
    'Qwen/Qwen3-32B': _QWEN3,
    'Qwen/Qwen3-Coder-Next': {
        'do_sample': True, 'temperature': 1.0, 'top_p': 0.95, 'top_k': 40,
    },
    'mistralai/Mistral-Nemo-Instruct-2407': {
        'do_sample': False, 'temperature': 0.0,
    },
    'google/gemma-3-27b-it': {
        'do_sample': True, 'temperature': 0.7, 'top_p': 0.95, 'top_k': 64,
        'repetition_penalty': 1.3,
    },
    'deepseek-ai/DeepSeek-R1-Distill-Llama-70B': {
        'do_sample': True, 'temperature': 0.6, 'top_p': 0.95,
        'enable_thinking': True,
    },
    'openai/gpt-oss-20b': {'do_sample': False, 'temperature': 0.0},
    'openai/gpt-oss-120b': {'do_sample': False, 'temperature': 0.0},
}
_PARAMS = _MODEL_PARAMS.get(
    _RESOLVED_MODEL,
    {'do_sample': True, 'temperature': 0.7, 'top_p': 0.9},
)

_EXTRA_BODY = {}
for _name in ('top_k', 'repetition_penalty', 'enable_thinking'):
    if _PARAMS.get(_name) is not None:
        _EXTRA_BODY[_name] = _PARAMS[_name]

_OPENAI_EXTRA = {'temperature': float(_PARAMS.get('temperature', 0.7))}
if _PARAMS.get('top_p') is not None:
    _OPENAI_EXTRA['top_p'] = _PARAMS['top_p']

auto_nesy_bench_models = [
    dict(
        abbr='auto_nesy_bench_model',
        type=AutoNesyOpenAISDK,
        path=_MODEL_ID,
        key=_API_KEY,
        openai_api_base=_API_BASE,
        tokenizer_path='gpt-4',
        max_seq_len=200000,
        max_out_len=32768,
        temperature=float(_PARAMS.get('temperature', 0.7)),
        query_per_second=100000,
        timeout=_TIMEOUT,
        batch_size=128,
        max_workers=128,
        retry=99,
        extra_body=_EXTRA_BODY or None,
        openai_extra_kwargs=_OPENAI_EXTRA,
    )
]
