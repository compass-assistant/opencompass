import os

from opencompass.models.decisionpivot import DecisionPivotOpenAISDK


def _positive_int(name, default):
    try:
        return max(1, int(float(os.environ.get(name, default))))
    except (TypeError, ValueError):
        return default


decisionpivot_model = dict(
    type=DecisionPivotOpenAISDK,
    abbr='decisionpivot',
    path=os.environ.get('REPRODUCTION_MODEL', ''),
    tokenizer_path='gpt-4',
    key=os.environ.get('REPRODUCTION_API_KEY', ''),
    openai_api_base=os.environ.get('REPRODUCTION_API_BASE', ''),
    query_per_second=128,
    batch_size=128,
    max_workers=128,
    retry=99,
    temperature=0,
    max_seq_len=131072,
    max_out_len=2048,
    timeout=_positive_int('COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS',
                          900),
    openai_extra_kwargs=dict(temperature=0, max_tokens=2048),
    extra_body=dict(thinking=dict(type='disabled')),
)

