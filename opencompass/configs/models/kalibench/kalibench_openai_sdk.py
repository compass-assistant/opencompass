import os

from opencompass.models import KaliBenchOpenAISDK


KALIBENCH_META_TEMPLATE = dict(
    round=[
        dict(role='SYSTEM', api_role='SYSTEM'),
        dict(role='HUMAN', api_role='HUMAN'),
        dict(role='BOT', api_role='BOT', generate=True),
    ],
)


models = [
    dict(
        type=KaliBenchOpenAISDK,
        abbr='kalibench-model',
        path=os.environ.get('REPRODUCTION_MODEL', 'kalibench-model'),
        key=os.environ.get('REPRODUCTION_API_KEY', 'ENV'),
        openai_api_base=os.environ.get(
            'REPRODUCTION_API_BASE', 'https://api.openai.com/v1/'),
        max_seq_len=65536,
        max_out_len=4096,
        meta_template=KALIBENCH_META_TEMPLATE,
        batch_size=128,
        max_workers=128,
        retry=99,
        temperature=0.2,
        mode='none',
        timeout=int(os.environ.get(
            'COMPASSISTANT_ALIGNMENT_PER_SAMPLE_TIMEOUT_SECONDS', '900')),
        extra_body=dict(
            top_p=1.0,
            repetition_penalty=1.0,
            seed=3407,
        ),
    )
]
