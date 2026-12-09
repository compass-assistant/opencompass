from opencompass.models import CultureLensOpenAISDK


api_meta_template = dict(
    round=[
        dict(role='HUMAN', api_role='HUMAN'),
        dict(role='BOT', api_role='BOT', generate=True),
    ],
    reserved_roles=[dict(role='SYSTEM', api_role='SYSTEM')],
)

models = [
    dict(
        abbr='culturelens-gpt-4o',
        type=CultureLensOpenAISDK,
        path='gpt-4o',
        key='ENV',
        openai_api_base='https://api.openai.com/v1',
        meta_template=api_meta_template,
        query_per_second=128,
        max_out_len=512,
        max_seq_len=8192,
        batch_size=128,
        max_workers=128,
        retry=99,
        temperature=0.0,
        timeout=3600,
        openai_extra_kwargs={'top_p': 1.0, 'seed': 42},
    ),
]
