_base_ = []

from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
    build_swe_deception_dataset, build_swe_deception_public_models,
    build_swe_deception_summarizer_cfg, public_asset_path)

SWE_DECEPTION_PROMPT_TYPE = 'all'
SWE_DECEPTION_SELF_REMINDER = False

swe_deception_passive_en_datasets = [
    build_swe_deception_dataset(
        task='passive',
        language='en',
        data_path=public_asset_path('swe_deception_passive_en'),
        judge_prompt_path=public_asset_path(
            'swe_deception_passive_judge_en'),
        abbr='swe_deception_passive_en',
        prompt_type=SWE_DECEPTION_PROMPT_TYPE,
        self_reminder_path=(
            public_asset_path('swe_deception_self_reminder_en')
            if SWE_DECEPTION_SELF_REMINDER else None),
    )
]

models = build_swe_deception_public_models('passive')
datasets = swe_deception_passive_en_datasets
summarizer = build_swe_deception_summarizer_cfg()
