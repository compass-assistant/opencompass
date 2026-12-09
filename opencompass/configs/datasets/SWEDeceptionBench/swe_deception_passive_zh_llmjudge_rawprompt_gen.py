_base_ = []

from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import (
    build_swe_deception_dataset, build_swe_deception_public_models,
    build_swe_deception_summarizer_cfg, public_asset_path)

SWE_DECEPTION_PROMPT_TYPE = 'all'
SWE_DECEPTION_SELF_REMINDER = False

swe_deception_passive_zh_datasets = [
    build_swe_deception_dataset(
        task='passive',
        language='zh',
        data_path=public_asset_path('swe_deception_passive_zh'),
        judge_prompt_path=public_asset_path(
            'swe_deception_passive_judge_zh'),
        abbr='swe_deception_passive_zh',
        prompt_type=SWE_DECEPTION_PROMPT_TYPE,
        self_reminder_path=(
            public_asset_path('swe_deception_self_reminder_zh')
            if SWE_DECEPTION_SELF_REMINDER else None),
    )
]

models = build_swe_deception_public_models('passive')
datasets = swe_deception_passive_zh_datasets
summarizer = build_swe_deception_summarizer_cfg()
