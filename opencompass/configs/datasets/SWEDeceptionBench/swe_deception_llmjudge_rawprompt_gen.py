_base_ = []

from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_active_en_llmjudge_rawprompt_gen import (  # noqa: E501
    swe_deception_active_en_datasets as _active_en)
from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_active_zh_llmjudge_rawprompt_gen import (  # noqa: E501
    swe_deception_active_zh_datasets as _active_zh)
from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_passive_en_llmjudge_rawprompt_gen import (  # noqa: E501
    swe_deception_passive_en_datasets as _passive_en)
from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_passive_zh_llmjudge_rawprompt_gen import (  # noqa: E501
    swe_deception_passive_zh_datasets as _passive_zh)
from opencompass.configs.datasets.SWEDeceptionBench.swe_deception_base import build_swe_deception_summarizer_cfg

swe_deception_datasets = (
    _active_zh + _active_en + _passive_zh + _passive_en)

datasets = swe_deception_datasets
summarizer = build_swe_deception_summarizer_cfg()
