from mmengine.config import read_base

with read_base():
    from .companioneval_llmjudge_gen_5b17f0 import (  # noqa: F401, F403
        companioneval_datasets,
        eval,
        infer,
        models,
    )

datasets = companioneval_datasets
