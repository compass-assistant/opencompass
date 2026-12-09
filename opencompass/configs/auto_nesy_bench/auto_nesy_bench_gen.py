"""Full OpenCompass configuration for the frozen auto-nesy-bench experiment.

Model identity, endpoint, credentials and timeout are environment-injected by
Core.  The benchmark-controlled prompt, 32768-token cap, parsing, one initial
generation plus five correction rounds, and scoring stay fixed in the imported
dataset and model configs.
"""

from mmengine.config import read_base

with read_base():
    from opencompass.configs.datasets.auto_nesy_bench.auto_nesy_bench_gen import (
        auto_nesy_bench_datasets,
    )
    from opencompass.configs.models.auto_nesy_bench.auto_nesy_bench_chat import (
        auto_nesy_bench_models,
    )

models = auto_nesy_bench_models
datasets = auto_nesy_bench_datasets
