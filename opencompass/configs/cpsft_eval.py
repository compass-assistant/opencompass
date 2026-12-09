from mmengine.config import read_base

with read_base():
    from .datasets.cpsft.cpsft_gen import cpsft_datasets  # noqa: F401, F403
    from .datasets.cpsft.cpsft_gen_7a1c9e import target_model_cfg  # noqa: F401, F403

models = [target_model_cfg]
datasets = cpsft_datasets
