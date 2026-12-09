from mmengine.config import read_base

with read_base():
    from .when_to_stop_asking_gen_4d2f0a import (  # noqa: F401
        when_to_stop_asking_datasets, when_to_stop_asking_eval_cfg,
        when_to_stop_asking_infer_cfg, when_to_stop_asking_reader_cfg)
