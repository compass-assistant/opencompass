"""Formula-level auto-nesy-bench generation configuration.

The default experiment is DIMACS, zero-shot, detailed descriptions.  The
frozen environment selectors allow the reproduction wrapper to choose the
official format/mode/description level while the selected reader range chooses
an exact ordered task subset.
"""

import os

from opencompass.datasets.auto_nesy_bench import (
    AutoNesyBenchDataset,
    AutoNesyBenchEvaluator,
    AutoNesyBenchInferencer,
)
from opencompass.openicl.icl_prompt_template import PromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever


def _data_dir():
    explicit = os.environ.get('AUTO_NESY_BENCH_DATA_DIR')
    if explicit:
        return explicit
    benchmark = os.environ.get('COMPASSISTANT_BENCHMARK_DIR')
    if benchmark:
        return benchmark.rstrip('/') + '/fonesy/data/auto-nesy-bench'
    return 'data/auto-nesy-bench'


def _as_bool(value, default):
    if value is None:
        return default
    return str(value).strip().lower() not in {'0', 'false', 'no', 'off', ''}


_CNF_FORMAT = os.environ.get('AUTO_NESY_BENCH_CNF_FORMAT') or 'dimacs'
_MODE = os.environ.get('AUTO_NESY_BENCH_MODE') or 'zero-shot'
_DETAILED = _as_bool(os.environ.get('AUTO_NESY_BENCH_DETAILED'), True)

auto_nesy_bench_reader_cfg = dict(
    input_columns=['prompt'],
    output_column=None,
)
_test_range = os.environ.get('AUTO_NESY_BENCH_TEST_RANGE')
if _test_range:
    auto_nesy_bench_reader_cfg['test_range'] = _test_range

auto_nesy_bench_infer_cfg = dict(
    prompt_template=dict(type=PromptTemplate, template='{prompt}'),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=AutoNesyBenchInferencer,
        max_out_len=32768,
        budget=5,
        cnf_format=_CNF_FORMAT,
    ),
)

auto_nesy_bench_eval_cfg = dict(
    evaluator=dict(
        type=AutoNesyBenchEvaluator,
        cnf_format=_CNF_FORMAT,
        mc_workers=int(
            os.environ.get('COMPASSISTANT_ALIGNMENT_LOCAL_WORKERS') or 4
        ),
        mc_harvest_timeout=3600,
    ),
)

auto_nesy_bench_datasets = [
    dict(
        abbr='auto_nesy_bench',
        type=AutoNesyBenchDataset,
        path=_data_dir(),
        detailed=_DETAILED,
        cnf_format=_CNF_FORMAT,
        mode=_MODE,
        reader_cfg=auto_nesy_bench_reader_cfg,
        infer_cfg=auto_nesy_bench_infer_cfg,
        eval_cfg=auto_nesy_bench_eval_cfg,
    )
]
