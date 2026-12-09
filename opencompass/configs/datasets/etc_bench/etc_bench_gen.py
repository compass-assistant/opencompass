"""ETC-Bench generative configuration.

Use the companion model configuration with the native OpenCompass CLI:

    opencompass --models etc_bench_openai_api --datasets etc_bench_gen

Set ETC_BENCH_MODEL, ETC_BENCH_API_BASE, ETC_BENCH_API_KEY and
ETC_BENCH_TIMEOUT for the operator-selected endpoint. The companion selects
ETCBenchOpenAISDK with greedy temperature=0.0, disabled thinking and the fixed
256-token output cap required by the benchmark.
"""

from opencompass.datasets import (ETCBenchDataset, ETCBenchEvaluator,
                                  ETCBenchPromptTemplate)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever


etc_bench_reader_cfg = dict(
    input_columns=['text'],
    output_column=None,
)

etc_bench_infer_cfg = dict(
    prompt_template=dict(
        type=ETCBenchPromptTemplate,
        messages=[
            dict(
                role='system',
                content=(
                    'You are an ASR post-processing normalizer. Rewrite the '
                    'given transcript into one deterministic shared written '
                    'form so that reference and hypothesis transcripts of the '
                    'same speech become identical: restore punctuation and '
                    'casing, drop fillers, stutters and repetitions, and write '
                    'numbers and symbols by written convention. Keep all other '
                    'content unchanged. Output only the normalized text, with '
                    'no explanation, quotes, JSON or markup.')),
            dict(role='user', content='{text}'),
        ],
    ),
    retriever=dict(type=ZeroRetriever),
    inferencer=dict(
        type=GenInferencer,
        max_out_len=256,
    ),
)

etc_bench_eval_cfg = dict(
    evaluator=dict(
        type=ETCBenchEvaluator,
        encoder='xlm-roberta-large',
        encoder_lang='en',
        idf=False,
        rescale_with_baseline=False,
        delta=0.10,
        epsilon=1e-6,
        batch_size=64,
    ),
    pred_postprocessor=dict(type='etc_bench'),
)

etc_bench_datasets = [
    dict(
        type=ETCBenchDataset,
        abbr='etc_bench',
        path='opencompass/etc_bench',
        reader_cfg=etc_bench_reader_cfg,
        infer_cfg=etc_bench_infer_cfg,
        eval_cfg=etc_bench_eval_cfg,
    )
]
