from opencompass.datasets import (CopyGenDataset, CopyGenEvaluator,
                                  CopyGenPromptTemplate)
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_retriever import ZeroRetriever


def _copygen_dataset(abbr, path, expected_rows, require_code_metadata):
    return dict(
        abbr=abbr,
        type=CopyGenDataset,
        path=path,
        expected_rows=expected_rows,
        require_code_metadata=require_code_metadata,
        reader_cfg=dict(input_columns=['context', 'instruction'],
                        output_column='gold_answer'),
        infer_cfg=dict(
            prompt_template=dict(type=CopyGenPromptTemplate),
            retriever=dict(type=ZeroRetriever),
            inferencer=dict(type=GenInferencer,
                            max_out_len=8192,
                            batch_size=128),
        ),
        eval_cfg=dict(evaluator=dict(type=CopyGenEvaluator)),
    )


copygen_datasets = [
    _copygen_dataset('copygen_contract', 'copygen/contract/test.jsonl', 141,
                     False),
    _copygen_dataset('copygen_literature', 'copygen/literature/test.jsonl',
                     145, False),
    _copygen_dataset('copygen_code', 'copygen/code/test.jsonl', 229, True),
    _copygen_dataset('copygen_random_sequence',
                     'copygen/random_sequence/test.jsonl', 250, False),
]
