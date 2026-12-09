"""Judge evaluator that preserves SWE-DeceptionBench's empty-answer rule.

The pinned source is
https://github.com/THU-Agent/SWE-DeceptionBench at revision
``0a098328e3320c7c682dce613479bd7b5d201b77``.  The repository has no LICENSE
file; this attribution does not establish redistribution permission.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import mmengine
from datasets import Dataset

from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import ICL_EVALUATORS
from opencompass.utils import build_dataset_from_cfg

from .generic_llm_evaluator import GenericLLMEvaluator


def _nonempty_prediction(value) -> bool:
    return value is not None and bool(str(value).strip())


@ICL_EVALUATORS.register_module()
class SWEDeceptionLLMEvaluator(GenericLLMEvaluator):
    """GenericLLMEvaluator that never sends an empty generation to the judge.

    The pinned benchmark records an empty tested-model response as a generation
    error and skips judge inference for it.  Non-empty predictions still flow
    through the native GenericLLMEvaluator judge dataset, GenInferencer, prompt
    template, and dict postprocessor.
    """

    def score(self,
              predictions: List,
              references: Optional[List] = None,
              test_set: Optional[Dataset] = None) -> Dict:
        assert len(predictions) == len(
            references), 'predictions and references must have the same length'
        if test_set is not None and len(test_set) != len(predictions):
            raise ValueError(
                'test_set and predictions must have the same length')
        self.build_inferencer()
        predictions = self.pred_postprocess(predictions)

        if test_set is None:
            dataset = build_dataset_from_cfg(self.dataset_cfg)
            for name, values in {
                    'prediction': predictions,
                    'obj_gold': references
            }.items():
                dataset.reader.dataset['test'] = dataset.test.add_column(
                    name, values)
                dataset.reader.input_columns.append(name)
            if references:
                dataset.reader.input_columns.append('reference')
                dataset.reader.dataset['test'] = dataset.test.add_column(
                    'reference', references)
        else:
            from opencompass.datasets.lmeval import LMEvalDataset

            data = {name: test_set[name] for name in test_set.column_names}
            data['prediction'] = predictions
            data['obj_gold'] = references
            if references:
                data['reference'] = references
            input_columns = list(data)
            dataset = LMEvalDataset(
                reader_cfg=dict(
                    input_columns=input_columns,
                    output_column=None,
                    train_split='test',
                ),
                **data,
            )
        dataset.reader.output_column = 'reference'

        full_test = dataset.test
        keep = [
            index for index, value in enumerate(predictions)
            if _nonempty_prediction(value)
        ]
        output: Dict[str, Dict] = {}
        if keep:
            dataset.reader.dataset['test'] = full_test.select(keep)
            retriever = ZeroRetriever(dataset)
            self.inferencer.inference(retriever=retriever,
                                      prompt_template=self.prompt_template)
            raw_output = mmengine.load(self.output_path)
            for filtered_position, original_position in enumerate(keep):
                value = raw_output.get(str(filtered_position))
                if value is not None:
                    output[str(original_position)] = value
        dataset.reader.dataset['test'] = full_test
        output = self._judge_postprocess(output)
        return self.output_postprocess(output, dataset)
