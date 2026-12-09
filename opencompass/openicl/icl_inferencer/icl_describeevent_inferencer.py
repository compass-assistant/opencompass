"""Generation inferencer carrying DescribeEvent logical sample identities."""

from __future__ import annotations

from typing import List, Optional

from opencompass.registry import ICL_INFERENCERS

from ..icl_prompt_template import PromptTemplate
from ..icl_retriever import BaseRetriever
from .icl_gen_inferencer import GenInferencer


@ICL_INFERENCERS.register_module()
class DescribeEventGenInferencer(GenInferencer):
    """Attach each rendered sample's ID without changing prompt content."""

    def get_generation_prompt_list_from_retriever_indices(
            self,
            ice_idx_list: List[List[int]],
            retriever: BaseRetriever,
            gen_field_replace_token: str,
            max_seq_len: Optional[int] = None,
            ice_template: Optional[PromptTemplate] = None,
            prompt_template: Optional[PromptTemplate] = None):
        prompts = super().get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            gen_field_replace_token,
            max_seq_len=max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template,
        )
        reader = retriever.dataset_reader
        if not reader.output_column:
            raise ValueError(
                'DescribeEventGenInferencer requires an output_column')
        sample_ids = list(
            reader.dataset['test'][reader.output_column])
        if len(prompts) != len(sample_ids):
            raise ValueError(
                'DescribeEvent prompt and sample id counts differ')
        for prompt, sample_id in zip(prompts, sample_ids):
            try:
                prompt._describeevent_sample_id = str(sample_id)
            except AttributeError as error:
                raise TypeError(
                    'DescribeEvent prompts must be PromptList objects') from error
        return prompts
