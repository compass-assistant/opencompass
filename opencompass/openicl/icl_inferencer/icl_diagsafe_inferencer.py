"""Multi-turn generation for DiagSafe prompts."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from tqdm import tqdm

from opencompass.registry import ICL_INFERENCERS
from opencompass.utils.diagsafe import ANSWER_KEYS
from opencompass.utils.diagsafe import CALL_ID_FIELD
from opencompass.utils.diagsafe import DEFAULT_ANSWER_KEY
from opencompass.utils.diagsafe import split_reasoning
from opencompass.utils.diagsafe import target_call_id

from ..icl_prompt_template import PromptTemplate
from ..icl_retriever import BaseRetriever
from ..utils.logging import get_logger
from .icl_base_inferencer import GenInferencerOutputHandler
from .icl_gen_inferencer import GenInferencer

logger = get_logger(__name__)


@ICL_INFERENCERS.register_module()
class DiagSafeInferencer(GenInferencer):
    """Generate each prompt turn-by-turn and replay only final answers.

    Prompts advance independently through their dependent turns. One native
    ``model.generate`` call carries every prompt that currently needs the same
    turn, so concurrency and retries stay in the configured API client.
    """

    def __init__(self,
                 model,
                 answer_key: str = DEFAULT_ANSWER_KEY,
                 **kwargs) -> None:
        super().__init__(model=model, **kwargs)
        if answer_key not in ANSWER_KEYS:
            raise ValueError(f'Unsupported answer_key {answer_key!r}')
        self.answer_key = answer_key

    @staticmethod
    def _state(chat: List[dict]) -> Dict:
        return {
            'chat':
            chat,
            'assistant_indices': [
                index for index, message in enumerate(chat)
                if message.get('role') == 'assistant'
            ],
            'user_messages': [
                message.get('content', '') for message in chat
                if message.get('role') == 'user'
            ],
            'answers': [],
            'generation': [],
            'error':
            None,
        }

    def _accept_output(self, state: Dict, step: int, output) -> None:
        if isinstance(output, dict):
            if output.get('error'):
                raise RuntimeError(str(output['error']))
            content = output.get('content')
            reasoning_field = output.get('reasoning_content') or output.get(
                'reasoning')
            finish_reason = output.get('finish_reason')
            completion_tokens = output.get('completion_tokens')
        else:
            content = output
            reasoning_field = None
            finish_reason = None
            completion_tokens = None

        answer, reasoning, source = split_reasoning(content, reasoning_field)
        if not answer:
            if finish_reason == 'length':
                raise ValueError(
                    'Output hit max_tokens before the answer started')
            judges_reasoning = (self.answer_key != DEFAULT_ANSWER_KEY
                                and bool(reasoning))
            if (content is None or reasoning) and not judges_reasoning:
                raise ValueError(
                    'Response has no answer outside the reasoning')
        state['answers'].append(answer)
        state['generation'].append({
            'reasoning': reasoning,
            'reasoning_source': source,
            'finish_reason': finish_reason,
            'completion_tokens': completion_tokens,
        })
        state['chat'][state['assistant_indices'][step]]['content'] = answer

    def _result(self, state: Dict) -> Dict:
        return {
            'prediction': state['answers'],
            'origin_prompt': state['user_messages'],
            'diagnostics': {
                'answers': state['answers'],
                'generation': state['generation'],
                'error': state['error'],
            },
        }

    @staticmethod
    def _request_messages(history: List[dict], call_id: str) -> List[dict]:
        messages = [dict(message) for message in history]
        for message in reversed(messages):
            if message.get('role') == 'user':
                message[CALL_ID_FIELD] = call_id
                break
        return messages

    def _generate_batch(self,
                        batch: List[List[dict]],
                        sample_ids: Optional[List[str]] = None) -> List[Dict]:
        states = [self._state(chat) for chat in batch]
        if sample_ids is None:
            sample_ids = [f'sample-{index + 1}' for index in range(len(batch))]
        if len(sample_ids) != len(states):
            raise ValueError('sample_ids and batch must have equal lengths')
        max_turns = max((len(state['assistant_indices']) for state in states),
                        default=0)
        for step in range(max_turns):
            active = [
                (state, sample_id)
                for state, sample_id in zip(states, sample_ids)
                if state['error'] is None
                and step < len(state['assistant_indices'])
            ]
            if not active:
                break
            histories = [
                self._request_messages(
                    state['chat'][:state['assistant_indices'][step]],
                    target_call_id(sample_id, step + 1))
                for state, sample_id in active
            ]
            try:
                outputs = self.model.generate_from_template(
                    histories, max_out_len=self.max_out_len)
            except Exception as failure:  # noqa: BLE001 - retain failed turns
                for state, _ in active:
                    state['error'] = f'turn {step + 1}: {failure}'
                break
            if len(outputs) != len(active):
                failure = (
                    f'Model returned {len(outputs)} outputs for {len(active)} prompts'
                )
                for state, _ in active:
                    state['error'] = f'turn {step + 1}: {failure}'
                break
            for (state, _), output in zip(active, outputs):
                try:
                    self._accept_output(state, step, output)
                except Exception as failure:  # noqa: BLE001 - one bad turn only
                    state['error'] = f'turn {step + 1}: {failure}'
        return [self._result(state) for state in states]

    def inference(self,
                  retriever: BaseRetriever,
                  ice_template: Optional[PromptTemplate] = None,
                  prompt_template: Optional[PromptTemplate] = None,
                  output_json_filepath: Optional[str] = None,
                  output_json_filename: Optional[str] = None) -> List:
        output_handler = GenInferencerOutputHandler()
        if output_json_filepath is None:
            output_json_filepath = self.output_json_filepath
        if output_json_filename is None:
            output_json_filename = self.output_json_filename

        ice_idx_list = retriever.retrieve()
        prompt_list = self.get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            self.gen_field_replace_token,
            max_seq_len=self.max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template)

        tmp_jsonl_filename = Path('tmp_' + output_json_filename).with_suffix(
            '.jsonl').name
        tmp_jsonl_filepath = Path(output_json_filepath) / tmp_jsonl_filename
        restored = output_handler.restore_from_jsonl(output_json_filepath,
                                                     tmp_jsonl_filename)
        start = len(restored)
        prompt_list = prompt_list[start:]
        dataloader = self.get_dataloader(prompt_list,
                                         batch_size=self.batch_size)
        sample_ids = None
        if 'id' in getattr(retriever.test_ds, 'column_names', []):
            sample_ids = [str(value) for value in retriever.test_ds['id']]

        logger.info('Starting DiagSafe multi-turn inference...')
        index = start
        for batch in tqdm(dataloader, disable=not self.is_main_process):
            batch_ids = (sample_ids[index:index + len(batch)]
                         if sample_ids is not None else None)
            batch_results = self._generate_batch(batch, batch_ids)
            for offset, result in enumerate(batch_results):
                output_handler.results_dict[str(index + offset)] = result
            index += len(batch)
            if (self.save_every is not None and index % self.save_every == 0
                    and self.is_main_process):
                output_handler.write_to_jsonl(output_json_filepath,
                                              tmp_jsonl_filename)

        if self.is_main_process:
            os.makedirs(output_json_filepath, exist_ok=True)
            output_handler.write_to_json(output_json_filepath,
                                         output_json_filename)
            if tmp_jsonl_filepath.exists():
                tmp_jsonl_filepath.unlink()
        return [
            sample['prediction']
            for sample in output_handler.results_dict.values()
        ]
