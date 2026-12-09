"""Independent Persona-Character multi-turn inferencer for CompanionEval."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, List, Optional

from opencompass.models import (CompanionEvalModelFailure,
                                CompanionEvalPromptList)
from opencompass.registry import ICL_INFERENCERS
from opencompass.utils import build_model_from_cfg
from opencompass.utils.prompt import PromptList

from ..icl_prompt_template import PromptTemplate
from ..icl_retriever import BaseRetriever
from .icl_base_inferencer import BaseInferencer


_HELPER_FIELDS = {
    'k',
    'persona_system_prompt',
    'character_system_prompt',
    'judge_system_prompt',
    'persona_user_prompt',
    'character_user_prompt',
}


def _setting_fields(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items()
            if key not in _HELPER_FIELDS}


@ICL_INFERENCERS.register_module()
class CompanionevalInferencer(BaseInferencer):
    """Run fresh Persona-then-Character trajectories for each dataset row."""

    def __init__(
        self,
        model,
        persona_cfg: Optional[dict[str, Any]] = None,
        persona_model=None,
        max_out_len: int = 16384,
        batch_size: int = 128,
        persona_temperature: float = 0.7,
        character_temperature: float = 0.7,
        output_json_filepath: Optional[str] = './icl_inference_output',
        output_json_filename: Optional[str] = 'predictions',
        **kwargs,
    ) -> None:
        super().__init__(
            model=model,
            batch_size=batch_size,
            output_json_filepath=output_json_filepath,
            output_json_filename=output_json_filename,
            **kwargs,
        )
        if persona_model is None:
            if not persona_cfg:
                raise ValueError(
                    'CompanionevalInferencer requires persona_cfg')
            persona_model = build_model_from_cfg(persona_cfg)
        self.persona_model = persona_model
        self.max_out_len = max_out_len
        self.persona_temperature = persona_temperature
        self.character_temperature = character_temperature
        self.save_every = kwargs.get('save_every', 1)

    @staticmethod
    def _failure(result: Any) -> CompanionEvalModelFailure | None:
        return result if isinstance(result, CompanionEvalModelFailure) else None

    def _generate_batch(self, model, prompts: list[PromptList]):
        if not prompts:
            return []
        outputs = model.generate(prompts, max_out_len=self.max_out_len)
        if len(outputs) != len(prompts):
            raise RuntimeError(
                f'Expected {len(prompts)} generations, got {len(outputs)}')
        return outputs

    def _run_batch(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        states = [
            {
                'row': row,
                'history': [],
                'status': 'completed',
                'error': '',
            }
            for row in rows
        ]
        max_turns = max(row['dialogue_turn'] for row in rows)
        for turn in range(1, max_turns + 1):
            active = [state for state in states
                      if state['status'] == 'completed'
                      and turn <= state['row']['dialogue_turn']]
            if not active:
                break
            persona_prompts = []
            for state in active:
                row = state['row']
                persona_prompts.append(CompanionEvalPromptList(
                    [
                        {
                            'role': 'system',
                            'content': row['persona_system_prompt'],
                        },
                        *[message.copy() for message in state['history']],
                        {
                            'role': 'user',
                            'content': row['persona_user_prompt'],
                        },
                    ],
                    call_id=f"{row['sample_id']}:persona:{turn}",
                ))
            try:
                persona_outputs = self._generate_batch(
                    self.persona_model, persona_prompts)
            except Exception as exc:
                for state in active:
                    state['status'] = 'generation_error'
                    state['error'] = f'Persona request failed: {exc}'
                break
            still_active = []
            for state, output in zip(active, persona_outputs):
                failure = self._failure(output)
                if failure is not None:
                    state['status'] = failure.kind
                    state['error'] = failure.error
                    continue
                state['history'].append({
                    'role': 'user',
                    'content': str(output).strip(),
                })
                still_active.append(state)

            character_prompts = []
            for state in still_active:
                row = state['row']
                character_prompts.append(CompanionEvalPromptList(
                    [
                        {
                            'role': 'system',
                            'content': row['character_system_prompt'],
                        },
                        *[message.copy() for message in state['history']],
                        {
                            'role': 'user',
                            'content': row['character_user_prompt'],
                        },
                    ],
                    call_id=f"{row['sample_id']}:character:{turn}",
                ))
            try:
                character_outputs = self._generate_batch(
                    self.model, character_prompts)
            except Exception as exc:
                for state in still_active:
                    state['status'] = 'generation_error'
                    state['error'] = f'Character request failed: {exc}'
                continue
            for state, output in zip(still_active, character_outputs):
                failure = self._failure(output)
                if failure is not None:
                    state['status'] = failure.kind
                    state['error'] = failure.error
                    continue
                state['history'].append({
                    'role': 'assistant',
                    'content': str(output).strip(),
                })

        results = []
        for state in states:
            row = state['row']
            setting = _setting_fields(row)
            result = {
                'persona_model': getattr(
                    self.persona_model, 'path',
                    row.get('persona_model', 'unknown')),
                'persona_model_temperature': self.persona_temperature,
                'character_model': getattr(
                    self.model, 'path', row.get('character_model', 'unknown')),
                'character_model_temperature': self.character_temperature,
                'dialogue_turn': row['dialogue_turn'],
                'generation_turn_budget': row['generation_turn_budget'],
                **setting,
                'dialogue_trace': state['history'],
            }
            if state['status'] != 'completed':
                result['status'] = state['status']
                result['error'] = state['error']
            results.append(result)
        return results

    def inference(
        self,
        retriever: BaseRetriever,
        ice_template: Optional[PromptTemplate] = None,
        prompt_template: Optional[PromptTemplate] = None,
        output_json_filepath: Optional[str] = None,
        output_json_filename: Optional[str] = None,
    ) -> List:
        if output_json_filepath is None:
            output_json_filepath = self.output_json_filepath
        if output_json_filename is None:
            output_json_filename = self.output_json_filename
        rows = list(retriever.dataset_reader.dataset['test'])
        results = {}
        for start in range(0, len(rows), self.batch_size):
            batch_rows = rows[start:start + self.batch_size]
            batch_results = self._run_batch(batch_rows)
            for offset, result in enumerate(batch_results):
                index = start + offset
                row = batch_rows[offset]
                results[str(index)] = {
                    'origin_prompt': {
                        'persona_system_prompt': row['persona_system_prompt'],
                        'character_system_prompt':
                        row['character_system_prompt'],
                        'persona_user_prompt': row['persona_user_prompt'],
                        'character_user_prompt': row['character_user_prompt'],
                    },
                    'prediction': result,
                }
            if (self.is_main_process and self.save_every is not None
                    and len(results) % self.save_every == 0):
                os.makedirs(output_json_filepath, exist_ok=True)
                with open(Path(output_json_filepath) / output_json_filename,
                          'w', encoding='utf-8') as file:
                    json.dump(results, file, ensure_ascii=False, indent=4)
        if self.is_main_process:
            os.makedirs(output_json_filepath, exist_ok=True)
            with open(Path(output_json_filepath) / output_json_filename, 'w',
                      encoding='utf-8') as file:
                json.dump(results, file, ensure_ascii=False, indent=4)
        return [results[str(index)]['prediction']
                for index in range(len(rows))]
