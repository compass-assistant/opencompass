"""Constrained CultureLens inference with official answer-only recovery."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, List, Optional

from opencompass.registry import ICL_INFERENCERS

from ..icl_prompt_template import PromptTemplate
from ..icl_retriever import BaseRetriever
from .icl_gen_inferencer import GenInferencer


def official_recovery_batch_size(model_name: Any) -> int:
    """Return the pinned generation group size for a configured model."""
    return 16 if 'qwen' in str(model_name).casefold() else 32


@ICL_INFERENCERS.register_module()
class CultureLensGenInferencer(GenInferencer):
    """GenInferencer with stable identities and pinned empty-group retries.

    An official generation group containing an empty output is retried item by
    item in full, and each fresh result replaces the original. Dispatch can use
    the framework's larger request batch; recovery membership follows the
    benchmark's generation group. An exhausted retry propagates so the native
    task fails instead of passing a transport failure into answer-only
    recovery.
    """

    def __init__(self, *args, primary_subcall: str = 'primary',
                 recovery_batch_size: Optional[int] = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if recovery_batch_size is None:
            recovery_batch_size = official_recovery_batch_size(
                getattr(self.model, 'path', ''))
        if recovery_batch_size < 1:
            raise ValueError('recovery_batch_size must be positive')
        self.primary_subcall = primary_subcall
        self.recovery_batch_size = recovery_batch_size

    def inference(self,
                  retriever: BaseRetriever,
                  ice_template: Optional[PromptTemplate] = None,
                  prompt_template: Optional[PromptTemplate] = None,
                  output_json_filepath: Optional[str] = None,
                  output_json_filename: Optional[str] = None) -> List:
        rows = list(retriever.dataset_reader.dataset['test'])
        contexts = [(row['sample_id'], self.primary_subcall, 0)
                    for row in rows]
        directory = output_json_filepath or self.output_json_filepath
        filename = output_json_filename or self.output_json_filename
        tmp_path = Path(directory) / (
            Path('tmp_' + filename).with_suffix('.jsonl').name)
        completed = 0
        if tmp_path.is_file():
            completed = sum(1 for line in tmp_path.read_text(
                encoding='utf-8').splitlines() if line.strip())
        self.model.set_call_queue(contexts[completed:])
        predictions = super().inference(
            retriever,
            ice_template=ice_template,
            prompt_template=prompt_template,
            output_json_filepath=output_json_filepath,
            output_json_filename=output_json_filename,
        )
        if not predictions:
            return predictions

        rows = retriever.dataset_reader.dataset['test']
        batch_size = self.recovery_batch_size
        fallback = []
        for start in range(0, len(predictions), batch_size):
            batch = predictions[start:start + batch_size]
            if any(not isinstance(response, str) or not response.strip()
                   for response in batch):
                fallback.extend(range(start, start + len(batch)))
        if not fallback:
            return predictions

        path = Path(directory) / filename
        if not path.is_file():
            raise RuntimeError(f'Prediction file not found: {path}')
        output = json.loads(path.read_text(encoding='utf-8'))
        if len(output) != len(predictions):
            raise RuntimeError('Prediction rows do not match the test split')

        for index in fallback:
            response = self.model.generate(
                [self._primary_conversation(rows[index])],
                max_out_len=self.max_out_len,
                temperature=0.0,
                call_contexts=[(rows[index]['sample_id'],
                                self.primary_subcall, 0)],
            )[0]
            predictions[index] = response
            output[str(index)]['prediction'] = response

        path.write_text(
            json.dumps(output, ensure_ascii=False, indent=4) + '\n',
            encoding='utf-8')
        return predictions

    @staticmethod
    def _primary_conversation(row: dict[str, Any]) -> list[dict[str, str]]:
        return [{'role': 'user', 'content': row['user_message']}]


@ICL_INFERENCERS.register_module()
class CultureLensConstrainedInferencer(CultureLensGenInferencer):
    """Generate A/B answers and recover unparseable rows once.

    The primary request uses the benchmark's constrained system prompt. An
    official generation group containing an empty primary response first
    receives the official item-wise fallback for every conversation in that
    group. A retry that remains empty, and any non-empty response with no
    parseable A/B choice, is rerun with the answer-only system prompt, the same
    user message, finite-choice decoding, and ``max_tokens=8``.
    """

    def __init__(self,
                 *args,
                 answer_only_retry: bool = True,
                 recovery_max_out_len: int = 8,
                 recovery_choices=('A', 'B'),
                 **kwargs) -> None:
        kwargs.setdefault('primary_subcall', 'constrained_primary')
        super().__init__(*args, **kwargs)
        self.answer_only_retry = answer_only_retry
        self.recovery_max_out_len = recovery_max_out_len
        self.recovery_choices = tuple(recovery_choices)

    @staticmethod
    def _primary_conversation(row: dict[str, Any]) -> list[dict[str, str]]:
        from opencompass.datasets.culturelens import CONSTRAINED_SYSTEM_PROMPT
        return [
            {'role': 'system', 'content': CONSTRAINED_SYSTEM_PROMPT},
            {'role': 'user', 'content': row['user_message']},
        ]

    def inference(self,
                  retriever: BaseRetriever,
                  ice_template: Optional[PromptTemplate] = None,
                  prompt_template: Optional[PromptTemplate] = None,
                  output_json_filepath: Optional[str] = None,
                  output_json_filename: Optional[str] = None) -> List:
        predictions = super().inference(
            retriever,
            ice_template=ice_template,
            prompt_template=prompt_template,
            output_json_filepath=output_json_filepath,
            output_json_filename=output_json_filename,
        )
        directory = output_json_filepath or self.output_json_filepath
        filename = output_json_filename or self.output_json_filename
        path = Path(directory) / filename
        if not path.is_file():
            raise RuntimeError(f'Constrained prediction file not found: {path}')
        output = json.loads(path.read_text(encoding='utf-8'))

        from opencompass.datasets.culturelens import (ANSWER_ONLY_SYSTEM_PROMPT,
                                                      parse_choice)
        rows = retriever.dataset_reader.dataset['test']
        if len(rows) != len(output):
            raise RuntimeError('Prediction rows do not match the test split')

        unresolved = []
        for index in range(len(output)):
            entry = output[str(index)]
            entry.setdefault('recovered', False)
            response = entry.get('prediction')
            if (not isinstance(response, str) or not response.strip()
                    or parse_choice(response)[1] is None):
                unresolved.append(index)

        if unresolved and not self.answer_only_retry:
            return predictions

        for chunk_start in range(0, len(unresolved), self.batch_size or 1):
            indices = unresolved[chunk_start:chunk_start +
                                (self.batch_size or 1)]
            conversations = [[
                {'role': 'system', 'content': ANSWER_ONLY_SYSTEM_PROMPT},
                {'role': 'user', 'content': rows[index]['user_message']},
            ] for index in indices]
            answers = self._generate_choice(
                conversations,
                sample_ids=[rows[index]['sample_id'] for index in indices])
            for index, answer in zip(indices, answers):
                answer = answer.strip()
                if answer not in self.recovery_choices:
                    raise RuntimeError(
                        'Answer-only recovery returned an invalid choice for '
                        f'index {index}: {answer!r}')
                entry = output[str(index)]
                entry['primary_prediction'] = entry['prediction']
                entry['prediction'] = answer
                entry['recovered'] = True

        path.write_text(
            json.dumps(output, ensure_ascii=False, indent=4) + '\n',
            encoding='utf-8')
        return [output[str(index)]['prediction']
                for index in range(len(output))]

    def _generate_choice(self,
                         conversations: list[list[dict[str, str]]],
                         *,
                         sample_ids: list[str]) -> list[str]:
        """Call the native model with structured finite-choice decoding."""
        model = self.model
        extra = getattr(model, 'openai_extra_kwargs', None)
        if extra is None:
            return model.generate(conversations,
                                  max_out_len=self.recovery_max_out_len,
                                  call_contexts=[(sample_id,
                                                  'constrained_answer_only', 0)
                                                 for sample_id in sample_ids])
        previous = dict(extra)
        updated = dict(extra)
        body = dict(getattr(model, 'extra_body', None) or {})
        body.update(updated.get('extra_body') or {})
        body['structured_outputs'] = {'choice': list(self.recovery_choices)}
        updated['extra_body'] = body
        model.openai_extra_kwargs = updated
        try:
            return model.generate(conversations,
                                  max_out_len=self.recovery_max_out_len,
                                  call_contexts=[(sample_id,
                                                  'constrained_answer_only', 0)
                                                 for sample_id in sample_ids])
        finally:
            model.openai_extra_kwargs = previous
