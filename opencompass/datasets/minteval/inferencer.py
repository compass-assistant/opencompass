"""Multi-turn inference for MintEval's open and closed prompt settings."""
from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import List

from opencompass.registry import ICL_INFERENCERS

from opencompass.openicl.icl_inferencer.icl_gen_inferencer import GenInferencer
from .model import decode_model_output


@ICL_INFERENCERS.register_module()
class MintevalInferencer(GenInferencer):
    """Run the exact chats with one request for open and two for closed.

    The dataset supplies a chat whose empty assistant slots mark generation
    turns.  The native GenInferencer scheduler is retained, with the response
    envelope unwrapped before it becomes assistant history for the next turn.
    """

    def __init__(self, *args, multiround: bool = True, **kwargs):
        super().__init__(*args, multiround=multiround, **kwargs)

    def _generate_multiround(self, entry: List,
                             extra_gen_kwargs: dict) -> List[List[dict]]:
        max_workers = self.batch_size or getattr(self.model, 'max_workers', 1)
        chat_gen_indices = []
        for chat in entry:
            indices = [
                i for i, message in enumerate(chat)
                if isinstance(message, dict)
                and message.get('role') == 'assistant'
                and not message.get('content', '')
            ]
            chat_gen_indices.append(indices)

        envelopes = [[] for _ in entry]

        def _gen_turn(chat_index: int, step: int):
            message_index = chat_gen_indices[chat_index][step]
            history = entry[chat_index][:message_index]
            output = self.model.generate_from_template(
                [history],
                max_out_len=self.max_out_len,
                **extra_gen_kwargs,
            )[0]
            record = decode_model_output(output)
            entry[chat_index][message_index]['content'] = record.get('text') or ''
            envelopes[chat_index].append(record)

        next_step = [0] * len(entry)
        in_flight = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for chat_index in range(len(entry)):
                if chat_gen_indices[chat_index]:
                    in_flight[executor.submit(_gen_turn, chat_index, 0)] = chat_index
                    next_step[chat_index] = 1

            while in_flight:
                done, _ = wait(set(in_flight), return_when=FIRST_COMPLETED)
                for future in done:
                    chat_index = in_flight.pop(future)
                    future.result()
                    step = next_step[chat_index]
                    if step < len(chat_gen_indices[chat_index]):
                        in_flight[executor.submit(_gen_turn, chat_index, step)] = chat_index
                        next_step[chat_index] = step + 1

        return envelopes
