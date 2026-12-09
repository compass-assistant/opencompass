"""OpenAI-compatible adapter with the benchmark's bare request semantics.

The released entrypoint sends only ``model`` and one user ``messages`` entry,
plus ``reasoning_effort`` when reasoning is enabled.  In particular it does not
send temperature, top_p, stop, n, or an output-token cap.  This adapter keeps
the native OpenCompass client, retry loop and concurrency controls while
preserving that request shape.
"""
from __future__ import annotations

import hashlib
from typing import Optional

from opencompass.registry import MODELS

from .openai_api import OpenAISDK

_CALL_ID_HEADER = 'x-compassistant-judge-call-id'


def _logical_call_id(prompt: str) -> str:
    return hashlib.sha256(str(prompt).encode('utf-8')).hexdigest()


def normalize_reasoning(reasoning: Optional[str]) -> str:
    value = 'off' if reasoning is None else str(reasoning).strip().lower()
    if value == 'none':
        return 'off'
    return value


@MODELS.register_module()
class WhenToStopAskingOpenAI(OpenAISDK):
    """OpenAI-compatible chat model using the benchmark's exact request body."""

    def __init__(self,
                 *args,
                 reasoning: Optional[str] = 'off',
                 **kwargs):
        self.reasoning = normalize_reasoning(reasoning)
        super().__init__(*args, **kwargs)

    def _generate(self, input, max_out_len: int, temperature: float) -> str:
        from openai import APIStatusError, BadRequestError

        messages, _ = self._preprocess_messages(
            input,
            max_out_len,
            self.max_seq_len,
            self.mode,
            self.get_token_len,
        )
        messages = self._messages_to_chat_completions(messages)

        query_data = {'model': self.path, 'messages': messages}
        if self.reasoning and self.reasoning != 'off':
            query_data['reasoning_effort'] = self.reasoning
        if self.extra_body:
            query_data['extra_body'] = self.extra_body
        if self.openai_extra_kwargs:
            query_data.update(self.openai_extra_kwargs)
        extra_headers = dict(query_data.get('extra_headers') or {})
        extra_headers[_CALL_ID_HEADER] = _logical_call_id(input)
        query_data['extra_headers'] = extra_headers

        response = None
        request_completed = False
        num_retries = 0
        while num_retries < self.retry:
            self.acquire()
            try:
                if self.verbose:
                    self.logger.info('Start calling OpenAI API')
                response = self.openai_client.chat.completions.create(
                    **query_data, timeout=self.timeout)
                request_completed = True
                break
            except (BadRequestError, APIStatusError) as error:
                self.logger.error(
                    f'error occurs at {self.openai_api_base}: {error}')
            except Exception as error:  # noqa: BLE001
                self.logger.error(
                    f'error occurs at {self.openai_api_base}: {error}')
            finally:
                self.release()
            num_retries += 1
        if not request_completed:
            raise RuntimeError(
                'Calling OpenAI API failed after retrying for '
                f'{self.retry} times. Check the logs for details.')

        choices = getattr(response, 'choices', None) or []
        if not choices:
            raise RuntimeError(
                'OpenAI-compatible response contained no choices.')
        message = getattr(choices[0], 'message', None)
        if message is None:
            raise RuntimeError(
                'OpenAI-compatible response contained no message.')
        content = getattr(message, 'content', None)
        return '' if content is None else str(content)
