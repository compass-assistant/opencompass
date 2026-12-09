"""OpenAI-compatible client preserving ToMStories' canonical content rules."""

from typing import Any

from opencompass.registry import MODELS
from opencompass.utils.prompt import PromptList

from .openai_api import OpenAISDK


CALL_ID_FIELD = 'compassistant_call_id'
CALL_ID_HEADER = 'x-compassistant-judge-call-id'


@MODELS.register_module()
class ToMStoriesOpenAISDK(OpenAISDK):
    """OpenAISDK with ToMStories' exact request and response semantics.

    OpenCompass normally merges provider reasoning fields into the returned
    content and retries a successful response whose content is empty unless
    ``finish_reason`` is ``stop``.  The pinned ToMStories adapter instead reads
    ``message.content or ""`` and parses every completed response, including an
    empty one.  This benchmark-local subclass keeps the native SDK client,
    worker pool, timeout and retry count while applying only those canonical
    benchmark rules.  Transport-only call metadata is removed from the chat
    messages and emitted as the logical replay header.
    """

    def _generate(self, input: Any, max_out_len: int, temperature: float) -> str:
        assert isinstance(input, (str, list, PromptList))
        messages, max_out_len = self._preprocess_messages(
            input, max_out_len, self.max_seq_len, self.mode,
            self.get_token_len)
        call_ids = []
        for message in messages:
            if not isinstance(message, dict):
                continue
            call_id = message.pop(CALL_ID_FIELD, None)
            if call_id is not None:
                call_ids.append(str(call_id))
        if not call_ids:
            raise RuntimeError('ToMStories request is missing a logical call id')
        if len(set(call_ids)) != 1:
            raise RuntimeError('ToMStories request has conflicting call ids')
        call_id = call_ids[0]
        messages = self._messages_to_chat_completions(messages)
        query_data = dict(
            model=self.path,
            max_tokens=max_out_len,
            temperature=temperature,
            messages=messages,
        )
        if self.extra_body:
            query_data['extra_body'] = self.extra_body
        if self.openai_extra_kwargs:
            query_data.update(self.openai_extra_kwargs)
        extra_headers = dict(query_data.pop('extra_headers', None) or {})
        extra_headers[CALL_ID_HEADER] = call_id
        query_data['extra_headers'] = extra_headers
        timeout = query_data.pop('timeout', self.timeout)

        num_retries = 0
        while num_retries < self.retry:
            self.acquire()
            try:
                response = self.openai_client.chat.completions.create(
                    **query_data, timeout=timeout)
                choices = getattr(response, 'choices', None) or []
                if not choices:
                    raise RuntimeError('OpenAI response did not contain a choice')
                message = getattr(choices[0], 'message', None)
                return getattr(message, 'content', '') or ''
            except Exception as error:
                self.logger.error('error occurs at %s', self.openai_api_base)
                self.logger.error(error)
            finally:
                self.release()
            num_retries += 1
        raise RuntimeError('Calling OpenAI API failed after retrying for '
                           f'{self.retry} times. Check the logs for details.')


__all__ = ['CALL_ID_FIELD', 'CALL_ID_HEADER', 'ToMStoriesOpenAISDK']
