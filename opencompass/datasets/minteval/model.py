"""OpenAI-compatible model adapter used by the MintEval integration.

MintEval's client keeps the assistant text and response metadata separate and
never falls back to reasoning text.  The OpenCompass chat model distinguishes
the same fields, so this adapter preserves both while retaining the standard
OpenAISDK transport, retry count and request fan-out.
"""
from __future__ import annotations

import json
from typing import Any, Dict, List

from opencompass.models.base_api import BaseAPIModel
from opencompass.models.openai_api import OpenAISDK
from opencompass.registry import MODELS


CALL_ID_HEADER = 'x-compassistant-judge-call-id'


def _reasoning_content(message: Any) -> str:
    for field in ('reasoning_content', 'reasoning'):
        value = getattr(message, field, None)
        if value:
            return value
    return ''


def _jsonable(value: Any):
    if value is None or isinstance(value, (str, int, float, bool, list, dict)):
        return value
    if hasattr(value, 'model_dump'):
        return value.model_dump(mode='json')
    if hasattr(value, 'dict'):
        return value.dict()
    return str(value)


@MODELS.register_module()
class MintEvalOpenAISDK(OpenAISDK):
    """OpenAISDK variant that returns text plus the pinned response metadata."""

    def __init__(self,
                 *args,
                 seed: int | None = 0,
                 max_workers: int | None = 128,
                 retry: int = 99,
                 **kwargs):
        self.seed = seed
        super().__init__(
            *args,
            max_workers=max_workers,
            retry=retry,
            **kwargs,
        )

    def _init_tokenizer(self):
        # The benchmark only needs an upper-bound token check.  Avoid an
        # unnecessary tokenizer download when the tested model name is opaque.
        self.tokenizer = None
        self.tokenizer_type = None

    def _create_fresh_client(self):
        # OpenAISDK owns transport and retry configuration; attach the
        # operator-requested attempt count to its native SDK client.
        client = super()._create_fresh_client()
        client.max_retries = max(1, int(self.retry))
        return client

    def get_token_len(self, prompt: str) -> int:
        return BaseAPIModel.get_token_len(self, prompt)

    def _generate(self, input, max_out_len: int, temperature: float) -> str:
        messages, max_out_len = self._preprocess_messages(
            input, max_out_len, self.max_seq_len, self.mode,
            self.get_token_len)
        call_id = None
        clean_messages = []
        for message in messages:
            message = dict(message)
            value = message.pop('_minteval_call_id', None)
            if value:
                call_id = str(value)
            clean_messages.append(message)
        messages = clean_messages
        messages = self._messages_to_chat_completions(messages)
        request_temperature = (self.temperature
                               if self.temperature is not None else temperature)
        query_data: Dict[str, Any] = dict(
            model=self.path,
            messages=messages,
            temperature=request_temperature,
            max_tokens=max_out_len,
        )
        if self.seed is not None:
            query_data['seed'] = self.seed
        if self.extra_body:
            query_data['extra_body'] = self.extra_body
        if call_id:
            query_data['extra_headers'] = {CALL_ID_HEADER: call_id}

        self.acquire()
        try:
            response = self.openai_client.chat.completions.create(
                **query_data, timeout=self.timeout)
            choices = getattr(response, 'choices', None) or []
            if not choices:
                raise ValueError(f'bad body: no choices in {response!r}')
            choice = choices[0]
            message = getattr(choice, 'message', None)
            if message is None:
                raise ValueError(f'bad body: no message in {response!r}')
            text = getattr(message, 'content', '') or ''
            payload = {
                'text': text,
                'reasoning': _reasoning_content(message) or None,
                'finish_reason': getattr(choice, 'finish_reason', None),
                'usage': _jsonable(getattr(response, 'usage', None)),
                'model_returned': getattr(response, 'model', None),
                'provider': getattr(response, 'provider', None),
            }
            return json.dumps(payload, ensure_ascii=False)
        except Exception as exc:  # noqa: BLE001 - transport failures are data
            error = f'{type(exc).__name__}: {exc}'
            self.logger.error('MintEval API request failed: %s', error)
            return json.dumps({
                'text': None,
                'reasoning': None,
                'finish_reason': None,
                'usage': None,
                'model_returned': None,
                'provider': None,
                'error': error,
            }, ensure_ascii=False)
        finally:
            self.release()


def decode_model_output(value: Any) -> Dict[str, Any]:
    """Decode the model envelope, accepting plain strings from native models."""
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (TypeError, ValueError):
            decoded = None
        if isinstance(decoded, dict) and 'text' in decoded:
            return decoded
        return {'text': value, 'finish_reason': None, 'error': None}
    if value is None:
        return {'text': None, 'finish_reason': None, 'error': None}
    return {'text': str(value), 'finish_reason': None, 'error': None}


def decode_turn_predictions(predictions: Any) -> List[Dict[str, Any]]:
    """Normalise an OpenCompass prediction into a list of model-call records."""
    if isinstance(predictions, (list, tuple)):
        return [decode_model_output(item) for item in predictions]
    return [decode_model_output(predictions)]
