"""OpenAI-compatible model adapter for the DescribeEvent API protocol."""

from __future__ import annotations

import contextvars
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional

from opencompass.registry import MODELS

from .openai_api import OpenAISDK


_CURRENT_CALL_ID: contextvars.ContextVar[Optional[str]] = (
    contextvars.ContextVar('describeevent_call_id', default=None))


def logical_call_id(sample_id: str) -> str:
    """Return the stable call id for one evaluation-round subcall."""
    return f'describeevent::{sample_id}::round=0::call=0'


def _message_text(message: Dict[str, Any]) -> str:
    content = message.get('content')
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(
            part.get('text', '') for part in content
            if isinstance(part, dict) and isinstance(part.get('text'), str))
    return ''


def _is_gdelt(messages: Iterable[Dict[str, Any]]) -> bool:
    return any(
        message.get('role') == 'system'
        and 'time days since previous event' in _message_text(message)
        for message in messages)


class _DescribeEventCompletions:

    def __init__(self, completions: Any):
        self._completions = completions

    def create(self, **kwargs: Any) -> Any:
        call_id = _CURRENT_CALL_ID.get()
        if not call_id:
            raise RuntimeError(
                'DescribeEvent request is missing its logical sample id')

        messages = kwargs.get('messages') or []
        query_data: Dict[str, Any] = {
            'model': kwargs['model'],
            'messages': messages,
        }
        if _is_gdelt(messages):
            query_data['temperature'] = 0.7
        if kwargs.get('extra_body') is not None:
            query_data['extra_body'] = kwargs['extra_body']

        extra_headers = dict(kwargs.get('extra_headers') or {})
        extra_headers.setdefault(
            'x-compassistant-judge-call-id', call_id)
        query_data['extra_headers'] = extra_headers
        if kwargs.get('timeout') is not None:
            query_data['timeout'] = kwargs['timeout']

        response = self._completions.create(**query_data)
        choices = getattr(response, 'choices', None)
        if not choices:
            raise RuntimeError(
                'DescribeEvent provider returned no choices')
        content = getattr(choices[0].message, 'content', None) or ''
        return SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason='stop',
            )
        ])


class _DescribeEventClient:

    def __init__(self, client: Any):
        self.chat = SimpleNamespace(
            completions=_DescribeEventCompletions(
                client.chat.completions))


@MODELS.register_module()
class DescribeEventOpenAISDK(OpenAISDK):
    """Use native OpenAISDK retries with the pinned request/response shape."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.openai_client = _DescribeEventClient(self.openai_client)
        self._pending_call_ids: Dict[int, str] = {}

    def generate_from_template(self, templates: List[Any], max_out_len: int,
                               **kwargs: Any) -> List[str]:
        call_ids = []
        for template in templates:
            sample_id = getattr(
                template, '_describeevent_sample_id', None)
            if not sample_id:
                raise RuntimeError(
                    'DescribeEvent prompt is missing its sample id')
            call_ids.append(logical_call_id(str(sample_id)))

        inputs = self.parse_template(templates, mode='gen')
        if len(inputs) != len(call_ids):
            raise RuntimeError(
                'DescribeEvent parsed prompt count changed unexpectedly')
        for parsed_input, call_id in zip(inputs, call_ids):
            self._pending_call_ids[id(parsed_input)] = call_id
        try:
            return self.generate(inputs, max_out_len=max_out_len, **kwargs)
        finally:
            for parsed_input in inputs:
                self._pending_call_ids.pop(id(parsed_input), None)

    def _generate(self, input: Any, max_out_len: int,
                  temperature: float) -> str:
        call_id = self._pending_call_ids.get(id(input))
        if not call_id:
            call_id = getattr(input, '_describeevent_call_id', None)
        if not call_id:
            raise RuntimeError(
                'DescribeEvent request is missing its logical sample id')
        token = _CURRENT_CALL_ID.set(call_id)
        try:
            return super()._generate(input, max_out_len, temperature)
        finally:
            _CURRENT_CALL_ID.reset(token)
