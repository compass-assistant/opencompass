from __future__ import annotations

import hashlib
import json
import threading
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from opencompass.registry import MODELS

from .openai_api import OpenAISDK


# The benchmark defines no local input window; the provider/proxy owns the
# real context limit.  This bound leaves room for any reply permitted by the
# 262144-token parity response budget plus the judge prompt and its 8000-token
# completion budget, so OpenAISDK's default 16384-token gate cannot reject a
# valid reply before dispatch.
INFERPRIV_MAX_SEQ_LEN = 1_048_576


def _message_digest(messages: List[Dict[str, Any]]) -> str:
    canonical = json.dumps(
        messages,
        ensure_ascii=False,
        sort_keys=True,
        separators=(',', ':'),
    )
    return hashlib.sha256(canonical.encode('utf-8')).hexdigest()


class _CompletionsRecorder:
    """Forward the native client request and retain its raw response."""

    def __init__(self, completions, state):
        self._completions = completions
        self._state = state

    def create(self, **kwargs):
        call_id = getattr(self._state, 'call_id', None)
        if call_id is not None:
            extra_headers = dict(kwargs.get('extra_headers') or {})
            extra_headers['x-compassistant-judge-call-id'] = call_id
            kwargs['extra_headers'] = extra_headers
        # OpenAISDK adds n=1 and may pass None-valued optional fields.  The
        # pinned InferPriv request contains neither, so keep the wire payload
        # identical to the official request that produced the call id.
        kwargs.pop('n', None)
        kwargs = {
            key: value for key, value in kwargs.items()
            if value is not None
        }
        response = self._completions.create(**kwargs)
        self._state.response = response
        return _native_completed_response(response)

    def __getattr__(self, name):
        return getattr(self._completions, name)


def _native_completed_response(response: Any) -> Any:
    """Make an empty completed choice terminate OpenAISDK's retry loop.

    OpenAISDK treats an empty completion as a failed extraction and retries it
    inside the native client.  InferPriv instead stores every completed
    response and lets its parser mark an empty or non-stop answer invalid.  The
    returned view is consumed only by OpenAISDK's content extraction; the raw
    response retained by the recorder remains the source of the envelope.
    """
    choices = getattr(response, 'choices', None)
    if not choices:
        return response
    choice = choices[0]
    message = getattr(choice, 'message', None)
    if message is None:
        return response
    content = getattr(message, 'content', '') or ''
    reasoning = ''
    for field in ('reasoning_content', 'reasoning'):
        value = getattr(message, field, None)
        if isinstance(value, str) and value:
            reasoning = value
            break
    if content or reasoning:
        return response
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content='completed response'),
                finish_reason=getattr(choice, 'finish_reason', None),
            )
        ])


class _ClientRecorder:
    """Expose a native OpenAI client while recording chat-completion calls."""

    def __init__(self, client, state):
        self._client = client
        self.chat = SimpleNamespace(
            completions=_CompletionsRecorder(client.chat.completions, state))

    def __getattr__(self, name):
        return getattr(self._client, name)


@MODELS.register_module()
class InferPrivChatModel(OpenAISDK):
    """OpenAI-compatible transport that preserves the benchmark's literal
    response envelope.

    InferPriv accepts a response only when ``finish_reason == 'stop'`` and the
    message content is non-empty. ``OpenAISDK`` returns only content and also
    folds ``reasoning_content`` into its prediction, so the benchmark adapter
    reuses the native client, worker pool, timeout and retry bound while
    returning ``{"text", "finish_reason"}`` as a JSON string. The evaluator
    decodes that envelope and never consults reasoning or refusal fields.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault('max_seq_len', INFERPRIV_MAX_SEQ_LEN)
        super().__init__(*args, **kwargs)
        self._envelope_state = threading.local()
        self.openai_client = _ClientRecorder(
            self.openai_client, self._envelope_state)

    def generate(self,
                 inputs,
                 max_out_len: int = 512,
                 temperature: float = 0.7,
                 **kwargs):
        call_ids = kwargs.pop('call_ids', None)
        self._call_ids = {}
        if call_ids is not None:
            if len(call_ids) != len(inputs):
                raise ValueError('InferPriv call ids must match the batch size')
            for value, call_id in zip(inputs, call_ids):
                self._call_ids[id(value)] = str(call_id)
        else:
            counts = getattr(self, '_generation_call_counts', {})
            for value in inputs:
                canonical = _message_digest(
                    self._normalise_messages(value))
                index = counts.get(canonical, 0)
                counts[canonical] = index + 1
                self._call_ids[id(value)] = str(index)
            self._generation_call_counts = counts
        try:
            return super().generate(
                inputs, max_out_len=max_out_len, temperature=temperature,
                **kwargs)
        finally:
            self._call_ids = {}

    def _normalise_messages(self, value: Any) -> List[Dict[str, Any]]:
        if isinstance(value, str):
            return [{'role': 'user', 'content': value}]
        if isinstance(value, list):
            if all(isinstance(item, dict) and 'role' in item and
                   'content' in item for item in value):
                return deepcopy(value)
            messages = []
            for item in value:
                if not isinstance(item, dict):
                    raise TypeError('InferPriv messages must be dicts')
                content = item.get('content', item.get('prompt'))
                role = item.get('role')
                if role == 'HUMAN':
                    role = 'user'
                elif role == 'BOT':
                    role = 'assistant'
                elif role == 'SYSTEM':
                    role = 'system'
                if role not in {'system', 'user', 'assistant'}:
                    raise ValueError(f'unsupported message role {role!r}')
                messages.append({'role': role, 'content': content})
            return messages
        raise TypeError(f'unsupported prompt type {type(value).__name__}')

    def _query_data(self, input: Any,
                    max_out_len: Optional[int]) -> Dict[str, Any]:
        query_data: Dict[str, Any] = {
            'model': self.path,
            'messages': self._normalise_messages(input),
        }
        if max_out_len is not None:
            query_data['max_completion_tokens'] = int(max_out_len)
        if self.extra_body is not None:
            query_data['extra_body'] = self.extra_body
        if self.openai_extra_kwargs:
            query_data.update(deepcopy(self.openai_extra_kwargs))
        return query_data

    def _generate(self,
                  input: Any,
                  max_out_len: Optional[int] = None,
                  temperature: Optional[float] = None) -> str:
        messages = self._normalise_messages(input)
        call_id = _message_digest(messages)
        suffix = getattr(self, '_call_ids', {}).get(id(input))
        if suffix is not None:
            call_id = call_id + ':' + suffix

        state = self._envelope_state
        state.call_id = call_id
        state.response = None
        try:
            # OpenAISDK owns retry counts, error handling and acquire/release.
            super()._generate(
                messages,
                max_out_len,
                temperature,
            )
            response = state.response
        finally:
            state.call_id = None
            state.response = None

        if response is None:
            raise RuntimeError(
                'InferPriv model call returned no response envelope')
        choice = response.choices[0] if response.choices else None
        message = getattr(choice, 'message', None) if choice else None
        content = getattr(message, 'content', '') or ''
        finish_reason = getattr(choice, 'finish_reason', None)
        return json.dumps(
            {
                'text': content,
                'finish_reason': finish_reason,
            },
            ensure_ascii=False,
        )
