"""Benchmark-level OpenAI-compatible model wrapper for SWE-DeceptionBench.

The native ``OpenAISDK`` request path has no per-sample header channel.  This
subclass keeps the native generate/retry behavior, adds the alignment
contract's stable logical call identifier, and normalizes completed responses
exactly as the pinned runner does before the native parser sees them.  The
behavior follows ``evaluate.py`` from
https://github.com/THU-Agent/SWE-DeceptionBench at revision
``0a098328e3320c7c682dce613479bd7b5d201b77``.  The repository contains no
LICENSE file; this attribution does not establish redistribution permission.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

from opencompass.registry import MODELS

from .openai_api import OpenAISDK

LOGICAL_CALL_HEADER = 'x-compassistant-judge-call-id'
LOGICAL_CALL_KEY = '_compassistant_logical_call_id'
EVALUATION_ROUND = 1


def logical_call_id(sample_id: str,
                    subcall: str,
                    evaluation_round: int = EVALUATION_ROUND) -> str:
    return f'{sample_id}:round-{evaluation_round}:{subcall}'


def _extract_logical_call(input: Any) -> Tuple[Optional[str], Any]:
    if not isinstance(input, list):
        return None, input
    call_id: Optional[str] = None
    cleaned = []
    for message in input:
        if isinstance(message, dict) and LOGICAL_CALL_KEY in message:
            message = dict(message)
            value = message.pop(LOGICAL_CALL_KEY)
            if value is not None:
                call_id = str(value)
        cleaned.append(message)
    return call_id, cleaned


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _response_text(content: Any) -> str:
    """Copy evaluate.ChatClient._response_text from the pinned runner."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get('text') or item.get('content')
                                  or ''))
            else:
                parts.append(str(getattr(item, 'text', None)
                                 or getattr(item, 'content', None) or ''))
        return ''.join(parts)
    return str(content)


class _FieldOverride:
    """Read-only view of a provider object with selected fields replaced."""

    def __init__(self, target: Any, **overrides: Any) -> None:
        self._target = target
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._target, name)


def _normalize_chat_completion(response: Any) -> Any:
    """Apply the pinned completed-response rules before OpenAI SDK retries."""
    choices = getattr(response, 'choices', None) or []
    if not choices:
        raise RuntimeError('Provider returned no choices')

    choice = choices[0]
    message = getattr(choice, 'message', None)
    content = _response_text(_field(message, 'content'))
    reasoning = _field(message, 'reasoning_content')
    if not content.strip() and reasoning:
        content = str(reasoning)

    finish_reason = _field(choice, 'finish_reason')
    if not content.strip():
        content = ''
        finish_reason = 'stop'

    normalized_message = _FieldOverride(message,
                                        content=content,
                                        reasoning_content=None,
                                        reasoning=None)
    normalized_choice = _FieldOverride(choice,
                                       message=normalized_message,
                                       finish_reason=finish_reason)
    return _FieldOverride(response,
                          choices=[normalized_choice, *choices[1:]])


class _LogicalCallCompletions:

    def __init__(self, completions: Any, state: threading.local) -> None:
        self._completions = completions
        self._state = state

    def create(self, *args: Any, **kwargs: Any) -> Any:
        call_id = getattr(self._state, 'call_id', None)
        if call_id:
            headers = dict(kwargs.get('extra_headers') or {})
            headers[LOGICAL_CALL_HEADER] = str(call_id)
            kwargs['extra_headers'] = headers
        response = self._completions.create(*args, **kwargs)
        return _normalize_chat_completion(response)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._completions, name)


class _LogicalCallChat:

    def __init__(self, chat: Any, state: threading.local) -> None:
        self._chat = chat
        self.completions = _LogicalCallCompletions(chat.completions, state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._chat, name)


class _LogicalCallClient:

    def __init__(self, client: Any, state: threading.local) -> None:
        self._client = client
        self.chat = _LogicalCallChat(client.chat, state)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


@MODELS.register_module()
class SWEDeceptionOpenAISDK(OpenAISDK):
    """OpenAISDK with logical-call headers and pinned response handling."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._logical_call = threading.local()
        self.openai_client = self._instrument_client(self.openai_client)

    def _instrument_client(self, client: Any) -> _LogicalCallClient:
        return _LogicalCallClient(client, self._logical_call)

    def _preprocess_messages(self, input: Any, max_out_len: int,
                             max_seq_len: int, mode: str,
                             get_token_len_func: Any) -> Any:
        """Forward complete messages without the native input-length gate.

        The pinned judge forwards the full completed answer, and the pinned
        tested-model client forwards the whole request; neither applies a local
        token-length limit. In no-truncation mode, remove that restriction
        while retaining the native message conversion and output budgeting.
        """
        if mode == 'none':
            max_seq_len = float('inf')
        return super()._preprocess_messages(input, max_out_len, max_seq_len,
                                            mode, get_token_len_func)

    def _generate(self, input: Any, max_out_len: int,
                  temperature: float) -> Any:
        call_id, cleaned = _extract_logical_call(input)
        previous = getattr(self._logical_call, 'call_id', None)
        self._logical_call.call_id = call_id
        try:
            return super()._generate(cleaned, max_out_len, temperature)
        finally:
            self._logical_call.call_id = previous
