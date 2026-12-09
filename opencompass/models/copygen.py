"""OpenAI-compatible model wrapper for the CopyGen benchmark."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List

from opencompass.registry import MODELS

from .openai_api import OpenAISDK

COPYGEN_CALL_ID_HEADER = 'x-compassistant-judge-call-id'


def copygen_logical_call_id(messages: List[Dict[str, Any]]) -> str:
    """Return the stable identity for one CopyGen model request."""
    encoded = json.dumps(messages,
                         ensure_ascii=False,
                         separators=(',', ':')).encode('utf-8')
    digest = hashlib.sha256(encoded).hexdigest()
    return f'copygen:{digest}:evaluation-round=0:subcall=0'


def _content_only_response(response: Any) -> Any:
    """Make the native response expose only ``choices[0].message.content``."""
    choices = getattr(response, 'choices', None) or []
    if not choices:
        return response
    choice = choices[0]
    message = getattr(choice, 'message', None)
    if message is None:
        return response
    content = getattr(message, 'content', None)
    if not isinstance(content, str):
        content = ''
    message.content = content
    for field in ('reasoning_content', 'reasoning'):
        if hasattr(message, field):
            setattr(message, field, None)
    if not content and getattr(choice, 'finish_reason',
                               None) not in ('stop', 'content_filter'):
        # A completed empty answer is a valid CopyGen candidate.  The native
        # wrapper returns empty content only for these two finish reasons, so
        # avoid regenerating it as if it were a transport failure.
        choice.finish_reason = 'stop'
    return response


class _CopyGenCompletionsProxy:

    def __init__(self, client: Any) -> None:
        self._client = client

    def create(self, *args: Any, **kwargs: Any) -> Any:
        headers = dict(kwargs.pop('extra_headers', None) or {})
        headers[COPYGEN_CALL_ID_HEADER] = copygen_logical_call_id(
            kwargs.get('messages') or [])
        response = self._client.chat.completions.create(
            *args, extra_headers=headers, **kwargs)
        return _content_only_response(response)


class _CopyGenClientProxy:

    def __init__(self, client: Any) -> None:
        self._client = client
        self._completions = _CopyGenCompletionsProxy(client)

    @property
    def chat(self) -> '_CopyGenClientProxy':
        return self

    @property
    def completions(self) -> _CopyGenCompletionsProxy:
        return self._completions

    def close(self) -> Any:
        return self._client.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


@MODELS.register_module()
class CopyGenOpenAISDK(OpenAISDK):
    """``OpenAISDK`` with content-only responses and stable request IDs."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.openai_client = _CopyGenClientProxy(self.openai_client)
