"""OpenAI-compatible transport adapter for KaliBench."""

import hashlib
import json
from types import SimpleNamespace
from typing import Any, Dict, List

from opencompass.registry import MODELS

from .openai_api import OpenAISDK


def kalibench_call_id(messages: List[Dict[str, Any]]) -> str:
    """Return the stable logical request id used by both KaliBench runners."""
    payload = json.dumps(
        messages, ensure_ascii=False, separators=(',', ':'), sort_keys=True)
    digest = hashlib.sha256(payload.encode('utf-8')).hexdigest()
    return f'kalibench-{digest}'


def _content_only_response(response: Any) -> Any:
    """Keep only assistant content, matching a vLLM ``outputs[0].text``."""
    choices = getattr(response, 'choices', None) or []
    if not choices:
        return SimpleNamespace(choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=''),
                finish_reason='stop',
            )
        ])

    normalized = []
    for choice in choices:
        message = getattr(choice, 'message', None)
        content = getattr(message, 'content', '') if message else ''
        content = content or ''
        finish_reason = getattr(choice, 'finish_reason', None)
        if not content and finish_reason not in {'stop', 'content_filter'}:
            finish_reason = 'stop'
        normalized.append(
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            ))
    return SimpleNamespace(choices=normalized)


def _normalize_request_kwargs(kwargs: Dict[str, Any],
                              temperature: Any) -> Dict[str, Any]:
    """Preserve KaliBench's frozen chat-completion request shape."""
    normalized = dict(kwargs)
    if 'max_completion_tokens' in normalized:
        normalized['max_tokens'] = normalized.pop('max_completion_tokens')
    normalized.setdefault('n', 1)
    if temperature is not None:
        normalized.setdefault('temperature', temperature)
    return normalized


@MODELS.register_module()
class KaliBenchOpenAISDK(OpenAISDK):
    """OpenAISDK with KaliBench request IDs and content-only responses."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._install_kalibench_transport()

    def _install_kalibench_transport(self) -> None:
        create = self.openai_client.chat.completions.create

        def create_with_call_id(*args, **kwargs):
            messages = kwargs.get('messages') or []
            headers = dict(kwargs.pop('extra_headers', None) or {})
            kwargs = _normalize_request_kwargs(kwargs, self.temperature)
            headers['x-compassistant-judge-call-id'] = kalibench_call_id(
                messages)
            response = create(*args, extra_headers=headers, **kwargs)
            return _content_only_response(response)

        self.openai_client.chat.completions.create = create_with_call_id
