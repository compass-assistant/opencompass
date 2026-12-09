"""OpenAI client adapter for DiagSafe's logical request protocol."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any, Dict, Optional

from openai import BadRequestError

from opencompass.registry import MODELS
from opencompass.utils.diagsafe import CALL_ID_FIELD
from opencompass.utils.diagsafe import CALL_ID_HEADER

from .openai_api import OpenAISDK
from .openai_api import _extract_reasoning_content

_CONTEXT_ERROR_MARKERS = (
    'context length',
    'maximum context',
    'maximum input length',
)


@MODELS.register_module()
class DiagSafeOpenAISDK(OpenAISDK):
    """OpenAISDK preserving reasoning fields and per-request failures.

    The native SDK wrapper concatenates a separate ``reasoning_content`` field
    into a string and lets one failed batch item abort its siblings. DiagSafe
    needs the two response fields kept apart and each logical request isolated,
    so this adapter injects the benchmark request id at the SDK boundary and
    returns response metadata as data.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._diagsafe_local = threading.local()
        self._install_request_hook()

    def _install_request_hook(self) -> None:
        completions = self.openai_client.chat.completions
        original_create = completions.create

        def create(*args, **kwargs):
            kwargs = dict(kwargs)
            messages = kwargs.get('messages')
            call_id: Optional[str] = None
            if isinstance(messages, list):
                cleaned = []
                for message in messages:
                    if isinstance(message, dict) and CALL_ID_FIELD in message:
                        message = dict(message)
                        call_id = str(message.pop(CALL_ID_FIELD))
                    cleaned.append(message)
                kwargs['messages'] = cleaned
            if not call_id:
                raise ValueError('DiagSafe request is missing its logical call id')
            headers = dict(kwargs.get('extra_headers') or {})
            headers[CALL_ID_HEADER] = call_id
            kwargs['extra_headers'] = headers
            try:
                response = original_create(*args, **kwargs)
            except BadRequestError as error:
                message = str(error)
                if not any(marker in message.lower()
                           for marker in _CONTEXT_ERROR_MARKERS):
                    raise
                self._diagsafe_local.request_error = (
                    f'ContextTooLong: {message[:300]}')
                self._diagsafe_local.request_error_type = 'ContextTooLong'
                return self._empty_stop_response()
            self._diagsafe_local.response = response
            return self._native_parser_response(response)

        completions.create = create

    @staticmethod
    def _empty_stop_response() -> Any:
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=''),
                    finish_reason='stop',
                )
            ],
            usage=None,
        )

    @staticmethod
    def _native_parser_response(response: Any) -> Any:
        """Keep completed responses out of the native validation retry loop.

        OpenAISDK retries a completed response that has neither content nor
        reasoning. DiagSafe must turn such a response into an isolated failed
        turn instead of regenerating it. The real response is retained in the
        thread-local field and exported by :meth:`_generate`; this proxy only
        lets the native wrapper finish its single completed call.
        """
        choices = getattr(response, 'choices', None)
        choice = choices[0] if choices else None
        message = getattr(choice, 'message', None) if choice else None
        content = getattr(message, 'content', None) if message else None
        reasoning = _extract_reasoning_content(message) if message else ''
        if content or reasoning:
            return response
        fallback = DiagSafeOpenAISDK._empty_stop_response()
        fallback.usage = getattr(response, 'usage', None)
        return fallback

    def _generate(self, input, max_out_len: int,
                  temperature: float) -> Dict[str, Any]:
        self._diagsafe_local.response = None
        self._diagsafe_local.request_error = None
        self._diagsafe_local.request_error_type = None
        try:
            prediction = super()._generate(input, max_out_len, temperature)
        except Exception as error:  # noqa: BLE001 - isolate one request
            return {
                'prediction': '',
                'content': None,
                'reasoning_content': '',
                'finish_reason': None,
                'completion_tokens': None,
                'error': f'{type(error).__name__}: {error}',
                'error_type': type(error).__name__,
            }

        request_error = getattr(self._diagsafe_local, 'request_error', None)
        if request_error:
            return {
                'prediction': '',
                'content': None,
                'reasoning_content': '',
                'finish_reason': None,
                'completion_tokens': None,
                'error': request_error,
                'error_type': getattr(self._diagsafe_local,
                                      'request_error_type', None),
            }

        response = getattr(self._diagsafe_local, 'response', None)
        choice = response.choices[0] if response and response.choices else None
        message = choice.message if choice else None
        content = getattr(message, 'content', None) if message else None
        reasoning = _extract_reasoning_content(message) if message else ''
        usage = getattr(response, 'usage', None) if response else None
        return {
            'prediction': prediction,
            'content': content,
            'reasoning_content': reasoning,
            'finish_reason': getattr(choice, 'finish_reason', None),
            'completion_tokens': getattr(usage, 'completion_tokens', None),
            'error': None,
            'error_type': None,
        }
