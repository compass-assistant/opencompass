"""OpenAI-compatible transport adapter for ArcticAbstain trials."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

from opencompass.registry import MODELS

from .openai_api import OpenAISDK


def _call_id(trial_identifier: str) -> str:
    if not trial_identifier:
        raise ValueError('the trial identity is empty')
    return str(trial_identifier)


def _finish_reason(value: Any) -> str | None:
    if value is None:
        return None
    reason = str(value).strip()
    return {
        'stop': 'STOP',
        'length': 'MAX_TOKENS',
        'max_tokens': 'MAX_TOKENS',
        'content_filter': 'REFUSAL',
        'refusal': 'REFUSAL',
        'safety': 'SAFETY',
    }.get(reason.lower(), reason.upper())


@MODELS.register_module()
class ArcticAbstainOpenAISDK(OpenAISDK):
    """OpenAISDK that preserves raw content and finish metadata per call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._arcticabstain_capture = threading.local()
        self._install_response_capture()

    def _install_response_capture(self) -> None:
        create = self.openai_client.chat.completions.create
        if getattr(create, '_arcticabstain_wrapped', False):
            return

        def wrapped(*args, **kwargs):
            capture = getattr(self._arcticabstain_capture, 'value', None) or {}
            headers = dict(kwargs.get('extra_headers') or {})
            headers['x-compassistant-judge-call-id'] = _call_id(
                capture.get('trial_id'))
            kwargs['extra_headers'] = headers
            response = create(*args, **kwargs)
            choices = getattr(response, 'choices', None) or []
            usage = getattr(response, 'usage', None)
            captured = {
                'content': None,
                'raw_text': None,
                'finish_reason': None,
                'model_version': getattr(response, 'model', None),
                'call_id': headers['x-compassistant-judge-call-id'],
                'usage': ({
                    'prompt_tokens': getattr(usage, 'prompt_tokens', None),
                    'completion_tokens': getattr(usage, 'completion_tokens',
                                                 None),
                    'total_tokens': getattr(usage, 'total_tokens', None),
                } if usage is not None else None),
            }
            self._arcticabstain_capture.value = captured
            if not isinstance(choices, list) or len(choices) != 1:
                # The pinned response_text returns no text and no finish
                # reason unless exactly one choice is present. Completed
                # invalid responses must reach the parser as N0 without a
                # native re-ask or fallback to the first choice.
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content='', refusal=None),
                    finish_reason='stop',
                )])
            choice = choices[0]
            message = getattr(choice, 'message', None) if choice else None
            content = getattr(message, 'content', '') or ''
            refusal = getattr(message, 'refusal', None) if message else None
            captured.update({
                'content': content,
                'raw_text': str(refusal) if refusal else content,
                'finish_reason': ('REFUSAL' if refusal else _finish_reason(
                    getattr(choice, 'finish_reason', None))),
            })
            native_reason = getattr(choice, 'finish_reason', None)
            normalized_native_reason = str(native_reason or '').strip().lower()
            if not content and normalized_native_reason not in (
                    'stop', 'content_filter'):
                # OpenAI's native loop treats an empty non-stop completion as
                # a transport failure and calls the provider again. Completed
                # empty, truncated, and refused responses are N0 or invalid in
                # this benchmark and must reach the parser without a re-ask.
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=message or SimpleNamespace(content='', refusal=None),
                    finish_reason='stop',
                )])
            if choice is None:
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content='', refusal=None),
                    finish_reason='stop',
                )])
            return response

        wrapped._arcticabstain_wrapped = True
        self.openai_client.chat.completions.create = wrapped

    def _generate(self, input, max_out_len: int, temperature: float):
        trial_identifier = getattr(input, 'trial_id', None)
        if not trial_identifier:
            raise ValueError(
                'ArcticAbstain prompts must carry their logical trial id')
        self._arcticabstain_capture.value = {'trial_id': trial_identifier}
        text = super()._generate(input, max_out_len, temperature)
        captured = getattr(self._arcticabstain_capture, 'value', None) or {}
        if 'raw_text' in captured:
            raw_text = captured['raw_text']
        else:
            raw_text = text if isinstance(text, str) else ''
        return {
            'prediction': raw_text,
            'finish_reason': captured.get('finish_reason'),
            'state': 'completed',
            'model': self.path,
            'arm': 'high',
            'model_version': captured.get('model_version'),
            'call_id': captured.get('call_id'),
            'usage': captured.get('usage'),
        }
