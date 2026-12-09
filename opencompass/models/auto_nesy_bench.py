"""OpenAI-compatible transport for auto-nesy-bench requests.

The benchmark's vLLM wrapper sends one stripped user prompt per call, keeps
only the generated text, and removes reasoning blocks before parsing.  This
subclass keeps OpenCompass's native ``OpenAISDK`` request path while making the
response handling and stable per-request call id match that contract.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from types import SimpleNamespace

from opencompass.models.openai_api import OpenAISDK
from opencompass.registry import MODELS

CALL_ID_HEADER = 'x-compassistant-judge-call-id'


def _content_only_response(response):
    """Project a Chat Completions response onto its assistant content.

    The benchmark consumes only the generated text field and never falls back
    to a separate reasoning field.  Removing reasoning from the response before
    the native request loop inspects it preserves that rule.  A response with
    no first choice or assistant message is rejected rather than treated as an
    empty answer.  Actual completed empty messages are marked with a stop finish
    reason so the native loop returns them to the parser instead of regenerating;
    the remaining native retry and error handling stay untouched.
    """
    choices = getattr(response, 'choices', None) or []
    if not choices:
        raise RuntimeError('OpenAI-compatible response contained no choice')
    choice = choices[0]
    message = getattr(choice, 'message', None)
    if message is None:
        raise RuntimeError(
            'OpenAI-compatible response contained no assistant message'
        )
    if isinstance(message, dict):
        content = message.get('content') or ''
    else:
        content = getattr(message, 'content', '') or ''
    finish_reason = getattr(choice, 'finish_reason', None)
    if not content:
        # The native client retries empty content unless finish_reason is
        # ``stop`` or ``content_filter``.  A completed empty answer from
        # the benchmark provider belongs to the parser, not to a hidden
        # regeneration loop, so present it as a completed empty message.
        finish_reason = 'stop'
    return SimpleNamespace(choices=[
        SimpleNamespace(
            message=SimpleNamespace(content=content),
            finish_reason=finish_reason,
        )
    ])


class _ContentOnlyCompletions:
    def __init__(self, completions) -> None:
        self._completions = completions

    def create(self, *args, **kwargs):
        return _content_only_response(self._completions.create(*args, **kwargs))


class _ContentOnlyChat:
    def __init__(self, chat) -> None:
        self.completions = _ContentOnlyCompletions(chat.completions)


class _ContentOnlyClient:
    def __init__(self, client) -> None:
        self.chat = _ContentOnlyChat(client.chat)


@MODELS.register_module()
class AutoNesyOpenAISDK(OpenAISDK):
    """``OpenAISDK`` with benchmark-faithful text and call-id handling."""

    def __init__(self, *args, **kwargs) -> None:
        self._call_id_local = threading.local()
        self._call_id_lock = threading.Lock()
        self._pending_call_ids = defaultdict(list)
        self._base_openai_extra_kwargs = {}
        super().__init__(*args, **kwargs)
        self.openai_client = _ContentOnlyClient(self.openai_client)

    def generate_from_template(self, templates, max_out_len, call_ids=None, **kwargs):
        """Generate with an explicit logical id for every prompt in the batch."""
        if call_ids is None:
            raise ValueError('auto-nesy-bench model calls require logical call ids')
        prompts = self.parse_template(templates, mode='gen')
        if isinstance(prompts, str):
            prompts = [prompts]
        prompts = [str(prompt) for prompt in prompts]
        call_ids = [str(call_id) for call_id in call_ids]
        if len(prompts) != len(call_ids):
            raise ValueError('call id count does not match prompt count')
        with self._call_id_lock:
            self._pending_call_ids.clear()
            for prompt, call_id in zip(prompts, call_ids):
                self._pending_call_ids[prompt].append(call_id)
        try:
            return super().generate_from_template(
                templates, max_out_len=max_out_len, **kwargs
            )
        finally:
            with self._call_id_lock:
                self._pending_call_ids.clear()

    @property
    def openai_extra_kwargs(self):
        extra = dict(self._base_openai_extra_kwargs or {})
        call_id = getattr(self._call_id_local, 'call_id', None)
        if call_id:
            headers = dict(extra.get('extra_headers') or {})
            headers.setdefault(CALL_ID_HEADER, call_id)
            extra['extra_headers'] = headers
        return extra or None

    @openai_extra_kwargs.setter
    def openai_extra_kwargs(self, value) -> None:
        self._base_openai_extra_kwargs = dict(value or {})

    def _generate(self, input, max_out_len, temperature):
        """Return only the assistant ``content`` field of one completion.

        Empty completed content is returned as an empty string: the benchmark
        parser, not a reasoning-field fallback or a regeneration loop, decides
        whether that answer is valid.  The native ``OpenAISDK._generate``
        retains ownership of requests, configured retries and error handling.
        """
        assert isinstance(input, str)
        prompt = input
        with self._call_id_lock:
            pending = self._pending_call_ids.get(prompt)
            if not pending:
                raise RuntimeError(
                    f'Missing logical call id for auto-nesy-bench prompt: {prompt[:80]!r}'
                )
            call_id = pending.pop(0)
            if not pending:
                self._pending_call_ids.pop(prompt, None)
        self._call_id_local.call_id = call_id
        try:
            return super()._generate(input, max_out_len, temperature)
        finally:
            self._call_id_local.call_id = None
