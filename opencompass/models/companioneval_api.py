"""Provider adapters for CompanionEval's pinned request and response rules."""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from opencompass.models.claude_sdk_api import ClaudeSDK
from opencompass.models.openai_api import OpenAISDK
from opencompass.registry import MODELS
from opencompass.utils.prompt import PromptList


CALL_ID_HEADER = 'x-compassistant-judge-call-id'
_LENGTH_SENTINEL = f'\x00companioneval-length-stop:{uuid.uuid4().hex}\x00'
_CALL_CONTEXT = threading.local()


@dataclass(frozen=True)
class CompanionEvalModelFailure:
    """A per-request failure that the multi-turn driver can score as invalid."""

    kind: str
    error: str


class CompanionEvalPromptList(PromptList):
    """Prompt list carrying the stable logical call id for one API request."""

    def __init__(self, messages=(), call_id: str | None = None):
        super().__init__(messages)
        self.call_id = call_id


def _set_call_id(input: Any) -> None:
    _CALL_CONTEXT.call_id = getattr(input, 'call_id', None)


def _clear_call_id() -> None:
    _CALL_CONTEXT.call_id = None


def _add_call_id_header(kwargs: dict[str, Any]) -> None:
    call_id = getattr(_CALL_CONTEXT, 'call_id', None)
    if not call_id:
        return
    headers = dict(kwargs.get('extra_headers') or {})
    headers.setdefault(CALL_ID_HEADER, str(call_id))
    kwargs['extra_headers'] = headers


def _normalise_openai_response(response: Any) -> Any:
    """Reduce an OpenAI response to the pinned content-only fields.

    The stock OpenAISDK retry loop is retained. Normalizing the successful
    response at the client boundary makes that loop observe the benchmark's
    rules: empty content is a completed answer, content_filter is ordinary
    content, reasoning fields are ignored, and length stops are explicit
    non-retried failures.
    """

    choices = getattr(response, 'choices', None)
    if not choices:
        return response
    choice = choices[0]
    message = getattr(choice, 'message', None)
    content = (getattr(message, 'content', '') or '').strip()
    if getattr(choice, 'finish_reason', None) == 'length':
        content = _LENGTH_SENTINEL
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason='stop',
                message=SimpleNamespace(
                    content=content,
                    reasoning_content=None,
                    reasoning=None,
                ),
            )
        ]
    )


def _normalise_anthropic_response(response: Any) -> Any:
    """Keep only text blocks and turn max_tokens into a sentinel failure."""

    if getattr(response, 'stop_reason', None) == 'max_tokens':
        text = _LENGTH_SENTINEL
    else:
        text = ''.join(
            getattr(block, 'text', '') or ''
            for block in (getattr(response, 'content', None) or [])
            if getattr(block, 'type', None) == 'text'
        ).strip()
    return SimpleNamespace(
        stop_reason='end_turn',
        content=[SimpleNamespace(type='text', text=text)],
    )


@MODELS.register_module()
class CompanionEvalOpenAISDK(OpenAISDK):
    """OpenAI-compatible model using the native SDK scheduler and retry loop.

    The provider response is normalized before OpenAISDK._generate inspects
    it, so the existing native retry/error implementation remains the only
    request loop. This subclass only enforces the pinned response semantics.
    """

    def __init__(self, *args, **kwargs) -> None:
        extra_kwargs = dict(kwargs.get('openai_extra_kwargs') or {})
        if kwargs.get('temperature') is not None:
            extra_kwargs.setdefault('temperature', kwargs['temperature'])
        if extra_kwargs:
            kwargs['openai_extra_kwargs'] = extra_kwargs
        super().__init__(*args, **kwargs)
        self._install_response_semantics()

    def _install_response_semantics(self) -> None:
        original_create = self.openai_client.chat.completions.create

        def create(*args, **kwargs):
            _add_call_id_header(kwargs)
            return _normalise_openai_response(
                original_create(*args, **kwargs))

        self.openai_client.chat.completions.create = create

    def _generate(
        self,
        input: str | PromptList,
        max_out_len: int,
        temperature: float,
    ) -> str | CompanionEvalModelFailure:
        _set_call_id(input)
        try:
            result = super()._generate(input, max_out_len, temperature)
        except RuntimeError as exc:
            return CompanionEvalModelFailure(
                kind='request_error', error=str(exc))
        finally:
            _clear_call_id()
        if result == _LENGTH_SENTINEL:
            return CompanionEvalModelFailure(
                kind='length',
                error=f'Model response exceeded max_tokens={max_out_len}',
            )
        return result


@MODELS.register_module()
class CompanionEvalClaudeSDK(ClaudeSDK):
    """Anthropic model using the native SDK scheduler and retry loop.

    Responses are reduced to text blocks before ClaudeSDK._generate parses
    them; thinking is ignored, empty text remains a completed answer, and a
    max_tokens stop is an explicit non-retried failure.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._install_response_semantics()

    def _install_response_semantics(self) -> None:
        original_create = self.anthropic.messages.create

        def create(*args, **kwargs):
            _add_call_id_header(kwargs)
            return _normalise_anthropic_response(
                original_create(*args, **kwargs))

        self.anthropic.messages.create = create

    def _generate(
        self,
        input: str | PromptList,
        max_out_len: int = 512,
    ) -> str | CompanionEvalModelFailure:
        _set_call_id(input)
        try:
            result = super()._generate(input, max_out_len)
        except RuntimeError as exc:
            return CompanionEvalModelFailure(
                kind='request_error', error=str(exc))
        finally:
            _clear_call_id()
        if result == _LENGTH_SENTINEL:
            return CompanionEvalModelFailure(
                kind='length',
                error=f'Model response exceeded max_tokens={max_out_len}',
            )
        return result
