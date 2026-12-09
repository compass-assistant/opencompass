"""CultureLens OpenAI-compatible model with stable replay call identifiers."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import deque
from typing import Any, Deque, Dict, List, Tuple

from opencompass.registry import MODELS

from .openai_api import OpenAISDK


CALL_ID_HEADER = 'x-compassistant-judge-call-id'
CallContext = Tuple[str, str, int]


class _IdentifiedText(str):
    """A string prompt carrying its benchmark call context."""

    culturelens_context: CallContext


class _IdentifiedList(list):
    """A list prompt carrying its benchmark call context."""

    culturelens_context: CallContext


class _ContentOnlyMessage:

    def __init__(self, message: Any) -> None:
        self.content = getattr(message, 'content', '') or ''


class _ContentOnlyChoice:

    def __init__(self, choice: Any) -> None:
        self.message = _ContentOnlyMessage(choice.message)
        finish_reason = getattr(choice, 'finish_reason', None)
        if not self.message.content:
            # CultureLens ignores finish_reason and treats any completed empty
            # generation as a benchmark-owned empty answer, never as a
            # transport failure. The native loop only returns without another
            # generation for a completed stop, so expose the empty completion
            # in that shape.
            finish_reason = 'stop'
        self.finish_reason = finish_reason


class _EmptyCompletedChoice:

    def __init__(self) -> None:
        self.message = _ContentOnlyMessage(None)
        self.finish_reason = 'stop'


class _ContentOnlyResponse:

    def __init__(self, response: Any) -> None:
        choices = [_ContentOnlyChoice(choice)
                   for choice in (getattr(response, 'choices', None) or [])]
        if not choices:
            choices = [_EmptyCompletedChoice()]
        self.choices = choices


class _ContentOnlyCompletions:

    def __init__(self, completions: Any) -> None:
        self._completions = completions

    def create(self, *args, **kwargs):
        return _ContentOnlyResponse(
            self._completions.create(*args, **kwargs))


class _ContentOnlyChat:

    def __init__(self, chat: Any) -> None:
        self.completions = _ContentOnlyCompletions(chat.completions)


class _ContentOnlyClient:

    def __init__(self, client: Any) -> None:
        self.chat = _ContentOnlyChat(client.chat)


def culturelens_call_id(messages: List[Dict[str, Any]],
                        *,
                        model: str,
                        max_tokens: int,
                        temperature: float,
                        top_p: float,
                        seed: int,
                        sample_id: str,
                        evaluation_round: int,
                        subcall: str,
                        extra_body: Any = None,
                        response_format: Any = None) -> str:
    """Deterministically identify one logical benchmark request.

    The identifier combines benchmark-controlled request content with the
    logical sample, evaluation round and subcall. It never depends on scheduling
    order, so transport retries retain the same identifier while distinct
    samples and stochastic judge rounds cannot collide.
    """
    payload = {
        'sample_id': str(sample_id),
        'evaluation_round': int(evaluation_round),
        'subcall': str(subcall),
        'model': model,
        'messages': messages,
        'max_tokens': int(max_tokens),
        'n': 1,
        'temperature': float(temperature),
        'top_p': float(top_p),
        'seed': int(seed),
        'extra_body': extra_body,
        'response_format': response_format,
    }
    canonical = json.dumps(payload,
                           ensure_ascii=False,
                           sort_keys=True,
                           separators=(',', ':'))
    digest = hashlib.sha256(canonical.encode('utf-8')).hexdigest()
    return f'culturelens-{digest}'


@MODELS.register_module()
class CultureLensOpenAISDK(OpenAISDK):
    """OpenAISDK that attaches the stable CultureLens replay header."""

    def __init__(self, *args, **kwargs) -> None:
        self._culturelens_local = threading.local()
        self._culturelens_base_extra_kwargs = None
        self._culturelens_queue_lock = threading.Lock()
        self._culturelens_call_queue: Deque[CallContext] = deque()
        super().__init__(*args, **kwargs)

    def set_call_queue(self, contexts: List[CallContext]) -> None:
        """Queue logical identities in the native dataset row order."""
        normalized = []
        for sample_id, subcall, evaluation_round in contexts:
            normalized.append((str(sample_id), str(subcall),
                               int(evaluation_round)))
        with self._culturelens_queue_lock:
            self._culturelens_call_queue = deque(normalized)

    def _take_call_queue(self, count: int) -> List[CallContext]:
        with self._culturelens_queue_lock:
            if len(self._culturelens_call_queue) < count:
                raise RuntimeError(
                    'CultureLens inference has fewer call identities than '
                    'prompts')
            return [self._culturelens_call_queue.popleft()
                    for _ in range(count)]

    @property
    def openai_extra_kwargs(self):
        base = getattr(self, '_culturelens_base_extra_kwargs', None)
        if base is None:
            return None
        result = copy.deepcopy(base)
        messages = getattr(self._culturelens_local, 'messages', None)
        if messages is None:
            return result
        extra_body = None
        configured_body = getattr(self, 'extra_body', None)
        if configured_body:
            extra_body = copy.deepcopy(configured_body)
        override_body = result.get('extra_body')
        if override_body:
            if extra_body is None:
                extra_body = {}
            extra_body.update(copy.deepcopy(override_body))
        response_format = result.get('response_format')
        sample_id, subcall, evaluation_round = getattr(
            self._culturelens_local, 'context', (None, None, None))
        if sample_id is None:
            raise RuntimeError(
                'CultureLens request is missing its logical call identity')
        call_id = culturelens_call_id(
            messages,
            model=self.path,
            max_tokens=getattr(self._culturelens_local, 'max_tokens', 512),
            temperature=getattr(self._culturelens_local, 'temperature', 0.0),
            top_p=float(result.get('top_p', 1.0)),
            seed=int(result.get('seed', 42)),
            sample_id=sample_id,
            evaluation_round=evaluation_round,
            subcall=subcall,
            extra_body=extra_body,
            response_format=response_format,
        )
        headers = dict(result.get('extra_headers') or {})
        headers[CALL_ID_HEADER] = call_id
        result['extra_headers'] = headers
        return result

    @openai_extra_kwargs.setter
    def openai_extra_kwargs(self, value):
        self._culturelens_base_extra_kwargs = value

    def _create_fresh_client(self):
        return _ContentOnlyClient(super()._create_fresh_client())

    def _messages_to_chat_completions(self, messages):
        output = super()._messages_to_chat_completions(messages)
        self._culturelens_local.messages = copy.deepcopy(output)
        return output

    def generate_from_template(self, templates, max_out_len, **kwargs):
        inputs = self.parse_template(templates, mode='gen')
        if hasattr(self, 'sync_rank') and self.sync_rank:
            inputs = self.sync_inputs(inputs)
        contexts = self._take_call_queue(len(inputs))
        return self.generate(inputs,
                             max_out_len=max_out_len,
                             call_contexts=contexts,
                             **kwargs)

    def generate(self,
                 inputs,
                 max_out_len: int = 512,
                 temperature: float = 0.7,
                 call_contexts: List[CallContext] | None = None,
                 **kwargs):
        if call_contexts is None:
            raise RuntimeError(
                'CultureLens generation requires logical call contexts')
        if len(call_contexts) != len(inputs):
            raise RuntimeError(
                'CultureLens call identities and prompts must have equal length')
        identified = []
        for input_value, context in zip(inputs, call_contexts):
            if isinstance(input_value, list):
                value = _IdentifiedList(input_value)
            else:
                value = _IdentifiedText(input_value)
            value.culturelens_context = context
            identified.append(value)
        return super().generate(identified,
                                max_out_len=max_out_len,
                                temperature=temperature,
                                **kwargs)

    def _generate(self, input, max_out_len, temperature):
        self._culturelens_local.messages = None
        self._culturelens_local.max_tokens = int(max_out_len)
        self._culturelens_local.temperature = float(temperature)
        context = getattr(input, 'culturelens_context', None)
        self._culturelens_local.context = context
        try:
            return super()._generate(input, max_out_len, temperature)
        finally:
            self._culturelens_local.messages = None
            self._culturelens_local.context = None


__all__ = ['CALL_ID_HEADER', 'CultureLensOpenAISDK', 'culturelens_call_id']
