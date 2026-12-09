import hashlib
import json
import threading
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from opencompass.models import OpenAISDK
from opencompass.registry import MODELS


def _normalise_messages(input: Any) -> List[Dict[str, Any]]:
    if isinstance(input, str):
        return [{'role': 'user', 'content': input}]
    messages = []
    for item in input:
        if isinstance(item, dict):
            if 'content' in item:
                messages.append({
                    'role':
                    item.get('role', item.get('api_role', 'user')),
                    'content':
                    item['content'],
                })
            elif 'prompt' in item:
                role = item.get('role', 'user')
                role = {
                    'HUMAN': 'user',
                    'BOT': 'assistant',
                    'SYSTEM': 'system'
                }.get(role, role)
                messages.append({'role': role, 'content': item['prompt']})
        else:
            messages.append({'role': 'user', 'content': str(item)})
    return messages


def cpsft_call_id(input: Any = None,
                  *,
                  stage: str = 'prediction',
                  sample_id: Optional[str] = None,
                  evaluation_round: int = 1,
                  subcall: Optional[str] = None) -> str:
    """Return a stable id for one logical benchmark request."""
    payload = {
        'stage': str(stage),
        'evaluation_round': int(evaluation_round),
    }
    if input is not None:
        payload['messages'] = _normalise_messages(input)
    if sample_id is not None:
        payload['sample_id'] = str(sample_id)
    if subcall is not None:
        payload['subcall'] = str(subcall)
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False,
                   sort_keys=True).encode('utf-8')).hexdigest()[:24]
    return f'cpsft-{stage}-r{int(evaluation_round)}-{digest}'


class CPSFTJudgeRequest(list):
    """Native messages plus the logical identity of a Judge subcall."""

    def __init__(self,
                 messages: List[Dict[str, Any]],
                 *,
                 sample_id: str,
                 subcall: str,
                 evaluation_round: int = 1):
        super().__init__(messages)
        self.sample_id = str(sample_id)
        self.subcall = str(subcall)
        self.evaluation_round = int(evaluation_round)
        self.call_id = cpsft_call_id(stage='judge',
                                     sample_id=self.sample_id,
                                     evaluation_round=self.evaluation_round,
                                     subcall=self.subcall)


class CPSFTRequestHeaders(Mapping):

    def __init__(self):
        self._local = threading.local()

    def set_call_id(self, call_id: str):
        self._local.call_id = call_id

    def clear(self):
        self._local.call_id = None

    def __getitem__(self, key):
        if key == 'x-compassistant-judge-call-id':
            value = getattr(self._local, 'call_id', None)
            if value:
                return value
        raise KeyError(key)

    def __iter__(self):
        if getattr(self._local, 'call_id', None):
            yield 'x-compassistant-judge-call-id'

    def __len__(self):
        return 1 if getattr(self._local, 'call_id', None) else 0


@MODELS.register_module()
class CPSFTAPIModel(OpenAISDK):
    """OpenAISDK with the benchmark's stable per-request replay header.

    The parent class remains responsible for request construction, concurrency
    and retry handling.  This adapter only attaches the logical call id from
    the exact messages used for the native request.
    """

    _drop_request_fields = ()
    _strip_result = True

    def __init__(self,
                 *args,
                 openai_extra_kwargs: Optional[Dict] = None,
                 **kwargs):
        self._cpsft_headers = CPSFTRequestHeaders()
        extra = dict(openai_extra_kwargs or {})
        existing_headers = dict(extra.get('extra_headers') or {})
        # The mapping must stay live so each worker thread sees its own id.
        extra['extra_headers'] = _MergeHeaders(existing_headers,
                                               self._cpsft_headers)
        super().__init__(*args, openai_extra_kwargs=extra, **kwargs)
        self.openai_client = _CPSFTClientProxy(self.openai_client,
                                               self._drop_request_fields)

    def _generate(self, input, max_out_len, temperature):
        call_id = getattr(input, 'call_id', None)
        if call_id is None:
            call_id = cpsft_call_id(input)
        self._cpsft_headers.set_call_id(call_id)
        try:
            result = super()._generate(input, max_out_len, temperature)
        finally:
            self._cpsft_headers.clear()
        if self._strip_result and isinstance(result, str):
            return result.strip()
        return result


@MODELS.register_module()
class CPSFTJudgeAPIModel(CPSFTAPIModel):
    """Judge client with the official Chat Completions request shape.

    The pinned judge calls pass only ``model``, ``messages`` and
    ``temperature=0.1``. ``OpenAISDK`` always adds ``max_tokens`` and ``n``,
    so the client boundary removes those two fields while the parent class
    retains control of concurrency and native retries.
    """

    _drop_request_fields = ('max_tokens', 'max_completion_tokens', 'n')
    _strip_result = False


def _content_only_response(response: Any) -> Any:
    """Expose only message.content and accept a completed empty response."""
    choices = getattr(response, 'choices', None)
    if not choices:
        return response
    choice = choices[0]
    message = getattr(choice, 'message', None)
    content = getattr(message, 'content', '')
    content = content if isinstance(content, str) else ''
    finish_reason = getattr(choice, 'finish_reason', None)
    if not content:
        # OpenAISDK treats an empty successful choice as a failed extraction
        # unless the server says stop/content_filter. The benchmark parser,
        # not the transport wrapper, owns successful empty-response handling.
        finish_reason = 'stop'
    message = SimpleNamespace(content=content, reasoning_content='')
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice])


class _CPSFTCompletionsProxy:

    def __init__(self, completions: Any, drop_fields):
        self._completions = completions
        self._drop_fields = tuple(drop_fields)

    def create(self, **kwargs):
        for field in self._drop_fields:
            kwargs.pop(field, None)
        if kwargs.get('extra_body') is None:
            kwargs.pop('extra_body', None)
        response = self._completions.create(**kwargs)
        return _content_only_response(response)


class _CPSFTChatProxy:

    def __init__(self, chat: Any, drop_fields):
        self.completions = _CPSFTCompletionsProxy(chat.completions,
                                                  drop_fields)


class _CPSFTClientProxy:

    def __init__(self, client: Any, drop_fields):
        self.chat = _CPSFTChatProxy(client.chat, drop_fields)


class _MergeHeaders(Mapping):

    def __init__(self, static_headers: Dict[str, str],
                 dynamic_headers: CPSFTRequestHeaders):
        self.static_headers = static_headers
        self.dynamic_headers = dynamic_headers

    def __getitem__(self, key):
        if key in self.static_headers:
            return self.static_headers[key]
        return self.dynamic_headers[key]

    def __iter__(self):
        seen = set()
        for key in self.static_headers:
            seen.add(key)
            yield key
        for key in self.dynamic_headers:
            if key not in seen:
                yield key

    def __len__(self):
        return len(set(self.static_headers) | set(self.dynamic_headers))
