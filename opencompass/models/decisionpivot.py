"""OpenAI client adapter for DecisionPivot's native request contract."""

import threading
from types import SimpleNamespace

from openai import NOT_GIVEN

from opencompass.models.openai_api import OpenAISDK


CALL_ID_HEADER = 'x-compassistant-judge-call-id'


class _Completions:

    def __init__(self, owner, completions):
        self._owner = owner
        self._completions = completions

    def create(self, *args, **kwargs):
        call_id = getattr(self._owner._request_context, 'call_id', None)
        if call_id:
            headers = dict(kwargs.get('extra_headers') or {})
            headers[CALL_ID_HEADER] = call_id
            kwargs['extra_headers'] = headers
        response = self._completions.create(*args, **kwargs)
        choices = getattr(response, 'choices', None) or []
        if not choices:
            return response
        sanitized = []
        for choice in choices:
            message = getattr(choice, 'message', None)
            content = getattr(message, 'content', None) or ''
            finish_reason = (getattr(choice, 'finish_reason', None)
                             if content else 'stop')
            sanitized.append(SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            ))
        return SimpleNamespace(choices=sanitized)


class _Chat:

    def __init__(self, owner, chat):
        self.completions = _Completions(owner, chat.completions)


class _Client:

    def __init__(self, owner, client):
        self._client = client
        self.chat = _Chat(owner, client.chat)

    def __getattr__(self, name):
        return getattr(self._client, name)


class DecisionPivotOpenAISDK(OpenAISDK):
    """OpenAISDK with stable call IDs and a content-only answer boundary."""

    def __init__(self, *args, **kwargs):
        extra_kwargs = dict(kwargs.get('openai_extra_kwargs') or {})
        extra_kwargs['max_completion_tokens'] = NOT_GIVEN
        kwargs['openai_extra_kwargs'] = extra_kwargs
        self._request_context = threading.local()
        self._logical_call_ids = {}
        self._parsed_call_ids = {}
        super().__init__(*args, **kwargs)

    def _create_fresh_client(self):
        return _Client(self, super()._create_fresh_client())

    def set_logical_call_ids(self, call_ids):
        self._logical_call_ids = dict(call_ids)
        self._parsed_call_ids = {}

    def parse_template(self, prompt_template, mode):
        parsed = super().parse_template(prompt_template, mode)
        if (isinstance(prompt_template, (list, tuple))
                and isinstance(parsed, list)
                and len(prompt_template) == len(parsed)):
            for source, target in zip(prompt_template, parsed):
                call_id = self._logical_call_ids.get(id(source))
                if call_id and isinstance(target, (list, tuple)):
                    self._parsed_call_ids[id(target)] = call_id
        return parsed

    def _generate(self, input, max_out_len, temperature):
        call_id = (self._parsed_call_ids.get(id(input))
                   or self._logical_call_ids.get(id(input)))
        if not call_id:
            raise RuntimeError('DecisionPivot request has no logical call id')
        self._request_context.call_id = call_id
        try:
            return super()._generate(input, max_out_len, temperature)
        finally:
            self._request_context.call_id = None
