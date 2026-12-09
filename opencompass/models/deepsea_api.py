"""DeepSEA API model and inferencer adapters.

These adapters keep the benchmark on OpenCompass's native OpenAISDK request
path.  They only add the stable logical request identity required by the
alignment proxy and expose each provider response's final content field before
the task parser runs.
"""

import threading
from collections import deque
from types import SimpleNamespace

from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.models.openai_api import OpenAISDK
from opencompass.registry import ICL_INFERENCERS, MODELS

CALL_ID_HEADER = 'x-compassistant-judge-call-id'


def call_id_for_sample(sample_id: str) -> str:
    """Return the stable logical request ID for one DeepSEA sample."""
    return f'deepsea:{sample_id}:round0:subcall0'


def _message_field(message, name):
    if isinstance(message, dict):
        return message.get(name)
    return getattr(message, name, None)


def normalize_reasoning_message(message):
    """Return a message exposing only the provider final content."""
    raw_content = _message_field(message, 'content')
    if raw_content is None:
        content = ''
    elif isinstance(raw_content, str):
        content = raw_content
    else:
        return message
    return SimpleNamespace(content=content)


def normalize_chat_response(response):
    try:
        choice = response.choices[0]
        message = choice.message
    except (AttributeError, IndexError, TypeError):
        return response
    normalized = normalize_reasoning_message(message)
    if normalized is message:
        return response
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=normalized,
                finish_reason=getattr(choice, 'finish_reason', None),
            )
        ],
        usage=getattr(response, 'usage', None),
    )


class _CompletionsProxy:
    def __init__(self, completions, model):
        self._completions = completions
        self._model = model

    def create(self, **kwargs):
        headers = dict(kwargs.get('extra_headers') or {})
        headers[CALL_ID_HEADER] = self._model.current_call_id()
        kwargs['extra_headers'] = headers
        response = self._completions.create(**kwargs)
        return normalize_chat_response(response)


class _ChatProxy:
    def __init__(self, chat, model):
        self.completions = _CompletionsProxy(chat.completions, model)


class _ClientProxy:
    def __init__(self, client, model):
        self.chat = _ChatProxy(client.chat, model)


class _CallIdStr(str):
    pass


class _CallIdList(list):
    pass


def _tag_input(value, call_id):
    if isinstance(value, str):
        tagged = _CallIdStr(value)
    elif isinstance(value, list):
        tagged = _CallIdList(value)
    else:
        raise TypeError(f'Unsupported DeepSEA prompt type: {type(value)!r}')
    tagged.call_id = call_id
    return tagged


@MODELS.register_module()
class DeepSEAOpenAISDK(OpenAISDK):
    """OpenAISDK with DeepSEA call IDs and content-only responses."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pending_call_ids = deque()
        self._call_id_lock = threading.Lock()
        self._call_id_tls = threading.local()

    def _create_fresh_client(self):
        return _ClientProxy(super()._create_fresh_client(), self)

    def set_call_ids(self, call_ids):
        with self._call_id_lock:
            self._pending_call_ids = deque(call_ids)

    def clear_call_ids(self):
        with self._call_id_lock:
            self._pending_call_ids.clear()

    def pending_call_id_count(self):
        with self._call_id_lock:
            return len(self._pending_call_ids)

    def current_call_id(self):
        call_id = getattr(self._call_id_tls, 'call_id', None)
        if not call_id:
            raise RuntimeError(
                'DeepSEA API request is missing a stable call ID')
        return call_id

    def generate(self, inputs, max_out_len=512, temperature=0.7, **kwargs):
        batch = [inputs] if isinstance(inputs, str) else list(inputs)
        with self._call_id_lock:
            if len(self._pending_call_ids) < len(batch):
                raise RuntimeError(
                    'DeepSEA call-ID queue is shorter than the prompt batch')
            call_ids = [
                self._pending_call_ids.popleft() for _ in range(len(batch))
            ]
        tagged = [
            _tag_input(item, call_id)
            for item, call_id in zip(batch, call_ids)
        ]
        return super().generate(tagged,
                                max_out_len=max_out_len,
                                temperature=temperature,
                                **kwargs)

    def _generate(self, input, max_out_len, temperature):
        call_id = getattr(input, 'call_id', None)
        if not call_id:
            raise RuntimeError(
                'DeepSEA API request is missing a stable call ID')
        self._call_id_tls.call_id = call_id
        try:
            return super()._generate(input, max_out_len, temperature)
        finally:
            self._call_id_tls.call_id = None


@ICL_INFERENCERS.register_module()
class DeepSEACallIdGenInferencer(GenInferencer):
    """GenInferencer that binds dataset order to stable request call IDs."""

    def inference(self, retriever, *args, **kwargs):
        if not hasattr(self.model, 'set_call_ids'):
            raise ValueError(
                'DeepSEA inference requires DeepSEAOpenAISDK call-ID support')
        dataset = retriever.dataset_reader.dataset['test']
        sample_ids = list(dataset['sample_id'])
        self.model.set_call_ids(
            [call_id_for_sample(str(sample_id)) for sample_id in sample_ids])
        try:
            result = super().inference(retriever, *args, **kwargs)
            if self.model.pending_call_id_count():
                raise RuntimeError(
                    'DeepSEA inference completed without consuming every '
                    'call ID')
            return result
        finally:
            self.model.clear_call_ids()
