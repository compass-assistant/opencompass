import threading

from opencompass.models.openai_api import OpenAISDK


CALL_ID_HEADER = 'x-compassistant-judge-call-id'
THINK_OPEN = chr(60) + 'think' + chr(62)
THINK_END = chr(60) + '/' + 'think' + chr(62)
API_REASONING_PLACEHOLDER = '[thinking not returned by API]'


_REQUEST_CONTEXT = threading.local()


def leanprm_call_id(sample_id):
    sample_id = '' if sample_id is None else str(sample_id).strip()
    if not sample_id:
        raise ValueError('LeanPRM request is missing its sample identity')
    return f'leanprm:{sample_id}:e0:s0'


def _sample_id_from_templates(templates):
    if not isinstance(templates, (list, tuple)) or len(templates) != 1:
        raise ValueError(
            'LeanPRM expects exactly one conversation per model request')
    chat = templates[0]
    if not isinstance(chat, (list, tuple)):
        raise ValueError('LeanPRM conversation is missing its chat messages')
    sample_ids = {
        message.get('sample_id')
        for message in chat
        if isinstance(message, dict) and message.get('sample_id')
    }
    if len(sample_ids) != 1:
        raise ValueError(
            'LeanPRM conversation must carry one unambiguous sample_id')
    return next(iter(sample_ids))


def _reasoning_text(message):
    for field in ('reasoning_content', 'reasoning'):
        value = getattr(message, field, None)
        if isinstance(value, str) and value:
            return value
    return ''


def serialize_api_response(content, reasoning=''):
    content = '' if content is None else str(content)
    reasoning = '' if reasoning is None else str(reasoning).strip()
    if not reasoning and THINK_END in content:
        think_end = content.rfind(THINK_END)
        reasoning = (content[:think_end].removeprefix(THINK_OPEN).strip())
        content = content[think_end + len(THINK_END):]
    reasoning = reasoning or API_REASONING_PLACEHOLDER
    return (f'{THINK_OPEN}\n{reasoning}\n{THINK_END}\n'
            f'{content.strip()}\n')


def serialize_api_message(message):
    serialized = serialize_api_response(
        getattr(message, 'content', ''), _reasoning_text(message))
    message.content = serialized
    for field in ('reasoning_content', 'reasoning'):
        if hasattr(message, field):
            setattr(message, field, None)
    return serialized


class LeanPRMSDK(OpenAISDK):
    """OpenAI-compatible transport adapter for LeanPRM's native parser."""

    def generate_from_template(self, templates, max_out_len, **kwargs):
        sample_id = _sample_id_from_templates(templates)
        for message in templates[0]:
            if isinstance(message, dict):
                message.pop('sample_id', None)
        previous = getattr(_REQUEST_CONTEXT, 'call_id', None)
        _REQUEST_CONTEXT.call_id = leanprm_call_id(sample_id)
        try:
            return super().generate_from_template(
                templates, max_out_len, **kwargs)
        finally:
            _REQUEST_CONTEXT.call_id = previous

    def _create_fresh_client(self):
        client = super()._create_fresh_client()
        original_create = client.chat.completions.create

        def create(*args, **kwargs):
            messages = kwargs.get('messages')
            if messages is None and args:
                messages = args[0]
            if not isinstance(messages, list):
                raise ValueError('LeanPRM request is missing chat messages')
            call_id = getattr(_REQUEST_CONTEXT, 'call_id', None)
            if not call_id:
                raise ValueError(
                    'LeanPRM request has no sample-scoped call identity')
            headers = dict(kwargs.get('extra_headers') or {})
            headers[CALL_ID_HEADER] = call_id
            kwargs['extra_headers'] = headers
            response = original_create(*args, **kwargs)
            for choice in getattr(response, 'choices', []) or []:
                message = getattr(choice, 'message', None)
                if message is not None:
                    serialize_api_message(message)
            return response

        client.chat.completions.create = create
        return client
