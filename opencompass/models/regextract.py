"""RegExtract final-answer-only OpenAI-compatible model adapter.

The benchmark prediction protocol parses only the final assistant message
content.  The shared ``OpenAISDK`` wrapper also accepts provider reasoning as
the answer when final content is empty, and folds a missing first choice or
assistant message into an empty generated string.  This narrow adapter keeps
the native constructor, client construction, request formation, retry loop,
and response selection intact while enforcing the benchmark boundary.
"""

from opencompass.registry import MODELS

from .openai_api import OpenAISDK

_REASONING_FIELDS = ('reasoning_content', 'reasoning')


def _get_message_value(message, field):
    if isinstance(message, dict):
        return message.get(field)
    return getattr(message, field, None)


def _clear_message_field(message, field):
    if isinstance(message, dict):
        message.pop(field, None)
        return
    try:
        setattr(message, field, '')
    except Exception:
        pass
    extra = getattr(message, 'model_extra', None)
    if isinstance(extra, dict):
        extra.pop(field, None)


def enforce_final_answer_response(response):
    """Validate and normalize one provider response in place."""
    choices = getattr(response, 'choices', None)
    if not choices:
        raise RuntimeError(
            'RegExtract provider response has no first choice')
    choice = choices[0]
    message = getattr(choice, 'message', None)
    if message is None:
        raise RuntimeError(
            'RegExtract provider response has no assistant message')
    content = _get_message_value(message, 'content')
    if not content:
        # A completed empty or reasoning-only answer is parser input, not a
        # reason for OpenAISDK to regenerate another answer.
        choice.finish_reason = 'stop'
    for field in _REASONING_FIELDS:
        _clear_message_field(message, field)
    return response


class _FinalAnswerCompletions:

    def __init__(self, create):
        self._create = create

    def create(self, *args, **kwargs):
        return enforce_final_answer_response(
            self._create(*args, **kwargs))


class _FinalAnswerChat:

    def __init__(self, completions):
        self.completions = completions


class _FinalAnswerClient:

    def __init__(self, client):
        self._client = client
        self.chat = _FinalAnswerChat(
            _FinalAnswerCompletions(client.chat.completions.create))

    def __getattr__(self, name):
        return getattr(self._client, name)


@MODELS.register_module()
class RegExtractOpenAISDK(OpenAISDK):
    """Native OpenAISDK with final-answer-only response handling."""

    def _create_fresh_client(self):
        return _FinalAnswerClient(super()._create_fresh_client())
