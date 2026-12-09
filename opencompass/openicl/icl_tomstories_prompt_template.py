"""Raw ToMStories chat templates with transport-only request metadata."""

from typing import Dict, List, Optional

from opencompass.registry import ICL_PROMPT_TEMPLATES
from opencompass.utils.prompt import safe_format

from .icl_raw_prompt_template import RawPromptTemplate


@ICL_PROMPT_TEMPLATES.register_module()
class ToMStoriesRawPromptTemplate(RawPromptTemplate):
    """Format logical call identity without changing prompt message content."""

    @staticmethod
    def _format_metadata(messages: List[Dict], entry: Dict) -> List[Dict]:
        for message in messages:
            call_id = message.get('compassistant_call_id')
            if isinstance(call_id, str):
                message['compassistant_call_id'] = safe_format(call_id,
                                                                **entry)
        return messages

    def generate_item(self,
                      entry: Dict,
                      output_field: Optional[str] = None,
                      output_field_replace_token: Optional[str] = '',
                      ice_field_replace_token: Optional[str] = ''):
        messages = super().generate_item(
            entry,
            output_field=output_field,
            output_field_replace_token=output_field_replace_token,
            ice_field_replace_token=ice_field_replace_token)
        return self._format_metadata(messages, entry)

    def generate_ice_item(self, entry: Dict, label=None):
        messages = super().generate_ice_item(entry, label=label)
        return self._format_metadata(messages, entry)


__all__ = ['ToMStoriesRawPromptTemplate']
