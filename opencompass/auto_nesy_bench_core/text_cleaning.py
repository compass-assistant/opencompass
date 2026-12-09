"""Reasoning/tool-call stripping before parsing (pinned benchmark behavior)."""

import re

_THINK_RE = re.compile(r'<think>.*?</think>', re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r'<tool_call>.*?</tool_call>', re.DOTALL | re.IGNORECASE)
_ORPHAN_CLOSE_RE = re.compile(r'^.*?</think>', re.DOTALL | re.IGNORECASE)
_ORPHAN_TOOL_CLOSE_RE = re.compile(r'^.*?</tool_call>', re.DOTALL | re.IGNORECASE)


def extract_thinking(text: str) -> str:
    """Return raw reasoning/tool-call blocks, or ``''`` when none exist."""
    parts = _THINK_RE.findall(text) + _TOOL_CALL_RE.findall(text)
    if parts:
        return '\n'.join(parts)
    lower = text.lower()
    if '</think>' in lower:
        match = _ORPHAN_CLOSE_RE.match(text)
        if match:
            return match.group(0)
    if '</tool_call>' in lower:
        match = _ORPHAN_TOOL_CLOSE_RE.match(text)
        if match:
            return match.group(0)
    return ''


def strip_thinking(text: str) -> str:
    """Remove reasoning/tool-call blocks and orphaned reasoning tails."""
    text = _THINK_RE.sub('', text)
    text = _TOOL_CALL_RE.sub('', text)
    if '</think>' in text.lower():
        text = _ORPHAN_CLOSE_RE.sub('', text)
    if '</tool_call>' in text.lower():
        text = _ORPHAN_TOOL_CLOSE_RE.sub('', text)
    return text.strip()
