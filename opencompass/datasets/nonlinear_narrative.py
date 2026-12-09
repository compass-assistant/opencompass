"""Nonlinear narrative generation benchmark.

This module adapts the executable protocol from
``Starscream-11813/LLM-nonlinear-storytelling`` at commit
``0d4490c72e321f498fc4dfc0dc00be40063fded2`` to the OpenCompass dataset
registry.  Prompt text, parsing, metrics, and judge instruments follow the
pinned ``experiments`` sources.  The only corpus input is the frozen
``dataset/dataset_anonymized.csv`` file.
"""

# Substantial prompt, parser, and metric material below is adapted from that
# pinned repository.  The upstream notice is retained here as required by its
# MIT license.
#
# MIT License
#
# Copyright (c) 2026 Anonymous Authors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
import os
import random
import re
import statistics
import tempfile
import threading
import time
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
from datasets import Dataset

from opencompass.datasets.base import BaseDataset
from opencompass.models import OpenAISDK
from opencompass.openicl.icl_dataset_reader import DatasetReader
from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.openicl.icl_retriever import ZeroRetriever
from opencompass.registry import ICL_EVALUATORS, ICL_INFERENCERS, LOAD_DATASET
from opencompass.utils import build_model_from_cfg
from opencompass.utils.datasets import DEFAULT_DATA_FOLDER
from opencompass.utils.fileio import download_url
from opencompass.utils.prompt import PromptList


DATASET_ID = 'nonlinear_narrative_anonymized_corpus'
DATASET_URL = (
    'https://raw.githubusercontent.com/Starscream-11813/'
    'LLM-nonlinear-storytelling/'
    '0d4490c72e321f498fc4dfc0dc00be40063fded2/'
    'dataset/dataset_anonymized.csv')
DATASET_RELATIVE_PATH = Path('dataset') / 'dataset_anonymized.csv'

CATEGORY_DESCRIPTIONS = {
    'ACHRONY': (
        'You cannot confidently assign chronological ranks because the text gives no dates, '
        'no ageing, no causal signposts, and no other ordering cues. Stop here only if the order '
        'is genuinely unrecoverable, not merely withheld until a late reveal.'
    ),
    'CHRONICLE': (
        'The chronological ranks run 1, 2, 3 ... n in told order. Simultaneous events appearing '
        'in either order still qualify.'
    ),
    'RETROGRADE': (
        'The ranks run n ... 3, 2, 1 throughout, and there is no present-day scene the narrative '
        'keeps returning to.'
    ),
    'ZIGZAG': (
        'The scenes split into two time periods that alternate on a regular beat; each period '
        'progresses in its own consistent direction; and the paired scenes are semantically related '
        '(echo, explanation, or contrast). One of the two strands may run backward.'
    ),
    'ANALEPSIS': (
        'One timeline dominates (it holds more than about three quarters of the scenes) and the '
        'remaining scenes are insertions from earlier than that timeline.'
    ),
    'PROLEPSIS': (
        'Same as above, but the insertions come from later than the dominant timeline. The inserted '
        'scene must be a real scene the reader can later place, not a vague premonition.'
    ),
    'SYLLEPSIS': (
        'There is no dominant timeline, but the scenes form blocks grouped by a nameable non-temporal '
        'principle: place, character, theme, or object. You must be able to state the principle.'
    ),
}

CATEGORIES = [
    'ACHRONY', 'CHRONICLE', 'RETROGRADE', 'ZIGZAG', 'ANALEPSIS', 'PROLEPSIS',
    'SYLLEPSIS'
]
STRUCTURAL_CATEGORIES = [
    'CHRONICLE', 'RETROGRADE', 'ZIGZAG', 'ANALEPSIS', 'PROLEPSIS'
]
EXPECTED_CATEGORY_COUNTS = {
    'ACHRONY': 10,
    'ANALEPSIS': 22,
    'CHRONICLE': 10,
    'PROLEPSIS': 10,
    'RETROGRADE': 10,
    'SYLLEPSIS': 11,
    'ZIGZAG': 10,
}

ORDER_SYS = (
    'You are a narrative-ordering engine. Reorder the supplied numbered events so\n'
    'their told order realizes the requested nonlinear category. Use every event index '
    'exactly once.\nReturn only one line of space-separated integers. Do not return prose, '
    'JSON, labels, punctuation,\nanalysis, markdown, or an explanation.'
)
FREE_SYS = (
    'You are a storyteller planning how to tell a story. You choose the order in which the '
    'events will be narrated. Use every event index exactly once.\n'
    'Return only one line of space-separated integers. Do not return prose, JSON, labels, '
    'punctuation, analysis, markdown, or an explanation.'
)
SOLVE_SYS = (
    "You are a narrative analyst. You reconstruct the true chronological order of a story's "
    'events from a telling that may present them out of order. Use every event index exactly '
    'once.\nReturn only one line of space-separated integers. Do not return prose, JSON, '
    'labels, punctuation, analysis, markdown, or an explanation.'
)
CLASSIFY_SYS = (
    'You are a narratologist. You name the way a telling departs from chronology. '
    'Answer with exactly one label from the supplied list and nothing else.'
)
PROSE_SYS = (
    'You are an expert fiction writer. Use only the supplied events. '
    'Return story prose only: no title, analysis, category name, bullets, or markdown.'
)

PDS_SYS = (
    'You rate stories on the Psychological Depth Scale. Reply with a single JSON '
    'object and nothing else: {"authenticity":n,"empathy":n,"engagement":n,'
    '"emotion_provocation":n,"narrative_complexity":n} with each n an integer 1-5.'
)
PAIR_SYS = (
    'You compare two stories built from the same events. Reply with a single JSON '
    'object and nothing else: {"winner":"A"|"B"|"tie"}.'
)
PAIR_QUESTION = (
    'Which is the better story overall -- more engaging, better told, '
    'more satisfying to read?'
)

T1 = 'T1_transpose_cued'
T2 = 'T2_transpose_free'
T3 = 'T3_reconstruct'
T4 = 'T4_classify'
T5 = 'T5_prose_cued'
T5B = 'T5b_prose_free'
ORDERING_TASKS = (T1, T2)
PERMUTATION_TASKS = (T1, T2, T3)
PROSE_TASKS = (T5, T5B)
TASKS = (T1, T2, T3, T4, T5, T5B)

DECODE = {
    T1: dict(max_tokens=8000, temperature=0.0, reasoning='low'),
    T2: dict(max_tokens=8000, temperature=0.0, reasoning='low'),
    T3: dict(max_tokens=8000, temperature=0.0, reasoning='low'),
    T4: dict(max_tokens=8000, temperature=0.0, reasoning='low'),
    T5: dict(max_tokens=4000, temperature=0.7, reasoning='low'),
    T5B: dict(max_tokens=4000, temperature=0.7, reasoning='low'),
}

REFUSAL = re.compile(
    r"\b(i'?m sorry|i am sorry|i can(?:'|no)?t (?:assist|help|comply)|"
    r'unable to (?:assist|help|comply)|i (?:won\'?t|will not) (?:be able to )?'
    r'(?:assist|help)|against my|violates? (?:the )?(?:content|usage) polic)',
    re.I,
)

_NATIVE_RETRY_EXHAUSTED = 'Calling OpenAI API failed after retrying for '

_CORPUS_CACHE: Dict[str, List[Dict[str, Any]]] = {}

CALL_ID_HEADER = 'x-compassistant-judge-call-id'


class _GenerationFailure(str):
    """Empty prediction that retains the native request error for the evaluator."""

    def __new__(cls, error: Any):
        value = super().__new__(cls, '')
        value.error = str(error)
        value.latency_s = None
        value.cost = None
        return value


class _CallIdStr(str):

    def __new__(cls, value: str, call_id: str):
        item = super().__new__(cls, value)
        item.call_id = call_id
        return item


class _LatencyStr(str):

    def __new__(cls, value: str, latency_s: float, cost: Any = None):
        item = super().__new__(cls, value)
        item.latency_s = float(latency_s)
        item.cost = cost
        return item


class _CompletedEmptyStr(str):
    """Empty answer text that marks a completed response as final.

    ``OpenAISDK._generate`` treats a message without content or reasoning as a
    failed request and calls the API again unless ``finish_reason`` is ``stop``
    or ``content_filter``.  The pinned benchmark scores a completed empty reply
    as an empty prediction, so the adapter gives the native content guard this
    truthy empty string; ``_content_text`` still reduces it to ``''`` before
    parsing.
    """

    def __new__(cls):
        return super().__new__(cls, '')

    def __bool__(self):
        return True


class _CompletionsAdapter:
    """Apply pinned content normalization and capture usage cost."""

    def __init__(self, completions: Any):
        self._completions = completions
        self._local = threading.local()

    @staticmethod
    def _text_blocks(value: Any) -> Any:
        if not isinstance(value, list):
            return value
        parts = []
        for block in value:
            if isinstance(block, dict):
                parts.append(str(block.get('text', '')))
            else:
                text = getattr(block, 'text', None)
                parts.append(str(text) if isinstance(text, str) else str(block))
        return ''.join(parts)

    @classmethod
    def _normalize(cls, response: Any) -> Any:
        choices = getattr(response, 'choices', None) or []
        if not choices:
            return response
        message = getattr(choices[0], 'message', None)
        if message is None:
            return response
        if isinstance(message, dict):
            content = cls._text_blocks(message.get('content'))
            content = content.strip() if isinstance(content, str) else ''
            if not content:
                reasoning = message.get('reasoning')
                content = (reasoning.strip()
                           if isinstance(reasoning, str) else '')
                if message.get('reasoning_content'):
                    message['reasoning_content'] = ''
            message['content'] = content or _CompletedEmptyStr()
        else:
            content = cls._text_blocks(getattr(message, 'content', ''))
            content = content.strip() if isinstance(content, str) else ''
            if not content:
                reasoning = getattr(message, 'reasoning', None)
                content = (reasoning.strip()
                           if isinstance(reasoning, str) else '')
                if getattr(message, 'reasoning_content', None):
                    message.reasoning_content = ''
            message.content = content or _CompletedEmptyStr()
        return response

    @staticmethod
    def _usage_cost(response: Any) -> Any:
        usage = getattr(response, 'usage', None)
        if isinstance(usage, dict):
            return usage.get('cost')
        return getattr(usage, 'cost', None)

    def create(self, *args, **kwargs):
        self._local.cost = None
        response = self._completions.create(*args, **kwargs)
        normalized = self._normalize(response)
        choices = getattr(normalized, 'choices', None) or []
        message = getattr(choices[0], 'message', None) if choices else None
        content = (message.get('content') if isinstance(message, dict)
                   else getattr(message, 'content', None))
        if not isinstance(content, _CompletedEmptyStr):
            self._local.cost = self._usage_cost(normalized)
        return normalized

    def last_cost(self) -> Any:
        return getattr(self._local, 'cost', None)

    def reset_cost(self) -> None:
        self._local.cost = None


class NonlinearNarrativeOpenAISDK(OpenAISDK):
    """OpenAISDK with a stable logical call ID on every native request.

    OpenCompass has no per-request header, timing, or usage hook on
    ``OpenAISDK``.  This subclass keeps the native request construction, retry
    loop and worker pool while wrapping each response for the pinned content
    normalization and usage cost.  A completed empty reply stays final instead
    of triggering another generation, and request failures become per-item
    markers so one exhausted call cannot discard successful results from the
    same batch.
    """

    REASONING_BOUNDARY = '\n<compassistant-reasoning-boundary>\n'
    _pending_call_ids: Optional[List[str]] = None

    def __init__(self, *args, **kwargs):
        kwargs['think_tag'] = self.REASONING_BOUNDARY
        super().__init__(*args, **kwargs)
        self.openai_client.chat.completions = _CompletionsAdapter(
            self.openai_client.chat.completions)

    def set_pending_call_ids(self, call_ids: Sequence[str]) -> None:
        self._pending_call_ids = list(call_ids)

    def _call_id_input(self, value: Any, call_id: str) -> Any:
        if isinstance(value, PromptList):
            value.call_id = call_id
            return value
        if isinstance(value, str):
            return _CallIdStr(value, call_id)
        wrapped = PromptList(value)
        wrapped.call_id = call_id
        return wrapped

    def _content_text(self, text: str) -> str:
        if self.REASONING_BOUNDARY in text:
            reasoning, content = text.split(self.REASONING_BOUNDARY, 1)
            return content.strip() or reasoning.strip()
        return text.strip()

    def _last_cost(self) -> Any:
        completions = getattr(
            getattr(self.openai_client, 'chat', None), 'completions', None)
        getter = getattr(completions, 'last_cost', None)
        return getter() if getter is not None else None

    def _reset_cost(self) -> None:
        completions = getattr(
            getattr(self.openai_client, 'chat', None), 'completions', None)
        resetter = getattr(completions, 'reset_cost', None)
        if resetter is not None:
            resetter()

    def generate(self, inputs, max_out_len=512, temperature=0.7, **kwargs):
        call_ids = kwargs.pop('call_ids', None)
        if call_ids is None:
            pending = self._pending_call_ids or []
            if pending:
                call_ids = pending[:len(inputs)]
                self._pending_call_ids = pending[len(inputs):]
        if not call_ids:
            return super().generate(inputs,
                                    max_out_len=max_out_len,
                                    temperature=temperature,
                                    **kwargs)
        if len(call_ids) != len(inputs):
            raise ValueError('call ID and input counts differ')
        wrapped = [
            self._call_id_input(item, call_id)
            for item, call_id in zip(inputs, call_ids)
        ]
        return super().generate(wrapped,
                                max_out_len=max_out_len,
                                temperature=temperature,
                                **kwargs)

    def _generate(self, input, max_out_len: int, temperature: float) -> str:
        started = time.perf_counter()
        self._reset_cost()
        call_id = getattr(input, 'call_id', None)
        model = copy.copy(self)
        extra_kwargs = copy.deepcopy(self.openai_extra_kwargs or {})
        extra_kwargs['temperature'] = float(temperature)
        if not call_id:
            model.openai_extra_kwargs = extra_kwargs
            text = self._content_text(
                OpenAISDK._generate(model, input, max_out_len, temperature))
            return _LatencyStr(text, time.perf_counter() - started,
                               self._last_cost())
        headers = dict(extra_kwargs.get('extra_headers') or {})
        headers[CALL_ID_HEADER] = call_id
        extra_kwargs['extra_headers'] = headers
        model.openai_extra_kwargs = extra_kwargs
        model._pending_call_ids = None
        try:
            text = self._content_text(
                OpenAISDK._generate(model, input, max_out_len, temperature))
            return _LatencyStr(text, time.perf_counter() - started,
                               self._last_cost())
        except Exception as error:  # noqa: BLE001 - per-request isolation
            failure = _GenerationFailure(
                f'{type(error).__name__}: {str(error)[:300]}')
            failure.latency_s = time.perf_counter() - started
            failure.cost = self._last_cost()
            return failure


def split_events(cell: str) -> List[str]:
    events = [event.strip() for event in str(cell).split(' | ')]
    if not 10 <= len(events) <= 20 or any(not event for event in events):
        raise ValueError("expected 10-20 non-empty ' | '-separated events")
    if len(events) != len(set(events)):
        raise ValueError('events must be unique to recover a permutation exactly')
    return events


def _numbered(events: Sequence[str]) -> str:
    return '\n'.join(f'{i}. {event}' for i, event in enumerate(events, 1))


def prompt_transpose_cued(row: Dict[str, Any]) -> str:
    events = split_events(row['fabula'])
    category = row['category']
    return f'''TARGET NONLINEAR CATEGORY
{category}

CATEGORY DESCRIPTION
{CATEGORY_DESCRIPTIONS[category]}

FABULA EVENTS IN CHRONOLOGICAL ORDER
{_numbered(events)}

Choose the told order. Output exactly {len(events)} space-separated indices: a permutation of
{' '.join(str(i) for i in range(1, len(events) + 1))}
No index may be missing or repeated. Output the indices only.'''


def prompt_transpose_free(row: Dict[str, Any]) -> str:
    events = split_events(row['fabula'])
    return f'''STORY EVENTS IN CHRONOLOGICAL ORDER
{_numbered(events)}

You are going to tell this story. Decide the order in which you would narrate these
events to a reader. Output exactly {len(events)} space-separated indices: a permutation of
{' '.join(str(i) for i in range(1, len(events) + 1))}
No index may be missing or repeated. Output the indices only.'''


def prompt_reconstruct(row: Dict[str, Any]) -> str:
    told = split_events(row['syuzhet'])
    return f'''SCENES IN THE ORDER THE STORY TELLS THEM
{_numbered(told)}

These scenes may be told out of chronological order. Work out the order in which the
events actually happened in the story world, earliest first.
Output exactly {len(told)} space-separated indices: a permutation of
{' '.join(str(i) for i in range(1, len(told) + 1))}
Each index refers to a scene above. No index may be missing or repeated.
Output the indices only.'''


def prompt_classify(row: Dict[str, Any]) -> str:
    told = split_events(row['syuzhet'])
    definitions = '\n'.join(
        f'{category}: {CATEGORY_DESCRIPTIONS[category]}'
        for category in CATEGORY_DESCRIPTIONS)
    return f'''SCENES IN THE ORDER THE STORY TELLS THEM
{_numbered(told)}

CATEGORY DEFINITIONS
{definitions}

Which single category best describes how this telling departs from chronology?
Answer with exactly one of: {', '.join(CATEGORY_DESCRIPTIONS)}
Output the label only.'''


def prompt_prose(row: Dict[str, Any]) -> str:
    events = split_events(row['fabula'])
    category = row['category']
    return f'''TARGET NONLINEAR CATEGORY
{category}

CATEGORY DESCRIPTION
{CATEGORY_DESCRIPTIONS[category]}

STORY EVENTS IN CHRONOLOGICAL ORDER
{_numbered(events)}

Write this as a short story of 550-750 words whose told order realizes the target
category. Cover every event above. Do not number the scenes and do not mention the
category. Output the story prose only.'''


def prompt_prose_free(row: Dict[str, Any]) -> str:
    events = split_events(row['fabula'])
    return f'''STORY EVENTS IN CHRONOLOGICAL ORDER
{_numbered(events)}

Write this as a short story of 550-750 words. Cover every event above.
Do not number the scenes. Output the story prose only.'''


def prompt_align(events: Sequence[str], story: str) -> str:
    return f'''STORY EVENTS (chronological, numbered)
{_numbered(events)}

STORY
{story}

The story narrates these events in some order, possibly not the chronological one.
List the event numbers in the order the STORY NARRATES them. Include each number
exactly once; if the story handles an event only in passing, still place it where
it is first narrated.
Output exactly {len(events)} space-separated indices and nothing else.'''


TASK_BUILDERS = {
    T1: (ORDER_SYS, prompt_transpose_cued),
    T2: (FREE_SYS, prompt_transpose_free),
    T3: (SOLVE_SYS, prompt_reconstruct),
    T4: (CLASSIFY_SYS, prompt_classify),
    T5: (PROSE_SYS, prompt_prose),
    T5B: (PROSE_SYS, prompt_prose_free),
}


def parse_permutation(raw: str, n: int, lenient: bool = True):
    text = str(raw).strip()
    text = re.sub(r'<think>.*?</think>', ' ', text, flags=re.S | re.I)
    text = text.replace('```json', ' ').replace('```', ' ')

    strict = re.sub(r'[\d\s,\[\]()\-]+', '', text)
    if not strict:
        nums = [int(value) for value in re.findall(r'\d+', text)]
        if len(nums) == n and sorted(nums) == list(range(1, n + 1)):
            return nums, 'strict'
    if not lenient:
        raise ValueError(f'expected indices only, got: {text[:160]!r}')

    for line in [text] + text.splitlines()[::-1]:
        nums = [int(value) for value in re.findall(r'\d+', line)]
        for start in range(0, max(1, len(nums) - n + 1)):
            window = nums[start:start + n]
            if len(window) == n and sorted(window) == list(range(1, n + 1)):
                return window, 'lenient'
    raise ValueError(f'no permutation of 1..{n} in reply: {text[:200]!r}')


def parse_label(raw: str, allowed: Sequence[str]) -> str:
    text = re.sub(r'<think>.*?</think>', ' ', str(raw), flags=re.S | re.I).upper()
    hits = [category for category in allowed
            if re.search(rf'\b{category}\b', text)]
    if len(hits) == 1:
        return hits[0]
    if hits:
        return max(hits, key=lambda category: text.rfind(category))
    raise ValueError(f'no category label in reply: {str(raw)[:160]!r}')


def parse_json_obj(raw: str) -> Dict[str, Any]:
    text = re.sub(r'```(?:json)?', ' ', str(raw))
    start = text.index('{')
    depth = 0
    for end, char in enumerate(text[start:], start):
        depth += char == '{'
        depth -= char == '}'
        if depth == 0:
            return json.loads(text[start:end + 1])
    raise ValueError(f'no JSON object: {str(raw)[:160]}')


def kendall_tau(order: Sequence[int]) -> float:
    n = len(order)
    if n < 2:
        return 1.0
    inversions = sum(
        1 for i, j in combinations(range(n), 2) if order[i] > order[j])
    return 1.0 - 2.0 * inversions / (n * (n - 1) / 2)


def lis_ratio(order: Sequence[int]) -> float:
    tails: List[int] = []
    for value in order:
        index = bisect_left(tails, value)
        tails[index:index + 1] = [value]
    return len(tails) / len(order) if order else 0.0


def spearman(a: Sequence[float], b: Sequence[float]) -> float:
    n = len(a)
    if n < 2:
        return 0.0
    mean_a, mean_b = sum(a) / n, sum(b) / n
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
    denom_a = sum((x - mean_a) ** 2 for x in a) ** 0.5
    denom_b = sum((y - mean_b) ** 2 for y in b) ** 0.5
    return numerator / (denom_a * denom_b) if denom_a and denom_b else 0.0


def displacement(order: Sequence[int]) -> float:
    n = len(order)
    if n < 2:
        return 0.0
    return sum(abs((i + 1) - rank)
               for i, rank in enumerate(order)) / (n * n)


def is_identity(order: Sequence[int]) -> bool:
    return list(order) == list(range(1, len(order) + 1))


def is_reverse(order: Sequence[int]) -> bool:
    return list(order) == list(range(len(order), 0, -1))


def scene_sequence(told: Sequence[int], event_scenes: Sequence[int]):
    sequence = [event_scenes[event - 1] for event in told]
    collapsed = [
        scene for i, scene in enumerate(sequence)
        if i == 0 or scene != sequence[i - 1]
    ]
    n_scenes = len(set(sequence))
    contiguity = n_scenes / len(collapsed) if collapsed else 0.0
    return collapsed, contiguity


def scene_ranks(collapsed: Sequence[int]) -> List[int]:
    positions = {
        scene: index + 1
        for index, scene in enumerate(sorted(set(collapsed)))
    }
    return [positions[scene] for scene in collapsed]


def _dominant_run(order: Sequence[int], min_share: float = 0.55) -> set:
    n = len(order)
    tails: List[int] = []
    tails_idx: List[int] = []
    previous = [-1] * n
    for index, value in enumerate(order):
        position = bisect_left(tails, value)
        if position == len(tails):
            tails.append(value)
            tails_idx.append(index)
        else:
            tails[position] = value
            tails_idx[position] = index
        previous[index] = tails_idx[position - 1] if position else -1
    if not tails_idx:
        return set()
    chain = []
    index = tails_idx[-1]
    while index != -1:
        chain.append(index)
        index = previous[index]
    chain.reverse()
    return set(chain) if len(chain) >= min_share * n else set()


def _alternation_score(order: Sequence[int]) -> float:
    n = len(order)
    if n < 4:
        return 0.0
    midpoint = (n + 1) / 2
    bands = [0 if value <= midpoint else 1 for value in order]
    switches = sum(1 for i in range(1, n) if bands[i] != bands[i - 1])
    balance = min(bands.count(0), bands.count(1)) / (n / 2)
    return (switches / (n - 1)) * balance


def _monotone_bands(order: Sequence[int]) -> bool:
    midpoint = (len(order) + 1) / 2
    valid = 0
    for want_low in (True, False):
        band = [value for value in order if (value <= midpoint) == want_low]
        if len(band) < 2:
            valid += 1
            continue
        upward = sum(1 for i in range(1, len(band))
                     if band[i] > band[i - 1]) / (len(band) - 1)
        if upward >= 0.8 or upward <= 0.2:
            valid += 1
    return valid == 2


def classify(order: Sequence[int]) -> str:
    n = len(order)
    if n < 3:
        return 'CHRONICLE'
    tau = kendall_tau(order)
    if tau >= 0.80:
        return 'CHRONICLE'
    if tau <= -0.60:
        return 'RETROGRADE'
    alternation = _alternation_score(order)
    dominant = _dominant_run(order)
    if alternation >= 0.62 and _monotone_bands(order):
        return 'ZIGZAG'
    if dominant:
        chain = [order[i] for i in sorted(dominant)]
        earlier = later = 0
        for index, value in enumerate(order):
            if index in dominant:
                continue
            before = [entry for position, entry in enumerate(chain)
                      if sorted(dominant)[position] < index]
            reference = before[-1] if before else chain[0]
            earlier += value < reference
            later += value > reference
        if earlier or later:
            return 'ANALEPSIS' if earlier >= later else 'PROLEPSIS'
    runs = 1 + sum(1 for i in range(1, n) if order[i] < order[i - 1])
    if runs <= max(2, n // 4) and lis_ratio(order) >= 0.45:
        return 'SYLLEPSIS'
    return 'ACHRONY'


def build_bands(gold_rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    items = list(gold_rows)
    bands = {}
    for category in CATEGORIES:
        taus = [row['tau'] for row in items if row['category'] == category]
        lis_values = [row['lis'] for row in items if row['category'] == category]
        if taus:
            bands[category] = {
                'tau_min': min(taus),
                'tau_max': max(taus),
                'lis_min': min(lis_values),
                'lis_max': max(lis_values),
                'n': len(taus),
            }
    return bands


def in_band(bands: Dict[str, Dict[str, Any]], category: str, tau: float,
            lis: float) -> Optional[bool]:
    band = bands.get(category)
    if not band:
        return None
    return bool(
        band['tau_min'] <= tau <= band['tau_max']
        and band['lis_min'] <= lis <= band['lis_max'])


def _parse_ints(value: str) -> List[int]:
    return [int(item) for item in str(value).split()]


def _assert_permutation(values: Sequence[int], n: int, label: str) -> None:
    if len(values) != n or sorted(values) != list(range(1, n + 1)):
        raise ValueError(f'{label} is not a permutation of 1..{n}')


def _assert_scene_contiguity(scene_ids: Sequence[int], label: str) -> None:
    positions: Dict[int, List[int]] = defaultdict(list)
    for position, scene in enumerate(scene_ids):
        positions[scene].append(position)
    for scene, indexes in positions.items():
        if indexes != list(range(indexes[0], indexes[-1] + 1)):
            raise ValueError(f'{label}: scene {scene} is not contiguous')


def _resolve_corpus_path(path: str) -> Path:
    raw = (path or os.environ.get('COMPASSISTANT_DATASET_MANIFEST', '')
           or DATASET_ID).strip()
    cache_root = Path(
        os.environ.get('COMPASS_DATA_CACHE') or DEFAULT_DATA_FOLDER
    ).expanduser()
    if raw in (DATASET_ID, DATASET_URL):
        candidate = cache_root / DATASET_ID / DATASET_RELATIVE_PATH
        if not candidate.is_file():
            download_url(
                DATASET_URL,
                str(candidate.parent),
                candidate.name,
            )
        if not candidate.is_file():
            raise FileNotFoundError(
                f'nonlinear narrative corpus download failed: {candidate}')
        return candidate

    candidate = Path(raw).expanduser()
    cached = cache_root / candidate
    if not candidate.exists() and cached.exists():
        candidate = cached
    if candidate.is_file() and candidate.suffix.lower() == '.json':
        manifest_path = candidate
        manifest = json.loads(candidate.read_text(encoding='utf-8'))
        items = manifest.get('items') if isinstance(manifest, dict) else None
        if not items:
            raise ValueError('dataset manifest has no items')
        candidate = Path(items[0]['path'])
        if not candidate.is_absolute():
            candidate = manifest_path.parent / candidate
    if candidate.is_dir():
        nested = candidate / DATASET_RELATIVE_PATH
        candidate = (nested if nested.is_file()
                     else candidate / 'dataset_anonymized.csv')
    if not candidate.is_file():
        raise FileNotFoundError(f'nonlinear narrative corpus not found: {candidate}')
    return candidate


def load_corpus_records(path: str = '') -> List[Dict[str, Any]]:
    corpus_path = _resolve_corpus_path(path)
    cache_key = str(corpus_path.resolve())
    if cache_key in _CORPUS_CACHE:
        return _CORPUS_CACHE[cache_key]

    csv.field_size_limit(10_000_000)
    with corpus_path.open(newline='', encoding='utf-8-sig') as handle:
        raw_rows = list(csv.DictReader(handle))
    if len(raw_rows) != 83:
        raise ValueError(f'expected 83 corpus rows, found {len(raw_rows)}')

    records: List[Dict[str, Any]] = []
    story_ids = set()
    for index, raw in enumerate(raw_rows):
        story_id = raw['story_id'].strip()
        if story_id in story_ids:
            raise ValueError(f'duplicate story_id: {story_id}')
        story_ids.add(story_id)

        fabula = raw['fabula'].strip()
        syuzhet = raw['syuzhet'].strip()
        fabula_events = split_events(fabula)
        syuzhet_events = split_events(syuzhet)
        n_events = len(fabula_events)
        if len(syuzhet_events) != n_events:
            raise ValueError(f'{story_id}: fabula and syuzhet lengths differ')

        fabula_order = _parse_ints(raw['fabula_order'])
        syuzhet_order = _parse_ints(raw['syuzhet_order'])
        fabula_scene_order = _parse_ints(raw['fabula_scene_order'])
        syuzhet_scene_order = _parse_ints(raw['syuzhet_scene_order'])
        _assert_permutation(fabula_order, n_events, f'{story_id} fabula_order')
        _assert_permutation(syuzhet_order, n_events, f'{story_id} syuzhet_order')
        if len(fabula_scene_order) != n_events:
            raise ValueError(f'{story_id}: fabula_scene_order length mismatch')
        if len(syuzhet_scene_order) != n_events:
            raise ValueError(f'{story_id}: syuzhet_scene_order length mismatch')
        for told_position, event_number in enumerate(syuzhet_order):
            expected_scene = fabula_scene_order[event_number - 1]
            if syuzhet_scene_order[told_position] != expected_scene:
                raise ValueError(
                    f'{story_id}: scene columns disagree at told position '
                    f'{told_position + 1}')
            if syuzhet_events[told_position] != fabula_events[event_number - 1]:
                raise ValueError(
                    f'{story_id}: syuzhet text disagrees with syuzhet_order '
                    f'at told position {told_position + 1}')
        _assert_scene_contiguity(fabula_scene_order,
                                 f'{story_id} fabula scenes')
        _assert_scene_contiguity(syuzhet_scene_order,
                                 f'{story_id} syuzhet scenes')

        tau = float(raw['tau'])
        lis_value = float(raw['lis'])
        recomputed_tau = kendall_tau(syuzhet_order)
        recomputed_lis = lis_ratio(syuzhet_order)
        if abs(tau - recomputed_tau) > 1e-3:
            raise ValueError(f'{story_id}: tau does not recompute')
        if abs(lis_value - recomputed_lis) > 1e-3:
            raise ValueError(f'{story_id}: LIS does not recompute')

        graph = json.loads(raw['story_graph'])
        for key in ('characters', 'events', 'edges'):
            if key not in graph:
                raise ValueError(f'{story_id}: story_graph lacks {key}')

        category = raw['nonlinear_category'].strip().upper()
        if category not in CATEGORY_DESCRIPTIONS:
            raise ValueError(f'{story_id}: unknown category {category}')
        records.append({
            'row': index,
            'story_id': story_id,
            'genre': raw['genre'].strip(),
            'source': raw['source'].strip(),
            'fabula': fabula,
            'syuzhet': syuzhet,
            'category': category,
            'gold_order': syuzhet_order,
            'gold_scene_order': fabula_scene_order,
            'tau': tau,
            'lis': lis_value,
        })

    counts = Counter(record['category'] for record in records)
    if dict(counts) != EXPECTED_CATEGORY_COUNTS:
        raise ValueError(f'unexpected category counts: {dict(counts)}')
    recomputed_bands = build_bands([{
        'category': record['category'],
        'tau': kendall_tau(record['gold_order']),
        'lis': lis_ratio(record['gold_order']),
    } for record in records])
    for record in records:
        record['bands'] = recomputed_bands

    _CORPUS_CACHE[cache_key] = records
    return records


def sample_id(task: str, story_id: str) -> str:
    return f'{task}:{story_id}'


def _prose_story_ids(records: Sequence[Dict[str, Any]]) -> set[str]:
    counts = Counter()
    selected = set()
    for record in records:
        category = record['category']
        if counts[category] < 2:
            selected.add(record['story_id'])
            counts[category] += 1
    return selected


def build_sample_specs(records: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    specs: List[Dict[str, str]] = []
    prose_story_ids = _prose_story_ids(records)
    for record in records:
        for task in TASKS:
            if task in PROSE_TASKS and record['story_id'] not in prose_story_ids:
                continue
            specs.append({
                'sample_id': sample_id(task, record['story_id']),
                'task': task,
                'story_id': record['story_id'],
            })
    specs.sort(key=lambda item: item['sample_id'])
    return specs


def _read_subset_payload(value: str) -> Optional[List[str]]:
    if not value:
        return None
    candidate = Path(value)
    text = candidate.read_text(encoding='utf-8') if candidate.is_file() else value
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [item.strip() for item in text.split(',') if item.strip()]
    return _extract_sample_ids(payload)


def _extract_sample_ids(payload: Any) -> List[str]:
    if isinstance(payload, list):
        output = []
        for item in payload:
            if isinstance(item, str):
                output.append(item)
            elif isinstance(item, dict):
                identifier = item.get('sample_id') or item.get('id')
                if identifier:
                    output.append(str(identifier))
        return output
    if isinstance(payload, dict):
        for key in ('sample_ids', 'selected_ids', 'items', 'samples'):
            if key in payload:
                return _extract_sample_ids(payload[key])
    return []


def configured_subset_ids() -> Optional[List[str]]:
    first = _read_subset_payload(
        os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST', ''))
    second = _read_subset_payload(
        os.environ.get('COMPASSISTANT_ALIGNMENT_SUBSET', ''))
    if first is not None and second is not None and first != second:
        raise ValueError('the two configured alignment subsets disagree')
    value = first if first is not None else second
    if value is None:
        return None
    if not value:
        raise ValueError('alignment subset is empty')
    return value


def _json_default(value: Any) -> Any:
    if hasattr(value, 'item'):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f'not JSON serializable: {type(value)!r}')


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if hasattr(value, 'item'):
        return _json_safe(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _round4(value: Any) -> Any:
    if isinstance(value, float) and not math.isnan(value):
        return round(value, 4)
    return value


def _defined_metric(value: Any) -> bool:
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _mean(values: Iterable[Any]) -> float:
    items = list(values)
    if not items:
        return float('nan')
    return sum(items) / len(items)


def _mean_missing(value: Any) -> bool:
    return (value is None
            or (isinstance(value, float) and math.isnan(value)))


def _mean_skipna(values: Iterable[Any]) -> float:
    items = [value for value in values if not _mean_missing(value)]
    return _mean(items)


def _median(values: Iterable[Any]) -> float:
    items = [value for value in values
             if isinstance(value, (int, float)) and not isinstance(value, bool)]
    return float(statistics.median(items)) if items else float('nan')


def _cost_sum(values: Iterable[Any]) -> float:
    return float(sum(value for value in values
                     if isinstance(value, (int, float))
                     and not isinstance(value, bool)))


def _failure_kind(raw: str, error: str = '') -> Optional[str]:
    text = str(raw or '')
    err = str(error or '')
    if text and REFUSAL.search(text[:400]):
        return 'refusal'
    if ('HTTP' in err or 'unreachable' in err or 'timeout' in err
            or _NATIVE_RETRY_EXHAUSTED in err):
        return 'api_error'
    if not text or 'empty content' in err:
        return 'empty'
    return 'malformed'


def _output_text(prediction: Any) -> str:
    if isinstance(prediction, _GenerationFailure):
        return ''
    if prediction is None:
        return ''
    if isinstance(prediction, list):
        text = ''.join(
            str(part.get('text', '')) if isinstance(part, dict)
            else str(part)
            for part in prediction)
    else:
        text = str(prediction)
    return text.strip()


def _score_ordering(rows: Sequence[Dict[str, Any]],
                    predictions: Sequence[Any], latencies: Sequence[Any],
                    costs: Sequence[Any],
                    errors: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        task = row['task']
        if task not in ORDERING_TASKS:
            continue
        prediction = _output_text(predictions[index])
        n_events = int(row['n_events'])
        base = {
            'model': row.get('_model_label', 'candidate'),
            'task': task,
            'story_id': row['story_id'],
            'sample_id': row['sample_id'],
            'category': row['category'],
            'source': row['source'],
            'n_events': n_events,
            'prediction': prediction,
            'status': 'completed',
            'parse_mode': None,
            'failure_kind': None,
            'latency_s': latencies[index] if index < len(latencies) else None,
            'cost': costs[index] if index < len(costs) else None,
            'valid': 0,
        }
        try:
            order, parse_mode = parse_permutation(prediction, n_events)
        except Exception:
            error = errors[index] if errors and index < len(errors) else ''
            failure = _failure_kind(prediction, error)
            output.append({**base, 'failure_kind': failure})
            continue

        gold_order = list(row['gold_order'])
        scene_order = list(row['gold_scene_order'])
        tau = kendall_tau(order)
        lis_value = lis_ratio(order)
        ranks, contiguity = scene_sequence(order, scene_order)
        bands = json.loads(row['gold_bands_json'])
        scored = {
            **base,
            'valid': 1,
            'parse_mode': parse_mode,
            'tau': tau,
            'lis': lis_value,
            'displacement': displacement(order),
            'identity': int(is_identity(order)),
            'reverse': int(is_reverse(order)),
            'near_chronological': int(tau >= 0.95),
            'scene_contiguity': contiguity,
            'pred_category': classify(scene_ranks(ranks)),
            'pred_category_event': classify(order),
            'agree_with_gold': kendall_tau(
                [gold_order.index(value) + 1 for value in order]),
            'tau_gold': float(row['tau_gold']),
            'lis_gold': float(row['lis_gold']),
            'tau_err': abs(tau - float(row['tau_gold'])),
        }
        if task == T1:
            scored['band_hit'] = in_band(bands, row['category'], tau, lis_value)
            scored['struct_hit'] = int(scored['pred_category'] == row['category'])
            scored['decidable'] = int(row['category'] in STRUCTURAL_CATEGORIES)
        output.append(scored)
    return output


def _score_reconstruct(rows: Sequence[Dict[str, Any]],
                       predictions: Sequence[Any], latencies: Sequence[Any],
                       costs: Sequence[Any],
                       errors: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        if row['task'] != T3:
            continue
        prediction = _output_text(predictions[index])
        n_events = int(row['n_events'])
        base = {
            'model': row.get('_model_label', 'candidate'),
            'task': T3,
            'story_id': row['story_id'],
            'sample_id': row['sample_id'],
            'category': row['category'],
            'source': row['source'],
            'n_events': n_events,
            'prediction': prediction,
            'status': 'completed',
            'failure_kind': None,
            'tau_told': float(row['tau_gold']),
            'latency_s': latencies[index] if index < len(latencies) else None,
            'cost': costs[index] if index < len(costs) else None,
            'valid': 0,
        }
        try:
            order, parse_mode = parse_permutation(prediction, n_events)
        except Exception:
            error = errors[index] if errors and index < len(errors) else ''
            output.append({
                **base,
                'parse_mode': None,
                'failure_kind': _failure_kind(prediction, error),
            })
            continue
        gold_order = list(row['gold_order'])
        chronological = [gold_order[position - 1] for position in order]
        output.append({
            **base,
            'valid': 1,
            'parse_mode': parse_mode,
            'order': order,
            'chronological': chronological,
            'tau_rec': kendall_tau(chronological),
            'spearman_rec': spearman(chronological,
                                     list(range(1, len(chronological) + 1))),
            'exact': int(chronological == sorted(chronological)),
            'adjacent_acc': sum(
                1 for i in range(len(chronological) - 1)
                if chronological[i + 1] > chronological[i]) /
            (len(chronological) - 1),
        })
    return output


def _score_classify(rows: Sequence[Dict[str, Any]],
                    predictions: Sequence[Any], latencies: Sequence[Any],
                    costs: Sequence[Any],
                    errors: Optional[Sequence[Any]] = None) -> List[Dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        if row['task'] != T4:
            continue
        prediction = _output_text(predictions[index])
        base = {
            'model': row.get('_model_label', 'candidate'),
            'task': T4,
            'story_id': row['story_id'],
            'sample_id': row['sample_id'],
            'category': row['category'],
            'source': row['source'],
            'prediction': prediction,
            'status': 'completed',
            'failure_kind': None,
            'tau_told': float(row['tau_gold']),
            'latency_s': latencies[index] if index < len(latencies) else None,
            'cost': costs[index] if index < len(costs) else None,
            'valid': 0,
            'pred': None,
            'hit': 0,
        }
        try:
            label = parse_label(prediction, list(CATEGORY_DESCRIPTIONS))
        except Exception:
            error = errors[index] if errors and index < len(errors) else ''
            output.append({
                **base,
                'failure_kind': _failure_kind(prediction, error),
            })
            continue
        output.append({
            **base,
            'valid': 1,
            'pred': label,
            'hit': int(label == row['category']),
        })
    return output


def _aggregate_ordering(rows: Sequence[Dict[str, Any]], task: str) -> Dict[str, Any]:
    subset = [row for row in rows if row['task'] == task]
    if not subset:
        return {}
    valid = [row for row in subset if row['valid']]
    non_chronicle = [row for row in valid if row['category'] != 'CHRONICLE']
    table = {
        'n': len(subset),
        'valid_rate': _mean(int(row['valid']) for row in subset),
        'refusal_rate': _mean(
            int(row['failure_kind'] == 'refusal') for row in subset),
        'malformed_rate': _mean(
            int(row['failure_kind'] == 'malformed') for row in subset),
        'tau': _mean(row['tau'] for row in valid),
        'lis': _mean(row['lis'] for row in valid),
        'identity_rate': _mean(row['identity'] for row in non_chronicle),
        'near_chrono_rate': _mean(
            row['near_chronological'] for row in non_chronicle),
        'scene_contiguity': _mean(row['scene_contiguity'] for row in valid),
        'agree_with_gold': _mean(row['agree_with_gold'] for row in valid),
        'tau_err_vs_gold': _mean(row['tau_err'] for row in valid),
    }
    if task == T1:
        decidable = [row for row in valid if row['decidable']]
        table['band_hit'] = _mean(row['band_hit'] for row in valid)
        table['struct_hit_decidable'] = _mean(
            row['struct_hit'] for row in decidable)
    table['cost_usd'] = _cost_sum(row['cost'] for row in subset)
    table['med_latency_s'] = _median(row['latency_s'] for row in subset)
    return {key: _round4(value) for key, value in table.items()}


def _aggregate_reconstruct(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    subset = [row for row in rows if row['task'] == T3]
    if not subset:
        return {}
    valid = [row for row in subset if row['valid']]
    table = {
        'n': len(subset),
        'valid_rate': _mean(int(row['valid']) for row in subset),
        'refusal_rate': _mean(
            int(row['failure_kind'] == 'refusal') for row in subset),
        'tau_rec': _mean(row['tau_rec'] for row in valid),
        'spearman_rec': _mean(row['spearman_rec'] for row in valid),
        'exact_rate': _mean(row['exact'] for row in valid),
        'adjacent_acc': _mean(row['adjacent_acc'] for row in valid),
        'cost_usd': _cost_sum(row['cost'] for row in subset),
        'med_latency_s': _median(row['latency_s'] for row in subset),
    }
    return {key: _round4(value) for key, value in table.items()}


def _aggregate_classify(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    subset = [row for row in rows if row['task'] == T4]
    if not subset:
        return {}
    valid = [row for row in subset if row['valid']]
    f1_values = []
    for category in CATEGORIES:
        true_positive = sum(
            row['pred'] == category and row['category'] == category
            for row in valid)
        false_positive = sum(
            row['pred'] == category and row['category'] != category
            for row in valid)
        false_negative = sum(
            row['pred'] != category and row['category'] == category
            for row in valid)
        precision = (true_positive / (true_positive + false_positive)
                     if true_positive + false_positive else 0.0)
        recall = (true_positive / (true_positive + false_negative)
                  if true_positive + false_negative else 0.0)
        f1_values.append(
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0)
    table = {
        'n': len(subset),
        'valid_rate': _mean(int(row['valid']) for row in subset),
        'refusal_rate': _mean(
            int(row['failure_kind'] == 'refusal') for row in subset),
        'accuracy': _mean(row['hit'] for row in valid) if valid else 0.0,
        'macro_f1': sum(f1_values) / len(f1_values),
        'n_distinct_labels': len({row['pred'] for row in valid}),
        'cost_usd': _cost_sum(row['cost'] for row in subset),
        'med_latency_s': _median(row['latency_s'] for row in subset),
    }
    return {key: _round4(value) for key, value in table.items()}

def _aggregate_ordering_table(rows: Sequence[Dict[str, Any]],
                              task: str) -> Dict[str, Any]:
    subset = [row for row in rows if row['task'] == task]
    models = sorted({
        row.get('_model_label', row.get('model', 'candidate'))
        for row in subset
    })
    table = {}
    for model in models:
        model_rows = [
            row for row in subset
            if row.get('_model_label', row.get('model', 'candidate')) == model
        ]
        aggregate = _aggregate_ordering(model_rows, task)
        if aggregate:
            table[model] = aggregate
    return table


def _baseline_ordering_rows(
        records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The pinned T1 identity, reverse, random-seed-0 and human rows."""
    rng = random.Random(0)
    rows = []
    predictions = []
    generators = (
        ('[baseline] identity',
         lambda n, record: list(range(1, n + 1))),
        ('[baseline] reverse',
         lambda n, record: list(range(n, 0, -1))),
        ('[baseline] random',
         lambda n, record: rng.sample(range(1, n + 1), n)),
        ('[reference] human (gold)',
         lambda n, record: list(record['gold_order'])),
    )
    for model_name, make_order in generators:
        for record in records:
            n_events = len(record['gold_order'])
            order = make_order(n_events, record)
            predictions.append(' '.join(str(value) for value in order))
            rows.append({
                '_model_label': model_name,
                'task': T1,
                'sample_id': f'baseline:{record["story_id"]}',
                'story_id': record['story_id'],
                'category': record['category'],
                'source': record['source'],
                'n_events': n_events,
                'gold_order': list(record['gold_order']),
                'gold_scene_order': list(record['gold_scene_order']),
                'tau_gold': record['tau'],
                'lis_gold': record['lis'],
                'gold_bands_json': json.dumps(
                    record['bands'], sort_keys=True, separators=(',', ':')),
            })
    return _score_ordering(rows, predictions,
                           [None] * len(rows), [None] * len(rows))


class _JudgeRun:
    """Small wrapper carrying judge outputs and transport failures."""

    def __init__(self, prediction: str = '', error: str = ''):
        self.prediction = prediction
        self.error = error


@LOAD_DATASET.register_module()
class NonlinearNarrativeDataset(BaseDataset):
    """Frozen 83-work nonlinear narrative benchmark."""

    @staticmethod
    def load(path: str = '', **kwargs):
        records = load_corpus_records(path)
        specs = build_sample_specs(records)
        by_id = {spec['sample_id']: spec for spec in specs}
        subset = configured_subset_ids()
        if subset is not None:
            missing = [item for item in subset if item not in by_id]
            if missing:
                raise ValueError(f'unknown sample_ids in subset: {missing[:5]}')
            specs = [by_id[item] for item in subset]
        if not specs:
            raise ValueError('nonlinear narrative selection is empty')

        record_map = {record['story_id']: record for record in records}
        rows = []
        for spec in specs:
            record = record_map[spec['story_id']]
            task = spec['task']
            system, builder = TASK_BUILDERS[task]
            decode = DECODE[task]
            rows.append({
                'sample_id': spec['sample_id'],
                'task': task,
                'story_id': record['story_id'],
                'category': record['category'],
                'source': record['source'],
                'genre': record['genre'],
                'fabula': record['fabula'],
                'syuzhet': record['syuzhet'],
                'gold_order': record['gold_order'],
                'gold_scene_order': record['gold_scene_order'],
                'n_events': len(record['gold_order']),
                'tau_gold': record['tau'],
                'lis_gold': record['lis'],
                'gold_bands_json': json.dumps(
                    record['bands'], sort_keys=True, separators=(',', ':')),
                'system': system,
                'prompt': builder(record),
                'decode_max_tokens': decode['max_tokens'],
                'decode_temperature': decode['temperature'],
            })
        return Dataset.from_list(rows)


@ICL_INFERENCERS.register_module()
class NonlinearNarrativeInferencer(GenInferencer):
    """GenInferencer with the benchmark's two pinned decoding regimes.

    OpenCompass normally applies one decoding configuration to a whole
    dataset.  This benchmark fixes 8k/0.0 for T1-T4 and 4k/0.7 for the prose
    arms, so the native ``GenInferencer`` prompt and output machinery is kept
    while requests are grouped by the per-sample decode table.
    """

    def inference(self, retriever, ice_template=None, prompt_template=None,
                  output_json_filepath=None, output_json_filename=None):
        from opencompass.openicl.icl_inferencer.icl_base_inferencer import (
            GenInferencerOutputHandler,
        )

        output_handler = GenInferencerOutputHandler()
        if output_json_filepath is None:
            output_json_filepath = self.output_json_filepath
        if output_json_filename is None:
            output_json_filename = self.output_json_filename
        tmp_jsonl_filename = Path('tmp_' + output_json_filename).with_suffix(
            '.jsonl').name
        tmp_jsonl_filepath = Path(output_json_filepath) / tmp_jsonl_filename
        output_handler.restore_from_jsonl(output_json_filepath,
                                          tmp_jsonl_filename)
        restored_indexes = set(output_handler.results_dict)

        ice_indexes = retriever.retrieve()
        prompts = self.get_generation_prompt_list_from_retriever_indices(
            ice_indexes,
            retriever,
            self.gen_field_replace_token,
            max_seq_len=self.max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template,
        )
        rows = [dict(row) for row in retriever.test_ds]
        if len(rows) != len(prompts):
            raise RuntimeError('prompt and dataset lengths differ')

        grouped: Dict[Tuple[float, int], List[int]] = defaultdict(list)
        for index, row in enumerate(rows):
            if str(index) in restored_indexes:
                continue
            grouped[(float(row['decode_temperature']),
                     int(row['decode_max_tokens']))].append(index)

        completed = len(output_handler.results_dict)
        for (temperature, max_tokens), indexes in grouped.items():
            model = self.model
            model_temperature = getattr(model, 'temperature', None)
            extra_kwargs = copy.deepcopy(
                getattr(model, 'openai_extra_kwargs', None) or {})
            if (model_temperature is None
                    or abs(float(model_temperature) - temperature) > 1e-12
                    or extra_kwargs.get('temperature') != temperature):
                model = copy.copy(self.model)
                model.temperature = temperature
                extra_kwargs['temperature'] = temperature
                model.openai_extra_kwargs = extra_kwargs
            for start in range(0, len(indexes), self.batch_size or 1):
                batch_indexes = indexes[start:start + (self.batch_size or 1)]
                before_batch = completed
                batch_prompts = [prompts[index] for index in batch_indexes]
                call_ids = [
                    f'{rows[index]["sample_id"]}:prediction:0'
                    for index in batch_indexes
                ]
                generated = model.generate_from_template(
                    batch_prompts,
                    max_out_len=max_tokens,
                    temperature=temperature,
                    call_ids=call_ids,
                )
                if len(generated) != len(batch_indexes):
                    raise RuntimeError(
                        'model returned the wrong number of predictions')
                for index, prediction in zip(batch_indexes, generated):
                    output_handler.save_results(
                        prompts[index], prediction, index, gold=None)
                    output_handler.results_dict[str(index)].update({
                        'latency_s': getattr(prediction, 'latency_s', None),
                        'cost': getattr(prediction, 'cost', None),
                        'sample_id': rows[index]['sample_id'],
                        'error': None,
                    })
                    if isinstance(prediction, _GenerationFailure):
                        output_handler.results_dict[str(index)]['error'] = (
                            prediction.error)
                completed += len(batch_indexes)
                if (self.save_every is not None
                        and completed // self.save_every
                        != before_batch // self.save_every
                        and self.is_main_process):
                    output_handler.write_to_jsonl(output_json_filepath,
                                                  tmp_jsonl_filename)

        if self.is_main_process:
            os.makedirs(output_json_filepath, exist_ok=True)
            output_handler.write_to_json(output_json_filepath,
                                         output_json_filename)
            if tmp_jsonl_filepath.exists():
                os.remove(tmp_jsonl_filepath)
        return [
            output_handler.results_dict[str(index)]['prediction']
            for index in range(len(rows))
        ]


@ICL_EVALUATORS.register_module()
class NonlinearNarrativeEvaluator(BaseEvaluator):
    """Deterministic T1-T4 scoring plus the native-judge prose arm."""

    def __init__(self,
                 judge_cfg: Optional[Dict[str, Any]] = None,
                 judge_name: str = 'Gemini 3.1 Pro',
                 model_id: Optional[str] = None,
                 judge_model: Any = None,
                 corpus_path: Optional[str] = None,
                 **kwargs):
        super().__init__()
        self.judge_cfg = judge_cfg or {}
        self.judge_name = judge_name
        self.model_id = model_id or os.environ.get('REPRODUCTION_MODEL',
                                                   'candidate')
        self.corpus_path = corpus_path or os.environ.get(
            'COMPASSISTANT_DATASET_MANIFEST', '')
        self._judge_model = judge_model
        self._judge_batch_size = int(
            self.judge_cfg.get('batch_size', 128) or 128)
        self._judge_dir = None

    def group(self, n, details, test_set):
        grouped = {}
        for index, detail in enumerate(details):
            key = detail.get('sample_id') if isinstance(detail, dict) else None
            key = str(key if key is not None else index)
            grouped.setdefault(key, []).append({'detail': detail})
        for replicas in grouped.values():
            if len(replicas) != n:
                raise AssertionError(
                    f'expected {n} replicas per sample, found {len(replicas)}')
        return grouped

    def _get_judge_model(self):
        if self._judge_model is None:
            if not self.judge_cfg:
                raise RuntimeError('judge_cfg is required for prose scoring')
            self._judge_model = build_model_from_cfg(self.judge_cfg)
        return self._judge_model

    def _judge_output_dir(self) -> str:
        if self._judge_dir is None:
            base = getattr(self, '_out_dir', '')
            if base:
                self._judge_dir = f'{base}_judge'
            else:
                self._judge_dir = tempfile.mkdtemp(
                    prefix='nonlinear_narrative_judge_')
        return self._judge_dir

    def _run_judge_tasks(self, jobs: Sequence[Dict[str, Any]], system: str,
                         max_tokens: int, tag: str) -> List[_JudgeRun]:
        if not jobs:
            return []
        payload = [{'system': system, 'prompt': job['prompt']} for job in jobs]
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode(
            'utf-8')).hexdigest()[:12]
        dataset = Dataset.from_list(payload)
        reader = DatasetReader(
            dataset,
            input_columns=['system', 'prompt'],
            output_column=None,
            train_split='test',
            test_split='test',
        )
        reader.dataset['train'] = reader.dataset['test']
        wrapper = SimpleNamespace(
            reader=reader,
            train=reader.dataset['train'],
            test=reader.dataset['test'],
        )
        retriever = ZeroRetriever(wrapper)
        template = RawPromptTemplate(messages=[
            {'role': 'system', 'content': '{system}'},
            {'role': 'user', 'content': '{prompt}'},
        ])
        model = self._get_judge_model()
        inferencer = GenInferencer(
            model,
            max_out_len=max_tokens,
            batch_size=self._judge_batch_size,
            output_json_filepath=self._judge_output_dir(),
            output_json_filename=(
                f'judge_{tag}_{digest}_{time.time_ns()}.json'),
        )
        setter = getattr(model, 'set_pending_call_ids', None)
        if setter is not None:
            setter([job['call_id'] for job in jobs])
        try:
            outputs = inferencer.inference(
                retriever=retriever, prompt_template=template)
        except Exception as error:
            message = f'{type(error).__name__}: {str(error)[:300]}'
            return [_JudgeRun(error=message) for _ in jobs]
        finally:
            if setter is not None:
                setter([])
        if len(outputs) != len(jobs):
            return [_JudgeRun(error='judge returned the wrong sample count')
                    for _ in jobs]
        return [
            _JudgeRun(error=value.error) if isinstance(
                value, _GenerationFailure) else _JudgeRun(
                    prediction=_output_text(value))
            for value in outputs
        ]

    def _run_alignment(self, prose_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        jobs = []
        for row in prose_rows:
            events = split_events(row['fabula'])
            jobs.append({
                'sample_id': row['sample_id'],
                'story_id': row['story_id'],
                'task': row['task'],
                'category': row['category'],
                'n_events': len(events),
                'word_count': len(_output_text(row['_prediction']).split()),
                'prompt': prompt_align(events, _output_text(row['_prediction'])),
                'call_id': f'{row["sample_id"]}:align:0',
            })
        runs = self._run_judge_tasks(jobs, SOLVE_SYS, 4000, 'align')
        output = []
        for job, run in zip(jobs, runs):
            record = {**job, 'status': 'failed'}
            if run.error:
                record['error'] = run.error
                output.append(record)
                continue
            try:
                order, mode = parse_permutation(run.prediction,
                                                job['n_events'])
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {str(error)[:200]}'
                output.append(record)
                continue
            record.update({
                'status': 'ok',
                'order': order,
                'parse_mode': mode,
                'raw': run.prediction,
            })
            output.append(record)
        return output

    def _run_pds(self, prose_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        jobs = []
        for row in prose_rows:
            jobs.append({
                'sample_id': row['sample_id'],
                'story_id': row['story_id'],
                'task': row['task'],
                'category': row['category'],
                'prompt': f"STORY:\n{_output_text(row['_prediction'])}",
                'call_id': f'{row["sample_id"]}:pds:0',
            })
        runs = self._run_judge_tasks(jobs, PDS_SYS, 1000, 'pds')
        output = []
        for job, run in zip(jobs, runs):
            record = {**job, 'status': 'failed'}
            if run.error:
                record['error'] = run.error
                output.append(record)
                continue
            try:
                values = parse_json_obj(run.prediction)
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {str(error)[:200]}'
                output.append(record)
                continue
            record['status'] = 'ok'
            record['raw'] = run.prediction
            for component in ('authenticity', 'empathy', 'engagement',
                              'emotion_provocation', 'narrative_complexity'):
                record[f'pds_{component}'] = values.get(component)
            output.append(record)
        return output

    def _run_pairwise(self, prose_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        by_story: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
        for row in prose_rows:
            by_story[row['story_id']][row['task']] = row
        pairs = []
        first_jobs = []
        for story_id, tasks in by_story.items():
            if T5 not in tasks or T5B not in tasks:
                continue
            cued = _output_text(tasks[T5]['_prediction'])
            free_text = _output_text(tasks[T5B]['_prediction'])
            pair = {
                'story_id': story_id,
                'sample_id': tasks[T5]['sample_id'],
                'free_sample_id': tasks[T5B]['sample_id'],
                'task': 'T5_vs_T5b',
                'category': tasks[T5]['category'],
            }
            pairs.append(pair)
            first_jobs.append({
                **pair,
                'call_id': f'{T5}:{story_id}:pairwise:0',
                'prompt': (
                    f'{PAIR_QUESTION}\n\nSTORY A:\n{cued}'
                    f'\n\nSTORY B:\n{free_text}'),
            })

        first_runs = self._run_judge_tasks(
            first_jobs, PAIR_SYS, 800, 'pairwise')
        records = []
        second_jobs = []
        second_targets = []
        for pair, run in zip(pairs, first_runs):
            record = {
                **pair,
                'status': 'failed',
            }
            records.append(record)
            if run.error:
                record['error'] = run.error
                continue
            try:
                first_verdict = parse_json_obj(run.prediction).get('winner')
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {str(error)[:200]}'
                continue
            cued = _output_text(by_story[pair['story_id']][T5]['_prediction'])
            free_text = _output_text(
                by_story[pair['story_id']][T5B]['_prediction'])
            second_jobs.append({
                **pair,
                'call_id': f'{T5}:{pair["story_id"]}:pairwise:1',
                'prompt': (
                    f'{PAIR_QUESTION}\n\nSTORY A:\n{free_text}'
                    f'\n\nSTORY B:\n{cued}'),
            })
            second_targets.append((record, first_verdict))

        second_runs = self._run_judge_tasks(
            second_jobs, PAIR_SYS, 800, 'pairwise')
        for (record, first_verdict), run in zip(second_targets, second_runs):
            if run.error:
                record['error'] = run.error
                continue
            try:
                second_verdict = parse_json_obj(run.prediction).get('winner')
                expected_flip = {'A': 'B', 'B': 'A', 'tie': 'tie'}
                agreed = (first_verdict
                          if first_verdict == expected_flip.get(
                              second_verdict, 'tie') else 'tie')
                record.update({
                    'status': 'ok',
                    'raw_verdicts': [first_verdict, second_verdict],
                    'winner': {'A': 'cued', 'B': 'free'}.get(agreed, 'tie'),
                })
            except Exception as error:
                record['error'] = f'{type(error).__name__}: {str(error)[:200]}'
        return records

    @staticmethod
    def _alignment_table(alignments: Sequence[Dict[str, Any]],
                         prose_rows_by_id: Dict[str, Dict[str, Any]],
                         bands: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
        rows = []
        for alignment in alignments:
            if alignment.get('status') != 'ok':
                continue
            source = prose_rows_by_id[alignment['sample_id']]
            order = alignment['order']
            gold_order = list(source['gold_order'])
            tau = kendall_tau(order)
            lis_value = lis_ratio(order)
            _, contiguity = scene_sequence(order,
                                           list(source['gold_scene_order']))
            rows.append({
                'status': 'ok',
                'model': alignment['_model'],
                'judge': alignment.get('judge'),
                'task': alignment['task'],
                'story_id': alignment['story_id'],
                'sample_id': alignment['sample_id'],
                'category': alignment['category'],
                'tau': tau,
                'lis': lis_value,
                'identity': int(is_identity(order)),
                'near_chronological': int(tau >= 0.95),
                'scene_contiguity': contiguity,
                'band_hit': in_band(bands, alignment['category'], tau,
                                    lis_value),
                'agree_with_gold': kendall_tau(
                    [gold_order.index(value) + 1 for value in order]),
                'word_count': alignment['word_count'],
                'order': order,
            })
        return rows

    @staticmethod
    def _pds_table(pds_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        components = ('authenticity', 'empathy', 'engagement',
                      'emotion_provocation', 'narrative_complexity')
        rows = []
        for pds in pds_rows:
            if pds.get('status') != 'ok':
                continue
            values = {component: pds.get(f'pds_{component}')
                      for component in components}
            if any(value is None for value in values.values()):
                continue
            rows.append({
                'status': 'ok',
                'model': pds['_model'],
                'task': pds['task'],
                'story_id': pds['story_id'],
                'sample_id': pds['sample_id'],
                'category': pds['category'],
                **values,
                'pds_mean': sum(values.values()) / len(values),
            })
        return rows

    @staticmethod
    def _pairwise_table(pairwise_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return [{
            'model': row['_model'],
            'story_id': row['story_id'],
            'sample_id': row['sample_id'],
            'free_sample_id': row['free_sample_id'],
            'category': row['category'],
            'winner': row['winner'],
        } for row in pairwise_rows if row.get('status') == 'ok']

    @staticmethod
    def _prose_metrics(alignment_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not alignment_rows:
            return {}
        models = sorted({row['model'] for row in alignment_rows})
        table = {}
        prefixes = {T5: 'cued', T5B: 'free'}
        value_keys = ('tau', 'lis', 'identity', 'near_chronological',
                      'band_hit', 'scene_contiguity', 'word_count')
        for model in models:
            model_rows = [row for row in alignment_rows
                          if row['model'] == model]
            output = {}
            for task, prefix in prefixes.items():
                task_rows = [row for row in model_rows
                             if row['task'] == task]
                if not task_rows:
                    continue
                for key in value_keys:
                    output[f'{prefix}_{key}'] = _mean(
                        row[key] for row in task_rows)
            if 'cued_tau' in output and 'free_tau' in output:
                output['tau_shift_cued_minus_free'] = round(
                    _round4(output['cued_tau'])
                    - _round4(output['free_tau']), 4)
            table[model] = {
                key: (_round4(value) if key != 'tau_shift_cued_minus_free'
                      else value)
                for key, value in output.items()
            }
        return table

    @staticmethod
    def _pds_metrics(pds_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not pds_rows:
            return {}
        components = ('authenticity', 'empathy', 'engagement',
                      'emotion_provocation', 'narrative_complexity')
        frame = pd.DataFrame(
            [{
                'model': row['model'],
                'task': row['task'],
                'pds_mean': row['pds_mean'],
                **{component: row[component] for component in components},
            } for row in pds_rows],
            columns=['model', 'task', 'pds_mean', *components],
        )
        task_means = frame.pivot_table(
            index='model', columns='task', values='pds_mean',
            aggfunc='mean').round(3)
        if task_means.empty:
            return {}
        component_means = frame[frame['task'] == T5].groupby('model')[
            list(components)].mean().round(3)
        combined = task_means.join(component_means)
        table = {}
        for model, values in combined.iterrows():
            output = {}
            for task, prefix in ((T5, 'cued'), (T5B, 'free')):
                if task in combined.columns:
                    output[f'{prefix}_pds'] = values[task]
            for component in components:
                output[component] = values[component]
            table[str(model)] = {
                key: round(float(value), 3)
                for key, value in output.items()
            }
        return table

    @staticmethod
    def _pairwise_metrics(pairwise_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        if not pairwise_rows:
            return {}
        models = sorted({row['model'] for row in pairwise_rows})
        table = {}
        for model in models:
            rows = [row for row in pairwise_rows if row['model'] == model]
            total = len(rows)
            counts = Counter(row['winner'] for row in rows)
            table[model] = {
                key: round(counts[key] / total, 3)
                for key in sorted(counts)
            }
            table[model]['n'] = total
        return table

    @staticmethod
    def _native_summary(metrics: Dict[str, Any],
                        model: str) -> Dict[str, Any]:
        """Flatten the primary model's literal table cells for the CLI summary."""
        output = {}
        for table_name, table in metrics.items():
            values = table.get(model) if isinstance(table, dict) else None
            if not isinstance(values, dict):
                continue
            for key, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(
                        value, bool):
                    output[f'{table_name}.{key}'] = value
        return output

    def _sample_result(self, row: Dict[str, Any], prediction: str,
                       scored: Optional[Dict[str, Any]],
                       alignment: Optional[Dict[str, Any]] = None,
                       pds: Optional[Dict[str, Any]] = None,
                       pairwise: Optional[Dict[str, Any]] = None,
                       error: Any = None) -> Dict[str, Any]:
        task = row['task']
        result = {
            'sample_id': row['sample_id'],
            'task': task,
            'story_id': row['story_id'],
            'category': row['category'],
            'prediction': prediction,
            'status': 'error' if error else 'completed',
            'valid': 0,
            'score': None,
            'failure_kind': None,
            'word_count': len(prediction.split()) if task in PROSE_TASKS else None,
        }
        if error:
            result['error'] = str(error)
        if task in ORDERING_TASKS:
            result['valid'] = int(bool(scored and scored.get('valid')))
            if result['valid']:
                result['score'] = float(scored['tau'])
            if scored:
                result['failure_kind'] = scored.get('failure_kind')
                result['parse_mode'] = scored.get('parse_mode')
                result['tau'] = scored.get('tau')
                result['lis'] = scored.get('lis')
                result['band_hit'] = scored.get('band_hit')
                result['agree_with_gold'] = scored.get('agree_with_gold')
        elif task == T3:
            result['valid'] = int(bool(scored and scored.get('valid')))
            if scored:
                result['failure_kind'] = scored.get('failure_kind')
            if result['valid']:
                result['score'] = float(scored['tau_rec'])
                result.update({
                    'parse_mode': None,
                    'tau_rec': scored.get('tau_rec'),
                    'exact': float(scored.get('exact', 0)),
                    'correct': bool(scored.get('exact')),
                })
        elif task == T4:
            result['valid'] = int(bool(scored and scored.get('valid')))
            if result['valid']:
                result['score'] = float(scored.get('hit', 0))
                result['correct'] = bool(scored.get('hit'))
            if scored:
                result['failure_kind'] = scored.get('failure_kind')
                result['pred_label'] = scored.get('pred')
        else:
            result['valid'] = int(bool(prediction))
            result['failure_kind'] = (
                'api_error' if error else (None if prediction else 'empty'))

            def fail(label: str, error: Any) -> None:
                result['status'] = 'failed'
                message = f'{label}: {error}'
                result['error'] = (f'{result["error"]}; {message}'
                                   if result.get('error') else message)

            if alignment and alignment.get('status') == 'ok':
                result['judge_status'] = 'ok'
                result['score'] = float(alignment['tau'])
                result['alignment_order'] = alignment['order']
                result['tau'] = alignment['tau']
                result['lis'] = alignment['lis']
                result['band_hit'] = alignment['band_hit']
                result['scene_contiguity'] = alignment['scene_contiguity']
                result['agree_with_gold'] = alignment['agree_with_gold']
            else:
                result['judge_status'] = 'failed'
                result['score'] = None
                if alignment:
                    result['judge_error'] = alignment.get('error')
                    if prediction:
                        fail('alignment', alignment.get('error')
                             or 'missing alignment judgement')
                elif prediction:
                    fail('alignment', 'missing alignment judgement')
        if task in PROSE_TASKS:
            if pds:
                result['pds_status'] = pds.get('status', 'failed')
                if pds.get('status') == 'ok':
                    result['pds'] = {
                        component: pds.get(
                            component, pds.get(f'pds_{component}'))
                        for component in (
                            'authenticity', 'empathy', 'engagement',
                            'emotion_provocation', 'narrative_complexity')
                    }
                else:
                    result['pds_error'] = pds.get('error')
                    fail('pds', pds.get('error') or 'missing PDS judgement')
            elif prediction:
                result['pds_status'] = 'not_run'
            if pairwise:
                result['pairwise_winner'] = pairwise.get('winner')
                result['pairwise_status'] = pairwise.get('status')
                if pairwise.get('status') != 'ok':
                    result['pairwise_error'] = pairwise.get('error')
                    fail('pairwise', pairwise.get('error')
                         or 'missing pairwise judgement')
        return result

    def score(self, predictions, references=None, test_set=None,
              latency_s=None, cost=None, error=None):
        if test_set is None:
            raise ValueError('test_set is required')
        rows = [dict(row) for row in test_set]
        predictions = list(predictions)
        if len(rows) != len(predictions):
            raise ValueError('predictions and test_set lengths differ')
        latencies = list(latency_s) if latency_s is not None else [None] * len(rows)
        costs = list(cost) if cost is not None else [None] * len(rows)
        errors = list(error) if error is not None else [None] * len(rows)
        for row in rows:
            row['_model_label'] = self.model_id

        ordering_rows = _score_ordering(
            rows, predictions, latencies, costs, errors)
        reconstruct_rows = _score_reconstruct(
            rows, predictions, latencies, costs, errors)
        classify_rows = _score_classify(
            rows, predictions, latencies, costs, errors)

        prose_rows = []
        for index, row in enumerate(rows):
            if row['task'] not in PROSE_TASKS:
                continue
            prediction = _output_text(predictions[index])
            if not prediction:
                continue
            prose_rows.append({**row, '_prediction': prediction})

        alignments: List[Dict[str, Any]] = []
        pds_rows: List[Dict[str, Any]] = []
        pairwise_rows: List[Dict[str, Any]] = []
        if prose_rows:
            alignments = self._run_alignment(prose_rows)
            pds_rows = self._run_pds(prose_rows)
            pairwise_rows = self._run_pairwise(prose_rows)
            for record in alignments + pds_rows + pairwise_rows:
                record['_model'] = self.model_id
                if 'judge' not in record:
                    record['judge'] = self.judge_name

        prose_by_id = {row['sample_id']: row for row in prose_rows}
        first_prose = prose_rows[0] if prose_rows else None
        bands = (json.loads(first_prose['gold_bands_json'])
                 if first_prose else {})
        alignment_rows = self._alignment_table(alignments, prose_by_id, bands)
        pds_scored = self._pds_table(pds_rows)
        pairwise_scored = self._pairwise_table(pairwise_rows)

        baseline_rows: List[Dict[str, Any]] = []
        if self.corpus_path:
            baseline_records = load_corpus_records(self.corpus_path)
            baseline_rows = _baseline_ordering_rows(baseline_records)
        metrics = {}
        t1_table = _aggregate_ordering_table(
            ordering_rows + baseline_rows, T1)
        if t1_table:
            metrics[T1] = t1_table
        t2_table = _aggregate_ordering_table(ordering_rows, T2)
        if t2_table:
            metrics[T2] = t2_table
        reconstruct_table = _aggregate_reconstruct(reconstruct_rows)
        if reconstruct_table:
            metrics[T3] = {self.model_id: reconstruct_table}
        classify_table = _aggregate_classify(classify_rows)
        if classify_table:
            metrics[T4] = {self.model_id: classify_table}
        prose_metrics = self._prose_metrics(alignment_rows)
        if prose_metrics:
            metrics['T5_prose'] = prose_metrics
            pds_metrics = self._pds_metrics(pds_scored)
            if pds_metrics:
                metrics['T5_pds'] = pds_metrics
            pairwise_metrics = self._pairwise_metrics(pairwise_scored)
            if pairwise_metrics:
                metrics['T5_pairwise'] = pairwise_metrics

        score_by_sample = {
            row['sample_id']: row
            for row in ordering_rows + reconstruct_rows + classify_rows
        }
        alignment_by_sample = {row['sample_id']: row for row in alignment_rows}
        pds_by_sample = {row['sample_id']: row for row in pds_rows}
        pairwise_by_story = {row['story_id']: row for row in pairwise_rows}
        alignment_meta = {
            row['sample_id']: row for row in alignments
        }
        sample_results = []
        for index, row in enumerate(rows):
            alignment = alignment_by_sample.get(row['sample_id'])
            if alignment is None:
                alignment = alignment_meta.get(row['sample_id'])
            result = self._sample_result(
                row,
                _output_text(predictions[index]),
                score_by_sample.get(row['sample_id']),
                alignment,
                pds_by_sample.get(row['sample_id']),
                pairwise_by_story.get(row['story_id']),
                errors[index],
            )
            result['latency_s'] = latencies[index]
            result['cost_usd'] = costs[index]
            sample_results.append(result)

        comparison_metrics = _comparison_metrics(metrics)
        comparison_sample_results = [
            _comparison_sample_result(item) for item in sample_results
        ]
        result_rows = _metric_result_rows(comparison_metrics)
        report = {
            'sample_ids': [row['sample_id'] for row in rows],
            'sample_results': comparison_sample_results,
            'metrics': comparison_metrics,
            'results': result_rows,
            'evidence': {
                'sample_count': len(rows),
                'prediction_count': sum(
                    bool(item['prediction'])
                    for item in comparison_sample_results),
            },
        }
        self._write_report(report, comparison_sample_results)
        return {**self._native_summary(metrics, self.model_id),
                'details': sample_results}

    @staticmethod
    def _write_report(report: Dict[str, Any],
                      sample_results: Sequence[Dict[str, Any]]) -> None:
        output_path = os.environ.get('COMPASSISTANT_ALIGNMENT_OUTPUT', '')
        if output_path:
            path = Path(output_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_json_safe(report),
                                       ensure_ascii=False, indent=2,
                                       default=_json_default,
                                       allow_nan=False),
                            encoding='utf-8')
        sample_path = os.environ.get('COMPASSISTANT_SAMPLE_RESULTS', '')
        if sample_path:
            path = Path(sample_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_json_safe({'items': list(sample_results)}),
                                       ensure_ascii=False, indent=2,
                                       default=_json_default,
                                       allow_nan=False),
                            encoding='utf-8')


def _metric_result_rows(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    for table_name, table in metrics.items():
        if not isinstance(table, dict):
            continue
        for model, values in table.items():
            if not isinstance(values, dict):
                continue
            for metric_key, value in values.items():
                if _defined_metric(value):
                    rows.append({
                        'result_id': f'{table_name}.{model}.{metric_key}',
                        'metric_key': metric_key,
                        'value': value,
                    })
    requested = [
        item.strip() for item in
        os.environ.get('COMPASSISTANT_REPRODUCTION_BASELINES', '').split(',')
        if item.strip()
    ]
    if not requested:
        return rows
    by_id = {row['result_id']: row for row in rows}
    selected = []
    for result_id in requested:
        selected.append(by_id.get(result_id, {
            'result_id': result_id,
            'metric_key': result_id.rsplit('.', 1)[-1],
            'value': None,
        }))
    return selected


def _comparison_metrics(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Remove wall-clock latency from the live-versus-replay comparison.

    The official reference measures a live generation call, while alignment
    replays that response through the framework.  Their elapsed times cannot
    be the same, so latency is retained per sample under ``diagnostics`` and
    in the native evaluator result rather than compared as a score metric.
    """
    output = {}
    for table_name, table in metrics.items():
        if not isinstance(table, dict):
            output[table_name] = table
            continue
        output[table_name] = {}
        for model, values in table.items():
            if not isinstance(values, dict):
                output[table_name][model] = values
                continue
            output[table_name][model] = {
                key: value for key, value in values.items()
                if key != 'med_latency_s' and _defined_metric(value)
            }
    return output


def _comparison_sample_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Move non-replayable wall-clock latency into the diagnostics channel."""
    record = dict(result)
    latency = record.pop('latency_s', None)
    if latency is not None:
        diagnostics = dict(record.get('diagnostics') or {})
        diagnostics['latency_s'] = latency
        record['diagnostics'] = diagnostics
    return record

