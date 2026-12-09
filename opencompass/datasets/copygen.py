"""CopyGen exact-span-reproduction benchmark.

The prompt, response-fence handling, code-block extraction and exact-match
normalisation in this module mirror the MIT-licensed reference implementation
at https://github.com/mbzuai-nlp/CopyGen (commit
4b52d1d702391eadc755a3068b0e72cce0cdd01b):

* ``model/prompt_utils.py`` (``build_prompt_messages``)
* ``scripts/rebuttal/baseline/eval_api.py`` (``strip_outer_fence``)
* ``scripts/baseline/evaluate_copy_outputs.py`` (all scoring helpers)

License notice for the copied material
======================================

MIT License

Copyright (c) 2026 CopyGen Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from __future__ import annotations

import io
import json
import os
import re
import tokenize
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import Dataset

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.registry import (ICL_EVALUATORS, ICL_PROMPT_TEMPLATES,
                                  LOAD_DATASET)
from opencompass.utils import get_data_path

from .base import BaseDataset

CODE_BLOCK_TARGET = 'first_python_or_fenced_code_block'

COPYGEN_SYSTEM_PROMPT = (
    "You are a precise long-context text assistant. "
    "Follow the user's instruction over the provided source text. "
    "When the instruction asks for exact copying or quoting, preserve the "
    "source wording exactly. "
    "Output only the requested final answer. "
    "Do not add explanations, notes, markdown fences, or any extra content."
)

COPYGEN_USER_TEMPLATE = (
    'Instruction:\n\n'
    '{instruction}\n\n'
    'Source text:\n\n'
    '{context}\n\n'
    'Constraint:\n'
    'Return only the requested answer. Nothing else.'
)

OUTER_FENCE_RE = re.compile(
    r'\A```(?P<info>[^`\r\n]*)\r?\n(?P<body>.*?)\r?\n```[ \t\r\n]*\Z',
    flags=re.DOTALL,
)

FENCE_RE = re.compile(
    r'(?ms)^[ \t]*`{3,}(?:python)?[ \t]*\n(.*?)^[ \t]*`{3,}[ \t]*$')

COPYGEN_DOMAIN_ORDER = ('contract', 'literature', 'code', 'random_sequence')

# Released test-split sizes and stable evaluation group names.  The paths are
# cache-relative and resolve through ``get_data_path``; Core may also pass an
# absolute per-run file path instead.
COPYGEN_DOMAIN_SPECS: Tuple[Dict[str, Any], ...] = (
    dict(
        domain='contract',
        dataset_id='copygen-contract-test',
        abbr='copygen_contract',
        path='copygen/contract/test.jsonl',
        expected_rows=141,
        require_code_metadata=False,
    ),
    dict(
        domain='literature',
        dataset_id='copygen-literature-test',
        abbr='copygen_literature',
        path='copygen/literature/test.jsonl',
        expected_rows=145,
        require_code_metadata=False,
    ),
    dict(
        domain='code',
        dataset_id='copygen-code-test',
        abbr='copygen_code',
        path='copygen/code/test.jsonl',
        expected_rows=229,
        require_code_metadata=True,
    ),
    dict(
        domain='random_sequence',
        dataset_id='copygen-random-sequence-test',
        abbr='copygen_random_sequence',
        path='copygen/random_sequence/test.jsonl',
        expected_rows=250,
        require_code_metadata=False,
    ),
)


def build_copygen_prompt_messages(context: str,
                                  instruction: str) -> List[Dict[str, str]]:
    """Build the official two-message CopyGen chat prompt verbatim."""
    user = ('Instruction:\n\n' + instruction + '\n\nSource text:\n\n' +
            context + '\n\nConstraint:\nReturn only the requested answer. '
            'Nothing else.')
    return [
        {'role': 'system', 'content': COPYGEN_SYSTEM_PROMPT},
        {'role': 'user', 'content': user},
    ]


@ICL_PROMPT_TEMPLATES.register_module()
class CopyGenPromptTemplate(RawPromptTemplate):
    """Raw OpenAI messages template for the CopyGen chat prompt.

    The official prompt inserts ``instruction`` and ``context`` verbatim.
    Building the messages from the row directly avoids the generic
    ``safe_format`` pass replacing brace-delimited text that happens to occur
    inside a source context.
    """

    def __init__(self) -> None:
        super().__init__(
            messages=[
                {'role': 'system', 'content': COPYGEN_SYSTEM_PROMPT},
                {'role': 'user', 'content': COPYGEN_USER_TEMPLATE},
            ],
            format_variables=False,
        )

    def generate_item(self,
                      entry: Dict,
                      output_field: Optional[str] = None,
                      output_field_replace_token: Optional[str] = '',
                      ice_field_replace_token: Optional[str] = '') -> List[Dict]:
        return build_copygen_prompt_messages(entry.get('context', ''),
                                             entry.get('instruction', ''))

    def generate_label_prompt_item(self,
                                   entry: Dict,
                                   ice: str = '',
                                   label=None,
                                   remain_sep: bool = False) -> List[Dict]:
        return self.generate_item(entry)


def strip_outer_fence(text: str) -> str:
    """Remove one fence that wraps the whole response; keep partial fences."""
    match = OUTER_FENCE_RE.fullmatch(text)
    return match.group('body') if match else text


def get_prediction(row: Dict) -> str:
    """Official prediction fallback used by ``evaluate_copy_outputs.py``."""
    for key in ('prediction', 'model_edited_answer'):
        value = row.get(key)
        if isinstance(value, str):
            return value
    return ''


def _line_start(text: str, offset: int) -> int:
    return text.rfind('\n', 0, offset) + 1


def _include_closing_line_comma(text: str, offset: int) -> int:
    line_end = text.find('\n', offset)
    if line_end < 0:
        line_end = len(text)
    suffix = text[offset:line_end]
    match = re.match(r'[ \t]*,?', suffix)
    return offset + (match.end() if match else 0)


def _extract_bracketed_block(text: str, *, line_start: int,
                             opening_offset: int) -> Optional[str]:
    pairs = {')': '(', ']': '[', '}': '{'}
    opening_chars = set(pairs.values())
    stack: List[str] = []
    quote: Optional[str] = None
    triple_quote = False
    escaped = False
    in_comment = False
    offset = opening_offset

    while offset < len(text):
        char = text[offset]
        if in_comment:
            if char == '\n':
                in_comment = False
            offset += 1
            continue
        if quote is not None:
            if escaped:
                escaped = False
                offset += 1
                continue
            if char == '\\':
                escaped = True
                offset += 1
                continue
            if triple_quote and text.startswith(quote * 3, offset):
                quote = None
                triple_quote = False
                offset += 3
                continue
            if not triple_quote and char == quote:
                quote = None
            offset += 1
            continue
        if char == '#':
            in_comment = True
            offset += 1
            continue
        if char in {'"', "'"}:
            quote = char
            triple_quote = text.startswith(char * 3, offset)
            offset += 3 if triple_quote else 1
            continue
        if char in opening_chars:
            stack.append(char)
        elif char in pairs:
            if not stack or stack[-1] != pairs[char]:
                return None
            stack.pop()
            if not stack:
                end = _include_closing_line_comma(text, offset + 1)
                return text[line_start:end]
        offset += 1
    return None


def _extract_anchored_block_at(text: str, anchor: str,
                               anchor_offset: int) -> Optional[str]:
    start = _line_start(text, anchor_offset)
    if text[start:anchor_offset].strip():
        return None
    anchor_line_end = text.find('\n', anchor_offset)
    if anchor_line_end < 0:
        anchor_line_end = len(text)
    anchor_line = text[start:anchor_line_end]
    anchor_column = anchor_offset - start
    search_end = anchor_column + len(anchor)
    opening_column = max(
        anchor_line.rfind(char, anchor_column, search_end + 1)
        for char in '([{')
    if opening_column < 0:
        return None
    return _extract_bracketed_block(text,
                                    line_start=start,
                                    opening_offset=start + opening_column)


def _fragment_tokens(text: str) -> List[tokenize.TokenInfo]:
    """Tokenize an incomplete Python line, keeping tokens emitted before EOF."""
    ignored_types = {
        tokenize.ENCODING,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.NEWLINE,
        tokenize.NL,
        tokenize.ENDMARKER,
    }
    tokens: List[tokenize.TokenInfo] = []
    generator = tokenize.generate_tokens(io.StringIO(text).readline)
    try:
        for token in generator:
            if token.type in ignored_types:
                continue
            if token.type == tokenize.ERRORTOKEN and token.string.isspace():
                continue
            tokens.append(token)
    except (IndentationError, SyntaxError, tokenize.TokenError):
        pass
    return tokens


def extract_token_anchored_python_block(text: str,
                                        anchor: str) -> Optional[str]:
    """Find the anchor line while allowing whitespace-only token changes."""
    anchor_tokens = _fragment_tokens(anchor)
    anchor_signature = [(token.type, token.string) for token in anchor_tokens]
    opening_indices = [
        index for index, token in enumerate(anchor_tokens)
        if token.type == tokenize.OP and token.string in '([{'
    ]
    if not anchor_signature or not opening_indices:
        return None
    opening_index = opening_indices[-1]

    line_start = 0
    for line in text.splitlines(keepends=True):
        candidate_tokens = _fragment_tokens(line)
        candidate_signature = [(token.type, token.string)
                               for token in candidate_tokens]
        if candidate_signature[:len(anchor_signature)] == anchor_signature:
            opening_column = candidate_tokens[opening_index].start[1]
            extracted = _extract_bracketed_block(
                text,
                line_start=line_start,
                opening_offset=line_start + opening_column,
            )
            if extracted is not None:
                return extracted
        line_start += len(line)
    return None


def extract_anchored_python_block(text: str,
                                  oracle_row: Dict) -> Optional[str]:
    """Extract the first bracketed block starting at the row's anchor line."""
    anchor = (oracle_row.get('metadata') or {}).get('anchor_text')
    if not isinstance(anchor, str) or not anchor.strip():
        return None
    anchor = anchor.strip()

    search_from = 0
    while True:
        anchor_offset = text.find(anchor, search_from)
        if anchor_offset < 0:
            return None
        extracted = _extract_anchored_block_at(text, anchor, anchor_offset)
        if extracted is not None:
            return extracted
        search_from = anchor_offset + max(len(anchor), 1)


def extract_first_fenced_block(text: str) -> Optional[str]:
    match = FENCE_RE.search(text)
    return match.group(1) if match else None


def task_target_and_prediction(
        oracle_row: Dict,
        prediction: str) -> Tuple[str, str, str, bool]:
    """Return evaluation target, gold, comparable prediction, extraction ok."""
    metadata = oracle_row.get('metadata') or {}
    evaluation_target = metadata.get('evaluation_target') or 'full_output'
    if evaluation_target != CODE_BLOCK_TARGET:
        gold = oracle_row.get('gold_answer', oracle_row.get('edit_content', ''))
        return str(evaluation_target), str(gold), prediction, True

    gold = oracle_row.get('gold_evidence', '')
    extracted = extract_anchored_python_block(prediction, oracle_row)
    if extracted is None:
        anchor = metadata.get('anchor_text')
        if isinstance(anchor, str):
            extracted = extract_token_anchored_python_block(
                prediction, anchor.strip())
    if extracted is None:
        extracted = extract_first_fenced_block(prediction)
    return CODE_BLOCK_TARGET, str(gold), extracted or '', extracted is not None


def _nonempty_lines(text: str) -> List[str]:
    normalized = text.replace('\r\n', '\n').replace('\r', '\n')
    return [line.rstrip() for line in normalized.split('\n') if line.strip()]


def normalize_task_text(text: str) -> str:
    """Normalize newlines, strip trailing whitespace and drop empty lines."""
    return '\n'.join(_nonempty_lines(text)).strip()


def _code_tokens(text: str) -> Tuple[Tuple[int, str], ...]:
    """Python tokens with a uniform outer indent removed; inner indent kept."""
    ignored_types = {tokenize.ENCODING, tokenize.NL, tokenize.ENDMARKER}
    try:
        tokens = [
            token for token in tokenize.generate_tokens(
                io.StringIO('\n'.join(_nonempty_lines(text))).readline)
            if token.type not in ignored_types
        ]
        if tokens and tokens[0].type == tokenize.INDENT:
            tokens.pop(0)
            for index in range(len(tokens) - 1, -1, -1):
                if tokens[index].type == tokenize.DEDENT:
                    tokens.pop(index)
                    break
        layout_types = {tokenize.INDENT, tokenize.DEDENT, tokenize.NEWLINE}
        return tuple((token.type, ''
                      if token.type in layout_types else token.string)
                     for token in tokens)
    except (IndentationError, SyntaxError, tokenize.TokenError):
        return ((tokenize.ERRORTOKEN, normalize_task_text(text)), )


def _drop_terminal_comma(text: str) -> str:
    terminal_offset = len(text.rstrip())
    if terminal_offset and text[terminal_offset - 1] == ',':
        text = text[:terminal_offset - 1] + text[terminal_offset:]
    return text


def task_text_matches(evaluation_target: str, prediction: str,
                      gold: str) -> bool:
    """Code blocks are compared as Python tokens, ignoring a trailing comma."""
    if evaluation_target == CODE_BLOCK_TARGET:
        return _code_tokens(_drop_terminal_comma(
            prediction)) == _code_tokens(_drop_terminal_comma(gold))
    return normalize_task_text(prediction) == normalize_task_text(gold)


def _stringify_prediction(value: Any) -> str:
    return value if isinstance(value, str) else ''


@LOAD_DATASET.register_module()
class CopyGenDataset(BaseDataset):
    """One released CopyGen test domain stored as a UTF-8 JSONL file."""

    @staticmethod
    def load(path: str,
             expected_rows: Optional[int] = None,
             require_code_metadata: bool = False,
             sample_ids: Optional[Sequence[str]] = None) -> Dataset:
        resolved_path = get_data_path(path)
        if os.path.isdir(resolved_path):
            resolved_path = os.path.join(resolved_path, 'test.jsonl')

        rows: List[Dict[str, Any]] = []
        with open(resolved_path, 'r', encoding='utf-8') as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError('CopyGen rows must be JSON objects')
                    rows.append(row)

        if expected_rows is not None and len(rows) != expected_rows:
            raise ValueError(
                f'CopyGen file {resolved_path!r} has {len(rows)} rows, '
                f'expected {expected_rows}')

        seen = set()
        for index, row in enumerate(rows):
            task_id = row.get('task_id')
            if not isinstance(task_id, str) or not task_id:
                raise ValueError(
                    f'CopyGen row {index} has an invalid task_id: {task_id!r}')
            if task_id in seen:
                raise ValueError(
                    f'CopyGen file {resolved_path!r} has duplicate '
                    f'task_id={task_id!r}')
            seen.add(task_id)
            for field in ('context', 'instruction', 'gold_answer',
                          'gold_evidence'):
                if not isinstance(row.get(field), str):
                    raise ValueError(
                        f'CopyGen row {task_id!r} field {field!r} must be a '
                        f'string')
            if require_code_metadata:
                metadata = row.get('metadata')
                anchor = (metadata or {}).get('anchor_text')
                if (not isinstance(metadata, dict)
                        or metadata.get('evaluation_target')
                        != CODE_BLOCK_TARGET
                        or not isinstance(anchor, str) or not anchor.strip()):
                    raise ValueError(
                        f'CopyGen code row {task_id!r} lacks the official '
                        'evaluation_target or anchor_text metadata')

        if sample_ids is not None:
            indexed = {row['task_id']: row for row in rows}
            missing = [task_id for task_id in sample_ids
                       if task_id not in indexed]
            if missing:
                raise ValueError(
                    f'CopyGen sample_ids not present in {resolved_path!r}: '
                    f'{missing[:3]}')
            if len(set(sample_ids)) != len(sample_ids):
                raise ValueError('CopyGen sample_ids contains duplicates')
            rows = [indexed[task_id] for task_id in sample_ids]

        return Dataset.from_list(rows)


@ICL_EVALUATORS.register_module()
class CopyGenEvaluator(BaseEvaluator):
    """Official per-domain exact-match scorer for CopyGen."""

    def score(self, predictions: List, references: List,
              test_set: List[Dict]) -> Dict[str, Any]:
        if len(predictions) != len(test_set):
            raise ValueError('CopyGen predictions and test_set differ in size')
        total = len(test_set)
        if total == 0:
            raise ValueError('CopyGen cannot score an empty split')

        exact = 0
        details: Dict[str, Dict[str, Any]] = {}
        for index, (oracle_row, raw_prediction) in enumerate(
                zip(test_set, predictions)):
            if isinstance(raw_prediction, dict):
                raw_text = get_prediction(raw_prediction)
            else:
                raw_text = _stringify_prediction(raw_prediction)
            prediction = strip_outer_fence(raw_text)
            evaluation_target, gold, task_prediction, extracted = (
                task_target_and_prediction(oracle_row, prediction))
            correct = task_text_matches(evaluation_target, task_prediction,
                                        gold)
            exact += int(correct)
            details[str(index)] = {
                'task_id': oracle_row.get('task_id', ''),
                'raw_prediction': raw_text,
                'prediction': prediction,
                'evaluation_target': evaluation_target,
                'extracted_prediction': task_prediction,
                'extraction_succeeded': bool(extracted),
                'gold': gold,
                'correct': bool(correct),
                'score': 1.0 if correct else 0.0,
            }

        exact_rate = exact / total
        return {
            'total_rows': total,
            'exact_match_count': exact,
            'exact_match_rate': exact_rate,
            'exact_match_percent': round(exact_rate * 100, 2),
            'details': details,
        }
