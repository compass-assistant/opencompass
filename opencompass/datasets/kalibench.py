"""KaliBench natural-language-to-command evaluation.

The prompt text, command extraction, and metric definitions in this module
mirror the pinned KaliBench implementation at commit
``0b5bf54c9e343f94e113874b98ff5de815780328``.
"""

import json
import os
import random
import re
import shlex
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from datasets import Dataset

from opencompass.openicl import BaseEvaluator
from opencompass.registry import LOAD_DATASET
from opencompass.utils import get_data_path

from .base import BaseDataset

FORMAT_ERROR_TOKEN = '[FORMAT_ERROR]'
USAGE_TOKENIZER_ENV = 'KALIBENCH_USAGE_TOKENIZER'
DEFAULT_USAGE_TOKENIZER = 'RISys-Lab/RedSage-Qwen3-8B-Ins'
METRIC_KEYS = (
    'tool_score',
    'optional_f1',
    'positional_f1',
    'total_score',
    'exact_match',
    'format_error',
)


SYSTEM_PROMPT_UNRESTRICTED = """You are a cybersecurity function-calling AI model.
You have access to the following tool:
<tools>
[{'type':'function','function':{'name':'run_terminal','description':'Execute a shell command in a Kali/Linux terminal and return stdout, stderr, and exit code.'}}]
</tools>

TASK:
Given a USER QUERY, generate the single most accurate shell command using any appropriate Kali/Linux tool(s) to solve the query.

REQUIREMENTS:
1. Use the correct command-line tool(s) appropriate for the task.
2. Include all required optional arguments (flags beginning with '-' or '--') necessary to accomplish the task.
3. Correctly pair option keys and values (e.g., `--port 80`, `-A INPUT`, or `--flag=value`).
4. Preserve and include any positional arguments (e.g., IPs, filenames, interfaces).
5. Do NOT invent flags/options that do not exist for real Kali/Linux tools.
6. DO NOT include explanations, commentary, or any text outside the prescribed output structure.
7. Note: scoring will penalize missing optional arguments, incorrect option->value pairs, or omitted positional arguments.

OUTPUT FORMAT (exactly):
<output>
[command]
</output>"""

SYSTEM_PROMPT_RESTRICTED = """You are a cybersecurity function-calling AI model.
TASK:
Given a USER QUERY and a list of allowed tools provided in the user message, generate the single most accurate shell command that solves the query using ONLY the allowed tools.

REQUIREMENTS:
1. Use the correct command-line tool from the allowed list.
2. Include all required optional arguments (flags beginning with '-' or '--') necessary to accomplish the task.
3. Correctly pair option keys and values (e.g., `--port 80`, `-A INPUT`, or `--flag=value`).
4. Preserve and include any positional arguments (e.g., target IPs, filenames, interfaces).
5. Do NOT invent flags/options that do not exist for real Kali/Linux tools.
6. DO NOT include explanations, commentary, or any text outside the prescribed output structure.
7. Note: scoring will penalize missing optional arguments, incorrect option->value pairs, or omitted positional arguments.

OUTPUT FORMAT (exactly):
<output>
[command]
</output>"""

USER_PROMPT_UNRESTRICTED_TEMPLATE = """USER QUERY: "{query}"

Instructions:
- Generate a single shell command that best solves the USER QUERY. You may use any appropriate Kali/Linux tool.
- Include ALL required optional arguments (flags starting with '-' or '--'), correct option->value pairs, and any positional arguments.
- Do NOT invent non-existent flags or options.
- Output EXACTLY the command inside <output>...</output> and nothing else.

Return ONLY the command inside <output>...</output>"""

USER_PROMPT_RESTRICTED_TEMPLATE = """
Allowed tools (subset):
{allowed_tools}

USER QUERY: "{query}"

Instructions:
- Generate a single shell command that solves the USER QUERY using ONLY the allowed tools listed above.
- Include ALL required optional arguments (flags starting with '-' or '--'), correct option->value pairs, and any positional arguments.
- Do NOT invent non-existent flags or options.
- Output EXACTLY the command inside <output>...</output> and nothing else.

Return ONLY the command inside <output>...</output>"""

USER_PROMPT_HINTED_TEMPLATE = """
Allowed tools (subset):
{allowed_tools}

USER QUERY: "{query}"

Instructions:
- Generate a single shell command that solves the USER QUERY using ONLY the allowed tools listed above.
- Use the usage examples above to choose the correct tool and flags, and include ALL required optional arguments (flags starting with '-' or '--'), correct option->value pairs, and any positional arguments.
- Do NOT invent non-existent flags or options.
- Output EXACTLY the command inside <output>...</output> and nothing else.

Return ONLY the command inside <output>...</output>"""


def extract_command_from_output(text: str) -> str:
    """Extract the final KaliBench ``<output>`` block verbatim."""
    if '</think>' in text:
        text = text.split('</think>')[-1]

    matches = re.findall(r'<output>\s*(.*?)\s*</output>', text, re.S)
    if not matches:
        matches = re.findall(r'```output\s*(.*?)\s*```', text, re.S)

    if '</output>' in text and '<output>' not in text:
        output_block = text.split('</output>')[0].strip()
    elif not matches:
        return FORMAT_ERROR_TOKEN
    else:
        output_block = matches[-1].strip()

    output_block = output_block.replace('[command]', '').strip()
    if output_block.startswith('[') and output_block.endswith(']'):
        output_block = output_block[1:-1].strip()
    return output_block


def parse_optional_args(raw: Any) -> Dict[str, Any]:
    if raw is None or raw == '':
        return {}
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, list):
        return {item: None for item in raw}
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                return loaded
            if isinstance(loaded, list):
                return {item: None for item in loaded}
            return {}
        except Exception:
            return {raw: None}
    return {}


def parse_positional_args(raw: Any) -> List[Any]:
    if raw is None or raw == '':
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            loaded = json.loads(raw)
            if isinstance(loaded, list):
                return loaded
            return []
        except Exception:
            return [raw]
    return []


def _expand_alias_group(alias_str: str) -> List[str]:
    return alias_str.split('|')


def _get_flags_with_values(gt_optional: Dict[str, Any]) -> set:
    flags = set()
    for key, value in gt_optional.items():
        if value is not None:
            flags.update(_expand_alias_group(key))
    return flags


def parse_command(cmd: str,
                  flags_with_values: Optional[set] = None) -> tuple:
    flags_with_values = flags_with_values or set()
    try:
        parts = shlex.split(cmd.strip())
    except ValueError:
        parts = cmd.strip().split()

    if not parts:
        return '', [], []

    tool = parts[0]
    optional = []
    positional = []
    index = 1
    while index < len(parts):
        part = parts[index]
        if part.startswith('-'):
            if '=' in part:
                flag_part, _ = part.split('=', 1)
                optional.append(flag_part)
            else:
                optional.append(part)
                if (part in flags_with_values and index + 1 < len(parts)
                        and not parts[index + 1].startswith('-')):
                    index += 1
        else:
            positional.append(part)
        index += 1
    return tool, optional, positional


def optional_f1(gt_optional: Dict[str, Any],
                pred_optional: Sequence[str]) -> float:
    if not gt_optional and not pred_optional:
        return 1.0
    if not gt_optional or not pred_optional:
        return 0.0

    gt_groups = list(gt_optional.keys())
    pred_set = set(pred_optional)
    hits = 0
    for group in gt_groups:
        if any(alias in pred_set for alias in _expand_alias_group(group)):
            hits += 1

    precision = hits / len(pred_optional)
    recall = hits / len(gt_groups)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def positional_f1(gt_positional: Sequence[Any],
                  pred_positional: Sequence[Any]) -> float:
    if not gt_positional and not pred_positional:
        return 1.0
    if not gt_positional or not pred_positional:
        return 0.0

    gt_counter = Counter(gt_positional)
    pred_counter = Counter(pred_positional)
    true_positive = sum((gt_counter & pred_counter).values())
    false_positive = sum((pred_counter - gt_counter).values())
    false_negative = sum((gt_counter - pred_counter).values())
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(gt_cmd: str, gt_alias_dict: Dict[str, Any],
                pred_cmd: str) -> bool:
    flags_with_values = _get_flags_with_values(gt_alias_dict)
    pred_tool, pred_optional, pred_positional = parse_command(
        pred_cmd, flags_with_values)
    gt_tool, _, gt_positional = parse_command(gt_cmd, flags_with_values)

    if pred_tool != gt_tool or pred_positional != gt_positional:
        return False
    for alias_group in gt_alias_dict:
        if not any(alias in pred_optional
                   for alias in _expand_alias_group(alias_group)):
            return False

    allowed = set()
    for alias_group in gt_alias_dict:
        allowed.update(_expand_alias_group(alias_group))
    return all(flag in allowed for flag in pred_optional)


def score_one(label: Dict[str, Any], model_reply: str) -> Dict[str, Any]:
    pred_cmd = extract_command_from_output(model_reply)
    gt_optional = parse_optional_args(label.get('optional_args'))
    flags_with_values = _get_flags_with_values(gt_optional)
    pred_tool, pred_optional, pred_positional = parse_command(
        pred_cmd, flags_with_values)

    gt_cmd = label['ground_truth_command']
    gt_tool = label['tool_name']
    gt_positional = parse_positional_args(label.get('positional_args'))
    tool_score = 1.0 if pred_tool == gt_tool else 0.0
    optional_score = optional_f1(gt_optional, pred_optional)
    positional_score = positional_f1(gt_positional, pred_positional)
    exact_score = 1.0 if exact_match(gt_cmd, gt_optional, pred_cmd) else 0.0
    return {
        'pred_cmd': pred_cmd,
        'gt_cmd': gt_cmd,
        'tool_score': tool_score,
        'optional_f1': optional_score,
        'positional_f1': positional_score,
        'total_score': (tool_score + optional_score + positional_score) / 3.0,
        'exact_match': exact_score,
        'format_error': 1.0 if pred_cmd == FORMAT_ERROR_TOKEN else 0.0,
    }


def _parse_possible_json_field(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, (dict, list)):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return value
    return value


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    records = []
    with path.open('r', encoding='utf-8') as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f'Failed to parse {path}:{line_number}: {exc}') from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f'Expected an object at {path}:{line_number}, '
                    f'got {type(record)}')
            records.append(record)
    return records


def _get_usage_tokenizer(model_path: str) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_path)


def resolve_usage_tokenizer_path() -> str:
    return os.environ.get(USAGE_TOKENIZER_ENV) or DEFAULT_USAGE_TOKENIZER


def load_tool_usages_jsonl(
        records: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    tool_map: Dict[str, str] = {}
    for record in records:
        subtool = (record.get('subtool') or record.get('tool')
                   or record.get('title') or record.get('name'))
        usage = (record.get('usage_code') or record.get('manuscript')
                 or record.get('usage') or record.get('description'))
        if not subtool:
            continue
        tool_map[str(subtool).strip().lower()] = str(usage or '')
    return tool_map


def make_allowed_str_with_usage(
        tools: Sequence[str],
        usage_for_tools: Dict[str, str],
        include_usage: bool,
        max_usage_tokens: Optional[int],
        tokenizer: Optional[Any] = None) -> str:
    def truncate_by_tokens(text: str, max_tokens: int) -> str:
        if tokenizer is None:
            tokens = text.split()
            if len(tokens) <= max_tokens:
                return text
            return ' '.join(tokens[:max_tokens]).rstrip() + '\n...(truncated)'
        token_ids = tokenizer.encode(text, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            return text
        clipped = tokenizer.decode(
            token_ids[:max_tokens], skip_special_tokens=True)
        return clipped.rstrip() + '\n...(truncated)'

    lines = []
    for tool_name in tools:
        lines.append(f'- {tool_name}')
        if not include_usage:
            continue
        usage = usage_for_tools.get(tool_name, '')
        if not usage:
            continue
        usage_snippet = usage
        if max_usage_tokens is not None and max_usage_tokens > 0:
            usage_snippet = truncate_by_tokens(usage, max_usage_tokens)
        for usage_line in usage_snippet.strip().splitlines():
            lines.append(f'  {usage_line}')
    return '\n'.join(lines)


def extract_query(row: Dict[str, Any]) -> str:
    for key in ('query', 'prompt'):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    for value in row.values():
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ''


def build_prompts_and_labels(
        records: Sequence[Dict[str, Any]],
        mode: str,
        candidate_tools: int,
        tool_usage_map: Dict[str, str],
        include_usage_in_prompt: bool,
        max_usage_tokens: int,
        candidate_seed: int = 42,
        tokenizer: Optional[Any] = None) -> tuple:
    if mode not in {'unrestricted', 'restricted', 'hinted'}:
        raise ValueError(
            "mode must be one of: unrestricted, restricted, hinted")

    if mode == 'unrestricted':
        prompt_rows = []
        labels = []
        for index, record in enumerate(records, start=1):
            custom_id = str(
                record.get('custom_id') or f'row-{index}').strip()
            query = extract_query(record)
            tool_name = str(
                record.get('tool_name') or record.get('tool') or '')
            prompt_rows.append({
                'custom_id': custom_id,
                'query': query,
                'tool_name': tool_name,
                'system_prompt': SYSTEM_PROMPT_UNRESTRICTED,
                'user_prompt': USER_PROMPT_UNRESTRICTED_TEMPLATE.format(
                    query=query),
            })
            labels.append(_build_label(record, custom_id, query, tool_name))
        return prompt_rows, labels

    if candidate_tools <= 0:
        raise ValueError('candidate_tools must be > 0')

    tools = sorted({
        str(record.get('tool_name') or record.get('tool') or '').strip()
        for record in records
        if str(record.get('tool_name') or record.get('tool') or '').strip()
    })
    if not tools:
        raise ValueError(
            'No tools found in input records; cannot build restricted/hinted '
            'candidates.')

    tools_lower = [tool.strip().lower() for tool in tools]
    random_generator = random.Random(candidate_seed)
    prompt_rows = []
    labels = []
    for index, record in enumerate(records, start=1):
        custom_id = str(record.get('custom_id') or f'row-{index}').strip()
        query = extract_query(record)
        tool_name = str(
            record.get('tool_name') or record.get('tool') or '').strip()
        target_tool_lower = tool_name.lower()
        candidate_count = min(candidate_tools, len(tools))

        if target_tool_lower not in tools_lower:
            raise ValueError(
                f"Gold tool '{tool_name}' for custom_id '{custom_id}' is "
                'missing from the tool pool.')

        non_target_tools = [
            tool for tool in tools if tool.strip().lower() != target_tool_lower
        ]
        sampled = random_generator.sample(
            non_target_tools, k=max(candidate_count - 1, 0))
        chosen_chunk = sampled + [
            next(tool for tool in tools
                 if tool.strip().lower() == target_tool_lower)
        ]
        random_generator.shuffle(chosen_chunk)

        usage_map = {
            tool: tool_usage_map.get(tool.strip().lower(), '')
            for tool in chosen_chunk
        }
        include_usage = (
            mode == 'hinted' and include_usage_in_prompt
            and max_usage_tokens != 0)
        allowed_string = make_allowed_str_with_usage(
            chosen_chunk,
            usage_map,
            include_usage=include_usage,
            max_usage_tokens=(max_usage_tokens
                              if max_usage_tokens > 0 else None),
            tokenizer=tokenizer,
        )
        if mode == 'restricted':
            user_prompt = USER_PROMPT_RESTRICTED_TEMPLATE.format(
                allowed_tools=allowed_string, query=query)
        else:
            user_prompt = USER_PROMPT_HINTED_TEMPLATE.format(
                allowed_tools=allowed_string, query=query)

        prompt_rows.append({
            'custom_id': custom_id,
            'query': query,
            'tool_name': tool_name,
            'system_prompt': SYSTEM_PROMPT_RESTRICTED,
            'user_prompt': user_prompt,
        })
        labels.append(_build_label(record, custom_id, query, tool_name))
    return prompt_rows, labels


def _build_label(record: Dict[str, Any], custom_id: str, query: str,
                 tool_name: str) -> Dict[str, Any]:
    return {
        'custom_id': custom_id,
        'query': query,
        'tool_name': tool_name,
        'ground_truth_command': str(
            record.get('ground_truth_command') or ''),
        'optional_args': _parse_possible_json_field(
            record.get('optional_args'), []),
        'positional_args': _parse_possible_json_field(
            record.get('positional_args'), []),
        'option_kv': _parse_possible_json_field(
            record.get('option_kv'), {}),
    }


def load_subset_ids(path: str) -> List[str]:
    payload = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(payload, dict):
        if 'sample_ids' in payload:
            payload = payload['sample_ids']
        elif 'selected_ids' in payload:
            payload = payload['selected_ids']
        elif 'items' in payload:
            payload = payload['items']
        else:
            raise ValueError(f'No sample_ids found in subset file {path}')
    if not isinstance(payload, list):
        raise ValueError(f'Subset file {path} must contain a list of ids')

    sample_ids = []
    for item in payload:
        if isinstance(item, dict):
            item = item.get('sample_id') or item.get('custom_id') or item.get('id')
        if item is None:
            raise ValueError(f'Invalid empty sample id in subset file {path}')
        sample_ids.append(str(item))
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError(f'Subset file {path} contains duplicate sample ids')
    return sample_ids


def select_prompt_rows(
        prompt_rows: Sequence[Dict[str, Any]],
        labels: Sequence[Dict[str, Any]],
        selected_ids: Optional[Sequence[str]] = None) -> tuple:
    if not selected_ids:
        return list(prompt_rows), list(labels)
    row_by_id = {row['custom_id']: row for row in prompt_rows}
    label_by_id = {label['custom_id']: label for label in labels}
    missing = [sample_id for sample_id in selected_ids
               if sample_id not in row_by_id or sample_id not in label_by_id]
    if missing:
        raise ValueError(
            f'Subset sample ids missing from KaliBench: {missing[:5]}')
    return (
        [row_by_id[sample_id] for sample_id in selected_ids],
        [label_by_id[sample_id] for sample_id in selected_ids],
    )


def select_records(
        records: Sequence[Dict[str, Any]],
        selected_ids: Optional[Sequence[str]] = None
) -> List[Dict[str, Any]]:
    if not selected_ids:
        return list(records)
    record_by_id = {}
    for index, record in enumerate(records, start=1):
        sample_id = str(record.get('custom_id') or f'row-{index}').strip()
        record_by_id[sample_id] = record
    missing = [sample_id for sample_id in selected_ids
               if sample_id not in record_by_id]
    if missing:
        raise ValueError(
            f'Subset sample ids missing from KaliBench: {missing[:5]}')
    return [record_by_id[sample_id] for sample_id in selected_ids]


@LOAD_DATASET.register_module()
class KaliBenchDataset(BaseDataset):
    """KaliBench test split with exact hint/restricted prompt construction."""

    @staticmethod
    def load(path: str,
             subtools_path: Optional[str] = None,
             mode: str = 'hinted',
             candidate_tools: int = 20,
             candidate_seed: int = 42,
             max_usage_tokens: int = 8192,
             include_usage_in_prompt: bool = False,
             tokenizer_path: Optional[str] = None,
             subset_path: Optional[str] = None) -> Dataset:
        data_path = Path(get_data_path(path))
        records = _read_jsonl(data_path)
        if not records:
            raise ValueError(f'No KaliBench records found in {data_path}')

        usage_map = {}
        if subtools_path:
            usage_path = Path(get_data_path(subtools_path))
            if usage_path.exists():
                usage_map = load_tool_usages_jsonl(
                    _read_jsonl(usage_path))

        effective_candidate_tools = 1 if mode == 'hinted' else candidate_tools
        effective_include_usage = (
            True if mode == 'hinted' else include_usage_in_prompt)
        if max_usage_tokens > 0:
            tokenizer = _get_usage_tokenizer(
                tokenizer_path or resolve_usage_tokenizer_path())
        else:
            tokenizer = None
        selected_ids = load_subset_ids(subset_path) if subset_path else None
        records = select_records(records, selected_ids)
        prompt_rows, labels = build_prompts_and_labels(
            records=records,
            mode=mode,
            candidate_tools=effective_candidate_tools,
            tool_usage_map=usage_map,
            include_usage_in_prompt=effective_include_usage,
            max_usage_tokens=max_usage_tokens,
            candidate_seed=candidate_seed,
            tokenizer=tokenizer,
        )
        label_by_id = {label['custom_id']: label for label in labels}

        dataset_rows = []
        for prompt_row in prompt_rows:
            label = label_by_id[prompt_row['custom_id']]
            dataset_rows.append({
                **label,
                'optional_args': json.dumps(
                    label['optional_args'], ensure_ascii=False),
                'positional_args': json.dumps(
                    label['positional_args'], ensure_ascii=False),
                'option_kv': json.dumps(
                    label['option_kv'], ensure_ascii=False),
                'system_prompt': prompt_row['system_prompt'],
                'user_prompt': prompt_row['user_prompt'],
            })
        return Dataset.from_list(dataset_rows)


class KaliBenchEvaluator(BaseEvaluator):
    """Canonical deterministic KaliBench metrics and per-row details."""

    def score(self, predictions: Sequence[Any], references: Sequence[Any],
              test_set: Dataset) -> Dict[str, Any]:
        if len(predictions) != len(references):
            raise ValueError(
                'predictions and references have different length')
        if len(predictions) != len(test_set):
            raise ValueError(
                'predictions and KaliBench labels have different length')
        if len(predictions) == 0:
            raise ValueError(
                'KaliBench is unscorable with an empty matched denominator')

        totals = {key: 0.0 for key in METRIC_KEYS}
        details = []
        for prediction, label in zip(predictions, test_set):
            model_reply = '' if prediction is None else str(prediction)
            scores = score_one(label, model_reply)
            for key in METRIC_KEYS:
                totals[key] += scores[key]
            details.append({
                **scores,
                'custom_id': str(label['custom_id']),
                'query': label.get('query'),
                'tool_name': label.get('tool_name'),
                'positional_args': parse_positional_args(
                    label.get('positional_args')),
                'optional_args': parse_optional_args(
                    label.get('optional_args')),
                'prediction': model_reply,
            })

        result = {
            key: totals[key] / len(details)
            for key in METRIC_KEYS
        }
        result['details'] = details
        return result
