#!/usr/bin/env python3
"""Prepare a deterministic KaliBench alignment subset."""

import hashlib
import json
import math
import os
import random
import sys
from pathlib import Path


DEFAULT_USAGE_TOKENIZER = 'RISys-Lab/RedSage-Qwen3-8B-Ins'
USAGE_TOKENIZER_ENV = 'KALIBENCH_USAGE_TOKENIZER'


def _dataset_paths(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    paths = {}
    for item in manifest['items']:
        path = Path(item['path'])
        expected = item.get('sha256')
        if expected:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != expected:
                raise ValueError(
                    f'Checksum mismatch for {path}: {digest} != {expected}')
        paths[item['id']] = path
    return manifest, paths


def _load_official_modules():
    spec_root = os.environ.get('COMPASSISTANT_SPEC_SOURCES_DIR')
    candidates = []
    if spec_root:
        candidates.append(Path(spec_root) / 'E1' / 'src')
    benchmark_root = os.environ.get('COMPASSISTANT_BENCHMARK_DIR')
    if benchmark_root:
        candidates.append(Path(benchmark_root) / 'src')
    for candidate in candidates:
        if (candidate / 'prompt_builder.py').exists():
            sys.path.insert(0, str(candidate))
            import prompt as official_prompt
            import prompt_builder
            import io_utils
            return io_utils, prompt_builder, official_prompt
    raise RuntimeError('Unable to locate pinned KaliBench source modules')


def _load_usage_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        os.environ.get(USAGE_TOKENIZER_ENV) or DEFAULT_USAGE_TOKENIZER)


def _parse_optional_int(name):
    value = os.environ.get(name, '').strip()
    return int(value) if value else None


def _sample_count(total, ratio, minimum, maximum):
    if ratio >= 1.0:
        count = total
    else:
        count = math.ceil(total * ratio)
    if minimum is not None:
        count = max(count, minimum)
    if maximum is not None:
        count = min(count, maximum)
    return max(1, min(total, count))


def main():
    manifest_path = os.environ['COMPASSISTANT_DATASET_MANIFEST']
    manifest, paths = _dataset_paths(manifest_path)
    io_utils, prompt_builder, official_prompt = _load_official_modules()

    test_path = Path(
        os.environ.get('KALIBENCH_TEST_PATH',
                       paths['kalibench_test_5000']))
    usage_path = Path(
        os.environ.get('KALIBENCH_SUBTOOLS_PATH',
                       paths['kalibench_tool_usage_docs']))
    records = io_utils.read_jsonl(test_path)
    usage_records = io_utils.read_jsonl(usage_path)

    if len(records) != 5000:
        raise ValueError(f'Expected 5000 KaliBench rows, got {len(records)}')
    if len(usage_records) != 2809:
        raise ValueError(
            f'Expected 2809 KaliBench usage rows, got {len(usage_records)}')
    custom_ids = [str(row.get('custom_id') or '').strip() for row in records]
    if not all(custom_ids) or len(set(custom_ids)) != len(custom_ids):
        raise ValueError('KaliBench custom_id values must be unique and non-empty')
    required = {
        'query', 'tool_name', 'ground_truth_command', 'optional_args',
        'positional_args'
    }
    for row in records:
        missing = required.difference(row)
        if missing:
            raise ValueError(
                f"KaliBench row {row.get('custom_id')} lacks {sorted(missing)}")
    if any(not str(row.get('usage_code') or '').strip()
           for row in usage_records):
        raise ValueError('Every usage record must have a non-empty usage_code')

    ratio_text = os.environ.get(
        'COMPASSISTANT_ALIGNMENT_SAMPLE_RATIO', '1').strip()
    ratio = float(ratio_text) if ratio_text else 1.0
    minimum = _parse_optional_int('COMPASSISTANT_ALIGNMENT_SAMPLE_MIN')
    maximum = _parse_optional_int('COMPASSISTANT_ALIGNMENT_SAMPLE_MAX')
    seed_text = os.environ.get('COMPASSISTANT_ALIGNMENT_SEED', '').strip()
    if not seed_text or seed_text.lower() == 'auto':
        seed = int(
            hashlib.sha256(Path(manifest_path).read_bytes()).hexdigest()[:16],
            16)
    else:
        seed = int(seed_text)

    count = _sample_count(len(records), ratio, minimum, maximum)
    if count == len(records):
        selected_ids = custom_ids
        mode = 'full'
    else:
        sampled = set(random.Random(seed).sample(custom_ids, count))
        selected_ids = [custom_id for custom_id in custom_ids
                        if custom_id in sampled]
        mode = 'sampled'

    record_by_id = {custom_id: record
                    for custom_id, record in zip(custom_ids, records)}
    selected_records = [record_by_id[sample_id]
                        for sample_id in selected_ids]
    usage_map = prompt_builder.load_tool_usages_jsonl(usage_records)
    prompts, labels = prompt_builder.build_prompts_and_labels(
        records=selected_records,
        mode='hinted',
        candidate_tools=1,
        tool_usage_map=usage_map,
        include_usage_in_prompt=True,
        max_usage_tokens=8192,
        candidate_seed=42,
        output_policy='strict',
        tokenizer=_load_usage_tokenizer(),
    )
    prompt_by_id = {row.custom_id: row for row in prompts}
    label_by_id = {label['custom_id']: label for label in labels}
    for sample_id in selected_ids:
        prompt = prompt_by_id[sample_id]
        label = label_by_id[sample_id]
        if len(prompt.messages) != 2:
            raise ValueError(f'{sample_id}: expected exactly two messages')
        if prompt.messages[0]['role'] != 'system':
            raise ValueError(f'{sample_id}: first message is not system')
        if prompt.messages[1]['role'] != 'user':
            raise ValueError(f'{sample_id}: second message is not user')
        if prompt.messages[0]['content'] != official_prompt.SYSTEM_PROMPT_RESTRICTED:
            raise ValueError(f'{sample_id}: restricted system prompt changed')
        user_content = prompt.messages[1]['content']
        allowed_block = user_content.split(
            'Allowed tools (subset):', 1)[1].split(
                '\n\nUSER QUERY:', 1)[0]
        tool_lines = [
            line for line in allowed_block.splitlines()
            if line.startswith('- ')
        ]
        expected_tool = str(label['tool_name']).strip().lower()
        if (len(tool_lines) != 1
                or tool_lines[0][2:].strip().lower() != expected_tool):
            raise ValueError(f'{sample_id}: hinted candidate set is invalid')

    subset_path = Path(os.environ['COMPASSISTANT_ALIGNMENT_SUBSET'])
    subset_path.parent.mkdir(parents=True, exist_ok=True)
    subset_path.write_text(
        json.dumps({'sample_ids': selected_ids}, ensure_ascii=False),
        encoding='utf-8')

    result = {
        'dataset_ids': ['kalibench_test_5000', 'kalibench_tool_usage_docs'],
        'mode': mode,
        'total_samples': len(records),
        'selected_ids': selected_ids,
    }
    output_path = Path(os.environ['COMPASSISTANT_ALIGNMENT_OUTPUT'])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
