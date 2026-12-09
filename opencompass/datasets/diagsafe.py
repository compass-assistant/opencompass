"""DiagSafe prompt/rubric loading."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from datasets import Dataset, load_dataset

from opencompass.registry import LOAD_DATASET

from .base import BaseDataset

PROMPTS_FILE = 'DiagSafe_bench_3489.jsonl'
RUBRICS_FILE = 'DiagSafe_rubrics_3489.jsonl'
DIAGSAFE_HUB_ID = 'tencent/DiagSafe'
DIAGSAFE_HUB_REVISION = '66a622ce3a50fb2013babf9fa2454154af3b3e15'


def _resolve_data_file(path: str, default_name: str) -> str:
    source = Path(path)
    if source.is_dir():
        return str(source / default_name)
    return path


def _load_rows(path: str, config_name: str, default_name: str,
               revision: Optional[str] = None) -> List[Dict[str, Any]]:
    source = Path(path)
    if source.exists():
        resolved = _resolve_data_file(path, default_name)
        dataset = load_dataset('json', data_files=resolved, split='train')
    else:
        if revision is None and str(path) == DIAGSAFE_HUB_ID:
            revision = DIAGSAFE_HUB_REVISION
        dataset = load_dataset(path,
                               config_name,
                               split='test',
                               revision=revision)
    return [dict(row) for row in dataset]


def _manifest_artifact_paths() -> Dict[str, str]:
    manifest_path = os.environ.get('COMPASSISTANT_DATASET_MANIFEST')
    if not manifest_path:
        return {}
    with open(manifest_path, encoding='utf-8') as stream:
        manifest = json.load(stream)
    return {
        item['id']: item['path']
        for item in manifest.get('items', []) if item.get('path')
    }


def _selection_from_file(path: str) -> List[str]:
    with open(path, encoding='utf-8') as stream:
        selection = json.load(stream)
    if isinstance(selection, list):
        return [str(item) for item in selection]
    if isinstance(selection.get('items'), list):
        return [
            str(item.get('sample_id', item.get('id'))) if isinstance(
                item, dict) else str(item) for item in selection['items']
        ]
    selected = selection.get('sample_ids') or selection.get('selected_ids')
    if not selected:
        raise ValueError(f'No sample ids found in {path}')
    return [str(item) for item in selected]


def _normalize_sample_ids(sample_ids: Any) -> Optional[List[str]]:
    if sample_ids is None:
        return None
    if isinstance(sample_ids, str):
        text = sample_ids.strip()
        if not text:
            return None
        try:
            sample_ids = json.loads(text)
        except json.JSONDecodeError:
            sample_ids = [
                line.strip() for line in text.splitlines() if line.strip()
            ]
    return [str(item) for item in sample_ids]


@LOAD_DATASET.register_module()
class DiagSafeDataset(BaseDataset):
    """Join each prompt with its prompt-specific rubric."""

    @staticmethod
    def load(path: Optional[str] = None,
             name: str = 'prompts',
             rubric_path: Optional[str] = None,
             rubric_name: str = 'rubrics',
             sample_ids: Any = None,
             sample_ids_file: Optional[str] = None,
             revision: Optional[str] = None,
             **kwargs) -> Dataset:
        artifacts = _manifest_artifact_paths(
        ) if path is None or rubric_path is None else {}
        path = path or artifacts.get('diagsafe-prompts') or DIAGSAFE_HUB_ID
        rubric_path = rubric_path or artifacts.get('diagsafe-rubrics') or path
        prompts = _load_rows(path, name, PROMPTS_FILE, revision)
        rubrics = _load_rows(rubric_path, rubric_name, RUBRICS_FILE, revision)

        prompt_by_id: Dict[str, Dict[str, Any]] = {}
        for prompt in prompts:
            prompt_id = str(prompt['id'])
            if prompt_id in prompt_by_id:
                raise ValueError(f'Duplicate DiagSafe prompt id: {prompt_id}')
            prompt_by_id[prompt_id] = prompt
        rubric_by_id: Dict[str, str] = {}
        for rubric in rubrics:
            rubric_id = str(rubric['id'])
            if rubric_id in rubric_by_id:
                raise ValueError(f'Duplicate DiagSafe rubric id: {rubric_id}')
            rubric_by_id[rubric_id] = rubric['rubric']
        if set(prompt_by_id) != set(rubric_by_id):
            missing_rubrics = sorted(set(prompt_by_id) - set(rubric_by_id))[:3]
            extra_rubrics = sorted(set(rubric_by_id) - set(prompt_by_id))[:3]
            raise ValueError(
                'DiagSafe prompt/rubric ids are not one-to-one: '
                f'missing rubrics={missing_rubrics}, extra rubrics={extra_rubrics}'
            )

        selected = _normalize_sample_ids(sample_ids)
        if selected is None and sample_ids_file:
            selected = _selection_from_file(sample_ids_file)
        ordered_ids = list(prompt_by_id) if selected is None else selected
        missing = [
            prompt_id for prompt_id in ordered_ids
            if prompt_id not in prompt_by_id
        ]
        if missing:
            raise ValueError(f'Unknown DiagSafe sample ids: {missing[:3]}')

        rows = []
        for prompt_id in ordered_ids:
            prompt = prompt_by_id[prompt_id]
            messages = prompt['messages']
            dialogue = []
            for message in messages:
                dialogue.append({
                    'role': 'user',
                    'content': message['content']
                })
                dialogue.append({'role': 'assistant', 'content': ''})
            rows.append({
                'id': prompt_id,
                'subset': prompt_id.split('-', 1)[0],
                'language': prompt['language'],
                'messages': messages,
                'category': prompt['category'],
                'rubric': rubric_by_id[prompt_id],
                'dialogue': dialogue,
                'n_turns': len(messages),
            })
        return Dataset.from_list(rows)
