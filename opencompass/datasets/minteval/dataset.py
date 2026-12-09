"""Loader and prompt construction for the frozen MintEval v0 split."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Iterable, List

from datasets import Dataset

from opencompass.registry import LOAD_DATASET
from opencompass.utils import get_data_path
from opencompass.utils.datasets import DEFAULT_DATA_FOLDER
from opencompass.utils.fileio import download_url_to_file

from ..base import BaseDataset
from .prompts import STEP2_TASK, closed_prompt_step1, open_prompt


_ARTIFACTS = {
    'minteval-v0-tasks': {
        'filename': 'tasks.jsonl',
        'url': ('https://raw.githubusercontent.com/spearmintai/minteval/'
                '54b9954baf87da643f05261e3f4534a522cd5700/results/tasks/'
                'tasks.jsonl'),
        'sha256': ('da9bf5bbe872f5a9575e7497fadf7ac5e4c06692058dfffe092cab'
                   '2765f1a38e'),
    },
    'minteval-v0-prompts': {
        'filename': 'prompts.jsonl',
        'url': ('https://raw.githubusercontent.com/spearmintai/minteval/'
                '54b9954baf87da643f05261e3f4534a522cd5700/results/tasks/'
                'prompts.jsonl'),
        'sha256': ('45bd4758da789699134a0bc249568d8614f51c8f031a0676cc3f5f'
                   'c9456c77f6'),
    },
    'btcusdt-15m-2022-2023': {
        'filename': 'BTCUSDT_15m_2022_2023.csv',
        'url': ('https://raw.githubusercontent.com/spearmintai/minteval/'
                '54b9954baf87da643f05261e3f4534a522cd5700/data/prices/'
                'BTCUSDT_15m_2022_2023.csv'),
        'sha256': ('e85162e4b747b1017c990626fe49a4be6d23e5d93658383bfcd842'
                   '6d46f9c62c'),
    },
}


def _read_jsonl(path: str) -> List[dict]:
    with open(path, encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _cached_artifact(artifact_id: str) -> Path:
    artifact = _ARTIFACTS[artifact_id]
    cache_root = Path(os.environ.get('COMPASS_DATA_CACHE')
                      or DEFAULT_DATA_FOLDER).expanduser()
    return cache_root / 'minteval-v0' / artifact['filename']


def _download_artifact(artifact_id: str) -> str:
    artifact = _ARTIFACTS[artifact_id]
    target = _cached_artifact(artifact_id)
    if target.is_file():
        if _sha256(target) != artifact['sha256']:
            raise ValueError(
                f'cached MintEval artifact {target} does not match the frozen '
                f"sha256 {artifact['sha256']}; remove it or set an explicit "
                'local-path override')
        return str(target.resolve())

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        download_url_to_file(artifact['url'], str(target),
                             hash_prefix=artifact['sha256'], progress=False)
    except Exception as exc:  # noqa: BLE001 - add the local override path
        raise RuntimeError(
            f'failed to download MintEval artifact {artifact_id} from '
            f"{artifact['url']}; place it at {target} or set the matching "
            'MINTEVAL_*_PATH override') from exc
    if not target.is_file() or _sha256(target) != artifact['sha256']:
        raise RuntimeError(
            f'downloaded MintEval artifact {target} failed sha256 validation')
    return str(target.resolve())


def resolve_artifact(path: str | None, artifact_id: str) -> str:
    """Resolve one frozen artifact, downloading its pinned URL on cache miss."""
    if artifact_id not in _ARTIFACTS:
        raise KeyError(f'unknown MintEval artifact: {artifact_id}')
    artifact = _ARTIFACTS[artifact_id]
    path = str(path) if path is not None else None
    if not path or path == artifact_id or path == artifact['url']:
        return _download_artifact(artifact_id)

    candidate = Path(path).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if not candidate.is_absolute():
        cache_dir = os.environ.get('COMPASS_DATA_CACHE')
        if cache_dir:
            cached = Path(cache_dir).expanduser() / candidate
            if cached.is_file():
                return str(cached.resolve())

    resolved = Path(get_data_path(path))
    if resolved.is_file():
        return str(resolved.resolve())
    raise FileNotFoundError(
        f'MintEval artifact {artifact_id} was not found at {path}; set an '
        'existing local path or leave the default to use the pinned download')


def _load_subset(path_or_json: str | None) -> List[str] | None:
    if not path_or_json:
        return None
    text = path_or_json
    try:
        is_file = os.path.exists(path_or_json)
    except (OSError, ValueError):
        is_file = False
    if is_file:
        text = Path(path_or_json).read_text(encoding='utf-8')
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        values = [line.strip() for line in text.splitlines() if line.strip()]
        return values or None
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict):
        values = payload.get('sample_ids') or payload.get('selected_ids') or []
    else:
        values = []
    result = [str(value) for value in values]
    return result or None


def _messages(strategy_id: str, setting: str, q: str) -> List[dict]:
    sample_id = f'{strategy_id}:{setting}'
    if setting == 'open':
        return [
            {
                'role': 'user',
                'content': open_prompt(q),
                '_minteval_call_id': f'{sample_id}:1',
            },
            {'role': 'assistant', 'content': ''},
        ]
    if setting == 'closed':
        return [
            {
                'role': 'user',
                'content': closed_prompt_step1(q),
                '_minteval_call_id': f'{sample_id}:1',
            },
            {'role': 'assistant', 'content': ''},
            {
                'role': 'user',
                'content': STEP2_TASK,
                '_minteval_call_id': f'{sample_id}:2',
            },
            {'role': 'assistant', 'content': ''},
        ]
    raise ValueError(f'unknown MintEval setting: {setting}')


@LOAD_DATASET.register_module()
class MintevalDataset(BaseDataset):
    """Load tasks and aligned trader instructions from the frozen manifests.

    ``task_json`` and ``prompt_json`` retain each original JSON object without
    Arrow coercion.  Named task diagnostics and ``prompt.attempts`` are also
    surfaced directly; only ``messages`` contains model-visible prompt text.
    """

    @staticmethod
    def load(path: str | None = None,
             prompts_path: str | None = None,
             price_file: str | None = None,
             settings: Iterable[str] = ('open', 'closed'),
             subset_path: str | None = None,
             **kwargs) -> Dataset:
        tasks_path = resolve_artifact(path, 'minteval-v0-tasks')
        prompts_file = resolve_artifact(prompts_path, 'minteval-v0-prompts')
        price = resolve_artifact(price_file, 'btcusdt-15m-2022-2023')
        tasks = _read_jsonl(tasks_path)
        prompts = _read_jsonl(prompts_file)

        task_ids = [task.get('strategy_id') for task in tasks]
        prompt_ids = [prompt.get('strategy_id') for prompt in prompts]
        if len(task_ids) != len(set(task_ids)):
            raise ValueError('MintEval task strategy_id values are not unique')
        if len(prompt_ids) != len(set(prompt_ids)):
            raise ValueError('MintEval prompt strategy_id values are not unique')
        if task_ids != prompt_ids:
            raise ValueError('MintEval tasks and prompts are not aligned by strategy_id')

        enabled_settings = list(settings)
        records = {}
        for task, prompt in zip(tasks, prompts):
            strategy_id = task['strategy_id']
            task_json = json.dumps(task, sort_keys=True)
            prompt_json = json.dumps(prompt, sort_keys=True)
            for setting in enabled_settings:
                sample_id = f'{strategy_id}:{setting}'
                records[sample_id] = {
                    'strategy_id': strategy_id,
                    'setting': setting,
                    'sample_id': sample_id,
                    'source': task['source'],
                    'spec_json': json.dumps(task['spec'], sort_keys=True),
                    'task_json': task_json,
                    'prompt_json': prompt_json,
                    'error': task.get('error'),
                    'K_bits': task.get('K_bits'),
                    'tau_max': task.get('tau_max'),
                    'tau_p90': task.get('tau_p90'),
                    'n_registers': task.get('n_registers'),
                    'nesting_depth': task.get('nesting_depth'),
                    'mccabe': task.get('mccabe'),
                    'halstead': task.get('halstead'),
                    'cand_id': task.get('cand_id'),
                    'n_fills': task.get('n_fills'),
                    'frac_bars_in_pos': task.get('frac_bars_in_pos'),
                    'always_flat': task.get('always_flat'),
                    'bust_early': task.get('bust_early'),
                    'spans_by_key': task.get('spans_by_key'),
                    'R_bench': task.get('R_bench'),
                    'sharpe_bench': task.get('sharpe_bench'),
                    'maxdd_bench': task.get('maxdd_bench'),
                    'n_trades_bench': task.get('n_trades_bench'),
                    'tau_bin': task.get('tau_bin'),
                    'r_band': task.get('r_band'),
                    'q': prompt['q'],
                    'valid': prompt.get('valid'),
                    'n_jargon': prompt.get('n_jargon'),
                    'prompt_len': prompt.get('prompt_len'),
                    'n_attempts': prompt.get('n_attempts'),
                    'attempts': prompt.get('attempts') or [],
                    'spec_desc': prompt.get('spec_desc'),
                    'recovery': prompt.get('recovery'),
                    'messages': _messages(strategy_id, setting, prompt['q']),
                    'price_file': price,
                    'subdivision': 'minteval_v0',
                }

        selected = _load_subset(subset_path or os.environ.get(
            'COMPASSISTANT_ALIGNMENT_SUBSET_MANIFEST'))
        if selected is None:
            ordered_ids = sorted(records)
        else:
            missing = [sample_id for sample_id in selected if sample_id not in records]
            if missing:
                raise ValueError(f'MintEval subset contains unknown ids: {missing[:5]}')
            ordered_ids = selected

        rows = []
        for index, sample_id in enumerate(ordered_ids):
            item = dict(records[sample_id])
            item['idx'] = index
            rows.append(item)
        return Dataset.from_list(rows)
