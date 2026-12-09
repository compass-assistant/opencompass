"""DecisionPivot core-track dataset and deterministic scorer.

The implementation mirrors the pinned DecisionPivot chat runner and scoring
code.  The benchmark supplies one typed choice question per item and expects
an answer object with a probability for every option.

Ported from StartLux Labs' DecisionPivot repository at commit
2b7000f312ccbbdce4e8625b56d8a8186ea0047a (Apache-2.0 code; generated core
items are CC BY 4.0).  The frozen items are pinned to Hugging Face revision
b6a65d303f3f8689d293869aff3db41f944984c6 and remain evaluation-only data.
"""

import collections
import hashlib
import json
import math
import os
import random
import re

from datasets import Dataset, DatasetDict

from opencompass.openicl.icl_evaluator import BaseEvaluator
from opencompass.openicl.icl_inferencer import GenInferencer
from opencompass.registry import ICL_EVALUATORS, ICL_INFERENCERS, LOAD_DATASET

from .base import BaseDataset


CORE_FAMILIES = (
    'answerable_facts',
    'clause_change',
    'dep_resolve',
    'filter_match',
    'ledger_reconcile',
    'log_count_check',
    'perm_inherit',
    'policy_case',
    'record_rule',
    'sched_conflict',
    'state_goal',
    'toolcall_valid',
    'triage_order',
)

DATASET_REVISION = 'b6a65d303f3f8689d293869aff3db41f944984c6'
SEED = 20261007
TAU = 0.90
TRIGGER = 0.20
LEVELS = (1, 2, 3)
BINS = 15
RESAMPLES = 1000

SYSTEM_PROMPT = (
    'You answer one typed question about the state you are given. Reply with '
    'the key of exactly one option, copied as it is written, and a probability '
    'for every option, as one JSON object and nothing else: '
    '{"choice": "<the key of the option you pick>", "probabilities": '
    '{"<key>": <probability>, ...}}. "probabilities" has one number between 0 '
    'and 1 for every option key, the numbers add up to 1, and each number is '
    'how likely you think it is that this option is the right one.'
)


def option_map(question):
    """Return the ordered option map used by the pinned chat runner."""
    if question['type'] == 'noul':
        return {'yes': 'yes', 'no': 'no'}
    criteria = question.get('criteria')
    if isinstance(criteria, list):
        return {str(index): text for index, text in enumerate(criteria)}
    return dict(criteria)


def option_keys(item):
    return list(option_map(item['questions']['q']))


def state_text(item):
    state = item['state']
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, indent=1)


def user_prompt(item):
    question = item['questions']['q']
    options = option_map(question)
    skeleton = '{"choice": "<key>", "probabilities": {' + ', '.join(
        f'"{key}": <p>' for key in options) + '}}'
    return (
        f'STATE\n{state_text(item)}\n\nQUESTION\n{question["instructions"]}'
        '\n\nOPTIONS (key: meaning)\n' +
        '\n'.join(f'{key}: {value}' for key, value in options.items()) +
        f'\n\nReply with the JSON object, in this form:\n{skeleton}')


def build_messages(item):
    return [{
        'role': 'system',
        'content': SYSTEM_PROMPT,
    }, {
        'role': 'user',
        'content': user_prompt(item),
    }]


def level_of(item, task_card):
    level_from = task_card.get('level_from')
    if level_from:
        value = item
        for part in level_from['field'].split('.'):
            value = value.get(part) if isinstance(value, dict) else None
        return level_from['values'].get(str(value)) if value is not None else None
    level = (item.get('meta') or {}).get('level')
    if isinstance(level, int) and not isinstance(level, bool) and level in LEVELS:
        return level
    return None


def _fenced(text):
    matches = re.findall(r'```(?:json|JSON)?\s*(.*?)```', text, re.S)
    return [match for match in matches if '{' in match]


def _objects(text):
    objects, depth, start = [], 0, None
    in_string, escaped, quote = False, False, None
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                in_string = False
            continue
        if char in '"\'' and depth > 0:
            in_string, quote = True, char
        elif char == '{':
            if depth == 0:
                start = index
            depth += 1
        elif char == '}' and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                objects.append(text[start:index + 1])
                start = None
    return objects


def _loads(text):
    for attempt in (text, re.sub(r',\s*([}\]])', r'\1', text)):
        try:
            return json.loads(attempt)
        except Exception:
            pass
    cleaned = re.sub(r',\s*([}\]])', r'\1', text)
    cleaned = re.sub(r"(?<![\w\"])'([^'\n]*)'(?![\w\"])", r'"\1"', cleaned)
    cleaned = re.sub(
        r'\b(True|False|None)\b',
        lambda match: {
            'True': 'true',
            'False': 'false',
            'None': 'null',
        }[match.group(1)],
        cleaned,
    )
    try:
        return json.loads(cleaned)
    except Exception:
        return None


def _num(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        match = re.fullmatch(
            r'\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*%?\s*',
            value,
        )
        if match:
            return float(match.group(1))
    return None


def match_key(value, keys):
    if value is None or isinstance(value, (dict, list, bool)):
        return None
    value = str(value).strip().strip('`"\' ')
    if not value:
        return None
    if value in keys:
        return value
    lowered = {key.lower(): key for key in keys}
    if len(lowered) == len(keys) and value.lower() in lowered:
        return lowered[value.lower()]
    head = re.split(r'[:\s(\[]', value, maxsplit=1)[0].strip('`"\'.,;')
    if head in keys:
        return head
    if len(lowered) == len(keys) and head.lower() in lowered:
        return lowered[head.lower()]
    hits = [
        key for key in keys
        if re.search(rf'(?<![A-Za-z0-9_\-]){re.escape(key)}'
                     r'(?![A-Za-z0-9_\-])', value, re.I)
    ]
    return hits[0] if len(hits) == 1 else None


def parse_reply(content, keys):
    """Parse a chat reply with the exact rules of runner/chat/common.py."""
    keys = list(keys)
    text = (content or '').strip()
    candidates = []
    for blob in _fenced(text) + [text]:
        for obj in _objects(blob):
            parsed = _loads(obj)
            if isinstance(parsed, dict):
                candidates.append(parsed)
    picked = None
    for candidate in reversed(candidates):
        if ('choice' in candidate or 'probabilities' in candidate
                or 'answer' in candidate
                or any(match_key(key, keys) for key in candidate)):
            picked = candidate
            break
    choice, raw_probabilities, notes = None, None, []
    if picked is not None:
        choice = match_key(picked.get('choice', picked.get('answer')), keys)
        raw_probabilities = picked.get(
            'probabilities', picked.get('probability', picked.get('p')))
        if (raw_probabilities is None
                and all(match_key(key, keys) or key in ('choice', 'answer')
                        for key in picked)
                and any(match_key(key, keys) for key in picked)):
            raw_probabilities = {
                key: value for key, value in picked.items()
                if key not in ('choice', 'answer')
            }
    if choice is None and picked is None:
        choice = match_key(text, keys) if len(text) < 80 else None
    probabilities, probability_sum = None, None
    if isinstance(raw_probabilities, dict):
        values, extra = {}, 0
        for key, value in raw_probabilities.items():
            matched = match_key(key, keys)
            number = _num(value)
            if matched is None or number is None:
                extra += 1
                continue
            values[matched] = values.get(matched, 0.0) + max(0.0, number)
        if values and sum(values.values()) > 0:
            probabilities = {key: values.get(key, 0.0) for key in keys}
            probability_sum = sum(values.values())
            if len(values) < len(keys):
                notes.append('partial_keys')
            if extra:
                notes.append('extra_keys')
    elif (isinstance(raw_probabilities, list)
          and len(raw_probabilities) == len(keys)):
        numbers = [_num(value) for value in raw_probabilities]
        if (all(value is not None for value in numbers)
                and sum(max(0.0, value) for value in numbers) > 0):
            probabilities = {
                key: max(0.0, value) for key, value in zip(keys, numbers)
            }
            probability_sum = sum(probabilities.values())
    if probabilities is not None:
        scale = (probability_sum / 100.0
                 if (probability_sum > 1.5
                     and abs(probability_sum - 100.0) <= 2.0)
                 else probability_sum)
        if abs(scale - 1.0) > 0.02:
            notes.append('psum_off')
        total = sum(probabilities.values())
        probabilities = {key: value / total
                         for key, value in probabilities.items()}
    if probabilities is not None:
        top = max(keys, key=lambda key: probabilities[key])
        if choice is None:
            notes.append('no_choice')
            choice = top
        elif probabilities[choice] < probabilities[top] - 1e-12:
            notes.append('choice_not_top')
        elif probabilities[choice] == probabilities[top] and top != choice:
            probabilities[choice] += 1e-7
            total = sum(probabilities.values())
            probabilities = {key: value / total
                             for key, value in probabilities.items()}
            notes.append('tie_to_choice')
        return {
            'status': 'ok',
            'p': probabilities,
            'choice': choice,
            'psum': probability_sum,
            'notes': notes,
        }
    if choice is not None:
        return {
            'status': 'choice_only',
            'p': {key: (1.0 if key == choice else 0.0) for key in keys},
            'choice': choice,
            'psum': None,
            'notes': notes,
        }
    return {
        'status': 'unparsed',
        'p': None,
        'choice': None,
        'psum': None,
        'notes': notes,
    }


def collect_probabilities(parsed):
    """Apply the official collector's nine-decimal round and normalisation."""
    probabilities = parsed.get('p') if isinstance(parsed, dict) else None
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    rounded = {}
    for key, value in probabilities.items():
        if not _finite(value):
            return None
        rounded[key] = round(max(0.0, float(value)), 9)
    total = sum(rounded.values())
    if not math.isfinite(total) or total <= 0:
        return None
    return {key: value / total for key, value in rounded.items()}


def logical_call_id(family, item_id, round_index=1, subcall='chat'):
    """Return the stable logical identity carried by every native request."""
    return (f'{family}|{item_id}|round={round_index}'
            f'|subcall={subcall}')


def probs_of(line, keys):
    """Read one answer-file line, returning None for malformed input."""
    if not isinstance(line, dict) or 'error' in line:
        return None
    probabilities = line.get('p')
    if probabilities is None:
        answers = line.get('answers')
        answer = answers.get('q') if isinstance(answers, dict) else None
        if not isinstance(answer, dict):
            return None
        if answer.get('type') == 'noul' and answer.get('noul') is not None:
            try:
                yes = float(answer['noul'])
            except (TypeError, ValueError, OverflowError):
                return None
            if not math.isfinite(yes):
                return None
            probabilities = {'yes': yes, 'no': 1 - yes}
        else:
            probabilities = answer.get('probabilities')
    if not isinstance(probabilities, dict) or not probabilities:
        return None
    values = {}
    for key in keys:
        try:
            value = float(probabilities.get(key, 0.0))
        except (TypeError, ValueError, OverflowError):
            return None
        if not math.isfinite(value):
            return None
        values[key] = max(0.0, value)
    total = sum(values.values())
    if not math.isfinite(total) or total <= 0:
        return None
    return {key: value / total for key, value in values.items()}


def read_run(path):
    """Read answer JSONL files, ignoring malformed lines."""
    lines, present = {}, set()
    if not os.path.exists(path):
        return lines, present
    with open(path, encoding='utf-8') as handle:
        for line in handle:
            if not line.endswith('\n'):
                continue
            try:
                value = json.loads(line)
            except Exception:
                continue
            if (not isinstance(value, dict)
                    or not isinstance(value.get('id'), str)):
                continue
            present.add(value['id'])
            if 'error' not in value:
                lines[value['id']] = value
    return lines, present


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest_paths(manifest_path):
    """Return the manifest's 13 (items.jsonl, task.json) artifact pairs."""
    with open(manifest_path, encoding='utf-8') as handle:
        manifest = json.load(handle)
    artifacts = {}
    for item in manifest.get('items', []):
        artifact_id = item.get('id')
        path = item.get('path')
        if not artifact_id or not path:
            continue
        artifacts[artifact_id] = item
    paths = {}
    for family in CORE_FAMILIES:
        items_id = f'decisionpivot-core-{family}-items'
        task_id = f'decisionpivot-core-{family}-task'
        if items_id not in artifacts or task_id not in artifacts:
            raise FileNotFoundError(
                f'DecisionPivot manifest lacks {items_id} or {task_id}')
        items = artifacts[items_id]
        task = artifacts[task_id]
        for artifact in (items, task):
            expected = artifact.get('sha256')
            if expected and _sha256(artifact['path']) != expected:
                raise ValueError(
                    f"{artifact['id']} does not match its manifest sha256")
        paths[family] = (items['path'], task['path'])
    return paths


def _resolve_artifacts(path=None, family=None, items_path=None,
                       task_path=None, revision=DATASET_REVISION,
                       manifest_path=None):
    if manifest_path:
        pairs = load_manifest_paths(manifest_path)
        if family not in pairs:
            raise KeyError(f'unknown DecisionPivot family {family!r}')
        return pairs[family]
    if items_path and task_path:
        return items_path, task_path
    if items_path and not task_path:
        task_path = os.path.join(os.path.dirname(items_path), 'task.json')
        return items_path, task_path
    if path and family:
        root = os.path.join(path, 'tasks', family)
        local_items = os.path.join(root, 'items.jsonl')
        local_task = os.path.join(root, 'task.json')
        if os.path.isfile(local_items) and os.path.isfile(local_task):
            return local_items, local_task
        try:
            from huggingface_hub import hf_hub_download
            return (
                hf_hub_download(
                    repo_id=path,
                    filename=f'tasks/{family}/items.jsonl',
                    revision=revision,
                    repo_type='dataset',
                ),
                hf_hub_download(
                    repo_id=path,
                    filename=f'tasks/{family}/task.json',
                    revision=revision,
                    repo_type='dataset',
                ),
            )
        except Exception as error:
            raise FileNotFoundError(
                f'cannot resolve DecisionPivot family {family!r} from '
                f'{path!r}') from error
    raise ValueError('DecisionPivot needs path+family or items_path+task_path')


def reader_test_range(indices):
    """Return a native DatasetReader test_range for ordered source rows."""
    positions = list(indices)
    if not positions:
        return '[:0]'
    if (any(not isinstance(index, int) or isinstance(index, bool)
            or index < 0 for index in positions)
            or positions != sorted(set(positions))):
        raise ValueError('subset positions must be unique ascending integers')
    runs = []
    start = previous = positions[0]
    for index in positions[1:]:
        if index == previous + 1:
            previous = index
        else:
            runs.append((start, previous + 1))
            start = previous = index
    runs.append((start, previous + 1))
    if len(runs) == 1 and runs[0][0] == 0:
        return f'[:{runs[0][1]}]'
    return (f'[{runs[0][0]}:{runs[0][1]}]'
            + ''.join(f' + index_list[{start}:{stop}]'
                      for start, stop in runs[1:]))


def subset_test_ranges(subset, items_paths=None):
    """Map a selected-id manifest to native DatasetReader test ranges."""
    if not isinstance(subset, dict):
        return {}
    selected = subset.get('items')
    selected = selected if isinstance(selected, dict) else {}
    raw_positions = subset.get('positions')
    raw_positions = raw_positions if isinstance(raw_positions, dict) else None
    ranges = {}
    for family in CORE_FAMILIES:
        item_ids = list(selected.get(family, []))
        if raw_positions is not None:
            positions = list(raw_positions.get(family, []))
        elif items_paths and family in items_paths:
            with open(items_paths[family], encoding='utf-8') as handle:
                order = {
                    json.loads(line)['id']: index
                    for index, line in enumerate(handle) if line.strip()
                }
            try:
                positions = [order[item_id] for item_id in item_ids]
            except KeyError as error:
                raise ValueError(
                    f'{family}: subset names unknown item {error.args[0]!r}'
                ) from error
        else:
            if item_ids:
                raise ValueError(
                    f'{family}: subset positions are unavailable')
            continue
        if item_ids and len(item_ids) != len(positions):
            raise ValueError(f'{family}: subset positions and ids differ')
        if positions:
            ranges[family] = reader_test_range(sorted(positions))
    return ranges


def load_decisionpivot_family(path=None, family=None, items_path=None,
                              task_path=None,
                              revision=DATASET_REVISION,
                              manifest_path=None):
    """Load and validate one frozen family, preserving item order."""
    if family not in CORE_FAMILIES:
        raise ValueError(f'unknown DecisionPivot family {family!r}')
    items_path, task_path = _resolve_artifacts(
        path=path,
        family=family,
        items_path=items_path,
        task_path=task_path,
        revision=revision,
        manifest_path=manifest_path,
    )
    with open(task_path, encoding='utf-8') as handle:
        task_card = json.load(handle)
    actual_sha = _sha256(items_path)
    accepted = [task_card.get('items_sha256')]
    accepted.extend(task_card.get('accepts_items_sha256') or [])
    if actual_sha not in accepted or task_card.get('items_sha256') is None:
        raise ValueError(f'{family}: items sha256 {actual_sha} is not accepted')
    if (task_card.get('track') != 'core'
            or task_card.get('rows') != 600
            or task_card.get('group_kind') != 'contrast'):
        raise ValueError(f'{family}: task card is not a core contrast task')

    rows = []
    identities = set()
    with open(items_path, encoding='utf-8') as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if item['id'] in identities:
                raise ValueError(f'{family}: duplicate item id {item["id"]}')
            identities.add(item['id'])
            question = (item.get('questions') or {}).get('q')
            if not question or question.get('type') != 'choice':
                raise ValueError(f'{family}: item {item["id"]} is not choice')
            keys = option_keys(item)
            if len(keys) < 2:
                raise ValueError(f'{family}: item {item["id"]} has <2 options')
            gold = item.get('gold')
            soft = item.get('soft')
            if (gold is None) == (soft is None):
                raise ValueError(
                    f'{family}: item {item["id"]} needs exactly gold or soft')
            if gold is not None and str(gold) not in keys:
                raise ValueError(f'{family}: gold is not an option')
            if not item.get('state'):
                raise ValueError(f'{family}: item {item["id"]} has empty state')
            if not item.get('group'):
                raise ValueError(f'{family}: item {item["id"]} has no group')
            level = level_of(item, task_card)
            rows.append({
                'id': item['id'],
                'prompt': user_prompt(item),
                'gold': str(gold) if gold is not None else None,
                'group': item['group'],
                'level': level if level is not None else 0,
                'family': family,
                'layer': task_card.get('layer'),
                'track': task_card.get('track'),
                'metric': task_card['metric'],
                'group_kind': task_card['group_kind'],
                'option_keys': keys,
            })

    if len(rows) != 600:
        raise ValueError(f'{family}: {len(rows)} items, expected 600')
    level_counts = collections.Counter(row['level'] for row in rows)
    if level_counts != collections.Counter({1: 200, 2: 200, 3: 200}):
        raise ValueError(f'{family}: level counts are {dict(level_counts)}')
    groups = {row['group'] for row in rows}
    if len(groups) != task_card.get('groups'):
        raise ValueError(
            f'{family}: {len(groups)} groups, task card says '
            f'{task_card.get("groups")}')

    return rows, task_card


@LOAD_DATASET.register_module()
class DecisionPivotDataset(BaseDataset):
    """The 13-family DecisionPivot core track."""

    @staticmethod
    def load(path='startlux-models/DecisionPivot', family=None,
             items_path=None, task_path=None,
             revision=DATASET_REVISION, manifest_path=None):
        rows, _ = load_decisionpivot_family(
            path=path,
            family=family,
            items_path=items_path,
            task_path=task_path,
            revision=revision,
            manifest_path=manifest_path,
        )
        dataset = Dataset.from_list(rows)
        return DatasetDict({'train': dataset, 'test': dataset})


@ICL_INFERENCERS.register_module()
class DecisionPivotGenInferencer(GenInferencer):
    """Attach frozen sample identities to each native chat request."""

    def get_generation_prompt_list_from_retriever_indices(
            self, ice_idx_list, retriever, gen_field_replace_token,
            max_seq_len=None, ice_template=None, prompt_template=None):
        prompts = super().get_generation_prompt_list_from_retriever_indices(
            ice_idx_list,
            retriever,
            gen_field_replace_token,
            max_seq_len=max_seq_len,
            ice_template=ice_template,
            prompt_template=prompt_template,
        )
        rows = retriever.test_ds
        if len(prompts) != len(rows):
            raise RuntimeError('DecisionPivot prompt/sample count mismatch')
        self.model.set_logical_call_ids({
            id(prompt): logical_call_id(row['family'], row['id'])
            for prompt, row in zip(prompts, rows)
        })
        return prompts


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) \
        and math.isfinite(float(value))


def _mean(values):
    values = [value for value in values
              if value is not None and _finite(value)]
    return sum(values) / len(values) if values else None


def _interval(draws):
    values = sorted(value for value in draws
                    if value is not None and _finite(value))
    if not values:
        return None, None
    return (values[int(0.025 * len(values))],
            values[min(len(values) - 1, int(0.975 * len(values)))])


def _make_resamples(count, resamples):
    rng = random.Random(SEED)
    return [rng.choices(range(count), k=count) for _ in range(resamples)]


def _clean(value):
    if isinstance(value, float):
        return None if not math.isfinite(value) else value
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item) for item in value]
    return value


class _TaskPrep:

    def __init__(self, rows):
        self.rows = rows
        self.n = len(rows)
        self.ids = [row['id'] for row in rows]
        self.keys = [list(row['option_keys']) for row in rows]
        self.gold = [None if row.get('gold') is None else str(row['gold'])
                     for row in rows]
        self.metric = rows[0]['metric']
        self.group_kind = rows[0].get('group_kind')
        groups = [row.get('group') for row in rows]
        self.groups = bool(any(groups))
        self.contrast = self.groups and self.group_kind == 'contrast'
        if self.groups:
            group_ids = {
                group: index
                for index, group in enumerate(sorted({g for g in groups if g}))
            }
            unit_of_item = [group_ids.get(group) for group in groups]
            next_unit = len(group_ids)
            for index, unit in enumerate(unit_of_item):
                if unit is None:
                    unit_of_item[index] = next_unit
                    next_unit += 1
            self.unit_of_item = unit_of_item
            self.n_units = next_unit
        else:
            self.unit_of_item = list(range(self.n))
            self.n_units = self.n
        self.members = [[] for _ in range(self.n_units)]
        for index, unit in enumerate(self.unit_of_item):
            self.members[unit].append(index)
        self.level = [int(row.get('level') or 0) for row in rows]
        self.yesno = all(set(keys) == {'yes', 'no'} for keys in self.keys)
        strata = collections.defaultdict(list)
        for unit, members in enumerate(self.members):
            levels = {self.level[index] for index in members}
            if len(levels) == 1 and next(iter(levels)) in LEVELS:
                strata[next(iter(levels))].append(unit)
        self.level_units = dict(strata)


class _SystemArrays:

    def __init__(self, prep, probs):
        self.top_probability = [0.0] * prep.n
        self.error = [1] * prep.n
        self.p_yes = [0.5] * prep.n
        for index in range(prep.n):
            keys = prep.keys[index]
            probability = probs[prep.ids[index]]
            if probability is None:
                self.top_probability[index] = 1.0 / len(keys)
                continue
            top = max(keys, key=lambda key: probability[key])
            self.top_probability[index] = probability[top]
            self.error[index] = 0 if top == prep.gold[index] else 1
            if 'yes' in probability:
                self.p_yes[index] = probability['yes']
        self.unit_n = [len(members) for members in prep.members]
        self.unit_c = [sum(1 - self.error[index] for index in members)
                       for members in prep.members]
        self.unit_all = [
            1 if all(self.error[index] == 0 for index in members) else 0
            for members in prep.members
        ]
        self.unit_direction = [None] * prep.n_units
        if prep.contrast and prep.yesno:
            for unit, members in enumerate(prep.members):
                if len(members) != 2:
                    continue
                gold = {prep.gold[members[0]], prep.gold[members[1]]}
                if gold != {'yes', 'no'}:
                    continue
                yes = (members[0] if prep.gold[members[0]] == 'yes'
                       else members[1])
                no = members[1] if yes == members[0] else members[0]
                self.unit_direction[unit] = (
                    1 if self.p_yes[yes] > self.p_yes[no] else 0)
        rounded = [round(value, 12) for value in self.top_probability]
        self.order = sorted(range(prep.n), key=lambda index: -rounded[index])
        order = self.order
        self.error_ordered = [self.error[index] for index in order]
        self.end_ordered = [
            position == prep.n - 1
            or rounded[order[position + 1]] != rounded[order[position]]
            for position in range(prep.n)
        ]
        self.high_ordered = [
            rounded[index] >= TAU - 1e-9 for index in order
        ]
        self.conf_ordered = [self.top_probability[index] for index in order]
        self.bin_ordered = [
            min(BINS - 1, int(self.top_probability[index] * BINS))
            for index in order
        ]
        self.level_ordered = [prep.level[index] for index in order]
        self.unit_ordered = [prep.unit_of_item[index] for index in order]


def _selective_scan(mult_o, err_o, end_o, hi_o, bin_o, conf_o, lv_o):
    cum_n = cum_e = prev_n = prev_e = 0
    best5 = best1 = 0
    aurc_sum = 0.0
    hi_n = hi_c = 0
    bin_n = [0] * BINS
    bin_conf = [0.0] * BINS
    bin_hit = [0] * BINS
    level_n = [0, 0, 0, 0]
    level_error = [0, 0, 0, 0]
    total_n = sum(mult_o)
    top_count = total_n * (1.0 - TRIGGER)
    errors_top = None
    for position in range(len(mult_o)):
        multiplicity = mult_o[position]
        if multiplicity:
            error = err_o[position]
            cum_n += multiplicity
            cum_e += multiplicity * error
            level = lv_o[position]
            level_n[level] += multiplicity
            level_error[level] += multiplicity * error
            bin_index = bin_o[position]
            bin_n[bin_index] += multiplicity
            bin_conf[bin_index] += multiplicity * conf_o[position]
            bin_hit[bin_index] += multiplicity * (1 - error)
            if hi_o[position]:
                hi_n += multiplicity
                hi_c += multiplicity * (1 - error)
        if end_o[position] and cum_n > prev_n:
            aurc_sum += (cum_n - prev_n) * (cum_e / cum_n)
            if cum_e * 20 <= cum_n:
                best5 = cum_n
            if cum_e * 100 <= cum_n:
                best1 = cum_n
            if errors_top is None and cum_n >= top_count:
                errors_top = (prev_e + (top_count - prev_n)
                              / (cum_n - prev_n) * (cum_e - prev_e))
            prev_n, prev_e = cum_n, cum_e
    result = {
        'n': cum_n,
        'errors': cum_e,
        'hi_n': hi_n,
        'hi_c': hi_c,
        'ln': level_n,
        'le': level_error,
    }
    if cum_n:
        result['auto_at_5'] = best5 / cum_n
        result['auto_at_1'] = best1 / cum_n
        result['aurc'] = aurc_sum / cum_n
        result['trigger_recall_20'] = (
            (cum_e - (errors_top if errors_top is not None else cum_e)) / cum_e
            if cum_e else float('nan'))
        result['ece'] = sum(
            abs(bin_conf[index] - bin_hit[index])
            for index in range(BINS)) / cum_n
    return result


def _task_stats(prep, arrays, counts):
    if counts is None:
        multiplicity = [1] * prep.n
        unit_counts = None
    else:
        unit_counts = counts
        multiplicity = [counts[unit] for unit in arrays.unit_ordered]
    scan = _selective_scan(
        multiplicity,
        arrays.error_ordered,
        arrays.end_ordered,
        arrays.high_ordered,
        arrays.bin_ordered,
        arrays.conf_ordered,
        arrays.level_ordered,
    )
    result = {}
    total = scan['n']
    if not total:
        return result
    result['accuracy'] = 1 - scan['errors'] / total
    result['auto_at_5'] = scan['auto_at_5']
    result['auto_at_1'] = scan['auto_at_1']
    result['aurc'] = scan['aurc']
    result['trigger_recall_20'] = scan['trigger_recall_20']
    result['ece'] = scan['ece']
    result['hi_n'] = scan['hi_n']
    result['hi_c'] = scan['hi_c']
    result['n_items'] = total
    result['share_at_090'] = scan['hi_n'] / total
    result['acc_at_090'] = (scan['hi_c'] / scan['hi_n']
                            if scan['hi_n'] else float('nan'))
    for level in LEVELS:
        if scan['ln'][level]:
            result[f'level{level}_accuracy'] = (
                1 - scan['le'][level] / scan['ln'][level])
    if prep.contrast:
        if unit_counts is None:
            result['pair_accuracy'] = sum(arrays.unit_all) / prep.n_units
            directions = [value for value in arrays.unit_direction
                          if value is not None]
            if directions:
                result['pair_direction'] = sum(directions) / len(directions)
        else:
            total_units = sum(unit_counts)
            if total_units:
                result['pair_accuracy'] = sum(
                    count * correct for count, correct
                    in zip(unit_counts, arrays.unit_all)) / total_units
            direction_n = direction_success = 0
            for unit, count in enumerate(unit_counts):
                if count and arrays.unit_direction[unit] is not None:
                    direction_n += count
                    direction_success += count * arrays.unit_direction[unit]
            if direction_n:
                result['pair_direction'] = (
                    direction_success / direction_n)
        for value, units in prep.level_units.items():
            if unit_counts is None:
                result[f'level{value}_pair_accuracy'] = (
                    sum(arrays.unit_all[unit] for unit in units) / len(units))
            else:
                weight = sum(unit_counts[unit] for unit in units)
                if weight:
                    result[f'level{value}_pair_accuracy'] = sum(
                        unit_counts[unit] * arrays.unit_all[unit]
                        for unit in units) / weight
    return result


def _chance(prep):
    if prep.metric == 'accuracy':
        return sum(1 / len(keys) for keys in prep.keys) / prep.n
    if prep.metric == 'pair_accuracy':
        group_chance = collections.defaultdict(lambda: 1.0)
        for index, row in enumerate(prep.rows):
            group_chance[row['group']] *= 1 / len(prep.keys[index])
        return sum(group_chance.values()) / len(group_chance)
    return 0.0


def _calibration(prep, probs):
    confidence, hits, brier, logscore, scores, labels = [], [], [], [], [], []
    for index, row in enumerate(prep.rows):
        keys = prep.keys[index]
        probability = probs[row['id']]
        effective = probability or {key: 1 / len(keys) for key in keys}
        gold = prep.gold[index]
        top = max(keys, key=lambda key: effective[key])
        confidence.append(effective[top])
        hits.append(float(top == gold and probability is not None))
        brier.append(sum((effective[key] - (key == gold)) ** 2
                         for key in keys))
        logscore.append(math.log(max(effective[gold], 1e-6)))
        if set(keys) == {'yes', 'no'}:
            scores.append(effective['yes'])
            labels.append(gold == 'yes')
    result = {'brier': sum(brier) / len(brier)}
    if confidence:
        bins = collections.defaultdict(list)
        for value, hit in zip(confidence, hits):
            bins[min(14, int(value * 15))].append((value, hit))
        result['ece'] = sum(
            abs(sum(value for value, _ in values)
                - sum(hit for _, hit in values))
            for values in bins.values()) / len(confidence)
        result['logscore'] = sum(logscore) / len(logscore)
        result['accuracy'] = sum(hits) / len(hits)
        result['mean_top_p'] = sum(confidence) / len(confidence)
    if scores and 0 < sum(labels) < len(labels):
        result['auroc'] = _auroc(scores, labels)
    return result


def _auroc(scores, labels):
    positive = sum(labels)
    negative = len(labels) - positive
    if not positive or not negative:
        return float('nan')
    order = sorted(range(len(scores)), key=lambda index: scores[index])
    rank_sum = 0.0
    index = 0
    while index < len(order):
        end = index
        while end < len(order) and scores[order[end]] == scores[order[index]]:
            end += 1
        rank = (index + 1 + end) / 2
        rank_sum += rank * sum(1 for pos in order[index:end] if labels[pos])
        index = end
    return (rank_sum - positive * (positive + 1) / 2) / (positive * negative)


def _metric_units(prep, probs):
    if prep.metric == 'accuracy':
        if prep.contrast:
            units = []
            for members in prep.members:
                correct = 0
                for index in members:
                    keys = prep.keys[index]
                    probability = probs[prep.ids[index]]
                    top = (max(keys, key=lambda key: probability[key])
                           if probability is not None else None)
                    correct += top == prep.gold[index]
                units.append((correct, len(members)))
            return units, lambda values: sum(a for a, _ in values) / sum(
                b for _, b in values)
        units = []
        for index in range(prep.n):
            keys = prep.keys[index]
            probability = probs[prep.ids[index]]
            top = (max(keys, key=lambda key: probability[key])
                   if probability is not None else None)
            units.append(float(top == prep.gold[index]))
        return units, lambda values: sum(values) / len(values)
    if prep.metric == 'pair_accuracy':
        units = []
        for members in prep.members:
            correct = []
            for index in members:
                keys = prep.keys[index]
                probability = probs[prep.ids[index]]
                top = (max(keys, key=lambda key: probability[key])
                       if probability is not None else None)
                correct.append(top == prep.gold[index])
            units.append(float(all(correct)))
        return units, lambda values: sum(values) / len(values)
    raise ValueError(f'unsupported DecisionPivot metric {prep.metric!r}')


def score_task(rows, probs, resamples=RESAMPLES):
    """Score one family and return the pinned per-task result keys."""
    prep = _TaskPrep(rows)
    units, metric_fn = _metric_units(prep, probs)
    value = metric_fn(units)
    value_indices = _make_resamples(len(units), resamples)
    value_draws = [metric_fn([units[index] for index in indices])
                   for indices in value_indices]
    low, high = _interval(value_draws)
    chance = _chance(prep)
    scale = lambda value: 100 * (value - chance) / (1 - chance)
    answered = sum(probability is not None for probability in probs.values())
    result = {
        'task': rows[0]['family'],
        'layer': rows[0].get('layer'),
        'track': rows[0].get('track') or 'core',
        'metric': prep.metric,
        'rows': len(rows),
        'units': len(units),
        'coverage': answered / len(rows),
        'value': value,
        'lo': low,
        'hi': high,
        'chance': chance,
        'score': scale(value),
        'score_lo': scale(low) if low is not None else None,
        'score_hi': scale(high) if high is not None else None,
        'answered': answered,
        'unanswered': len(rows) - answered,
    }
    result.update(_calibration(prep, probs))
    arrays = _SystemArrays(prep, probs)
    point = _task_stats(prep, arrays, None)
    group_indices = _make_resamples(prep.n_units, resamples)
    draws = collections.defaultdict(list)
    for indices in group_indices:
        counts = [0] * prep.n_units
        for unit in indices:
            counts[unit] += 1
        stats = _task_stats(prep, arrays, counts)
        for key in point:
            draws[key].append(stats.get(key, float('nan')))
    for key in (
            'accuracy', 'pair_accuracy', 'pair_direction', 'auto_at_5',
            'auto_at_1', 'acc_at_090', 'share_at_090', 'aurc',
            'trigger_recall_20'):
        if key in point:
            result[key] = point[key]
            result[f'{key}_lo'], result[f'{key}_hi'] = _interval(draws[key])
    result['hi_n'] = point['hi_n']
    result['hi_c'] = point['hi_c']
    result['ece_lo'], result['ece_hi'] = _interval(draws['ece'])
    result['ece'] = point['ece']
    levels = {}
    for level in LEVELS:
        row = {}
        if f'level{level}_accuracy' in point:
            row['n_items'] = sum(1 for value in prep.level if value == level)
            for metric_name in ('accuracy', 'pair_accuracy'):
                key = f'level{level}_{metric_name}'
                if key in point:
                    row[metric_name] = point[key]
                    row[f'{metric_name}_lo'], row[f'{metric_name}_hi'] = \
                        _interval(draws[key])
                    result[key] = point[key]
        if row:
            levels[str(level)] = row
    if levels:
        result['levels'] = levels
    bootstrap = {}
    for key in (
            'accuracy', 'pair_accuracy', 'auto_at_5', 'ece', 'hi_n', 'hi_c',
            'n_items', 'level3_pair_accuracy', 'level3_accuracy'):
        if key in draws:
            bootstrap[key] = _clean(draws[key])
    result['_bootstrap'] = bootstrap
    return _clean(result)


def normalize_task_result(result):
    """Undo BaseEvaluator's singleton-list wrapping of non-numeric fields."""
    if not isinstance(result, dict):
        return result
    normalized = {}
    for key, value in result.items():
        if (key != 'details' and isinstance(value, list)
                and len(value) == 1):
            value = value[0]
        normalized[key] = value
    return normalized


def aggregate_core(task_results):
    """Aggregate the 13 families with the pinned macro/pooled rules."""
    task_results = {
        family: normalize_task_result(result)
        for family, result in (task_results or {}).items()
    }
    families = [family for family in CORE_FAMILIES if family in task_results]
    if len(families) != len(CORE_FAMILIES):
        return None
    required = ('accuracy', 'auto_at_5', 'hi_n', 'hi_c', 'rows', 'ece')
    if any(task_results[family].get('error') is not None
           or any(task_results[family].get(key) is None for key in required)
           for family in families):
        return None
    grouped = [
        family for family in families
        if task_results[family].get('pair_accuracy') is not None
    ]
    level3 = [
        family for family in grouped
        if (task_results[family].get('levels') or {}).get('3', {})
        .get('pair_accuracy') is not None
    ]
    accuracy = _mean([task_results[family]['accuracy']
                      for family in families])
    pair_accuracy = _mean([
        task_results[family]['pair_accuracy'] for family in grouped
    ]) if grouped else None
    level3_pair_accuracy = _mean([
        task_results[family]['levels']['3']['pair_accuracy']
        for family in level3
    ]) if level3 else None
    auto_at_5 = _mean([task_results[family]['auto_at_5']
                       for family in families])
    hi_n = sum(task_results[family].get('hi_n') or 0 for family in families)
    hi_c = sum(task_results[family].get('hi_c') or 0 for family in families)
    rows = sum(task_results[family].get('rows') or 0 for family in families)
    ece = _mean([task_results[family]['ece'] for family in families])
    tokens = (_mean([task_results[family].get('tokens_mean')
                     for family in families])
              if all(task_results[family].get('tokens_mean') is not None
                     for family in families) else None)
    thought_share = (_mean([
        task_results[family].get('thought_share') for family in families
    ]) if all(task_results[family].get('thought_share') is not None
              for family in families) else None)
    result = {
        'families': len(families),
        'families_with_pairs': len(grouped),
        'families_with_level3_pairs': len(level3),
        'accuracy': accuracy,
        'pair_accuracy': pair_accuracy,
        'pair_accuracy_pct': (100 * pair_accuracy
                              if pair_accuracy is not None else None),
        'level3_pair_accuracy': level3_pair_accuracy,
        'auto_at_5': auto_at_5,
        'acc_at_090': hi_c / hi_n if hi_n else None,
        'share_at_090': hi_n / rows if rows else None,
        'ece': ece,
        'tokens': tokens,
        'thought_share': thought_share,
        'rows': rows,
    }
    draws = collections.defaultdict(list)
    resample_count = 0
    for family in families:
        bootstrap = task_results[family].get('_bootstrap') or {}
        for key in ('accuracy', 'pair_accuracy', 'level3_pair_accuracy',
                    'auto_at_5', 'ece', 'hi_n', 'hi_c', 'n_items'):
            if key in bootstrap:
                resample_count = max(resample_count, len(bootstrap[key]))
    for index in range(resample_count):
        def get(family, key):
            values = ((task_results[family].get('_bootstrap') or {})
                      .get(key) or [])
            if index >= len(values) or values[index] is None:
                return float('nan')
            return float(values[index])

        draws['accuracy'].append(_mean([get(family, 'accuracy')
                                         for family in families]))
        if grouped:
            draws['pair_accuracy'].append(_mean([
                get(family, 'pair_accuracy') for family in grouped
            ]))
        if level3:
            draws['level3_pair_accuracy'].append(_mean([
                get(family, 'level3_pair_accuracy') for family in level3
            ]))
        draws['auto_at_5'].append(_mean([get(family, 'auto_at_5')
                                          for family in families]))
        bootstrap_hi_n = sum(get(family, 'hi_n') for family in families)
        bootstrap_rows = sum(get(family, 'n_items') for family in families)
        draws['acc_at_090'].append(
            sum(get(family, 'hi_c') for family in families)
            / bootstrap_hi_n if bootstrap_hi_n else float('nan'))
        draws['share_at_090'].append(
            bootstrap_hi_n / bootstrap_rows if bootstrap_rows else float('nan'))
        draws['ece'].append(_mean([get(family, 'ece')
                                    for family in families]))
    result['ci'] = {key: _interval(values) for key, values in draws.items()}
    for key in (
            'accuracy', 'pair_accuracy', 'level3_pair_accuracy', 'auto_at_5',
            'acc_at_090', 'share_at_090', 'ece'):
        low, high = result['ci'].get(key, (None, None))
        result[f'{key}_lo'] = low
        result[f'{key}_hi'] = high
    return _clean(result)


@ICL_EVALUATORS.register_module()
class DecisionPivotEvaluator(BaseEvaluator):
    """Deterministic parser and scorer for the DecisionPivot core track."""

    def __init__(self, resamples=RESAMPLES):
        super().__init__()
        self.resamples = resamples

    def _content(self, prediction):
        return prediction if isinstance(prediction, str) else ''

    def score(self, predictions, references, test_set):
        if len(predictions) != len(references) or len(predictions) != len(test_set):
            return {
                'error': 'predictions, references and test_set differ in length'
            }
        rows = []
        for row, reference in zip(test_set, references):
            item = dict(row)
            item['gold'] = str(reference)
            item['option_keys'] = list(item['option_keys'])
            rows.append(item)
        probs = {}
        parsed = {}
        details = []
        for row, prediction in zip(rows, predictions):
            content = self._content(prediction)
            if not content.strip():
                parsed_value = {
                    'status': 'unparsed',
                    'p': None,
                    'choice': None,
                    'notes': ['empty'],
                }
            else:
                try:
                    parsed_value = parse_reply(content, row['option_keys'])
                except OverflowError:
                    parsed_value = {
                        'status': 'unparsed',
                        'p': None,
                        'choice': None,
                        'notes': ['numeric_overflow'],
                    }
            probability = collect_probabilities(parsed_value)
            probs[row['id']] = probability
            parsed[row['id']] = parsed_value
            top = (max(row['option_keys'], key=lambda key: probability[key])
                   if probability is not None else None)
            correct = bool(probability is not None and top == row['gold'])
            details.append({
                'id': row['id'],
                'prediction': content,
                'probabilities': probability,
                'choice': parsed_value['choice'],
                'parse_status': parsed_value['status'],
                'parse_notes': parsed_value['notes'],
                'top_option': top,
                'gold': row['gold'],
                'correct': correct,
                'score': 1.0 if correct else 0.0,
            })
        if not any(value is not None for value in probs.values()):
            return {
                'error': 'no usable answer',
                'coverage': 0.0,
                'details': details,
            }
        result = score_task(rows, probs, resamples=self.resamples)
        result['details'] = details
        return result

