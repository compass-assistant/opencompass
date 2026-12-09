"""ETC-Bench canonicalization dataset and SENA evaluator."""

from __future__ import annotations

from collections.abc import Sequence
import hashlib
import json
import os
import random
from pathlib import Path
from threading import local
from urllib.request import urlopen

from datasets import Dataset

from opencompass.models import OpenAISDK
from opencompass.openicl import BaseEvaluator
from opencompass.openicl.icl_raw_prompt_template import RawPromptTemplate
from opencompass.registry import (ICL_EVALUATORS, LOAD_DATASET, MODELS,
                                  ICL_PROMPT_TEMPLATES, TEXT_POSTPROCESSORS)
from opencompass.utils import get_data_path

from .base import BaseDataset


ETC_BENCH_REVISION = 'c317d5de3f9462370057df42441a3b7f3ecee728'
ETC_BENCH_BASE_URL = (
    'https://raw.githubusercontent.com/zh-qian2004/etc-bench/'
    f'{ETC_BENCH_REVISION}/benchmark/')
ETC_BENCH_ID_SALT = 'etc-bench-v1'
ETC_BENCH_PAIR_SALT = 'etc-bench-pair-v1'
ETC_BENCH_CALL_ID_FIELD = '_etc_bench_call_id'
ETC_BENCH_CALL_ID_SUFFIX = ':inference:canonicalize'
ETC_BENCH_SYSTEM_PROMPT = (
    'You are an ASR post-processing normalizer. Rewrite the given transcript '
    'into one deterministic shared written form so that reference and '
    'hypothesis transcripts of the same speech become identical: restore '
    'punctuation and casing, drop fillers, stutters and repetitions, and '
    'write numbers and symbols by written convention. Keep all other content '
    'unchanged. Output only the normalized text, with no explanation, quotes, '
    'JSON or markup.')

ETC_BENCH_FILES = {
    'manifest.json':
    'b3e1515b405d12cc717fc56410000e27e356b89b5d30000993e0ee0bf531e5f8',
    'ar.jsonl':
    '9de825b2fad3477d364f596f7c5de243e408105a6650e435481ef3f3e3be1196',
    'bn.jsonl':
    'a5c4a6cab0eac66b84342a5b6272d0d7443ed7f4b45613d149e998f34d1c18ed',
    'de.jsonl':
    'bbe296bccc38ecde54df7c2e1ff685eb25b731127bdd0fd14f0e818b684d911d',
    'en.jsonl':
    '32096abc82c1acffc040a14a33de9eedba747beec6625dd26ebb36f95066a08a',
    'fa.jsonl':
    'b0d5e2d9665221a40ae3a2aeff6e18f64630e4868acb66b270dc4d599e6cc10b',
    'fr.jsonl':
    '5b83596f44dce7fed35c002db222efb1e13a9350d38d1bbff4e7fd376fc6d47e',
    'hi.jsonl':
    '319b3d1dabe999c78c0bc8b166b202af5c9d75d7f1f3329c867ac859d1c40fb7',
    'id.jsonl':
    'bd4e1ba40a6592c85ee5c3dcf437b666179aaa274e75eb6a7d564e5f0eae551d',
    'ja.jsonl':
    '1a7c516f08c67acd2070e6ab091410e7cf4d0dc25e9d372f43f30ce9f0c716c6',
    'ru.jsonl':
    '76edb06fd7f9468f8b83ae5ac008d4f483b9a9e6b56da0ef687b74266fb4f248',
    'vi.jsonl':
    'cc7f8ff6b30a84a4aca5749c09484dfa3794a57d4265130abb90db2147fe4df4',
    'zh.jsonl':
    '9d764d9bffc8646adade85d7f457aaa7c937700b5c79709726bb642cd8f93e00',
}

INPUT_FIELDS = {'id', 'language', 'category', 'phenomenon', 'a', 'b'}


class _ETCCapturingCompletions:

    def __init__(self, completions, capture) -> None:
        self._completions = completions
        self._capture = capture

    def create(self, **kwargs):
        headers = dict(kwargs.get('extra_headers') or {})
        headers['x-compassistant-judge-call-id'] = self._capture.call_id
        kwargs['extra_headers'] = headers
        response = self._completions.create(**kwargs)
        self._capture.response = response
        reason = _unusable_response_reason(response)
        if reason:
            raise _ETCUnusableResponse(reason)
        choice = response.choices[0]
        message = getattr(choice, 'message', None)
        if (message is not None and getattr(message, 'content', None) == ''):
            raise _ETCCompletedEmptyResponse()
        return response


class _ETCCapturingChat:

    def __init__(self, chat, capture) -> None:
        self.completions = _ETCCapturingCompletions(chat.completions, capture)


class _ETCCapturingClient:

    def __init__(self, client, capture) -> None:
        self.chat = _ETCCapturingChat(client.chat, capture)


class _ETCUnusableResponse(BaseException):
    """Stop a completed unusable response before the native retry loop."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _ETCCompletedEmptyResponse(BaseException):
    """Keep a completed empty final string out of the native retry loop."""


def _ok_prediction(text: str) -> dict:
    return {'canonical_text': text, 'status': 'ok', 'error': None}


def _error_prediction(reason: str) -> dict:
    return {'canonical_text': None, 'status': 'error', 'error': reason}


def _unusable_response_reason(response) -> str | None:
    choices = getattr(response, 'choices', None)
    if choices is None:
        return 'no_choices'
    if (not isinstance(choices, Sequence)
            or isinstance(choices, (str, bytes, bytearray))):
        return 'invalid_choices'
    if not choices:
        return 'no_choices'
    choice = choices[0]
    if getattr(choice, 'finish_reason', None) == 'content_filter':
        return 'content_filter'
    message = getattr(choice, 'message', None)
    if message is None:
        return 'no_message'
    if getattr(message, 'refusal', None):
        return 'refusal'
    raw_content = getattr(message, 'content', None)
    if raw_content is not None and not isinstance(raw_content, str):
        return 'invalid_content'
    finish_reason = getattr(choice, 'finish_reason', None)
    if raw_content is None:
        reasoning = (getattr(message, 'reasoning_content', None)
                     or getattr(message, 'reasoning', None))
        if reasoning:
            return 'reasoning_only'
        return f'no_final_content:{finish_reason}'
    if raw_content == '' and finish_reason not in ('stop', 'length'):
        return f'no_final_content:{finish_reason}'
    return None


@MODELS.register_module()
class ETCBenchOpenAISDK(OpenAISDK):
    """OpenAISDK variant emitting ETC native prediction metadata."""

    def __init__(self, *args, **kwargs) -> None:
        self._etc_capture = local()
        super().__init__(*args, **kwargs)

    def _create_fresh_client(self):
        return _ETCCapturingClient(super()._create_fresh_client(),
                                   self._etc_capture)

    def _generate(self, input, max_out_len: int, temperature: float) -> dict:
        self._etc_capture.response = None
        self._etc_capture.call_id = None
        cleaned_input = []
        for item in input:
            if not isinstance(item, dict):
                cleaned_input.append(item)
                continue
            message = dict(item)
            call_id = message.pop(ETC_BENCH_CALL_ID_FIELD, None)
            if call_id is not None:
                self._etc_capture.call_id = call_id
            cleaned_input.append(message)
        if not self._etc_capture.call_id:
            raise ValueError('ETC-Bench request is missing its stable call ID')
        try:
            text = super()._generate(cleaned_input, max_out_len, temperature)
        except _ETCUnusableResponse as error:
            return _error_prediction(error.reason)
        except _ETCCompletedEmptyResponse:
            return _ok_prediction('')
        response = getattr(self._etc_capture, 'response', None)
        if response is not None:
            message = response.choices[0].message
            content = getattr(message, 'content', None)
            if isinstance(content, str):
                return _ok_prediction(content)
        if isinstance(text, str):
            return _ok_prediction(text)
        return _error_prediction('invalid_model_output')


@ICL_PROMPT_TEMPLATES.register_module()
class ETCBenchPromptTemplate(RawPromptTemplate):
    """Attach an internal per-side call ID without changing message content."""

    def generate_item(self, entry, *args, **kwargs):
        messages = super().generate_item(entry, *args, **kwargs)
        if not messages:
            raise ValueError('ETC-Bench prompt is empty')
        call_id = str(entry['id']) + ETC_BENCH_CALL_ID_SUFFIX
        messages[-1][ETC_BENCH_CALL_ID_FIELD] = call_id
        return messages


def etc_bench_opaque_id(language: str, sample_id: str, side: str) -> str:
    """Return the official opaque input id for one side of a pair."""
    payload = f'{ETC_BENCH_ID_SALT}|{language}|{sample_id}|{side}'
    return 'e' + hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def etc_bench_pair_id(language: str, sample_id: str) -> str:
    """Return an opaque alignment id for a minimal pair."""
    payload = f'{ETC_BENCH_PAIR_SALT}|{language}|{sample_id}'
    return 'p' + hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line_number, line in enumerate(
            path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(
                f'{path}:{line_number}: invalid JSON: {error.msg}') from error
        if not isinstance(row, dict):
            raise ValueError(f'{path}:{line_number}: record must be an object')
        rows.append(row)
    return rows


def _download_release(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, expected in ETC_BENCH_FILES.items():
        target = directory / name
        if target.is_file() and _sha256(target) == expected:
            continue
        with urlopen(ETC_BENCH_BASE_URL + name, timeout=60) as response:
            payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if actual != expected:
            raise ValueError(
                f'{name}: downloaded SHA-256 {actual} does not match {expected}')
        target.write_bytes(payload)


def _resolve_benchmark_dir(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    cache_root = os.environ.get('COMPASS_DATA_CACHE') or os.path.join(
        os.path.expanduser('~'), '.cache', 'opencompass')
    cached = Path(cache_root) / candidate
    if (cached / 'manifest.json').is_file():
        return cached
    try:
        resolved = Path(get_data_path(path))
    except Exception:
        resolved = cached
    if (resolved / 'manifest.json').is_file():
        return resolved
    _download_release(resolved)
    return resolved


def _validate_release(directory: Path) -> dict:
    for name, expected in ETC_BENCH_FILES.items():
        path = directory / name
        if not path.is_file():
            raise FileNotFoundError(
                f'ETC-Bench release file is missing: {path}')
        actual = _sha256(path)
        if actual != expected:
            raise ValueError(
                f'{path}: SHA-256 {actual} does not match pinned digest '
                f'{expected}')
    manifest = json.loads(
        (directory / 'manifest.json').read_text(encoding='utf-8'))
    for language, meta in manifest['languages'].items():
        rows = _read_jsonl(directory / meta['file'])
        if len(rows) != meta['rows']:
            raise ValueError(
                f"{language}: expected {meta['rows']} rows, got {len(rows)}")
    return manifest


def _load_benchmark(directory: Path, languages=None) -> list[tuple[str, dict]]:
    manifest = _validate_release(directory)
    selected = set(languages) if languages else None
    records = []
    seen = set()
    for language in sorted(manifest['languages']):
        if selected is not None and language not in selected:
            continue
        rows = _read_jsonl(directory / manifest['languages'][language]['file'])
        for row in rows:
            missing = INPUT_FIELDS - set(row)
            if missing:
                raise ValueError(
                    f'{language}: record is missing fields {sorted(missing)}')
            if row['language'] != language:
                raise ValueError(
                    f"{language}: record language is {row['language']!r}")
            for field in ('id', 'language', 'category', 'phenomenon', 'a', 'b'):
                if not isinstance(row[field], str):
                    raise ValueError(
                        f'{language}: field {field!r} must be a string')
            key = (language, row['id'])
            if key in seen:
                raise ValueError(f'duplicate ETC-Bench sample: {key}')
            seen.add(key)
            records.append((language, row))
    return records


@LOAD_DATASET.register_module()
class ETCBenchDataset(BaseDataset):
    """ETC-Bench side-A and side-B canonicalization inputs."""

    @staticmethod
    def load(path: str, languages=None) -> Dataset:
        directory = _resolve_benchmark_dir(path)
        records = _load_benchmark(directory, languages)
        if not records:
            raise ValueError('ETC-Bench selection is empty')

        pair_ids = {
            (language, row['id']): etc_bench_pair_id(language, row['id'])
            for language, row in records
        }

        sides = {'a': [], 'b': []}
        for language, row in records:
            pair_id = pair_ids[(language, row['id'])]
            for side in ('a', 'b'):
                sides[side].append({
                    'id': etc_bench_opaque_id(language, row['id'], side),
                    'pair_id': pair_id,
                    'language': language,
                    'sample_id': row['id'],
                    'side': side,
                    'category': row['category'],
                    'phenomenon': row['phenomenon'],
                    'text': row[side],
                    'a': row['a'],
                    'b': row['b'],
                })

        random.Random(0).shuffle(sides['a'])
        random.Random(1).shuffle(sides['b'])
        rows = sides['a'] + sides['b']
        return Dataset.from_list(rows)


@TEXT_POSTPROCESSORS.register_module('etc_bench')
def etc_bench_postprocess(prediction):
    """Apply the official decode-level strip to successful canonical text."""
    if isinstance(prediction, dict):
        processed = dict(prediction)
        text = processed.get('canonical_text')
        if processed.get('status') == 'ok' and isinstance(text, str):
            processed['canonical_text'] = text.strip()
        return processed
    if isinstance(prediction, str):
        return prediction.strip()
    return prediction


def _prediction_side(prediction):
    """Return (status, canonical_text, error) from a native prediction."""
    if isinstance(prediction, dict):
        status = prediction.get('status')
        text = prediction.get('canonical_text')
        if status == 'ok':
            if (not isinstance(text, str)
                    or prediction.get('error') is not None):
                return 'error', None, 'invalid_ok_record'
            return 'ok', text, None
        if status == 'error':
            if prediction.get('canonical_text') is not None:
                return 'error', None, 'invalid_error_record'
            reason = prediction.get('error')
            if not isinstance(reason, str) or not reason:
                reason = 'unusable_response'
            return 'error', None, reason
        return 'error', None, 'invalid_status'
    if isinstance(prediction, str):
        return 'ok', prediction, None
    return None, None, None


def _new_tally() -> dict:
    return {'total': 0, 'exact': 0, 'semantic': 0, 'joint': 0}


def _add(tally: dict, exact: bool, semantic: bool, joint: bool) -> None:
    tally['total'] += 1
    tally['exact'] += int(exact)
    tally['semantic'] += int(semantic)
    tally['joint'] += int(joint)


def _finish(tally: dict) -> dict:
    total = tally['total']
    return {
        **tally,
        'exact_match_pct':
        round(100 * tally['exact'] / total, 2) if total else 0.0,
        'semantic_preservation_pct':
        round(100 * tally['semantic'] / total, 2) if total else 0.0,
        'sena_pct':
        round(100 * tally['joint'] / total, 2) if total else 0.0,
    }


def _score_f1(scorer, candidates: list[str],
              references: list[str]) -> list[float]:
    _, _, f1 = scorer.score(candidates, references)
    return [float(value) for value in f1]


def _build_bert_scorer(model_type: str, lang: str, device, batch_size: int,
                       idf: bool, rescale_with_baseline: bool):
    from bert_score import BERTScorer
    return BERTScorer(
        model_type=model_type,
        lang=lang,
        device=device,
        batch_size=batch_size,
        idf=idf,
        rescale_with_baseline=rescale_with_baseline,
    )


@ICL_EVALUATORS.register_module()
class ETCBenchEvaluator(BaseEvaluator):
    """Official pair-relative SENA scoring for ETC-Bench."""

    def __init__(self,
                 encoder: str = 'xlm-roberta-large',
                 encoder_lang: str = 'en',
                 idf: bool = False,
                 rescale_with_baseline: bool = False,
                 delta: float = 0.10,
                 epsilon: float = 1e-6,
                 batch_size: int = 64,
                 device=None,
                 pred_postprocessor=None) -> None:
        super().__init__(pred_postprocessor=pred_postprocessor)
        self.encoder = encoder
        self.encoder_lang = encoder_lang
        self.idf = idf
        self.rescale_with_baseline = rescale_with_baseline
        self.delta = delta
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.device = device

    def evaluate(self,
                 k,
                 n,
                 original_dataset,
                 predictions,
                 references=None,
                 test_set=None):
        if test_set is None:
            test_set = original_dataset
        predictions = self.pred_postprocess(predictions)
        return self.score(predictions, test_set)

    def score(self, predictions, test_set):
        rows = list(test_set)
        if predictions is None:
            predictions = []
        if len(predictions) > len(rows):
            raise ValueError('more predictions than ETC-Bench side inputs')

        pairs = {}
        for index, row in enumerate(rows):
            pair_id = row['pair_id']
            pair = pairs.setdefault(
                pair_id, {
                    'pair_id': pair_id,
                    'language': row['language'],
                    'sample_id': row['sample_id'],
                    'category': row['category'],
                    'phenomenon': row['phenomenon'],
                    'a': row['a'],
                    'b': row['b'],
                    'canonical_a': None,
                    'canonical_b': None,
                    'status_a': 'missing',
                    'status_b': 'missing',
                    'error_a': None,
                    'error_b': None,
                })
            prediction = predictions[index] if index < len(predictions) else None
            side = row['side']
            status, canonical, error = _prediction_side(prediction)
            if status == 'ok':
                pair[f'canonical_{side}'] = canonical
                pair[f'status_{side}'] = 'ok'
            elif status == 'error':
                pair[f'status_{side}'] = 'error'
                pair[f'error_{side}'] = error

        records = []
        for pair in sorted(pairs.values(),
                           key=lambda item: (item['language'], item['sample_id'])):
            valid = pair['status_a'] == 'ok' and pair['status_b'] == 'ok'
            records.append({
                **pair,
                'valid': valid,
                'scored_a': pair['canonical_a']
                if pair['status_a'] == 'ok' else pair['a'],
                'scored_b': pair['canonical_b']
                if pair['status_b'] == 'ok' else pair['b'],
            })

        scorer = _build_bert_scorer(
            model_type=self.encoder,
            lang=self.encoder_lang,
            device=self.device,
            batch_size=self.batch_size,
            idf=self.idf,
            rescale_with_baseline=self.rescale_with_baseline,
        )
        t_values = _score_f1(scorer, [row['a'] for row in records],
                             [row['b'] for row in records])
        f_a_values = _score_f1(scorer, [row['scored_a'] for row in records],
                               [row['a'] for row in records])
        f_b_values = _score_f1(scorer, [row['scored_b'] for row in records],
                               [row['b'] for row in records])

        overall = _new_tally()
        by_language, by_category, by_phenomenon = {}, {}, {}
        details = []
        for record, t_value, f_a, f_b in zip(records, t_values, f_a_values,
                                             f_b_values):
            fidelity = min(f_a, f_b)
            exact = record['valid'] and record['canonical_a'] == record[
                'canonical_b']
            semantic = record['valid'] and (
                fidelity + self.delta + self.epsilon >= t_value)
            joint = exact and semantic
            _add(overall, exact, semantic, joint)
            for key, table in ((record['language'], by_language),
                               (record['category'], by_category),
                               (f"{record['category']}/{record['phenomenon']}",
                                by_phenomenon)):
                table.setdefault(key, _new_tally())
                _add(table[key], exact, semantic, joint)
            details.append({
                'id': record['pair_id'],
                'language': record['language'],
                'sample_id': record['sample_id'],
                'category': record['category'],
                'phenomenon': record['phenomenon'],
                't': round(t_value, 6),
                'f_a': round(f_a, 6),
                'f_b': round(f_b, 6),
                'f': round(fidelity, 6),
                'exact': exact,
                'semantic': semantic,
                'score': int(joint),
                'valid': record['valid'],
                'canonical_a': record['canonical_a'],
                'canonical_b': record['canonical_b'],
                'status_a': record['status_a'],
                'status_b': record['status_b'],
                'error_a': record['error_a'],
                'error_b': record['error_b'],
            })

        overall_report = _finish(overall)
        return {
            'sena_pct': overall_report['sena_pct'],
            'exact_match_pct': overall_report['exact_match_pct'],
            'semantic_preservation_pct':
            overall_report['semantic_preservation_pct'],
            'metric':
            'Semantic-preserving Exact-match Normalization Accuracy (SENA)',
            'configuration': {
                'encoder': self.encoder,
                'encoder_lang': self.encoder_lang,
                'idf': self.idf,
                'rescale_with_baseline': self.rescale_with_baseline,
                'delta': self.delta,
                'epsilon': self.epsilon,
                'exact_match': 'raw string equality',
            },
            'overall': overall_report,
            'by_language': {
                key: _finish(value)
                for key, value in sorted(by_language.items())
            },
            'by_category': {
                key: _finish(value)
                for key, value in sorted(by_category.items())
            },
            'by_phenomenon': {
                key: _finish(value)
                for key, value in sorted(by_phenomenon.items())
            },
            'details': details,
        }
