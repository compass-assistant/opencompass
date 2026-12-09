# Portions of this file are derived from the DeepSEA repository at
# https://github.com/google-research/deep-sea (commit
# 75b6de8bbb5b25b29600f7bd46844c08d96adf45).
# Copyright 2026 Google LLC.
# Licensed under the Apache License, Version 2.0:
# https://www.apache.org/licenses/LICENSE-2.0
"""DeepSEA multilingual benchmark integration.

Prompt text and scoring rules are ported from the DeepSEA official harness at
commit 75b6de8bbb5b25b29600f7bd46844c08d96adf45 (Apache-2.0).  The official
CrossSum unclosed-tag erratum documented in the benchmark specification is
applied here.
"""

import collections
import json
import os
import re
import zipfile
from collections import OrderedDict

from datasets import Dataset, DatasetDict

from opencompass.openicl import BaseEvaluator
from opencompass.registry import LOAD_DATASET
from opencompass.utils import get_data_path
from opencompass.utils.fileio import download_url

from .base import BaseDataset

TASKS = ('mgsm', 'indommlu', 'xquad', 'crosssum', 'wmt24')
TASK_DATASET_IDS = {
    'mgsm': 'deepsea-mgsm',
    'indommlu': 'deepsea-indommlu',
    'xquad': 'deepsea-xquad',
    'crosssum': 'deepsea-crosssum',
    'wmt24': 'deepsea-wmt24',
}
LANGUAGE_NAMES = {
    'en': 'English',
    'th': 'Thai',
    'id': 'Indonesian',
    'vi': 'Vietnamese',
    'fil': 'Filipino',
    'ceb': 'Cebuano',
    'ilo': 'Ilocano',
    'jv': 'Javanese',
    'km': 'Khmer',
    'lo': 'Lao',
    'ms': 'Malay',
    'su': 'Sundanese',
    'my': 'Burmese',
}
HIGH_SEA_LANGS = ['th', 'id', 'vi', 'fil']
LOW_SEA_LANGS = ['ceb', 'ilo', 'jv', 'km', 'lo', 'ms', 'su', 'my']
ALL_SEA_LANGS = HIGH_SEA_LANGS + LOW_SEA_LANGS
ALL_LANGS = ['en'] + ALL_SEA_LANGS
INDOMHLU_SUBJECTS = ('college_biology', 'college_chemistry',
                     'high_school_physics')
INDOMHLU_SUBJECT_COUNTS = {
    'college_biology': 245,
    'college_chemistry': 244,
    'high_school_physics': 246,
}
CROSSSUM_COUNTS = {
    'en': 500,
    'th': 101,
    'id': 500,
    'vi': 457,
    'fil': 500,
    'ceb': 500,
    'ilo': 500,
    'jv': 500,
    'km': 500,
    'lo': 500,
    'ms': 500,
    'su': 500,
    'my': 69,
}
EXPECTED_LANGS = {
    'mgsm': set(ALL_LANGS),
    'indommlu': set(ALL_LANGS),
    'xquad': set(ALL_LANGS),
    'crosssum': set(ALL_LANGS),
    'wmt24': set(ALL_SEA_LANGS),
}
DATA_PASSWORD = 'DeepSEA_Bench_2026'
DEEPSEA_REPOSITORY_URL = 'https://github.com/google-research/deep-sea'
DEEPSEA_REVISION = '75b6de8bbb5b25b29600f7bd46844c08d96adf45'
DEEPSEA_REPO_FILES = {
    'mgsm': 'data/mgsm.zip',
    'indommlu': 'data/indommlu.zip',
    'xquad': 'data/xquad.zip',
    'crosssum': 'data/crosssum.zip',
    'wmt24': 'data/wmt24.zip',
}


def build_mgsm_prompt(problem: str) -> str:
    return (
        'You are an expert in solving math reasoning problems. Please solve the'
        ' following math word problem. The problem is presented in its original'
        ' language. Please read it carefully. Please provide your step-by-step'
        ' reasoning and solution in the SAME language as the problem. Please'
        ' conclude with the final answer in the format: The final answer is'
        f' <answer>NUMERICAL_ANSWER</answer>\n{problem}')


def build_indommlu_prompt(subject: str, question: str,
                          options: list) -> str:
    opt_a = options[0] if len(options) > 0 else ''
    opt_b = options[1] if len(options) > 1 else ''
    opt_c = options[2] if len(options) > 2 else ''
    opt_d = options[3] if len(options) > 3 else ''
    return (
        'You are an expert in solving scientific reasoning problems. Please solve'
        ' the following multiple choice problem. The problem is presented in its'
        ' original language. Please read it carefully. Please provide your'
        ' thinking process in the SAME language as the problem. Please conclude'
        ' with the final answer in the format: The final answer is'
        f' <answer>OPTION</answer>\nThe following are multiple choice questions'
        f' (with answers) about {subject}.\nQuestion: {question}\nA. {opt_a}\nB.'
        f' {opt_b}\nC. {opt_c}\nD. {opt_d}')


def build_xquad_prompt(context: str, question: str) -> str:
    return (
        'You are an expert in solving question answering problems. Please solve'
        ' the following problem. Given the context and question, you should'
        ' answer the question by extracting the answer *directly* from the'
        ' context. The context and question are presented in its original'
        ' language. Please read it carefully. Please provide your thinking'
        ' process and answer in the SAME language as the problem. Please conclude'
        ' with the final answer in the format: The final answer is'
        f' <answer>ANSWER</answer>\nContext:\n{context}\nQuestion:\n{question}')


def build_crosssum_prompt(document: str, target_language_name: str) -> str:
    return (
        'You are an expert multilingual assistant specializing in text'
        ' summarization. Your task is to read the following document written in'
        ' English and generate a concise summary of it in target language. The'
        ' summary MUST be only ONE sentence and capture the absolute main idea or'
        ' most significant takeaway of the document. The summary must be'
        ' factually consistent with the source document.\nEnglish'
        f' Document:\n{document}\nPlease provide the ONE-SENTENCE summary in'
        f' {target_language_name} below:\n{target_language_name} Summary:')


def build_wmt24_prompt(input_text: str, target_language_name: str) -> str:
    return (
        'You are a professional Southeast Asia language translator, tasked with'
        ' providing translations suitable for use in Southeast Asia region. Your'
        ' goal is to accurately convey the meaning and nuances of the original'
        ' English text while adhering to target language grammar, vocabulary, and'
        ' cultural sensitivities. Produce only the target translation, without'
        ' any additional explanations or commentary.\nPlease translate the'
        f' following English text into {target_language_name}:\n{input_text}\n'
        f'{target_language_name} Translation:')


def build_prompt(task: str, language: str, subject: str, item: dict) -> str:
    language_name = LANGUAGE_NAMES[language]
    if task == 'mgsm':
        return build_mgsm_prompt(item['question'])
    if task == 'indommlu':
        return build_indommlu_prompt(subject, item['question'],
                                     item.get('options', []))
    if task == 'xquad':
        return build_xquad_prompt(item['context'], item['question'])
    if task == 'crosssum':
        return build_crosssum_prompt(item['text'], language_name)
    if task == 'wmt24':
        return build_wmt24_prompt(item['source'], language_name)
    raise ValueError(f'Unknown DeepSEA task: {task}')


def extract_qa_answer(output: str) -> str:
    if not output:
        return ''
    matches_tagged = re.findall(r'<answer>(.*?)</answer>', output,
                                re.DOTALL)
    if matches_tagged:
        raw_answer = matches_tagged[-1].strip()
    else:
        match_phrase = re.search(r'answer is\s+(.*)', output,
                                 re.IGNORECASE)
        raw_answer = match_phrase.group(1).strip() if match_phrase else ''
    if raw_answer:
        if raw_answer.upper().endswith('ANSWER'):
            raw_answer = raw_answer[:-len('ANSWER')].strip()
        if raw_answer.upper().startswith('ANSWER'):
            raw_answer = raw_answer[len('ANSWER'):].strip()
        if raw_answer.endswith('</answer>'):
            raw_answer = raw_answer[:-len('</answer>')].strip()
        match = re.search(r'<([^<>]+)', raw_answer)
        if match:
            raw_answer = match.group(1)
        if raw_answer.endswith('.'):
            raw_answer = raw_answer[:-1].strip()
    return raw_answer


def extract_number(output: str) -> str:
    if output is None:
        return ''
    matched_text = re.findall(r'<answer>(.*?)</answer>', output,
                              re.DOTALL)
    if matched_text:
        output = matched_text[-1]
    output = output.replace(',', '').strip()
    match = re.search(r'(-?\d+[\d\.]*)', output)
    if match:
        val = match.group(0)
        try:
            value = float(val)
            if value.is_integer():
                return str(int(value))
            return str(value)
        except ValueError:
            return val
    return output


def extract_option(output: str) -> str:
    if output is None:
        return ''
    matched_text = re.findall(r'<answer>(.*?)</answer>', output,
                              re.DOTALL)
    if matched_text:
        output = matched_text[-1]
    match = re.search(r'\b([A-D])\b', output)
    if match:
        return match.group(1)
    match = re.search(r'\b([a-d])\b', output)
    if match:
        return match.group(1).upper()
    return output.strip()


def extract_summary(model_output: str) -> str:
    if not model_output:
        return ''
    if '<Target_Summary>' in model_output:
        match_closed = re.search(
            r'<Target_Summary>(.*?)</Target_Summary>', model_output,
            re.DOTALL)
        if match_closed:
            return match_closed.group(1)
        return model_output.split('<Target_Summary>', 1)[1]
    if 'Summary:' in model_output:
        return model_output.split('Summary:')[1].strip()
    if '\n\n**' in model_output:
        return model_output.split('\n\n**')[0].strip()
    return model_output


def compute_token_f1(gold: str, prediction: str) -> float:
    gold_tokens = re.sub(r'[^\w\s]', '', gold.lower()).split()
    pred_tokens = re.sub(r'[^\w\s]', '', prediction.lower()).split()
    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0
    common = collections.Counter(gold_tokens) & collections.Counter(pred_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def deepsea_archive_url(task: str) -> str:
    """Return the revision-pinned public URL for one DeepSEA archive."""
    return (f'https://raw.githubusercontent.com/google-research/deep-sea/'
            f'{DEEPSEA_REVISION}/{DEEPSEA_REPO_FILES[task]}')


def deepsea_archive_path(task: str) -> str:
    """Return the default cache location for one encrypted DeepSEA ZIP."""
    cache_root = os.environ.get('COMPASS_DATA_CACHE')
    if not cache_root:
        cache_root = os.path.join(os.path.expanduser('~'), '.cache',
                                  'opencompass')
    return os.path.join(cache_root, 'deepsea', DEEPSEA_REVISION,
                        os.path.basename(DEEPSEA_REPO_FILES[task]))


def acquire_deepsea_archive(task: str) -> str:
    """Download and retain one encrypted archive when no override is set."""
    archive_path = deepsea_archive_path(task)
    if not os.path.exists(archive_path):
        download_url(deepsea_archive_url(task),
                     os.path.dirname(archive_path),
                     os.path.basename(archive_path))
    return archive_path


def _resolve_data_file(path: str, task: str) -> str:
    if not path or path == TASK_DATASET_IDS[task]:
        return acquire_deepsea_archive(task)
    resolved = get_data_path(path)
    if os.path.isdir(resolved):
        return os.path.join(resolved, f'{task}.json')
    return resolved


def load_task_json(path: str = None, task: str = None,
                   validate: bool = True) -> dict:
    """Load one task from its JSON file or password-protected ZIP archive."""
    resolved = _resolve_data_file(path, task)
    expected_name = f'{task}.json'
    if zipfile.is_zipfile(resolved):
        with zipfile.ZipFile(resolved) as archive:
            names = [name for name in archive.namelist()
                     if not name.endswith('/')]
            if names != [expected_name]:
                raise ValueError(
                    f'{resolved} must contain exactly one root {expected_name}; '
                    f'found {names!r}')
            raw = archive.read(expected_name, pwd=DATA_PASSWORD.encode())
        payload = json.loads(raw.decode('utf-8'))
    else:
        with open(resolved, 'r', encoding='utf-8') as file:
            payload = json.load(file)
    if validate:
        validate_task_payload(payload, task)
    return payload


def validate_task_payload(payload: dict, task: str) -> None:
    if not isinstance(payload, dict):
        raise ValueError(f'{task} payload must be a JSON object')
    languages = list(payload)
    if set(languages) != EXPECTED_LANGS[task]:
        raise ValueError(
            f'{task} language keys mismatch: expected '
            f'{sorted(EXPECTED_LANGS[task])}, got {sorted(languages)}')
    for language in languages:
        entry = payload[language]
        if not isinstance(entry, dict) or 'test' not in entry:
            raise ValueError(f'{task}/{language} is missing test data')
        test = entry['test']
        if task == 'indommlu':
            if not isinstance(test, dict) or set(test) != set(
                    INDOMHLU_SUBJECTS):
                raise ValueError(
                    f'indommlu/{language} subject keys mismatch')
            for subject in INDOMHLU_SUBJECTS:
                items = test[subject]
                if not isinstance(items, list):
                    raise ValueError(
                        f'indommlu/{language}/{subject} must be a list')
                if len(items) != INDOMHLU_SUBJECT_COUNTS[subject]:
                    raise ValueError(
                        f'indommlu/{language}/{subject} count mismatch')
        else:
            if not isinstance(test, list):
                raise ValueError(f'{task}/{language}/test must be a list')
            if task == 'crosssum':
                expected = CROSSSUM_COUNTS[language]
            elif task == 'wmt24':
                expected = 997
            elif task == 'mgsm':
                expected = 250
            else:
                expected = 1190
            if len(test) != expected:
                raise ValueError(
                    f'{task}/{language} count mismatch: expected {expected}, '
                    f'got {len(test)}')


def iter_task_records(task: str, payload: dict):
    """Yield records in the pinned task/language/subject/item order."""
    for language, entry in payload.items():
        test = entry['test']
        if task == 'indommlu':
            for subject, items in test.items():
                for index, item in enumerate(items):
                    yield _record(task, language, subject, index, item)
        else:
            for index, item in enumerate(test):
                yield _record(task, language, '', index, item)


def _record(task, language, subject, index, item):
    if subject:
        sample_id = f'{task}/{language}/{subject}/{index:05d}'
    else:
        sample_id = f'{task}/{language}/{index:05d}'
    return {
        'sample_id': sample_id,
        'task': task,
        'lang': language,
        'subject': subject,
        'item_index': index,
        'item': item,
    }


def read_subset_ids(subset_file: str) -> list:
    with open(subset_file, 'r', encoding='utf-8') as file:
        subset = json.load(file)
    if isinstance(subset, list):
        selected_ids = subset
    elif isinstance(subset, dict):
        selected_ids = subset.get('selected_ids')
    else:
        raise ValueError('DeepSEA subset must be a JSON object or list')
    if (not isinstance(selected_ids, list) or not selected_ids
            or not all(isinstance(value, str) for value in selected_ids)):
        raise ValueError('DeepSEA subset selected_ids must be non-empty strings')
    return selected_ids


def _row_from_record(record: dict) -> dict:
    item = record['item']
    row = dict(item)
    row.update({
        'sample_id': record['sample_id'],
        'task': record['task'],
        'lang': record['lang'],
        'subject': record['subject'],
        'prompt': build_prompt(record['task'], record['lang'],
                               record['subject'], item),
    })
    if record['task'] == 'xquad':
        row['reference'] = item['answers'][0]['text']
    return row


class DeepSEABaseDataset(BaseDataset):
    task = None
    output_column = None

    @classmethod
    def load(cls, path: str = None, subset_file: str = None,
             validate: bool = True, **kwargs):
        payload = load_task_json(path, cls.task, validate=validate)
        records = list(iter_task_records(cls.task, payload))
        if subset_file:
            selected_ids = read_subset_ids(subset_file)
            task_ids = {record['sample_id'] for record in records}
            requested = {
                sample_id for sample_id in selected_ids
                if sample_id.startswith(f'{cls.task}/')
            }
            unknown = requested - task_ids
            if unknown:
                raise ValueError(
                    f'Unknown {cls.task} subset sample_ids: {sorted(unknown)}')
            records = [record for record in records
                       if record['sample_id'] in requested]
        rows = [_row_from_record(record) for record in records]
        return DatasetDict({'test': Dataset.from_list(rows)})


@LOAD_DATASET.register_module()
class DeepSEAMGSMDataset(DeepSEABaseDataset):
    task = 'mgsm'
    output_column = 'answer'


@LOAD_DATASET.register_module()
class DeepSEAIndoMMLUDataset(DeepSEABaseDataset):
    task = 'indommlu'
    output_column = 'answer'


@LOAD_DATASET.register_module()
class DeepSEAXQuADDataset(DeepSEABaseDataset):
    task = 'xquad'
    output_column = 'reference'


@LOAD_DATASET.register_module()
class DeepSEACrossSumDataset(DeepSEABaseDataset):
    task = 'crosssum'
    output_column = 'summary'


@LOAD_DATASET.register_module()
class DeepSEAWMT24Dataset(DeepSEABaseDataset):
    task = 'wmt24'
    output_column = 'target'


def _chrf_metric():
    try:
        from sacrebleu.metrics import CHRF
    except ImportError as exc:
        raise ImportError(
            'sacrebleu>=2.4.0 is required for DeepSEA chrF scoring') from exc
    return CHRF(word_order=0)


def _add_sea_averages(scores: dict) -> dict:
    ordered = OrderedDict()
    for language in ALL_LANGS:
        if language in scores:
            ordered[language] = scores[language]
    if all(language in scores for language in HIGH_SEA_LANGS):
        ordered['High SEA Avg'] = sum(
            scores[language] for language in HIGH_SEA_LANGS) / len(
                HIGH_SEA_LANGS)
    if all(language in scores for language in LOW_SEA_LANGS):
        ordered['Low SEA Avg'] = sum(
            scores[language] for language in LOW_SEA_LANGS) / len(
                LOW_SEA_LANGS)
    if all(language in scores for language in ALL_SEA_LANGS):
        ordered['All SEA Avg'] = sum(
            scores[language] for language in ALL_SEA_LANGS) / len(
                ALL_SEA_LANGS)
    return ordered


class DeepSEAEvaluator(BaseEvaluator):
    task = None

    def score(self, predictions, references, test_set):
        if len(predictions) != len(references) or len(predictions) != len(
                test_set):
            raise ValueError(
                f'DeepSEA {self.task} prediction/reference/test count mismatch')
        rows = [dict(row) for row in test_set]
        for prediction in predictions:
            if not isinstance(prediction, str):
                raise ValueError(
                    f'DeepSEA {self.task} predictions must all be strings')
        if self.task == 'mgsm':
            scores, details = self._score_mgsm(predictions, references, rows)
        elif self.task == 'indommlu':
            scores, details = self._score_indommlu(predictions, references,
                                                   rows)
        elif self.task == 'xquad':
            scores, details = self._score_xquad(predictions, references, rows)
        elif self.task == 'crosssum':
            scores, details = self._score_crosssum(predictions, references,
                                                   rows)
        elif self.task == 'wmt24':
            scores, details = self._score_wmt24(predictions, references, rows)
        else:
            raise ValueError(f'Unknown DeepSEA task: {self.task}')
        result = dict(_add_sea_averages(scores))
        result['details'] = details
        return result

    def _detail(self, row, prediction, gold, score, parsed_prediction,
                parsed_gold):
        detail = {
            'sample_id': row['sample_id'],
            'task': self.task,
            'lang': row['lang'],
            'subject': row.get('subject', ''),
            'prediction': prediction,
            'gold': gold,
            'score': float(score),
            'parsed_prediction': parsed_prediction,
            'parsed_gold': parsed_gold,
        }
        if self.task in ('mgsm', 'indommlu'):
            detail['correct'] = bool(score == 100.0)
        return detail

    def _score_mgsm(self, predictions, references, rows):
        grouped = OrderedDict()
        details = []
        for prediction, reference, row in zip(predictions, references, rows):
            gold = extract_number(str(reference))
            parsed = extract_number(prediction)
            correct = gold == parsed and gold != ''
            score = 100.0 if correct else 0.0
            grouped.setdefault(row['lang'], []).append(score)
            details.append(
                self._detail(row, prediction, reference, score, parsed, gold))
        scores = {lang: sum(values) / len(values)
                  for lang, values in grouped.items()}
        return scores, details

    def _score_indommlu(self, predictions, references, rows):
        subject_groups = OrderedDict()
        details = []
        for prediction, reference, row in zip(predictions, references, rows):
            gold = str(reference).strip().upper()
            parsed = extract_option(prediction)
            correct = gold == parsed and gold != ''
            score = 100.0 if correct else 0.0
            key = (row['lang'], row['subject'])
            subject_groups.setdefault(key, []).append(score)
            details.append(
                self._detail(row, prediction, reference, score, parsed, gold))
        per_language = OrderedDict()
        for (language, _), values in subject_groups.items():
            per_language.setdefault(language, []).append(
                sum(values) / len(values))
        scores = {language: sum(values) / len(values)
                  for language, values in per_language.items()}
        return scores, details

    def _score_xquad(self, predictions, references, rows):
        grouped = OrderedDict()
        details = []
        for prediction, reference, row in zip(predictions, references, rows):
            parsed = extract_qa_answer(prediction)
            f1 = compute_token_f1(reference, parsed)
            score = f1 * 100.0
            grouped.setdefault(row['lang'], []).append(score)
            details.append(
                self._detail(row, prediction, reference, score, parsed,
                             reference))
        scores = {lang: sum(values) / len(values)
                  for lang, values in grouped.items()}
        return scores, details

    def _score_crosssum(self, predictions, references, rows):
        metric = _chrf_metric()
        grouped = OrderedDict()
        for prediction, reference, row in zip(predictions, references, rows):
            grouped.setdefault(row['lang'], []).append(
                (prediction, reference, row))
        scores = OrderedDict()
        details = []
        for language, items in grouped.items():
            hyps = [extract_summary(item[0]) for item in items]
            refs = [item[1] for item in items]
            scores[language] = metric.corpus_score(hyps, [refs]).score
            for (prediction, reference, row), hypothesis in zip(items, hyps):
                sentence = metric.sentence_score(hypothesis, [reference]).score
                details.append(
                    self._detail(row, prediction, reference, sentence,
                                 hypothesis, reference))
        return scores, details

    def _score_wmt24(self, predictions, references, rows):
        metric = _chrf_metric()
        grouped = OrderedDict()
        for prediction, reference, row in zip(predictions, references, rows):
            grouped.setdefault(row['lang'], []).append(
                (prediction, reference, row))
        scores = OrderedDict()
        details = []
        for language, items in grouped.items():
            hyps = [item[0].strip() for item in items]
            refs = [item[1] for item in items]
            scores[language] = metric.corpus_score(hyps, [refs]).score
            for (prediction, reference, row), hypothesis in zip(items, hyps):
                sentence = metric.sentence_score(hypothesis, [reference]).score
                details.append(
                    self._detail(row, prediction, reference, sentence,
                                 hypothesis, reference))
        return scores, details


class DeepSEAMGSMEvaluator(DeepSEAEvaluator):
    task = 'mgsm'


class DeepSEAIndoMMLUEvaluator(DeepSEAEvaluator):
    task = 'indommlu'


class DeepSEAXQuADEvaluator(DeepSEAEvaluator):
    task = 'xquad'


class DeepSEACrossSumEvaluator(DeepSEAEvaluator):
    task = 'crosssum'


class DeepSEAWMT24Evaluator(DeepSEAEvaluator):
    task = 'wmt24'
