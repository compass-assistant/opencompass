"""RegExtract dataset and deterministic evaluation.

Pinned benchmark source: IBM/PFAS-regulations at repository revision
842a78ca45a3d426a5b4613181268236b5c60593.  The evaluation corpus is the
twenty ``golden_dataset_txts/document-NN.txt`` inputs paired with the twenty
``golden_dataset_json/document-NN.json`` gold files.  Scoring follows
``evaluation.py`` from the same revision, including its per-field ROUGE-Lsum
provenance metric, case-insensitive value matching, greedy regulation
matching over type/date/who/products, and document-level averaging.

The source_errata resolutions from the benchmark spec are applied here:
non-string predicted PFAS definition values are passed through the normal
comparison helper instead of raising, non-object top-level predictions and
non-list ``regulations`` values are structurally invalid, and invalid
documents are excluded from every aggregate mean.
"""

import hashlib
import json
import os
import re

from datasets import Dataset
from rouge_score import rouge_scorer

from opencompass.openicl import BaseEvaluator
from opencompass.registry import ICL_EVALUATORS, LOAD_DATASET
from opencompass.utils import (DEFAULT_DATA_FOLDER, download_url_to_file,
                               get_data_path)
from opencompass.utils.datasets_info import DATASETS_MAPPING

from .base import BaseDataset

REGEXTRACT_REVISION = '842a78ca45a3d426a5b4613181268236b5c60593'
REGEXTRACT_DATASET_ID = 'opencompass/RegExtract'
REGEXTRACT_DOCUMENT_COUNT = 20
REGEXTRACT_REGULATION_COUNT = 46
REGEXTRACT_DOCUMENT_IDS = tuple(
    f'document-{index:02d}'
    for index in range(1, REGEXTRACT_DOCUMENT_COUNT + 1))
REGEXTRACT_RAW_BASE = (
    'https://raw.githubusercontent.com/IBM/PFAS-regulations/'
    f'{REGEXTRACT_REVISION}/')

# SHA-256 values copied from the frozen dataset manifest (E1/E7).
REGEXTRACT_TXT_SHA256 = (
    '35f291e21bf1b5f798cd066cad30eaaf979fd96000ae83f9cd9d5e548c7134db',
    '60314e1e482d29ab0bd9106aa2029bebbc9fdf3e173269fc35cead1e5b73b3e0',
    '8d5412c04b007d2aea12a1145d87660ccdf7f803e4904cef43e79843987bd5af',
    'c1e17ba2aa4005e7e8775eb2a8acfbe50600b00d51d183800fac8a0f80a799d1',
    '68d532049beaf6d99895ef872ec7d069e1776d2cf4221f82e57f7e12a23a4f51',
    '9db7d88a6dae6cbb6129d3ea00d1ceb57972c8828bb47135c1488f70dd9a960b',
    '6bb43ff2930c28937f89a6719113a4453b707f0779d3dadab0905ac53828990c',
    'ee6bce354ca0b488ac552ac30187fcd97fd7a80c60e674651bb88505871979c9',
    '18ce6b1169ac673b16381c270a90562b911db913e53e83c21ff0453c6a2a05f1',
    'ad6a218b8b01d1f0f6f22724e53d0a3926cf29bb0728b4791168948bd6c94e95',
    'd82e8cb035dca3ecafdff8558037aeeb804546331abbffdf690434f604b23cba',
    '78145c0b98b02601c901bbd0f99d053bab282b8384dc291c572910a23c4151ee',
    'd8dc8cc1eb8a11b8ec7a18a0f9228398daf117bf28691c4887aaab50c05905f3',
    '6cf5078299c39b1056731d8dfdaaceee8b6ef51111652b379e82ea2a10a449a1',
    'c08d2872b5e49826049d4a8ca8a0d4cc7ebb88151c2ff76aad8e100ec79e05e2',
    'df52ce8b4161bdf8580c9239ef0a3cc2a8c3f5094e70002f8418068d9a59edc3',
    '8c12d1fdd90e9ab4bcf211b471677df341431bafe42ae2b680df5d24fed33fed',
    '626e7ce792aa288fb38e0744162f69fe46e207680839a722ed96734a5aeedcc0',
    '1deca866c7ea3cc2a44a90904ba47e8e3fadaf58ad34e525a9b055c9e2d9e53b',
    '6bdbce30cc8133b4dc8c8cccab1d2f77409789fa09f3c64b22907867a62884a4',
)
REGEXTRACT_GOLD_SHA256 = (
    '75fb97430c840dd56e34a24309e9b01f95d7e92ae8df10aa1fd11456b0b4b438',
    '8b11b343da1907d4b2e32f03151a9ea740c468784cc6ff8d253cae0598d7685d',
    'a364bb57105fb37e5b7e071053b10fa3adf89ce12d68e1ed8999b4a09c964626',
    '577a813907a01eb3a08b045e96b0e02311411d2e9f241b9eb138ea5fe043d5e7',
    'b01252fec163814254ed5616ea1f43f34a98716269a2caab9c832f19d9ad4e11',
    '84fa0d61bdb0b05c9118cbcc9d798cf990ebb75679856ad3362eca0558e8a44b',
    '8c5bcd9c6c9074ad78abc8acd1ab6dee6a89985fec6ba900a3b311e7788e96ba',
    '03d6df083ee0578c4a40767aa146a34e87459720cf61876030617f9965034a10',
    '94cd8b3a933b89e0099330cbca4d097335efaa3f7b19308b1fc0ffd76d36978f',
    'a182d18b0f992313259e159706fefb749ba951daa8fd0070f8f07d59e30b7679',
    '2e3b035fe61c814493bb56dd6772f1b805ada6a0acff292a6994efbd99b691c2',
    '2338b4785c5e68f0cc54e511e461a2837fe0e54035285c9f7f807ca6c9426d20',
    '31641966d0a8b64bdf0c34ea97ee2937432596585545a7f4b287ada04cf1b8d5',
    '1de1329d472b8161753791c91ce7611e01db5770aebf9b36e06d932f36528af9',
    '4d0e4ae758f934d11a08eb9fb802c6a1bf588b9cfab8a0a9ef7a048373fd63f1',
    '49254b793bf6998632c15c88b6018cab31a8565dbe08e23ca7f540ebfab95dd3',
    '5dbfa18d94eb4207e38f205989ddf5449558510204056dbb2824bbad8b7ae410',
    '913f468adcaa07edd7bc6db820fc66fc372c2c0a935f9acdd39c783b5574e8cc',
    'ebe3867f7161be039a686006fa6b3608ae3b30882283b1674178f368059ad376',
    '5a6eabc966a684b77af390895bb127c9562dedf232f04ec59b8c287854dab9d8',
)
REGEXTRACT_FROZEN_FILES = tuple(
    (f'golden_dataset_txts/document-{index:02d}.txt', digest)
    for index, digest in enumerate(REGEXTRACT_TXT_SHA256, start=1)
) + tuple(
    (f'golden_dataset_json/document-{index:02d}.json', digest)
    for index, digest in enumerate(REGEXTRACT_GOLD_SHA256, start=1))


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _ensure_frozen_corpus(root):
    for relative_path, expected_sha256 in REGEXTRACT_FROZEN_FILES:
        destination = os.path.join(root, relative_path)
        if (os.path.isfile(destination)
                and _sha256_file(destination) == expected_sha256):
            continue
        os.makedirs(os.path.dirname(destination), exist_ok=True)
        download_url_to_file(
            REGEXTRACT_RAW_BASE + relative_path,
            destination,
            hash_prefix=expected_sha256,
            progress=False,
        )


def _resolve_data_root(path):
    if path != REGEXTRACT_DATASET_ID:
        return get_data_path(path)

    local_path = DATASETS_MAPPING[REGEXTRACT_DATASET_ID]['local']
    cache_dir = os.environ.get('COMPASS_DATA_CACHE', '')
    if cache_dir:
        _ensure_frozen_corpus(os.path.join(cache_dir, local_path))
    elif os.path.exists(local_path):
        _ensure_frozen_corpus(local_path)
    else:
        _ensure_frozen_corpus(os.path.join(DEFAULT_DATA_FOLDER, local_path))
    return get_data_path(path)


METADATA_FIELDS = ('title', 'location', 'reference', 'status', 'date',
                   'pfas_definition')
REGULATION_FIELDS = ('type', 'date', 'who', 'products')
_BENCHMARK_TOP_LEVEL_FIELDS = METADATA_FIELDS + ('regulations', )

METRIC_KEYS = (
    'title_value',
    'title_provenance',
    'location_value',
    'location_provenance',
    'reference_value',
    'reference_provenance',
    'status_value',
    'status_provenance',
    'date_value',
    'date_provenance',
    'pfas_definition_value',
    'pfas_definition_provenance',
    'regulations_match_precision',
    'regulations_match_recall',
    'regulations_match_f1',
    'regulations_value_avg_score',
    'regulations_provenance_avg_score',
    'regulations_type_value_avg_score',
    'regulations_type_provenance_avg_score',
    'regulations_who_value_avg_score',
    'regulations_who_provenance_avg_score',
    'regulations_date_value_avg_score',
    'regulations_date_provenance_avg_score',
    'regulations_products_value_avg_score',
    'regulations_products_provenance_avg_score',
    'num_pred_regulations',
)

_ROUGE_SCORER = None


def _get_rouge_scorer():
    global _ROUGE_SCORER
    if _ROUGE_SCORER is None:
        _ROUGE_SCORER = rouge_scorer.RougeScorer(['rougeL', 'rougeLsum'],
                                                 use_stemmer=True)
    return _ROUGE_SCORER


def rouge_similarity(gt_value, pred_value):
    """ROUGE-Lsum F1 with the official None semantics."""
    if gt_value is None and pred_value is None:
        return 1.0
    if gt_value is None or pred_value is None:
        return 0.0
    scores = _get_rouge_scorer().score(str(gt_value), str(pred_value))
    return scores['rougeLsum'].fmeasure


def f1_score_list(gt_list, pred_list):
    """Case-insensitive unique-item set F1, as in the official scorer."""
    gt_set = {
        item.lower() if isinstance(item, str) else item
        for item in (gt_list or [])
    }
    pred_set = {
        item.lower() if isinstance(item, str) else item
        for item in (pred_list or [])
    }
    if not gt_set and not pred_set:
        return 1.0
    tp = len(gt_set & pred_set)
    fp = len(pred_set - gt_set)
    fn = len(gt_set - pred_set)
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compare_value_field(field, gt_value, pred_value):
    if field in ('currently_unavoidable', 'intentionally_added'):
        return float(gt_value == pred_value)
    if field in ('who', 'action', 'products', 'exceptions'):
        return f1_score_list(gt_value, pred_value)
    if field == 'title':
        return rouge_similarity(gt_value, pred_value)
    if isinstance(gt_value, str) or isinstance(pred_value, str):
        gt_value = gt_value.lower() if isinstance(gt_value, str) else gt_value
        pred_value = (pred_value.lower()
                      if isinstance(pred_value, str) else pred_value)
        return float(gt_value == pred_value)
    return float(gt_value == pred_value)


def compare_provenance_field(gt_provenance, pred_provenance):
    return rouge_similarity(gt_provenance, pred_provenance)


def compare_regulation_combined(gt_regulation, pred_regulation):
    """Score the four benchmark regulation fields for one pair."""
    value_scores = {}
    provenance_scores = {}
    for field in REGULATION_FIELDS:
        pred_field = 'reg_type' if (field == 'type'
                                    and 'type' not in pred_regulation) else field
        target = pred_regulation.get(pred_field)
        gt_field = gt_regulation.get(field)
        if not isinstance(target, dict):
            gt_value = (gt_field.get('value')
                        if isinstance(gt_field, dict) else gt_field)
            value_scores[field] = compare_value_field(field, gt_value,
                                                      target)
            provenance_scores[field] = 0.0
            continue

        pred_value = target.get('value')
        pred_provenance = target.get('provenance')
        gt_value = gt_field.get('value') if isinstance(gt_field, dict) else None
        gt_provenance = (gt_field.get('provenance')
                         if isinstance(gt_field, dict) else None)
        value_scores[field] = compare_value_field(field, gt_value, pred_value)
        provenance_scores[field] = compare_provenance_field(
            gt_provenance, pred_provenance)
    return value_scores, provenance_scores


def compare_code_combined(gt, pred):
    """Per-document RegExtract score.

    Mirrors ``compare_code_combined`` from the pinned evaluation.py, with the
    documented errata fix for non-string PFAS definition predictions.
    """
    scores = {}
    for field in METADATA_FIELDS:
        gt_field = gt.get(field)
        pred_field = pred.get(field)
        gt_value = (gt_field.get('value')
                    if isinstance(gt_field, dict) else gt_field)
        pred_value = (pred_field.get('value')
                      if isinstance(pred_field, dict) else pred_field)
        if (field == 'pfas_definition' and isinstance(pred_value, str)
                and 'mpart' in pred_value):
            pred_value = 'single_fluorinated_carbon'
        scores[f'{field}_value'] = compare_value_field(field, gt_value,
                                                       pred_value)

        gt_provenance = (gt_field.get('provenance')
                         if isinstance(gt_field, dict) else None)
        if not isinstance(pred_field, dict):
            scores[f'{field}_provenance'] = 0.0
            continue
        scores[f'{field}_provenance'] = compare_provenance_field(
            gt_provenance, pred_field.get('provenance'))

    gt_regulations = gt.get('regulations', [])
    pred_regulations = pred.get('regulations', [])

    value_reg_scores = []
    prov_reg_scores = []
    field_value_scores = {field: [] for field in REGULATION_FIELDS}
    field_prov_scores = {field: [] for field in REGULATION_FIELDS}
    matched = set()

    for gt_regulation in gt_regulations:
        best_score = 0
        best_prov_score = 0
        best_pred_idx = -1
        best_value_field_scores = None
        best_prov_field_scores = None
        for pred_idx, pred_regulation in enumerate(pred_regulations):
            if pred_idx in matched:
                continue
            value_scores, prov_scores = compare_regulation_combined(
                gt_regulation, pred_regulation)
            value_score = sum(value_scores.values()) / len(value_scores)
            prov_score = sum(prov_scores.values()) / len(prov_scores)
            if value_score > best_score:
                best_score = value_score
                best_prov_score = prov_score
                best_pred_idx = pred_idx
                best_value_field_scores = value_scores
                best_prov_field_scores = prov_scores

        if best_pred_idx >= 0:
            matched.add(best_pred_idx)
        value_reg_scores.append(best_score)
        prov_reg_scores.append(best_prov_score)
        for field in REGULATION_FIELDS:
            field_value_scores[field].append(
                best_value_field_scores[field]
                if best_value_field_scores is not None else 0)
            field_prov_scores[field].append(
                best_prov_field_scores[field]
                if best_prov_field_scores is not None else 0)

    num_matched = len(matched)
    num_gt = len(gt_regulations)
    num_pred = len(pred_regulations)
    precision = num_matched / num_pred if num_pred > 0 else 0.0
    recall = num_matched / num_gt if num_gt > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall > 0 else 0.0)
    scores['regulations_match_precision'] = precision
    scores['regulations_match_recall'] = recall
    scores['regulations_match_f1'] = f1
    scores['regulations_value_avg_score'] = (
        sum(value_reg_scores) / len(gt_regulations) if gt_regulations else 1.0)
    scores['regulations_provenance_avg_score'] = (
        sum(prov_reg_scores) / len(gt_regulations) if gt_regulations else 1.0)
    for field in REGULATION_FIELDS:
        scores[f'regulations_{field}_value_avg_score'] = (
            sum(field_value_scores[field]) / len(field_value_scores[field])
            if gt_regulations else 1.0)
        scores[f'regulations_{field}_provenance_avg_score'] = (
            sum(field_prov_scores[field]) / len(field_prov_scores[field])
            if gt_regulations else 1.0)
    scores['num_pred_regulations'] = len(pred_regulations)
    return scores


def parse_prediction(prediction):
    """Apply the official greedy JSON-object parser to a final answer."""
    if not isinstance(prediction, str):
        return None, 'prediction is not a string'
    match = re.search(r'\{[\s\S]*\}', prediction)
    if match is None:
        return None, 'no JSON object found in generated_text'
    try:
        parsed = json.loads(match.group(0))
    except (ValueError, TypeError) as exc:
        return None, f'JSON decode failed: {exc}'
    if not isinstance(parsed, dict):
        return None, 'top-level JSON value is not an object'
    results = parsed.get('results')
    if (not any(field in parsed for field in _BENCHMARK_TOP_LEVEL_FIELDS)
            and isinstance(results, list) and results
            and isinstance(results[0], dict)
            and 'generated_text' in results[0]):
        return None, 'raw results[0].generated_text envelope'
    if 'regulations' in parsed and not isinstance(parsed['regulations'],
                                                  list):
        return None, 'regulations is not a list'
    return parsed, None


@LOAD_DATASET.register_module()
class RegExtractDataset(BaseDataset):
    """Twenty paired RegExtract documents and golden JSON objects."""

    @staticmethod
    def load(path, sample_ids=None, prompt=None):
        root = _resolve_data_root(path)
        if not isinstance(root, str) or not os.path.isdir(root):
            raise FileNotFoundError(
                'RegExtract data root not found: '
                f'{root!r}. Provide the pinned IBM/PFAS-regulations checkout '
                'at $COMPASS_DATA_CACHE/regextract/'
                f'{REGEXTRACT_REVISION} or pass an absolute directory path.')

        txt_dir = os.path.join(root, 'golden_dataset_txts')
        gold_dir = os.path.join(root, 'golden_dataset_json')
        txt_names = sorted(name for name in os.listdir(txt_dir)
                           if re.fullmatch(r'document-\d+\.txt', name))
        gold_names = sorted(name for name in os.listdir(gold_dir)
                            if re.fullmatch(r'document-\d+\.json', name))
        txt_stems = [name[:-len('.txt')] for name in txt_names]
        gold_stems = [name[:-len('.json')] for name in gold_names]
        if txt_stems != gold_stems or txt_stems != list(
                REGEXTRACT_DOCUMENT_IDS):
            raise ValueError(
                'RegExtract requires the exact ordered document-01 through '
                f'document-{REGEXTRACT_DOCUMENT_COUNT:02d} txt/gold universe; '
                f'found {txt_stems} vs {gold_stems}')

        if prompt is not None and (not isinstance(prompt, str) or not prompt):
            raise ValueError('prompt must be a non-empty string when provided')

        rows = []
        regulation_count = 0
        for row_index, stem in enumerate(txt_stems):
            with open(os.path.join(txt_dir, f'{stem}.txt'), 'r',
                      encoding='utf-8') as handle:
                document_text = handle.read()
            with open(os.path.join(gold_dir, f'{stem}.json'), 'r',
                      encoding='utf-8') as handle:
                gold = json.load(handle)
            if not isinstance(gold, dict):
                raise ValueError(f'{stem}.json is not a JSON object')
            regulations = gold.get('regulations')
            if not isinstance(regulations, list):
                raise ValueError(f'{stem}.json has a non-list regulations')
            regulation_count += len(regulations)
            row = {
                'document_id': stem,
                'document_text': document_text,
                'gold': json.dumps(gold, ensure_ascii=False),
                'subdivision': 'regextract',
                'idx': row_index,
            }
            if prompt is not None:
                row['prompt'] = prompt + '\n\nDocument:\n' + document_text
            rows.append(row)

        if len(rows) != REGEXTRACT_DOCUMENT_COUNT:
            raise ValueError(
                'RegExtract requires exactly '
                f'{REGEXTRACT_DOCUMENT_COUNT} documents, found {len(rows)}')
        if regulation_count != REGEXTRACT_REGULATION_COUNT:
            raise ValueError(
                'RegExtract requires exactly '
                f'{REGEXTRACT_REGULATION_COUNT} gold regulations, found '
                f'{regulation_count}')
        if sample_ids is not None:
            if not isinstance(sample_ids, (list, tuple)) or not sample_ids:
                raise ValueError(
                    'sample_ids must be a non-empty ordered list')
            row_map = {row['document_id']: row for row in rows}
            missing = [
                sample_id for sample_id in sample_ids
                if str(sample_id) not in row_map
            ]
            if missing:
                raise ValueError(
                    f'Unknown RegExtract sample_ids: {missing}')
            rows = [row_map[str(sample_id)] for sample_id in sample_ids]
        return Dataset.from_list(rows)


@ICL_EVALUATORS.register_module()
class RegExtractEvaluator(BaseEvaluator):
    """Deterministic, judge-free RegExtract document scoring."""

    def score(self, predictions, references, test_set=None):
        if len(predictions) != len(references):
            return {
                'error': 'predictions and references have different length'
            }

        if test_set is None:
            sample_ids = [str(index) for index in range(len(predictions))]
        else:
            sample_ids = list(test_set['document_id'])

        details = []
        valid_scores = []
        for sample_id, prediction, reference in zip(sample_ids, predictions,
                                                    references):
            detail = {
                'sample_id': sample_id,
                'prediction': prediction,
                'valid': False,
                'score': None,
            }
            parsed, parse_error = parse_prediction(prediction)
            if parse_error is not None:
                detail['invalid_reason'] = parse_error
                details.append(detail)
                continue
            if isinstance(reference, str):
                gold = json.loads(reference)
            else:
                gold = reference
            document_scores = compare_code_combined(gold, parsed)
            document_scores = {
                key: float(document_scores[key])
                for key in METRIC_KEYS
            }
            detail['valid'] = True
            detail['score'] = document_scores['regulations_match_f1']
            detail.update(document_scores)
            details.append(detail)
            valid_scores.append(document_scores)

        result = {}
        if valid_scores:
            for key in METRIC_KEYS:
                result[key] = float(
                    sum(scores[key] for scores in valid_scores) /
                    len(valid_scores))
            result['valid_count'] = len(valid_scores)
            result['invalid_count'] = len(details) - len(valid_scores)
        else:
            for key in METRIC_KEYS:
                result[key] = None
            result['valid_count'] = 0
            result['invalid_count'] = len(details)
        result['details'] = details
        return result
